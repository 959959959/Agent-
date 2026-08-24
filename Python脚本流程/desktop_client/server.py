"""Local-only HTTP API and static desktop UI server."""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import platform
import re
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import urllib.parse
import webbrowser
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from live_clip_agent.contracts import (
    ContractError, file_sha256, load_manifest, load_model_profile, load_skill, load_style_pack
)
from live_clip_agent.credentials import get_secret, set_secret
from live_clip_agent.model_runtime import resolve_role, validate_profile_capabilities
from live_clip_agent.models import default_registry
from live_clip_agent.skill_packages import (
    discover_skill_packages, install_skill_package, skill_markdown,
)
from live_clip_agent.platforms import create_adapter
from live_clip_agent.jianying_tools import agent_tool_manifest
from live_clip_agent.feedback_store import FeedbackStore
from live_clip_agent.edit_spec import compile_edit_spec, validate_edit_spec
from live_clip_agent.reference_library import (
    analyze_reference_video, analyze_success_task, analyze_paired_success_sample,
    apply_paired_reference_review,
)
from live_clip_agent.review_policy import (
    DEFAULT_REVIEW_POLICY,
    rollback_review_policy,
    validate_review_policy,
)

from .runtime import JobRuntime
from .store import ClientStore
from .agent import AgentCoordinator, classify_failure
from .runtime_lock import RuntimeOwnershipError


ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[2])).resolve()
WEB_ROOT = (
    Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent)).resolve()
    / "desktop_client/web"
)
VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".m4v", ".avi", ".webm"}


def _range_from_review_comment(comment: str) -> tuple[int | None, int | None]:
    """Read explicit start/end seconds from common review-note phrasing."""
    text = str(comment or "")
    number = r"(\d+(?:\.\d+)?)"
    unit = r"(?:\u79d2|s)"

    def first(patterns: tuple[str, ...]) -> float | None:
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return float(match.group(1))
        return None

    start_seconds = first((
        rf"(?:\u5f00\u5934|\u5f00\u59cb)\s*(?:\u4ece|\u5728|\u4e3a|\u5230)?\s*{number}\s*{unit}",
        rf"{number}\s*{unit}\s*(?:\u5f00\u5934|\u5f00\u59cb)",
    ))
    end_seconds = first((
        rf"(?:\u7ed3\u5c3e|\u7ed3\u675f)(?:\u8fb9\u754c)?\s*(?:\u5ef6\u8fdf|\u63a8\u8fdf)?\s*(?:\u4ece|\u5728|\u5230|\u4e3a)?\s*{number}\s*{unit}",
        rf"{number}\s*{unit}\s*(?:\u7ed3\u5c3e|\u7ed3\u675f)",
    ))
    start_ms = round(start_seconds * 1000) if start_seconds is not None else None
    end_ms = round(end_seconds * 1000) if end_seconds is not None else None
    return start_ms, end_ms


def _boundary_from_candidate_text(
    candidate: dict[str, Any], phrase: str, side: str,
) -> int | None:
    """Resolve a spoken subtitle phrase to its ASR timestamp."""
    needle = str(phrase or "").strip()
    if not needle or side not in {"start", "end"}:
        return None
    sentences = list(candidate.get("sentences") or [])
    compact = lambda value: re.sub(r"[\s,，。！？!?、:：;；\"'“”‘’]", "", str(value or ""))
    compact_needle = compact(needle)
    for sentence in sentences:
        text = str(sentence.get("text") or "")
        index = text.find(needle)
        if index < 0 and compact_needle:
            index = compact(text).find(compact_needle)
        if index < 0:
            continue
        words = list(sentence.get("words") or [])
        if words and text.find(needle) >= 0:
            target = index + (len(needle) if side == "end" else 0)
            cursor = 0
            for word in words:
                value = str(word.get("text") or "")
                next_cursor = cursor + len(value)
                if target <= next_cursor:
                    key = "end_ms" if side == "end" else "start_ms"
                    fallback = "end" if side == "end" else "start"
                    return int(word.get(key, word.get(fallback, 0)))
                cursor = next_cursor
        key = "end_ms" if side == "end" else "start_ms"
        fallback = "end" if side == "end" else "start"
        return int(sentence.get(key, sentence.get(fallback, 0)))

    # ASR often splits a sales phrase at a sentence boundary, for example
    # "送出一" + "号连接". Search the concatenated subtitle text and map the
    # match to the sentence containing the requested edge.
    combined = "".join(compact(sentence.get("text")) for sentence in sentences)
    match_start = combined.find(compact_needle) if compact_needle else -1
    if match_start >= 0:
        match_end = match_start + len(compact_needle)
        cursor = 0
        target = match_start if side == "start" else max(match_start, match_end - 1)
        for sentence in sentences:
            length = len(compact(sentence.get("text")))
            if cursor <= target < cursor + length:
                key = "start_ms" if side == "start" else "end_ms"
                fallback = "start" if side == "start" else "end"
                return int(sentence.get(key, sentence.get(fallback, 0)))
            cursor += length
    return None


def decode_log_bytes(data: bytes) -> str:
    """Decode logs that may contain both UTF-8 and legacy Windows Chinese lines."""
    decoded: list[str] = []
    for line in data.splitlines(keepends=True):
        for encoding in ("utf-8", "gb18030"):
            try:
                decoded.append(line.decode(encoding))
                break
            except UnicodeDecodeError:
                continue
        else:
            decoded.append(line.decode("utf-8", errors="replace"))
    return "".join(decoded)


def default_data_dir() -> Path:
    if platform.system() == "Windows":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local"))
        return base / "LiveClipAgent"
    if platform.system() == "Darwin":
        return Path.home() / "Library/Application Support/LiveClipAgent"
    return Path.home() / ".local/share/live-clip-agent"


def platform_name() -> str:
    return "macos" if platform.system() == "Darwin" else "windows"


class DesktopApplication:
    def __init__(self, data_dir: Path):
        self.data_dir = data_dir.resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.store = ClientStore(self.data_dir / "client.sqlite3")
        self.runtime = JobRuntime(ROOT, self.data_dir, self.store)
        self.agent = AgentCoordinator(ROOT, self.store, self.runtime)
        self.runtime.supervisor = self.agent
        self.token = secrets.token_urlsafe(24)
        self.dialog_lock = threading.Lock()
        self.reference_threads: dict[str, threading.Thread] = {}
        self._restore_persisted_model_profiles()
        self._seed_defaults()

    def _restore_persisted_model_profiles(self) -> None:
        """Recover profiles when a bundle/source path changed between launches."""
        records = self.store.model_profile_records()
        if not records:
            return
        user_root = (self.data_dir / "model_profiles").resolve()
        user_root.mkdir(parents=True, exist_ok=True)
        builtin_root = (ROOT / "config/model_profiles").resolve()
        persisted = {item["id"]: item for item in records}
        for profile_id, record in persisted.items():
            profile = record["profile"]
            if not isinstance(profile, dict):
                continue
            target = user_root / f"{profile_id}.json"
            current = next(
                (
                    path for path in (target, builtin_root / f"{profile_id}.json")
                    if path.is_file()
                ),
                None,
            )
            # A hash mismatch means the saved profile came from another bundle
            # or from an edited built-in file; keep it as a user override.
            if current is not None and record.get("sha256") == file_sha256(current):
                continue
            target.write_text(
                json.dumps(profile, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )

        configured = self.store.get_setting("default_model_profile")
        if not configured:
            return
        requested = Path(str(configured)).expanduser().resolve()
        try:
            profile_id = load_model_profile(requested)["profile_id"]
        except (ContractError, OSError, json.JSONDecodeError):
            profile_id = requested.stem
        profile = next(
            (item for item in self._model_profiles() if item["id"] == profile_id),
            None,
        )
        if profile and Path(profile["path"]).resolve() != requested:
            self.store.set_setting("default_model_profile", profile["path"])

    def _seed_defaults(self) -> None:
        default_skill_path = (ROOT / "skills/fashion-live-clip/skill.json").resolve()
        defaults = {
            "default_platform": platform_name(),
            "default_skill": str(default_skill_path),
            "default_style": str((ROOT / "config/style_packs/fashion_clean_red.json").resolve()),
            "default_manifest": str((ROOT / "config/manifests/local_v1.json").resolve()),
            "default_model_profile": str((ROOT / "config/model_profiles/qwen_default.json").resolve()),
            "default_provider": "dashscope",
            "watch_enabled": False,
            "watch_path": "",
            "watch_mode": "production",
            "resume_incomplete_jobs": False,
            "global_agent_enabled": True,
            "global_agent_runtime": "model_api",
            "global_agent_intervention": "supervise",
            "global_agent_reasoning_effort": "high",
            "agent_max_recovery_attempts": 2,
            "agent_max_step_retries": 2,
            "agent_full_control": True,
            "agent_experience_backfill_version": 1,
            "queue_enabled": True,
            "review_policy": DEFAULT_REVIEW_POLICY,
        }
        config_keys = {"default_skill", "default_style", "default_manifest", "default_model_profile"}
        allowed_config_roots = (
            (ROOT / "config").resolve(),
            (ROOT / "skills").resolve(),
            (self.data_dir / "skills").resolve(),
            (self.data_dir / "model_profiles").resolve(),
        )
        for key, value in defaults.items():
            current = self.store.get_setting(key)
            # Migrate the original legacy fashion skill to the packaged skill so
            # the default selection matches the version shown in the Skills tab.
            if key == "default_skill" and current:
                legacy_path = (ROOT / "config/skills/fashion_live_v1.json").resolve()
                try:
                    current_path = Path(str(current)).expanduser().resolve()
                except (OSError, RuntimeError):
                    current_path = None
                if current_path == legacy_path and default_skill_path.is_file():
                    current = None
            current_path = Path(str(current)).expanduser().resolve() if current else None
            path_is_current = bool(current_path and current_path.is_file() and any(
                root == current_path or root in current_path.parents for root in allowed_config_roots
            ))
            stale_bundle_path = key in config_keys and not path_is_current
            if current is None or stale_bundle_path:
                self.store.set_setting(key, value)
        if int(self.store.get_setting("agent_experience_backfilled", 0)) < 1:
            self._backfill_agent_experience()
            self.store.set_setting("agent_experience_backfilled", 1)

    def _backfill_agent_experience(self) -> None:
        """Seed factual historical outcomes without inventing recovery decisions."""
        for job in self.store.list_jobs(limit=200):
            if job["status"] not in {"completed", "failed", "recovery_pending"}:
                continue
            if job["status"] == "completed":
                failure_code = None
                outcome = "completed"
                action = "complete_task"
                summary = "历史任务已完成并通过质量门禁。"
            else:
                details = {"reason": job.get("error") or "", "checkpoint": {
                    "current_step": job.get("current_step"),
                    "media_export_status": job.get("media_export_status"),
                    "editor_cleanup_status": job.get("editor_cleanup_status"),
                }}
                failure_code = classify_failure(int(job.get("exit_code") or 1), details)
                outcome = "failed"
                action = "pause_task"
                summary = f"历史任务失败记录：{job.get('error') or failure_code}"
            self.store.add_agent_experience(
                job_id=job["id"], session_id=job.get("agent_session_id"),
                skill_id=job.get("skill_id"), model_profile_id=job.get("model_profile_id"),
                failure_code=failure_code, action=action, outcome=outcome, summary=summary,
                evidence={"historical_backfill": True, "status": job["status"], "exit_code": job.get("exit_code")},
            )

    def review_policy(self) -> dict[str, Any]:
        return validate_review_policy(self.store.get_setting("review_policy", None))

    def update_review_policy(self, payload: dict[str, Any]) -> dict[str, Any]:
        policy = validate_review_policy(payload)
        self.store.set_setting("review_policy", policy)
        return policy

    def rollback_review_policy(self) -> dict[str, Any]:
        policy = rollback_review_policy()
        self.store.set_setting("review_policy", policy)
        self.store.set_setting("review_policy_last_rollback", {
            "reason": "manual_emergency_rollback",
            "mode": "calibration",
        })
        return policy

    def bootstrap(self) -> dict[str, Any]:
        sessions = self.store.list_agent_sessions()
        latest_session = self.store.get_agent_session(sessions[0]["id"]) if sessions else None
        jobs = self.store.list_jobs()
        for job in jobs:
            snapshot_path = job.get("model_snapshot_path") or job.get("model_profile_path")
            if not snapshot_path:
                continue
            try:
                snapshot = load_model_profile(snapshot_path)
            except (ContractError, OSError, json.JSONDecodeError):
                continue
            snapshot["resolved_steps"] = {
                role: resolve_role(snapshot, role)
                for role in ("asr_refine", "segment_classification", "vision_match", "subtitle_refine", "quality_review")
            }
            job["model_snapshot"] = snapshot
        return {
            "app": {"name": "Live Clip Agent", "version": "2.0.0-preview", "platform": platform_name()},
            "token": self.token,
            "settings": self.store.all_settings(),
            "review_policy": self.review_policy(),
            "skills": self.skills(),
            "styles": self._config_list(ROOT / "config/style_packs", "style_pack_id", "name", load_style_pack),
            "manifests": self._config_list(ROOT / "config/manifests", "manifest_id", "manifest_id", load_manifest),
            "model_profiles": self._model_profiles(),
            "providers": self.providers(),
            "agent_runtimes": self.agent_runtimes(),
            "agent_sessions": sessions,
            "latest_agent_session": latest_session,
            "agent_experience": self.store.agent_experience_summary(),
            "agent_tools": agent_tool_manifest(),
            "reference_samples": self.reference_samples(),
            "jobs": jobs,
            "queue": self.runtime.queue_status(),
            "environment": self.environment(),
            "paths": {
                "data": str(self.data_dir),
                "official": str(self.runtime.output_dir / "official"),
                "failed": str(self.runtime.output_dir / "failed"),
            },
        }

    def reference_samples(self, skill_id: str | None = None) -> dict[str, Any]:
        feedback = FeedbackStore(self.runtime.tasks_dir / "knowledge.db")
        return {
            "samples": feedback.list_reference_samples(skill_id),
            "calibration": feedback.reference_calibration(skill_id),
            "strategies": feedback.strategy_summary(skill_id),
        }

    def queue_reference_samples(
        self, paths: list[str], skill_path: str | None = None,
    ) -> dict[str, Any]:
        videos = self.runtime.expand_video_sources(paths)
        resolved_skill_path = Path(skill_path or self.store.get_setting("default_skill", ""))
        skill = load_skill(resolved_skill_path)
        feedback = FeedbackStore(self.runtime.tasks_dir / "knowledge.db")
        queued: list[dict[str, Any]] = []
        for video in videos:
            reference_id = uuid.uuid4().hex
            feedback.upsert_reference_sample(
                reference_id, str(video), skill_id=skill.get("skill_id"), status="queued",
            )
            thread = threading.Thread(
                target=self._analyze_reference_sample,
                args=(reference_id, video, skill),
                daemon=True,
                name=f"reference-analysis-{reference_id[:8]}",
            )
            self.reference_threads[reference_id] = thread
            thread.start()
            queued.append({"reference_id": reference_id, "source_path": str(video), "status": "queued"})
        return {"samples": queued}

    def queue_paired_reference_sample(
        self, original_path: str, finished_path: str, skill_path: str | None = None,
    ) -> dict[str, Any]:
        original = self._resolve_single_pair_video(original_path, "原始素材")
        finished = self._resolve_single_pair_video(finished_path, "成功成片")
        resolved_skill_path = Path(skill_path or self.store.get_setting("default_skill", ""))
        skill = load_skill(resolved_skill_path)
        reference_id = f"pair-{uuid.uuid4().hex}"
        feedback = FeedbackStore(self.runtime.tasks_dir / "knowledge.db")
        feedback.upsert_reference_sample(
            reference_id, str(finished), skill_id=skill.get("skill_id"), status="queued",
            data={"source_type": "paired_original_and_finished", "original_source_path": str(original)},
        )
        thread = threading.Thread(
            target=self._analyze_paired_reference_sample,
            args=(reference_id, original, finished, skill),
            daemon=True,
            name=f"paired-reference-{reference_id[-8:]}",
        )
        self.reference_threads[reference_id] = thread
        thread.start()
        return {"sample": {"reference_id": reference_id, "source_path": str(finished), "status": "queued"}}

    def _resolve_single_pair_video(self, raw_path: str, label: str) -> Path:
        source = Path(str(raw_path or "")).expanduser().resolve()
        videos = self.runtime.expand_video_sources([source])
        if len(videos) != 1:
            raise ValueError(f"{label}请选择单个视频，或选择只包含一个视频的文件夹")
        video = videos[0]
        if video.suffix.lower() not in VIDEO_SUFFIXES:
            raise ValueError(f"{label}必须是支持的视频格式")
        return video

    def review_paired_reference(
        self, reference_id: str, alignment_index: int, decision: str,
    ) -> dict[str, Any]:
        feedback = FeedbackStore(self.runtime.tasks_dir / "knowledge.db")
        sample = next(
            (item for item in feedback.list_reference_samples() if item.get("reference_id") == str(reference_id)),
            None,
        )
        if not sample:
            raise ValueError("配对学习记录不存在")
        if str(sample.get("status")) != "completed":
            raise ValueError("只有已完成的配对记录才能审核")
        data = dict(sample.get("data") or {})
        if data.get("source_type") != "paired_original_and_finished":
            raise ValueError("该记录不是原素材与成片配对样本")
        original_sentences: list[dict[str, Any]] = []
        work_dir = self.data_dir / "reference-work" / str(reference_id) / "original"
        for filename in ("asr_result_v2.json", "asr_result.json"):
            path = work_dir / filename
            if path.is_file():
                try:
                    payload = json.loads(path.read_text(encoding="utf-8"))
                    original_sentences = list(payload.get("sentences") or [])
                    if original_sentences:
                        break
                except (OSError, UnicodeError, json.JSONDecodeError):
                    continue
        updated = apply_paired_reference_review(
            data, [{"alignment_index": alignment_index, "decision": decision}], original_sentences,
        )
        feedback.upsert_reference_sample(
            str(reference_id), str(sample.get("source_path") or ""),
            skill_id=sample.get("skill_id"), status="completed", data=updated,
        )
        return {"sample": next(
            item for item in feedback.list_reference_samples(sample.get("skill_id"))
            if item.get("reference_id") == str(reference_id)
        )}

    def _analyze_reference_sample(
        self, reference_id: str, video: Path, skill: dict[str, Any],
    ) -> None:
        feedback = FeedbackStore(self.runtime.tasks_dir / "knowledge.db")
        try:
            feedback.upsert_reference_sample(
                reference_id, str(video), skill_id=skill.get("skill_id"), status="processing",
            )
            analysis_dir = self.data_dir / "reference-work" / reference_id
            profile = analyze_reference_video(
                video, skill, analyze_audio=True, work_dir=analysis_dir, root=ROOT
            )
            feedback.upsert_reference_sample(
                reference_id, str(video), skill_id=skill.get("skill_id"),
                status="completed", data=profile,
            )
        except Exception as exc:
            feedback.upsert_reference_sample(
                reference_id, str(video), skill_id=skill.get("skill_id"),
                status="failed", error=f"{type(exc).__name__}: {exc}",
            )
        finally:
            self.reference_threads.pop(reference_id, None)

    def _analyze_paired_reference_sample(
        self, reference_id: str, original: Path, finished: Path, skill: dict[str, Any],
    ) -> None:
        feedback = FeedbackStore(self.runtime.tasks_dir / "knowledge.db")
        try:
            feedback.upsert_reference_sample(
                reference_id, str(finished), skill_id=skill.get("skill_id"), status="processing",
                data={"source_type": "paired_original_and_finished", "original_source_path": str(original)},
            )
            profile = analyze_paired_success_sample(
                original, finished, skill,
                work_dir=self.data_dir / "reference-work" / reference_id,
                root=ROOT,
            )
            feedback.upsert_reference_sample(
                reference_id, str(finished), skill_id=skill.get("skill_id"),
                status="completed", data=profile,
            )
        except Exception as exc:
            feedback.upsert_reference_sample(
                reference_id, str(finished), skill_id=skill.get("skill_id"),
                status="failed",
                data={
                    "source_type": "paired_original_and_finished",
                    "original_source_path": str(original),
                },
                error=f"{type(exc).__name__}: {exc}",
            )
        finally:
            self.reference_threads.pop(reference_id, None)

    def queue_job_success_sample(self, job_id: str) -> dict[str, Any]:
        """Queue a completed task's exact source/evidence as a positive sample."""
        job = self.store.get_job(job_id)
        if not job:
            raise ValueError("job not found")
        if str(job.get("status")) != "completed":
            raise ValueError("only completed tasks can be marked as successful samples")
        output = Path(str(job.get("output_path") or "")).expanduser().resolve()
        if not output.is_file():
            raise ValueError("completed task output video is missing")
        task_root = Path(str(job.get("task_path") or "")).expanduser().resolve()
        skill_path = Path(str(job.get("skill_snapshot_path") or job.get("skill_path") or ""))
        skill = load_skill(skill_path)
        reference_id = f"task-{job_id}"
        feedback = FeedbackStore(self.runtime.tasks_dir / "knowledge.db")
        existing = next(
            (item for item in feedback.list_reference_samples(skill.get("skill_id"))
             if str(item.get("reference_id")) == reference_id),
            None,
        )
        if existing and existing.get("status") in {"queued", "processing", "completed"}:
            return {"sample": existing, "already_queued": True}
        feedback.upsert_reference_sample(
            reference_id, str(output), skill_id=skill.get("skill_id"), status="queued",
            data={"source_type": "completed_task", "task_id": job_id, "task_root": str(task_root)},
        )
        self.store.add_task_event(job_id, "success_sample_queued", {"reference_id": reference_id})
        thread = threading.Thread(
            target=self._analyze_job_success_sample,
            args=(reference_id, job, task_root, output, skill),
            daemon=True,
            name=f"success-sample-{job_id[:8]}",
        )
        self.reference_threads[reference_id] = thread
        thread.start()
        return {"sample": {"reference_id": reference_id, "status": "queued", "source_path": str(output)}}

    def _analyze_job_success_sample(
        self, reference_id: str, job: dict[str, Any], task_root: Path,
        output: Path, skill: dict[str, Any],
    ) -> None:
        feedback = FeedbackStore(self.runtime.tasks_dir / "knowledge.db")
        try:
            feedback.upsert_reference_sample(
                reference_id, str(output), skill_id=skill.get("skill_id"), status="processing",
            )
            profile = analyze_success_task(task_root, output, skill)
            feedback.upsert_reference_sample(
                reference_id, str(output), skill_id=skill.get("skill_id"),
                status="completed", data=profile,
            )
            self.store.add_task_event(job["id"], "success_sample_completed", {
                "reference_id": reference_id,
                "audio_segments": (profile.get("audio_profile") or {}).get("segment_count", 0),
            })
        except Exception as exc:
            feedback.upsert_reference_sample(
                reference_id, str(output), skill_id=skill.get("skill_id"),
                status="failed", error=f"{type(exc).__name__}: {exc}",
            )
            self.store.add_task_event(job["id"], "success_sample_failed", {"reference_id": reference_id, "error": str(exc)})
        finally:
            self.reference_threads.pop(reference_id, None)

    @property
    def installed_skills_dir(self) -> Path:
        path = self.data_dir / "skills"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def skills(self) -> list[dict[str, Any]]:
        return discover_skill_packages(
            ROOT / "skills", ROOT / "config/skills", self.installed_skills_dir,
            self.store.skill_states(),
        )

    def install_skill(self, source: str) -> dict[str, Any]:
        skills = self.skills()
        result = install_skill_package(
            Path(source), self.installed_skills_dir, {item["id"] for item in skills}
        )
        self.store.set_skill_state(
            result["skill_id"], enabled=True, installed_path=str(result["path"])
        )
        return next(item for item in self.skills() if item["id"] == result["skill_id"])

    def set_skill_enabled(self, skill_id: str, enabled: bool) -> dict[str, Any]:
        skill = next((item for item in self.skills() if item["id"] == skill_id), None)
        if not skill:
            raise ValueError("Skill 不存在")
        self.store.set_skill_state(skill_id, enabled=enabled)
        return next(item for item in self.skills() if item["id"] == skill_id)

    def delete_skill(self, skill_id: str) -> None:
        skill = next((item for item in self.skills() if item["id"] == skill_id), None)
        if not skill:
            raise ValueError("Skill 不存在")
        if skill["kind"] != "installed":
            raise ValueError("内置或兼容 Skill 不能删除，只能禁用")
        folder = Path(skill["path"]).resolve().parent
        installed_root = self.installed_skills_dir.resolve()
        if folder.parent != installed_root:
            raise ValueError("Skill 删除路径未通过安全检查")
        shutil.rmtree(folder)
        self.store.delete_skill_state(skill_id)

    def _model_profiles(self) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        seen: set[str] = set()
        user_root = self.data_dir / "model_profiles"
        builtin_root = ROOT / "config/model_profiles"
        builtin_ids: set[str] = set()
        if builtin_root.is_dir():
            for builtin_path in builtin_root.glob("*.json"):
                try:
                    builtin_ids.add(load_model_profile(builtin_path)["profile_id"])
                except ContractError:
                    continue
        for folder in (user_root, builtin_root):
            if not folder.is_dir():
                continue
            for path in sorted(folder.glob("*.json")):
                try:
                    data = load_model_profile(path)
                    if data["profile_id"] in seen:
                        continue
                    seen.add(data["profile_id"])
                    errors = validate_profile_capabilities(data)
                    result.append({
                        "id": data["profile_id"], "name": data["name"],
                        "version": data.get("version", ""), "description": data.get("description", ""),
                        "path": str(path.resolve()), "supervisor": data["supervisor"],
                        "steps": data["steps"],
                        "resolved_steps": {
                            role: resolve_role(data, role)
                            for role in ("asr_refine", "segment_classification", "vision_match", "subtitle_refine", "quality_review")
                        },
                        "valid": not errors, "errors": errors,
                        "editable": True,
                        "deletable": folder == user_root,
                        "builtin": folder == builtin_root,
                        "overrides_builtin": folder == user_root and data["profile_id"] in builtin_ids,
                    })
                except ContractError:
                    continue
        return result

    @staticmethod
    def _provider_env_names() -> dict[str, str]:
        return {
            "dashscope": "DASHSCOPE_API_KEY", "openai": "OPENAI_API_KEY",
            "deepseek": "DEEPSEEK_API_KEY",
            "anthropic": "ANTHROPIC_API_KEY", "openai_compatible": "OPENAI_COMPATIBLE_API_KEY",
            "local": "LOCAL_MODEL_API_KEY",
        }

    @staticmethod
    def _provider_defaults() -> dict[str, dict[str, str]]:
        return {
            "deepseek": {
                "base_url": "https://api.deepseek.com",
                "model": "deepseek-v4-flash",
            },
        }

    def providers(self) -> list[dict[str, Any]]:
        configs = self.store.provider_configs()
        provider_names = {
            "anthropic": "Anthropic · Claude",
            "dashscope": "阿里云百炼 · DashScope",
            "deepseek": "DeepSeek",
            "local": "本地模型服务",
            "openai": "OpenAI",
            "openai_compatible": "OpenAI 兼容接口",
        }
        result = []
        for item in default_registry.describe():
            provider_id = item["id"]
            config = configs.get(provider_id, {})
            defaults = self._provider_defaults().get(provider_id, {})
            result.append({
                **item,
                "name": provider_names.get(provider_id, provider_id),
                "base_url": config.get("base_url") or defaults.get("base_url", ""),
                "default_model": config.get("model") or defaults.get("model", ""),
                "credential_ref": config.get("credential_ref", ""),
                "credential_configured": bool(
                    get_secret(provider_id, self._provider_env_names().get(provider_id, ""))
                ),
            })
        return result

    def agent_runtimes(self) -> list[dict[str, Any]]:
        def executable_status(name: str) -> tuple[str, bool, str]:
            executable = shutil.which(name)
            if not executable:
                return "", False, "未安装"
            return executable, True, f"已发现：{executable}；登录状态在首次介入时验证"

        codex_path, codex_ok, codex_detail = executable_status("codex")
        claude_path, claude_ok, claude_detail = executable_status("claude")
        return [
            {
                "id": "model_api", "name": "第三方模型 API", "available": True,
                "detail": "使用已选择的模型 Profile 作为全局总控 Agent",
                "path": "", "supports_reasoning_effort": False,
            },
            {
                "id": "codex", "name": "Codex", "available": codex_ok,
                "detail": codex_detail, "path": codex_path,
                "supports_reasoning_effort": True,
            },
            {
                "id": "claude_code", "name": "Claude Code", "available": claude_ok,
                "detail": claude_detail, "path": claude_path,
                "supports_reasoning_effort": False,
            },
        ]

    def configure_provider(self, payload: dict[str, Any]) -> dict[str, Any]:
        provider_id = str(payload.get("provider", "")).strip()
        if provider_id not in {item["id"] for item in default_registry.describe()}:
            raise ValueError("未知模型 Provider")
        base_url = str(payload.get("base_url", "")).strip()
        if not base_url:
            base_url = self._provider_defaults().get(provider_id, {}).get("base_url", "")
        if provider_id == "openai" and "api.example.com" in base_url.lower():
            raise ValueError("OpenAI 官方地址请留空或填写 https://api.openai.com/v1")
        if provider_id == "openai_compatible" and not base_url:
            raise ValueError("OpenAI 兼容接口必须填写服务商提供的 API 地址")
        api_key = str(payload.get("api_key", "")).strip()
        previous = self.store.provider_configs().get(provider_id, {})
        credential_ref = set_secret(provider_id, api_key) if api_key else previous.get("credential_ref", "")
        self.store.save_provider(
            provider_id,
            {
                "base_url": base_url,
                "credential_ref": credential_ref,
                "model": str(payload.get("model_id", "")).strip()
                or previous.get("model")
                or self._provider_defaults().get(provider_id, {}).get("model", ""),
            },
        )
        self.store.set_setting("default_provider", provider_id)
        return next(item for item in self.providers() if item["id"] == provider_id)

    def provider_client(self, payload: dict[str, Any]):
        provider_id = str(payload.get("provider", "")).strip()
        config = self.store.provider_configs().get(provider_id, {})
        base_url = str(
            payload.get("base_url") or config.get("base_url")
            or self._provider_defaults().get(provider_id, {}).get("base_url", "")
        )
        if provider_id == "openai" and "api.example.com" in base_url.lower():
            raise ValueError("OpenAI 官方地址请留空或填写 https://api.openai.com/v1")
        if provider_id == "openai_compatible" and not base_url:
            raise ValueError("OpenAI 兼容接口必须填写服务商提供的 API 地址")
        api_key = str(payload.get("api_key") or get_secret(
            provider_id, self._provider_env_names().get(provider_id, "")
        ))
        if "teamorouter.com" in base_url.lower() and not api_key.startswith("sk-teamo-"):
            raise ValueError("TeamoRouter requires an sk-teamo-* API Key")
        return default_registry.create(provider_id, base_url=base_url, api_key=api_key)

    def save_model_profile(self, payload: dict[str, Any]) -> dict[str, Any]:
        profile = dict(payload.get("profile") or {})
        profile.pop("api_key", None)
        profile_id = str(profile.get("profile_id", "")).strip()
        if not profile_id or not all(char.isalnum() or char in "_-" for char in profile_id):
            raise ValueError("Profile ID 只能包含字母、数字、下划线和连字符")
        user_root = (self.data_dir / "model_profiles").resolve()
        builtin_root = (ROOT / "config/model_profiles").resolve()
        requested_path = str(payload.get("path", "")).strip()
        if requested_path:
            target = Path(requested_path).expanduser().resolve()
            if target.parent not in {user_root, builtin_root} or target.suffix.lower() != ".json":
                raise ValueError("模型 Profile 保存路径未通过安全检查")
            if not target.is_file():
                raise ValueError("要更新的模型 Profile 不存在")
            current = load_model_profile(target)
            if current["profile_id"] != profile_id:
                raise ValueError("不能修改模型 Profile ID")
        else:
            user_root.mkdir(parents=True, exist_ok=True)
            target = user_root / f"{profile_id}.json"
        pending = target.with_suffix(".json.tmp")
        pending.write_text(json.dumps(profile, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        try:
            checked = load_model_profile(pending)
            errors = validate_profile_capabilities(checked)
            if errors:
                raise ValueError("模型 Profile 能力不匹配：" + "；".join(errors))
        except Exception:
            pending.unlink(missing_ok=True)
            raise
        pending.replace(target)
        self.store.save_model_profile_record(profile_id, checked, file_sha256(target))
        configured = str(self.store.get_setting("default_model_profile", "") or "").strip()
        if configured:
            try:
                configured_id = load_model_profile(Path(configured).expanduser().resolve())["profile_id"]
            except (ContractError, OSError, json.JSONDecodeError):
                configured_id = Path(configured).stem
            if configured_id == profile_id:
                self.store.set_setting("default_model_profile", str(target.resolve()))
        sync = self.runtime.sync_model_profile(target, checked)
        result = next(item for item in self._model_profiles() if item["id"] == profile_id)
        result["synced_tasks"] = sync
        return result

    def set_default_model_profile(self, profile_path: str) -> str:
        requested = Path(str(profile_path)).expanduser().resolve()
        profile = next(
            (item for item in self._model_profiles() if Path(item["path"]).resolve() == requested),
            None,
        )
        if not profile:
            raise ValueError("默认模型 Profile 不存在或不属于当前客户端")
        self.store.set_setting("default_model_profile", profile["path"])
        return profile["path"]

    def delete_model_profile(self, payload: dict[str, Any]) -> dict[str, Any]:
        requested_path = str(payload.get("path", "")).strip()
        requested_id = str(payload.get("profile_id", "")).strip()
        profile = next(
            (
                item for item in self._model_profiles()
                if (requested_path and Path(item["path"]).resolve() == Path(requested_path).expanduser().resolve())
                or (requested_id and item["id"] == requested_id)
            ),
            None,
        )
        if not profile:
            raise ValueError("模型 Profile 不存在")
        if not profile.get("deletable"):
            raise ValueError("内置模型 Profile 不能删除")
        target = Path(profile["path"]).resolve()
        user_root = (self.data_dir / "model_profiles").resolve()
        if target.parent != user_root or target.suffix.lower() != ".json":
            raise ValueError("模型 Profile 删除路径未通过安全检查")
        current_default = Path(str(self.store.get_setting("default_model_profile", ""))).resolve()
        target.unlink()
        self.store.delete_model_profile_record(profile["id"])
        available = self._model_profiles()
        restored_profile = next(
            (item for item in available if item["id"] == profile["id"] and not item["editable"]),
            None,
        )
        if current_default == target:
            fallback = (ROOT / "config/model_profiles/qwen_default.json").resolve()
            fallback_profile = restored_profile or next(
                (item for item in available if Path(item["path"]).resolve() == fallback),
                available[0] if available else None,
            )
            if not fallback_profile:
                raise RuntimeError("删除后没有可用的模型 Profile")
            self.store.set_setting("default_model_profile", fallback_profile["path"])
        return {
            "deleted": {"id": profile["id"], "name": profile["name"], "path": profile["path"]},
            "restored_profile": restored_profile,
            "settings": self.store.all_settings(),
            "model_profiles": self._model_profiles(),
        }

    def _config_list(self, folder: Path, id_field: str, name_field: str, loader) -> list[dict[str, Any]]:
        result = []
        for path in sorted(folder.glob("*.json")):
            try:
                data = loader(path)
                item = {
                    "id": data[id_field], "name": data[name_field], "version": data.get("version", ""),
                    "path": str(path.resolve()), "colors": data.get("colors"),
                    "description": data.get("description", ""),
                }
                if id_field == "style_pack_id":
                    workflow = data.get("workflow") if isinstance(data.get("workflow"), dict) else {}
                    overrides = workflow.get("skill_overrides") if isinstance(workflow.get("skill_overrides"), dict) else {}
                    packaging = overrides.get("packaging_rules") if isinstance(overrides.get("packaging_rules"), dict) else {}
                    duration = overrides.get("duration") if isinstance(overrides.get("duration"), dict) else {}
                    item["preview"] = {
                        "target_seconds": duration.get("target_seconds"),
                        "transition_style": packaging.get("transition_style"),
                        "flash_black_duration_ms": packaging.get("flash_black_duration_ms"),
                        "mirror_on_source_change": packaging.get("mirror_on_source_change"),
                        "flower_text_enabled": packaging.get("flower_text_enabled"),
                        "sound_effects_enabled": packaging.get("sound_effects_enabled"),
                    }
                result.append(item)
            except ContractError:
                continue
        return result

    def environment(self) -> dict[str, Any]:
        checks = []
        checks.append(self._check("ffmpeg", shutil.which("ffmpeg") is not None, shutil.which("ffmpeg") or "未安装"))
        checks.append(self._check("ffprobe", shutil.which("ffprobe") is not None, shutil.which("ffprobe") or "未安装"))
        qwen_key = get_secret("dashscope", "DASHSCOPE_API_KEY")
        checks.append(self._check("Qwen API", bool(qwen_key), "已安全配置" if qwen_key else "未配置"))
        checks.append(self._gpu_asr_check())
        current_platform = platform_name()
        adapter = create_adapter(current_platform, ROOT)
        if current_platform == "windows":
            from jianying_compat import DEFAULT_LEARNING_ROOT, discover_jianying, version_tuple

            editor = adapter.root / "open_draft.py"
            if not editor.is_file():
                editor = adapter.root / "Python脚本流程" / "open_draft.py"
            checks.append(
                self._check(
                    "主控 Agent 剪映导出能力",
                    editor.is_file(),
                    f"策略记忆：{DEFAULT_LEARNING_ROOT}",
                )
            )
            executable = discover_jianying()
            version = ".".join(str(item) for item in version_tuple(executable)) if executable else ""
            checks.append(
                self._check(
                    "剪映桌面端",
                    executable is not None,
                    f"{version}；{executable}" if executable else "未检测到具体版本目录",
                )
            )
        else:
            errors = adapter.preflight()
            checks.append(self._check("CapCut macOS 适配", not errors, "；".join(errors) if errors else "已就绪"))
        bundled_runtime = bool(getattr(sys, "frozen", False))
        python_ok = bundled_runtime or sys.version_info < (3, 13)
        python_detail = (
            f"{sys.version_info.major}.{sys.version_info.minor}（客户端内置，已验证）"
            if bundled_runtime else f"{sys.version_info.major}.{sys.version_info.minor}"
        )
        checks.append(self._check("Python", python_ok, python_detail))
        return {"ready": all(item["ok"] for item in checks), "checks": checks}

    @staticmethod
    def _gpu_asr_check() -> dict[str, Any]:
        try:
            from live_clip_agent.gpu_runtime import verify_gpu_runtime

            status = verify_gpu_runtime()
            return DesktopApplication._check(
                "GPU 转写（强制）", True, f"{status['driver']}；CUDA 12 + cuDNN 9 已就绪"
            )
        except Exception as exc:
            return DesktopApplication._check("GPU 转写（强制）", False, str(exc))

    @staticmethod
    def _check(name: str, ok: bool, detail: str) -> dict[str, Any]:
        return {"name": name, "ok": ok, "detail": detail}

    def native_dialog(self, mode: str, initial: str = "") -> str:
        if mode not in {"video", "folder", "skill_folder", "skill_zip"}:
            raise ValueError(f"不支持的选择器类型：{mode}")
        command = [sys.executable, "--dialog-helper", mode] if getattr(sys, "frozen", False) else [
            sys.executable, str(ROOT / "desktop_client/dialog_helper.py"), mode
        ]
        if initial:
            command += ["--initial", initial]
        if not self.dialog_lock.acquire(blocking=False):
            raise RuntimeError("已有文件选择窗口打开，请先完成或关闭它")
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=300)
        finally:
            self.dialog_lock.release()
        if result.returncode:
            raise RuntimeError(result.stderr.strip() or "系统选择器失败")
        selected = result.stdout.strip()
        if not selected:
            return ""
        target = Path(selected).expanduser().resolve()
        if mode in {"video", "skill_zip"} and not target.is_file():
            raise RuntimeError(f"没有选择有效的视频文件：{target}")
        if mode in {"folder", "skill_folder"} and not target.is_dir():
            raise RuntimeError(f"没有选择有效的文件夹：{target}")
        return str(target)

    @staticmethod
    def open_path(path: str) -> None:
        target = Path(path).expanduser().resolve()
        if not target.exists():
            raise ValueError(f"路径不存在：{target}")
        if platform.system() == "Windows":
            os.startfile(str(target))
        elif platform.system() == "Darwin":
            subprocess.Popen(["open", str(target)])
        else:
            subprocess.Popen(["xdg-open", str(target)])

    @staticmethod
    def browse_path(path: str = "", mode: str = "folder") -> dict[str, Any]:
        if mode not in {"video", "folder"}:
            raise ValueError(f"不支持的浏览类型：{mode}")
        if platform.system() == "Windows" and not path:
            roots = [
                {"name": f"{letter}:\\", "path": f"{letter}:\\", "kind": "folder"}
                for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                if Path(f"{letter}:\\").exists()
            ]
            return {"current": "", "parent": "", "roots": roots, "entries": []}
        current = Path(path).expanduser().resolve() if path else Path.home().resolve()
        if not current.is_dir():
            raise ValueError(f"目录不存在：{current}")
        entries: list[dict[str, str]] = []
        try:
            children = sorted(current.iterdir(), key=lambda item: (not item.is_dir(), item.name.lower()))
        except PermissionError as exc:
            raise ValueError(f"无权读取目录：{current}") from exc
        for child in children:
            try:
                if child.is_dir():
                    entries.append({"name": child.name, "path": str(child), "kind": "folder"})
                elif mode == "video" and child.suffix.lower() in VIDEO_SUFFIXES:
                    entries.append({"name": child.name, "path": str(child), "kind": "video"})
            except OSError:
                continue
            if len(entries) >= 1000:
                break
        parent = str(current.parent) if current.parent != current else ""
        return {"current": str(current), "parent": parent, "roots": [], "entries": entries}

    def close(self) -> None:
        self.runtime.stop()
        self.store.close()


class RequestHandler(BaseHTTPRequestHandler):
    server_version = "LiveClipAgent/1.0"

    @property
    def app(self) -> DesktopApplication:
        return self.server.app

    def log_message(self, format: str, *args) -> None:
        return

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/bootstrap":
            return self._json(self.app.bootstrap())
        if parsed.path == "/api/jobs":
            return self._json({"jobs": self.app.store.list_jobs()})
        if parsed.path == "/api/review-policy":
            return self._json({"review_policy": self.app.review_policy()})
        if parsed.path == "/api/reference-samples":
            skill_id = urllib.parse.parse_qs(parsed.query).get("skill_id", [None])[0]
            return self._json(self.app.reference_samples(skill_id))
        if parsed.path == "/api/agent/sessions":
            return self._json({"sessions": self.app.store.list_agent_sessions()})
        if parsed.path.startswith("/api/agent/sessions/"):
            session_id = parsed.path.rstrip("/").split("/")[-1]
            session = self.app.store.get_agent_session(session_id)
            if not session:
                return self._error(HTTPStatus.NOT_FOUND, "Agent 会话不存在")
            return self._json({"session": session})
        if parsed.path.startswith("/api/jobs/"):
            parts = parsed.path.strip("/").split("/")
            job = self.app.store.get_job(parts[2]) if len(parts) >= 3 else None
            if not job:
                return self._error(HTTPStatus.NOT_FOUND, "任务不存在")
            if len(parts) == 4 and parts[3] == "log":
                log = Path(job["log_path"])
                content = decode_log_bytes(log.read_bytes())[-30000:] if log.is_file() else ""
                return self._json({"log": content})
            if len(parts) == 4 and parts[3] == "report":
                report = Path(job["quality_report"] or "")
                if not report.is_file():
                    return self._json({"report": None})
                return self._json({"report": json.loads(report.read_text(encoding="utf-8"))})
            if len(parts) == 4 and parts[3] == "review-plan":
                return self._json(self.app.runtime.review_plan(job["id"]))
            if len(parts) == 4 and parts[3] == "candidates":
                review_ready = (
                    job.get("status") in {"completed", "failed"}
                    and job.get("media_export_status") == "completed"
                )
                if not review_ready:
                    return self._json({
                        "candidates": [],
                        "reviews": [],
                        "review_ready": False,
                        "message": "任务仍在自动质量复核或重剪导出，完成后再进行人工审核",
                    })
                task_root = Path(job.get("task_path") or self.app.runtime.tasks_dir / job["id"])
                candidate_path = task_root / "work" / "ranked_candidates.json"
                if not candidate_path.is_file():
                    return self._json({"candidates": []})
                payload = json.loads(candidate_path.read_text(encoding="utf-8"))
                feedback = FeedbackStore(self.app.runtime.tasks_dir / "knowledge.db")
                reviews = feedback.list_reviews(job["id"])
                latest = {}
                for review in reviews:
                    latest.setdefault(review["candidate_id"], review)
                candidates = []
                for candidate in payload.get("candidates", []):
                    item = dict(candidate)
                    item["user_review"] = latest.get(candidate.get("candidate_id"))
                    item["media_url"] = f"/api/jobs/{urllib.parse.quote(job['id'])}/source"
                    candidates.append(item)
                return self._json({"candidates": candidates, "reviews": reviews, "review_ready": True})
            if len(parts) == 4 and parts[3] == "reviews":
                feedback = FeedbackStore(self.app.runtime.tasks_dir / "knowledge.db")
                return self._json({"reviews": feedback.list_reviews(job["id"])})
            if len(parts) == 4 and parts[3] == "source":
                return self._send_job_source(job)
            if len(parts) == 4 and parts[3] == "checkpoints":
                return self._json({"checkpoints": self.app.store.list_checkpoints(job["id"])})
            return self._json({"job": job})
        if parsed.path == "/api/environment":
            return self._json(self.app.environment())
        if parsed.path == "/api/providers":
            return self._json({"providers": self.app.providers()})
        if parsed.path.startswith("/api/skills/") and parsed.path.endswith("/markdown"):
            skill_id = urllib.parse.unquote(parsed.path.strip("/").split("/")[2])
            skill = next((item for item in self.app.skills() if item["id"] == skill_id), None)
            if not skill or not skill.get("markdown_path"):
                return self._error(HTTPStatus.NOT_FOUND, "Skill Markdown 不存在")
            return self._json({"markdown": skill_markdown(skill["markdown_path"])})
        return self._static(parsed.path)

    def do_POST(self) -> None:
        if not self._authorized():
            return self._error(HTTPStatus.FORBIDDEN, "无效会话")
        try:
            payload = self._body()
            if self.path == "/api/jobs":
                raw_sources = payload.get("video_paths") or [payload["video_path"]]
                if not isinstance(raw_sources, list):
                    raise ValueError("video_paths 必须是路径数组")
                videos = self.app.runtime.expand_video_sources(raw_sources)
                jobs = [self.app.runtime.enqueue(
                    video, payload["platform"], payload["mode"], Path(payload["skill_path"]),
                    Path(payload["style_path"]), Path(payload["manifest_path"]),
                    Path(payload.get("model_profile_path") or self.app.store.get_setting("default_model_profile")),
                ) for video in videos]
                return self._json(
                    {"job": jobs[0], "jobs": jobs, "count": len(jobs)}, HTTPStatus.CREATED
                )
            if self.path == "/api/reference-samples":
                raw_paths = payload.get("paths") or payload.get("video_paths") or []
                if isinstance(raw_paths, str):
                    raw_paths = [raw_paths]
                if not isinstance(raw_paths, list) or not raw_paths:
                    raise ValueError("请提供参考视频文件或文件夹路径")
                return self._json(
                    self.app.queue_reference_samples(
                        [str(item) for item in raw_paths], payload.get("skill_path"),
                    ),
                    HTTPStatus.CREATED,
                )
            if self.path.startswith("/api/reference-pairs/") and self.path.endswith("/review"):
                parts = self.path.strip("/").split("/")
                if len(parts) != 4:
                    raise ValueError("无效的配对记录编号")
                return self._json(self.app.review_paired_reference(
                    urllib.parse.unquote(parts[2]),
                    payload.get("alignment_index"),
                    payload.get("decision", ""),
                ))
            if self.path == "/api/reference-pairs":
                return self._json(
                    self.app.queue_paired_reference_sample(
                        payload.get("original_path", ""),
                        payload.get("finished_path", ""),
                        payload.get("skill_path"),
                    ),
                    HTTPStatus.CREATED,
                )
            if self.path == "/api/agent/submit":
                if isinstance(payload.get("video_paths"), list) and payload["video_paths"]:
                    videos = self.app.runtime.expand_video_sources(payload["video_paths"])
                    items = [
                        {
                            "video_path": str(video),
                            "skill_path": payload.get("skill_path")
                            or self.app.store.get_setting("default_skill", ""),
                        }
                        for video in videos
                    ]
                    session = self.app.agent.submit_batch(
                        payload.get("message", ""), items,
                        payload.get("model_profile_path") or self.app.store.get_setting("default_model_profile"),
                        payload.get("style_path") or self.app.store.get_setting("default_style"),
                        payload.get("manifest_path") or self.app.store.get_setting("default_manifest"),
                        payload.get("platform", "windows"), payload.get("mode", "production"),
                    )
                elif isinstance(payload.get("items"), list) and payload["items"]:
                    session = self.app.agent.submit_batch(
                        payload.get("message", ""), payload["items"],
                        payload.get("model_profile_path") or self.app.store.get_setting("default_model_profile"),
                        payload.get("style_path") or self.app.store.get_setting("default_style"),
                        payload.get("manifest_path") or self.app.store.get_setting("default_manifest"),
                        payload.get("platform", "windows"), payload.get("mode", "production"),
                    )
                else:
                    session = self.app.agent.submit(
                        payload.get("message", ""), payload["video_path"], payload.get("skill_path", ""),
                        payload["model_profile_path"], payload["style_path"], payload["manifest_path"],
                        payload.get("platform", "windows"), payload.get("mode", "production"),
                    )
                return self._json({"session": session}, HTTPStatus.CREATED)
            if self.path == "/api/queue/pause":
                return self._json({"queue": self.app.runtime.pause_queue()})
            if self.path == "/api/queue/start":
                return self._json({"queue": self.app.runtime.start_queue()})
            if self.path == "/api/queue/clear-recent":
                return self._json(self.app.runtime.clear_recent_jobs())
            if self.path == "/api/review-policy":
                return self._json({"review_policy": self.app.update_review_policy(payload)})
            if self.path == "/api/review-policy/rollback":
                return self._json({"review_policy": self.app.rollback_review_policy()})
            if self.path == "/api/skills/import":
                skill = self.app.install_skill(payload["path"])
                return self._json({"skill": skill}, HTTPStatus.CREATED)
            if self.path.startswith("/api/skills/"):
                parts = self.path.strip("/").split("/")
                skill_id = urllib.parse.unquote(parts[2]) if len(parts) >= 3 else ""
                if len(parts) == 4 and parts[3] == "enabled":
                    return self._json({"skill": self.app.set_skill_enabled(skill_id, bool(payload["enabled"]))})
                if len(parts) == 4 and parts[3] == "delete":
                    self.app.delete_skill(skill_id)
                    return self._json({"deleted": True})
            if self.path == "/api/providers/configure":
                return self._json({"provider": self.app.configure_provider(payload)})
            if self.path == "/api/providers/test":
                return self._json({"result": self.app.provider_client(payload).health_check()})
            if self.path == "/api/providers/models":
                return self._json({"models": self.app.provider_client(payload).list_models()})
            if self.path == "/api/model-profiles":
                return self._json({"profile": self.app.save_model_profile(payload)}, HTTPStatus.CREATED)
            if self.path == "/api/model-profiles/delete":
                return self._json(self.app.delete_model_profile(payload))
            if self.path.startswith("/api/jobs/"):
                parts = self.path.strip("/").split("/")
                if len(parts) == 4 and parts[3] == "learn-success":
                    return self._json(self.app.queue_job_success_sample(parts[2]), HTTPStatus.CREATED)
                if len(parts) == 5 and parts[3] == "review-plan" and parts[4] == "approve":
                    return self._json(self.app.runtime.approve_review_plan(parts[2], payload))
                if len(parts) == 5 and parts[3] == "review-plan" and parts[4] == "reject":
                    return self._json(self.app.runtime.reject_review_plan(parts[2], payload))
                if len(parts) == 4 and parts[3] == "reviews":
                    return self._record_review(job_id=parts[2], payload=payload)
                if len(parts) == 4 and parts[3] == "cancel":
                    return self._json({"cancelled": self.app.runtime.cancel(parts[2])})
                if len(parts) == 4 and parts[3] == "retry":
                    return self._json({"job": self.app.runtime.retry(parts[2])}, HTTPStatus.CREATED)
                if len(parts) == 4 and parts[3] == "resume":
                    return self._json({"job": self.app.runtime.resume(parts[2])})
                if len(parts) == 4 and parts[3] == "recover":
                    return self._json({"job": self.app.runtime.recover(parts[2])})
                if len(parts) == 4 and parts[3] == "retry-checkpoint":
                    return self._json({"job": self.app.runtime.retry_from_checkpoint(parts[2])})
            if self.path == "/api/settings":
                for key, value in payload.items():
                    if key == "default_model_profile":
                        self.app.set_default_model_profile(str(value))
                    else:
                        self.app.store.set_setting(key, value)
                return self._json({"settings": self.app.store.all_settings()})
            if self.path == "/api/dialog":
                return self._json({"path": self.app.native_dialog(payload["mode"], payload.get("initial", ""))})
            if self.path == "/api/browse":
                return self._json(self.app.browse_path(payload.get("path", ""), payload.get("mode", "folder")))
            if self.path == "/api/open-path":
                self.app.open_path(payload["path"])
                return self._json({"opened": True})
        except (KeyError, ValueError, RuntimeError, OSError, json.JSONDecodeError) as exc:
            return self._error(HTTPStatus.BAD_REQUEST, str(exc))
        return self._error(HTTPStatus.NOT_FOUND, "接口不存在")

    def _feedback_store(self) -> FeedbackStore:
        return FeedbackStore(self.app.runtime.tasks_dir / "knowledge.db")

    def _record_review(self, job_id: str, payload: dict[str, Any]) -> None:
        job = self.app.store.get_job(job_id)
        if not job:
            return self._error(HTTPStatus.NOT_FOUND, "job not found")
        if not (
            job.get("status") in {"completed", "failed"}
            and job.get("media_export_status") == "completed"
        ):
            raise ValueError("任务仍在自动复核或导出，暂不能提交人工审核")
        candidate_id = str(payload.get("candidate_id", "")).strip()
        status = str(payload.get("status", "")).strip()
        if not candidate_id:
            raise ValueError("candidate_id is required")
        task_root = Path(job.get("task_path") or self.app.runtime.tasks_dir / job_id)
        candidate_path = task_root / "work" / "ranked_candidates.json"
        if not candidate_path.is_file():
            raise ValueError("candidate analysis is not ready")
        candidates = json.loads(candidate_path.read_text(encoding="utf-8")).get("candidates", [])
        candidate = next((item for item in candidates if item.get("candidate_id") == candidate_id), None)
        if not candidate:
            raise ValueError("candidate_id does not belong to this task")
        feedback = self._feedback_store()
        comment = str(payload.get("comment") or "")
        # An empty natural-language instruction still saves the review. Only
        # non-empty text is allowed to create a regeneration task.
        apply_instruction = bool(payload.get("apply_instruction")) and bool(comment.strip())
        correct_start_text = str(payload.get("correct_start_text") or "").strip()
        correct_end_text = str(payload.get("correct_end_text") or "").strip()
        subtitle_correction_text = str(payload.get("subtitle_correction_text") or "").strip()
        subtitle_corrections: list[dict[str, str]] = []
        if subtitle_correction_text and subtitle_correction_text != str(candidate.get("text") or "").strip():
            original_subtitle = str(candidate.get("text") or "").strip()
            if not original_subtitle:
                raise ValueError("当前候选没有可校正的字幕文本")
            subtitle_corrections.append({"original": original_subtitle, "corrected": subtitle_correction_text})
        reason_codes = [str(item) for item in (payload.get("reason_codes") or []) if str(item)]
        if subtitle_corrections and "subtitle_incorrect" not in reason_codes:
            reason_codes.append("subtitle_incorrect")
        text_start_ms = _boundary_from_candidate_text(candidate, correct_start_text, "start")
        text_end_ms = _boundary_from_candidate_text(candidate, correct_end_text, "end")
        if correct_start_text and text_start_ms is None:
            raise ValueError("未在候选字幕中找到开始话术")
        if correct_end_text and text_end_ms is None:
            raise ValueError("未在候选字幕中找到结束话术")
        parsed_start_ms, parsed_end_ms = _range_from_review_comment(comment)
        correct_start_ms = (
            text_start_ms if text_start_ms is not None
            else parsed_start_ms if parsed_start_ms is not None
            else payload.get("correct_start_ms")
        )
        correct_end_ms = (
            text_end_ms if text_end_ms is not None
            else parsed_end_ms if parsed_end_ms is not None
            else payload.get("correct_end_ms")
        )
        # A satisfied review with no manual boundary or subtitle change is
        # explicit evidence that the model's blocking reason was a false
        # positive. Persist it as a namespaced reason so calibration can learn
        # repeated errors without confusing them with real subtitle/boundary
        # corrections.
        if status == "satisfied" and not subtitle_corrections:
            candidate_start = candidate.get("start_ms")
            candidate_end = candidate.get("end_ms")
            unchanged_range = (
                correct_start_ms in (None, candidate_start)
                and correct_end_ms in (None, candidate_end)
            )
            if unchanged_range:
                blocked_reasons = {
                    "subtitle_incorrect",
                    "asr_incorrect",
                    "audio_transcript_mismatch",
                    "audio_unintelligible",
                    "filler_or_irrelevant_speech",
                    "semantic_incomplete",
                    "hook_invalid",
                }
                model_reasons = set(
                    str(item).strip().lower()
                    for item in (
                        (candidate.get("multimodal_review") or {}).get("reasons") or []
                    )
                )
                for reason in sorted(model_reasons & blocked_reasons):
                    marker = f"model_false_positive:{reason}"
                    if marker not in reason_codes:
                        reason_codes.append(marker)
        structure = candidate.get("structure") if isinstance(candidate.get("structure"), list) else []
        candidate_category_id = str(structure[0]) if len(structure) == 1 else ""
        visual_events = candidate.get("visual_events") or []
        full_visual_path = task_root / "work" / "vision_events.json"
        if full_visual_path.is_file():
            try:
                full_visual_payload = json.loads(full_visual_path.read_text(encoding="utf-8"))
                if isinstance(full_visual_payload.get("events"), list):
                    visual_events = full_visual_payload["events"]
            except (OSError, UnicodeError, json.JSONDecodeError):
                pass
        review_id = feedback.record_review(
            session_id=job_id,
            candidate_id=candidate_id,
            skill_id=job.get("skill_id"),
            category_id=candidate_category_id,
            status=status,
            reason_codes=reason_codes,
            correct_start_ms=correct_start_ms,
            correct_end_ms=correct_end_ms,
            correct_start_text=correct_start_text,
            correct_end_text=correct_end_text,
            comment=comment,
            original_start_ms=candidate.get("start_ms"),
            original_end_ms=candidate.get("end_ms"),
            visual_events=visual_events,
            subtitle_corrections=subtitle_corrections,
        )
        feedback.record_edit(
            job_id,
            candidate_id,
            f"review:{status}",
            candidate,
            {
                "reason_codes": reason_codes,
                "correct_start_ms": correct_start_ms,
                "correct_end_ms": correct_end_ms,
                "correct_start_text": correct_start_text,
                "correct_end_text": correct_end_text,
                "comment": comment,
                "subtitle_corrections": subtitle_corrections,
            },
        )
        regeneration = None
        if apply_instruction and not comment:
            comment = "根据本次审核的边界和审核选项重新生成"
        if apply_instruction:
            if status != "needs_recut":
                raise ValueError("只有选择“需要修复”时才能按说明重新生成")
            if not comment:
                raise ValueError("按说明重新生成时必须填写自然语言修改要求")
            instruction_parts = [f"针对这条候选片段重新生成：{comment}"]
            if correct_start_text:
                instruction_parts.append(f"开始话术优先从“{correct_start_text}”开始")
            elif correct_start_ms is not None:
                instruction_parts.append(f"开始边界固定从{float(correct_start_ms) / 1000:g}秒开始")
            if correct_end_text:
                instruction_parts.append(f"结束话术截止到“{correct_end_text}”")
            elif correct_end_ms is not None:
                instruction_parts.append(f"结束边界固定到{float(correct_end_ms) / 1000:g}秒结束")
            if subtitle_corrections:
                correction = subtitle_corrections[0]
                instruction_parts.append(
                    f"Human subtitle correction: replace {correction['original']!r} with {correction['corrected']!r}; keep audio, numbers and boundaries unchanged"
                )
            hotwords = {"corrections": {
                item["original"]: item["corrected"] for item in subtitle_corrections
            }} if subtitle_corrections else None
            review_message = "；".join(instruction_parts)
            # A review regeneration keeps the previous effective Skill and
            # manifest as its baseline.  The current style contributes only its
            # explicitly bounded snapshot upgrade (clothing-only display,
            # 3-second fragments, 12-character subtitles and 500ms flash).
            current_style_path = self.app.runtime.current_style_path(Path(job["style_path"]))
            # Keep human-review boundaries as structured data. The natural-language
            # message is useful for the audit trail, but it must not be the only
            # carrier because batch submission can replace it with a default prompt.
            review_edit_spec = compile_edit_spec(review_message, job["skill_path"])
            review_constraints = review_edit_spec.setdefault("human_review_constraints", {})
            if correct_start_text:
                review_constraints["start_phrase"] = correct_start_text
            if correct_end_text:
                review_constraints["end_phrase"] = correct_end_text
            if correct_start_ms is not None:
                review_constraints["requested_start_ms"] = int(correct_start_ms)
            if correct_end_ms is not None:
                review_constraints["requested_end_ms"] = int(correct_end_ms)
            review_constraints["boundary_tolerance_ms"] = 120
            review_edit_spec.setdefault("evidence", {}).setdefault("human_review", {}).update({
                "review_id": review_id,
                "source_job_id": job_id,
                "candidate_id": candidate_id,
            })
            review_edit_spec = validate_edit_spec(review_edit_spec)
            try:
                session = self.app.agent.submit(
                    review_message,
                    job["video_path"],
                    job["skill_path"],
                    job["model_profile_path"],
                    str(current_style_path),
                    job["manifest_path"],
                    job.get("platform", platform_name()),
                    job.get("mode", "production"),
                    hotwords=hotwords,
                    edit_spec=review_edit_spec,
                )
                regeneration = {
                    "session_id": session.get("id"),
                    "job_id": session.get("job_id"),
                }
            except Exception as exc:
                regeneration = {"error": str(exc)}
        return self._json({"review_id": review_id, "review": feedback.list_reviews(job_id, candidate_id)[0], "regeneration": regeneration})

    def _job_source_path(self, job: dict[str, Any]) -> Path | None:
        task_root = Path(job.get("task_path") or self.app.runtime.tasks_dir / job["id"])
        input_dir = task_root / "input"
        if input_dir.is_dir():
            candidates = sorted(item for item in input_dir.iterdir() if item.suffix.lower() in VIDEO_SUFFIXES)
            if candidates:
                return candidates[0]
        source = Path(str(job.get("video_path") or "")).expanduser()
        return source if source.is_file() and source.suffix.lower() in VIDEO_SUFFIXES else None

    def _send_job_source(self, job: dict[str, Any]) -> None:
        source = self._job_source_path(job)
        if not source:
            return self._error(HTTPStatus.NOT_FOUND, "source video not found")
        size = source.stat().st_size
        content_type = mimetypes.guess_type(source.name)[0] or "video/mp4"
        range_header = self.headers.get("Range", "")
        start, end = 0, size - 1
        status = HTTPStatus.OK
        if range_header.startswith("bytes="):
            requested = range_header[6:].split(",", 1)[0].strip()
            left, _, right = requested.partition("-")
            if left:
                start = int(left)
            if right:
                end = int(right)
            else:
                end = min(size - 1, start + 2 * 1024 * 1024 - 1)
            if start < 0 or start >= size or end < start:
                self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                return
            end = min(end, size - 1)
            status = HTTPStatus.PARTIAL_CONTENT
        length = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        with source.open("rb") as stream:
            stream.seek(start)
            remaining = length
            while remaining:
                chunk = stream.read(min(1024 * 1024, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def _authorized(self) -> bool:
        return self.headers.get("X-Live-Clip-Token") == self.app.token

    def _body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length > 1024 * 1024:
            raise ValueError("请求过大")
        raw = self.rfile.read(length) if length else b"{}"
        return json.loads(raw.decode("utf-8"))

    def _json(self, payload: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _error(self, status: HTTPStatus, message: str) -> None:
        self._json({"error": message}, status)

    def _static(self, requested: str) -> None:
        relative = requested.lstrip("/") or "index.html"
        target = (WEB_ROOT / relative).resolve()
        if WEB_ROOT.resolve() not in target.parents and target != WEB_ROOT.resolve():
            return self._error(HTTPStatus.FORBIDDEN, "禁止访问")
        if not target.is_file():
            target = WEB_ROOT / "index.html"
        data = target.read_bytes()
        content_type = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type + ("; charset=utf-8" if content_type.startswith("text/") else ""))
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)


class ApplicationServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, app):
        super().__init__(address, RequestHandler)
        self.app = app


def available_port(host: str, preferred: int) -> int:
    with socket.socket() as sock:
        try:
            sock.bind((host, preferred))
            return preferred
        except OSError:
            sock.bind((host, 0))
            return int(sock.getsockname()[1])


def main() -> int:
    parser = argparse.ArgumentParser(description="Live Clip Agent desktop client")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--data-dir", type=Path, default=default_data_dir())
    parser.add_argument("--no-open", action="store_true")
    args = parser.parse_args()
    app = DesktopApplication(args.data_dir)
    try:
        app.runtime.start()
    except RuntimeOwnershipError as exc:
        print(
            f"[ERROR] Live Clip Agent 已有实例正在使用数据目录：{app.data_dir}\n{exc}",
            file=sys.stderr,
            flush=True,
        )
        app.close()
        return 17
    port = available_port(args.host, args.port)
    server = ApplicationServer((args.host, port), app)
    url = f"http://{args.host}:{port}/"
    print(url, flush=True)
    if not args.no_open:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        app.close()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
