"""对现有 Windows 剪映脚本的受控适配。"""

from __future__ import annotations

import os
import json
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

from live_clip_agent.jianying_subagent import JianyingSubAgent


def _is_human_review_pause(step: int, returncode: int, payload: dict) -> bool:
    """Treat a bounded Step-6 review handoff as a successful tool result."""
    return (
        step == 6
        and returncode == 3
        and payload.get("status") == "needs_review"
        and not (payload.get("failures") or [])
        and bool(payload.get("draft"))
    )


class WindowsJianyingAdapter:
    version = "2.0.0"

    def __init__(self, root: Path):
        self.root = root.resolve()
        source_legacy_root = self.root / "Python脚本流程"
        self.legacy_root = source_legacy_root if source_legacy_root.is_dir() else self.root
        self.jianying_agent = JianyingSubAgent(self.root)

    @staticmethod
    def _python_command(flag: str, script: Path) -> list[str]:
        if getattr(sys, "frozen", False):
            return [sys.executable, flag]
        return [sys.executable, str(script)]

    def run_legacy_pipeline(
        self,
        video: Path,
        skill_path: Path,
        start_from: int = 1,
        stop_after: int | None = None,
        bgm: int = 10,
        result_json: Path | None = None,
        model_profile_path: Path | None = None,
    ) -> Path:
        result_json = result_json or (self.root / ".codex_tmp" / "live_clip_pipeline_result.json")
        command = self._python_command("--legacy-pipeline", self.legacy_root / "auto_run.py") + [
            str(video),
            "--start-from",
            str(start_from),
            "--bgm",
            str(bgm),
            "--production",
            "--skill",
            str(skill_path),
            "--result-json",
            str(result_json),
        ]
        if stop_after is not None:
            command += ["--stop-after", str(stop_after)]
        env = os.environ.copy()
        env["LIVE_CLIP_SKILL"] = str(skill_path)
        self._apply_skill_environment(env, skill_path)
        # Keep analysis artifacts and human feedback in the desktop task
        # workspace. The Jianying draft is an editor asset, not the API's
        # persistent task directory.
        task_work = result_json.parent.resolve()
        env["LIVE_CLIP_TASK_WORK_DIR"] = str(task_work)
        # Feedback is shared across tasks so calibration learned from one
        # review is available to the next source video.
        env["LIVE_CLIP_FEEDBACK_DB"] = str(task_work.parent.parent / "knowledge.db")
        env["LIVE_CLIP_SESSION_ID"] = task_work.parent.name
        if model_profile_path:
            env["LIVE_CLIP_MODEL_PROFILE"] = str(model_profile_path.resolve())
        env["JIANJI_NO_OPEN_DRAFT"] = "1"
        result = subprocess.run(command, cwd=self.root, env=env)
        if result.returncode:
            raise RuntimeError(f"Windows 剪映流水线失败，退出码 {result.returncode}")
        try:
            payload = json.loads(result_json.read_text(encoding="utf-8"))
            draft = Path(payload["draft"]).resolve()
        except (FileNotFoundError, KeyError, TypeError, json.JSONDecodeError) as exc:
            raise RuntimeError("Windows 流水线未返回有效草稿路径") from exc
        if not (draft / "draft_content.json").is_file():
            raise RuntimeError(f"Windows 流水线草稿无效：{draft}")
        return draft

    def run_agent_step(
        self, step: int, video: Path, skill_path: Path, *, draft: Path | None,
        bgm: int, result_json: Path, model_profile_path: Path | None = None,
    ) -> Path:
        command = self._python_command("--legacy-pipeline", self.legacy_root / "auto_run.py")
        if step == 1:
            command += [str(video)]
        elif draft:
            command += ["--draft", str(draft)]
        else:
            raise RuntimeError(f"Agent 执行步骤 {step} 前缺少剪映草稿")
        command += [
            "--start-from", str(step), "--stop-after", str(step),
            "--bgm", str(bgm), "--production", "--skill", str(skill_path),
            "--result-json", str(result_json),
        ]
        env = os.environ.copy()
        env["LIVE_CLIP_SKILL"] = str(skill_path)
        self._apply_skill_environment(env, skill_path)
        task_work = result_json.parent.resolve()
        env["LIVE_CLIP_TASK_WORK_DIR"] = str(task_work)
        env["LIVE_CLIP_FEEDBACK_DB"] = str(task_work.parent.parent / "knowledge.db")
        env["LIVE_CLIP_SESSION_ID"] = task_work.parent.name
        approved_snapshot = task_work / "approved_plan.snapshot.json"
        if step == 4 and approved_snapshot.is_file():
            # The approval endpoint has already materialized the exact human
            # order and trims into step4_segments.json.  Step 4 may re-close
            # technical boundaries, but it must not select a different plan.
            env["LIVE_CLIP_REUSE_STEP4_SEGMENTS"] = "1"
            env["LIVE_CLIP_APPROVED_PLAN_SNAPSHOT"] = str(approved_snapshot)
        reselection_context = task_work / "reselection_context.json"
        if step == 4 and reselection_context.is_file():
            env["LIVE_CLIP_RESELECTION_CONTEXT"] = str(reselection_context)
        recovery_plan = task_work / "recovery_plan.json"
        if recovery_plan.is_file():
            # The legacy step runner remains the execution authority; this
            # file tells it which bounded recovery stage is being verified.
            # It is intentionally an explicit artifact rather than an opaque
            # environment-only model instruction.
            env["LIVE_CLIP_RECOVERY_PLAN"] = str(recovery_plan)
        if model_profile_path:
            env["LIVE_CLIP_MODEL_PROFILE"] = str(model_profile_path.resolve())
        env["JIANJI_NO_OPEN_DRAFT"] = "1"
        hotwords_path = result_json.parent.parent / "config" / "hotwords.json"
        if draft and hotwords_path.is_file():
            shutil.copy2(hotwords_path, draft / "hotwords.json")
        result = subprocess.run(command, cwd=self.root, env=env)
        payload: dict = {}
        try:
            payload = json.loads(result_json.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass
        if result.returncode and not _is_human_review_pause(
            step, result.returncode, payload
        ):
            failures = payload.get("failures") or []
            detail = str(failures[-1]) if failures else f"退出码 {result.returncode}"
            raise RuntimeError(f"Agent 工具步骤 {step} 失败：{detail}")
        resolved = Path(str(payload.get("draft") or draft or "")).resolve()
        if not (resolved / "draft_content.json").is_file():
            raise RuntimeError(f"Agent 工具步骤 {step} 未返回有效剪映草稿")
        return resolved

    def export(self, draft: Path, output: Path, retries: int = 2) -> Path:
        return self.jianying_agent.export(draft, output, retries=retries)

    @staticmethod
    def _read_result_payload(result_json: Path) -> dict:
        try:
            payload = json.loads(result_json.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            return {}
        return payload if isinstance(payload, dict) else {}

    @classmethod
    def _write_recut_transaction(cls, result_json: Path, **transaction: object) -> None:
        payload = cls._read_result_payload(result_json)
        payload["recut_transaction"] = {
            **dict(payload.get("recut_transaction") or {}),
            **transaction,
        }
        result_json.parent.mkdir(parents=True, exist_ok=True)
        result_json.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @staticmethod
    def _remove_recut_candidate(candidate: Path, draft: Path) -> None:
        """Remove only an adapter-created sibling candidate."""
        candidate = candidate.resolve()
        draft = draft.resolve()
        if (
            candidate.parent != draft.parent
            or not candidate.name.startswith(f".{draft.name}.liveclip-recut-")
        ):
            raise RuntimeError(f"拒绝清理未验证的重剪候选目录：{candidate}")
        if candidate.is_dir():
            shutil.rmtree(candidate)

    def _commit_recut_candidate(
        self, draft: Path, candidate: Path, result_json: Path, start_from: int
    ) -> Path:
        """Atomically swap a completed candidate into the stable draft path."""
        token = uuid.uuid4().hex[:12]
        displaced = draft.parent / f".{draft.name}.liveclip-before-recut-{token}"
        backup_root = result_json.parent / "recut_draft_backups"
        backup_root.mkdir(parents=True, exist_ok=True)
        backup = backup_root / f"{result_json.stem}_{token}"
        draft.rename(displaced)
        try:
            candidate.rename(draft)
        except Exception:
            displaced.rename(draft)
            raise
        try:
            shutil.move(str(displaced), str(backup))
        except Exception:
            # The completed candidate is already at the stable path. Keep the
            # previous version as a hidden sibling when archival moving fails.
            backup = displaced
        self._write_recut_transaction(
            result_json,
            state="committed",
            start_from=start_from,
            draft=str(draft),
            previous_draft_backup=str(backup),
        )
        return draft

    def rollback_recut(self, draft: Path, result_json: Path, *, reason: str) -> bool:
        """Restore the complete pre-recut draft after a downstream failure."""
        payload = self._read_result_payload(result_json)
        transaction = payload.get("recut_transaction") or {}
        backup_value = transaction.get("previous_draft_backup")
        if transaction.get("state") != "committed" or not backup_value:
            return False
        draft = draft.resolve()
        backup = Path(str(backup_value)).expanduser().resolve()
        if not draft.is_dir() or not backup.is_dir() or draft == backup:
            return False
        token = uuid.uuid4().hex[:12]
        restore_candidate = draft.parent / f".{draft.name}.liveclip-restore-{token}"
        displaced = draft.parent / f".{draft.name}.liveclip-rejected-{token}"
        shutil.copytree(backup, restore_candidate)
        draft.rename(displaced)
        try:
            restore_candidate.rename(draft)
        except Exception:
            displaced.rename(draft)
            raise
        shutil.rmtree(displaced)
        self._write_recut_transaction(
            result_json,
            state="rolled_back",
            rollback_reason=reason,
            restored_draft=str(draft),
        )
        return True

    def recut(
        self, draft: Path, skill_path: Path, actions: list[str], result_json: Path,
        model_profile_path: Path | None = None, bgm: int = 10,
    ) -> Path:
        content_actions = {
            "reselect_non_overlapping_segments",
            "adjust_structure_or_extend_context",
            "reselect_required_content",
            "replace_hook",
            "change_style_or_reselect_segments",
        }
        delivery_actions = {"repair_delivery_evidence"}
        subtitle_actions = {"retranscribe_and_verify_numbers"}
        has_content_repair = any(action in content_actions for action in actions)
        has_delivery_repair = any(action in delivery_actions for action in actions)
        if has_content_repair or (has_delivery_repair and has_content_repair):
            start_from = 4
        elif any(action in subtitle_actions for action in actions):
            # Subtitle evidence must be regenerated before downstream
            # delivery steps (including BGM) are replayed.
            start_from = 7
        elif has_delivery_repair:
            start_from = 8
        elif actions == ["restart_adapter_and_export"]:
            return draft
        else:
            raise RuntimeError(f"没有可自动执行的重剪动作：{', '.join(actions)}")
        token = uuid.uuid4().hex[:12]
        candidate = draft.parent / f".{draft.name}.liveclip-recut-{token}"
        if candidate.exists():
            raise RuntimeError(f"重剪候选目录已存在：{candidate}")
        shutil.copytree(draft, candidate)
        self._write_recut_transaction(
            result_json,
            state="running",
            start_from=start_from,
            draft=str(draft),
            candidate=str(candidate),
        )
        command = self._python_command("--legacy-pipeline", self.legacy_root / "auto_run.py") + [
            "--draft",
            str(candidate),
            "--start-from",
            str(start_from),
            "--production",
            "--bgm",
            str(bgm),
            "--skill",
            str(skill_path),
            "--result-json",
            str(result_json),
        ]
        env = os.environ.copy()
        env["LIVE_CLIP_SKILL"] = str(skill_path)
        self._apply_skill_environment(env, skill_path)
        task_work = result_json.parent.resolve()
        env["LIVE_CLIP_TASK_WORK_DIR"] = str(task_work)
        env["LIVE_CLIP_FEEDBACK_DB"] = str(task_work.parent.parent / "knowledge.db")
        env["LIVE_CLIP_SESSION_ID"] = task_work.parent.name
        if "repair_delivery_evidence" in actions:
            env["LIVE_CLIP_DELIVERY_RECOVERY"] = "1"
            # Step 10 must be allowed to remap a missing/stale BGM to a
            # verified file that is actually present in the local cache.
            env["LIVE_CLIP_BGM_RECOVERY"] = "1"
        if any(action in subtitle_actions for action in actions):
            env["LIVE_CLIP_SUBTITLE_RECOVERY_ATTEMPT"] = "1"
        if model_profile_path:
            env["LIVE_CLIP_MODEL_PROFILE"] = str(model_profile_path.resolve())
        env["JIANJI_NO_OPEN_DRAFT"] = "1"
        try:
            result = subprocess.run(command, cwd=self.root, env=env)
            if result.returncode:
                self._write_recut_transaction(
                    result_json,
                    state="failed_rolled_back",
                    exit_code=result.returncode,
                    original_draft_preserved=True,
                )
                raise RuntimeError(f"自动重剪失败，退出码 {result.returncode}")
            if not (candidate / "draft_content.json").is_file():
                self._write_recut_transaction(
                    result_json,
                    state="failed_rolled_back",
                    failure="candidate_draft_invalid",
                    original_draft_preserved=True,
                )
                raise RuntimeError("自动重剪未生成有效候选草稿")
            return self._commit_recut_candidate(draft, candidate, result_json, start_from)
        except Exception:
            if candidate.is_dir():
                self._remove_recut_candidate(candidate, draft)
            raise

    @staticmethod
    def _apply_skill_environment(env: dict[str, str], skill_path: Path) -> None:
        """Expose bounded ASR style rules to the legacy step process."""
        try:
            skill = json.loads(Path(skill_path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        rules = skill.get("asr_rules", {}) if isinstance(skill, dict) else {}
        if not isinstance(rules, dict):
            return
        mapping = {
            "max_sentence_chars": ("ASR_MAX_SENTENCE_CHARS", 6, 80),
            "min_sentence_chars": ("ASR_MIN_SENTENCE_CHARS", 1, 20),
            "sentence_gap_ms": ("ASR_SENTENCE_GAP_MS", 100, 3000),
        }
        for key, (environment_name, minimum, maximum) in mapping.items():
            if rules.get(key) is None:
                continue
            try:
                value = int(rules[key])
            except (TypeError, ValueError):
                continue
            env[environment_name] = str(min(maximum, max(minimum, value)))
        if rules.get("semantic_segment") is not None:
            env["ASR_SEMANTIC_SEGMENT"] = "1" if bool(rules["semantic_segment"]) else "0"
        if rules.get("semantic_strict") is not None:
            env["ASR_SEMANTIC_STRICT"] = "1" if bool(rules["semantic_strict"]) else "0"
        phrase_mapping = {
            "break_before_phrases": "ASR_BREAK_BEFORE_PHRASES",
            "break_after_phrases": "ASR_BREAK_AFTER_PHRASES",
            "protected_phrases": "ASR_PROTECTED_PHRASES",
        }
        for key, environment_name in phrase_mapping.items():
            values = rules.get(key)
            if isinstance(values, list):
                env[environment_name] = json.dumps(
                    [str(item) for item in values if str(item)], ensure_ascii=False
                )
