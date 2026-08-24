"""Persistent single-worker job queue and watch-folder scanner."""

from __future__ import annotations

import json
import contextlib
import gc
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from live_clip_agent.contracts import (
    ContractError,
    file_sha256,
    load_model_profile,
    load_skill,
    load_style_pack,
    resolved_model_versions,
)
from live_clip_agent.feedback_store import FeedbackStore
from live_clip_agent.review_policy import apply_review_policy
from live_clip_agent.model_runtime import validate_profile_capabilities
from live_clip_agent.execution_graph import validate_execution_graph
from live_clip_agent.review_plan import (
    approve_review_plan as create_approved_review_snapshot,
    build_plan_feedback,
    materialize_approved_segments,
    verify_approved_snapshot,
)
from live_clip_agent.task import TaskWorkspace

from .store import ClientStore, now_iso
from .agent import classify_failure
from .runtime_lock import RuntimeOwnershipLock


VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".m4v", ".avi", ".webm"}


class _InProcessAgent:
    """Process-shaped wrapper for the WinError 8 fallback.

    Windows can reject every CreateProcess variant when the desktop client is
    close to its commit/handle limit.  The Agent CLI is still safe to run in
    the queue worker because the queue already serializes jobs; this wrapper
    lets the rest of the lifecycle keep using poll()/wait()/terminate().
    """

    def __init__(self, target, log):
        self.pid = os.getpid()
        self._done = threading.Event()
        self._exit_code: int | None = None
        self._terminate_requested = False

        def run() -> None:
            try:
                with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                    self._exit_code = int(target() or 0)
            except SystemExit as exc:
                self._exit_code = int(exc.code or 0) if isinstance(exc.code, int) else 1
            except BaseException as exc:  # report through the normal job result path
                log.write(f"[{now_iso()}] Agent 内部执行异常：{type(exc).__name__}: {exc}\n")
                log.flush()
                self._exit_code = 1
            finally:
                self._done.set()

        self._thread = threading.Thread(target=run, daemon=True, name="live-clip-agent-in-process")
        self._thread.start()

    def poll(self) -> int | None:
        return self._exit_code if self._done.is_set() else None

    def wait(self, timeout: float | None = None) -> int:
        if not self._done.wait(timeout):
            raise subprocess.TimeoutExpired("in-process-agent", timeout)
        return int(self._exit_code or 0)

    def terminate(self) -> None:
        # Python cannot safely kill an arbitrary thread.  The request is kept
        # for diagnostics; the running Agent is allowed to finish consistently.
        self._terminate_requested = True


class JobRuntime:
    PROCESS_START_ATTEMPTS = 3
    PROCESS_START_RETRY_SECONDS = (0.5, 1.5)
    STATE_SYNC_INTERVAL_SECONDS = 1
    MAINTENANCE_INTERVAL_SECONDS = 30
    DEFAULT_JOB_TIMEOUT_SECONDS = 6 * 60 * 60
    PROCESS_TERMINATE_GRACE_SECONDS = 20
    HISTORY_CLEANUP_INTERVAL_SECONDS = 10 * 60

    def __init__(self, root: Path, data_dir: Path, store: ClientStore):
        self.root = root.resolve()
        self.data_dir = data_dir.resolve()
        self.store = store
        self.logs_dir = self.data_dir / "logs"
        self.tasks_dir = self.data_dir / "tasks"
        self.output_dir = self.data_dir / "output"
        for directory in (self.logs_dir, self.tasks_dir, self.output_dir / "official", self.output_dir / "failed"):
            directory.mkdir(parents=True, exist_ok=True)
        self.pending: queue.Queue[str] = queue.Queue()
        self._pending_cancelled: set[str] = set()
        self.processes: dict[str, subprocess.Popen] = {}
        self._processes_lock = threading.RLock()
        self._job_lifecycle_lock = threading.RLock()
        self._stop = threading.Event()
        self._queue_enabled = threading.Event()
        self._queue_gate_lock = threading.Lock()
        self._ownership = RuntimeOwnershipLock(self.data_dir)
        self._started = False
        self.supervisor = None
        if bool(self.store.get_setting("queue_enabled", True)):
            self._queue_enabled.set()
        self.worker = threading.Thread(target=self._worker, daemon=True, name="live-clip-worker")
        self.watcher = threading.Thread(target=self._watcher, daemon=True, name="live-clip-watcher")
        self.maintenance = threading.Thread(
            target=self._maintenance_worker, daemon=True, name="live-clip-maintenance"
        )

    def start(self) -> None:
        if self._started:
            return
        self._ownership.acquire()
        self._started = True
        try:
            self._start_owned_runtime()
        except BaseException:
            self._started = False
            self._ownership.release()
            raise

    def _start_owned_runtime(self) -> None:
        # Old terminal rows can retain a historical PID after an earlier client
        # version exits. Clearing the identifier is safe: logs, checkpoints,
        # reports and task history remain untouched.
        self.store.clear_terminal_job_pids()
        auto_resume = bool(self.store.get_setting("resume_incomplete_jobs", False))
        queue_enabled = bool(self.store.get_setting("queue_enabled", True))
        if queue_enabled:
            self._queue_enabled.set()
        else:
            self._queue_enabled.clear()
        for job in reversed(self.store.list_jobs()):
            if job["status"] == "recovery_pending":
                # A verified media export must never be re-exported merely because the
                # desktop client restarted. Recovery stays an explicit user action.
                continue
            if job["status"] in {"queued", "running", "cancelling", "paused", "interrupted"}:
                if job["status"] == "queued" and not queue_enabled:
                    self.pending.put(job["id"])
                    continue
                if not auto_resume:
                    self.store.update_job(
                        job["id"], status="paused", pid=None,
                        error="客户端已安全暂停旧任务；点击继续后才会运行",
                    )
                    continue
                self.store.update_job(job["id"], status="queued", pid=None, error="客户端重启后恢复队列")
                self.pending.put(job["id"])
        self.worker.start()
        self.watcher.start()
        self.maintenance.start()

    def queue_status(self) -> dict[str, Any]:
        jobs = self.store.list_jobs()
        running = next((job for job in jobs if job["status"] == "running"), None)
        enabled = self._queue_enabled.is_set()
        return {
            "enabled": enabled,
            "paused": not enabled,
            "running_job_id": running["id"] if running else None,
            "pending_count": sum(1 for job in jobs if job["status"] == "queued"),
        }

    def pause_queue(self) -> dict[str, Any]:
        # The active process is intentionally untouched and may finish safely.
        with self._queue_gate_lock:
            self.store.set_setting("queue_enabled", False)
            self._queue_enabled.clear()
        return self.queue_status()

    def start_queue(self) -> dict[str, Any]:
        with self._queue_gate_lock:
            self.store.set_setting("queue_enabled", True)
            self._queue_enabled.set()
        return self.queue_status()

    def stop(self) -> None:
        self._stop.set()
        self._queue_enabled.set()
        with self._processes_lock:
            processes = list(self.processes.values())
        for process in processes:
            if process.poll() is None:
                process.terminate()
        if self.worker.is_alive():
            self.worker.join(timeout=3)
        if self.watcher.is_alive():
            self.watcher.join(timeout=3)
        if self.maintenance.is_alive():
            self.maintenance.join(timeout=3)
        self._ownership.release()
        self._started = False

    def _maintenance_worker(self) -> None:
        """Sync live checkpoints quickly and repair stale runtime state periodically."""
        last_cleanup = time.monotonic()
        last_history_cleanup = time.monotonic()
        while not self._stop.wait(self.STATE_SYNC_INTERVAL_SECONDS):
            self._sync_running_jobs()
            if time.monotonic() - last_cleanup >= self.MAINTENANCE_INTERVAL_SECONDS:
                self._cleanup_runtime_state()
                last_cleanup = time.monotonic()
            if time.monotonic() - last_history_cleanup >= self.HISTORY_CLEANUP_INTERVAL_SECONDS:
                self._cleanup_history()
                last_history_cleanup = time.monotonic()

    def _sync_running_jobs(self) -> None:
        """Mirror task.json checkpoints into the web-facing job row while running."""
        with self._processes_lock:
            running_ids = list(self.processes)
        for job_id in running_ids:
            current = self.store.get_job(job_id)
            if not current or current.get("status") not in {"running", "cancelling"}:
                continue
            task_path = self.tasks_dir / job_id
            details = self._task_details(task_path)
            checkpoint = details.get("checkpoint")
            if not isinstance(checkpoint, dict):
                continue
            updates = {
                "task_path": str(task_path),
                "current_step": checkpoint.get("current_step"),
                "last_completed_step": checkpoint.get("last_completed_step"),
                "next_action": checkpoint.get("next_action"),
                "media_export_status": checkpoint.get("media_export_status"),
                "editor_cleanup_status": checkpoint.get("editor_cleanup_status"),
            }
            changed = {
                key: value for key, value in updates.items()
                if value is not None and current.get(key) != value
            }
            if changed:
                self.store.update_job(job_id, **changed)

    def _cleanup_runtime_state(self) -> None:
        with self._processes_lock:
            for job_id, process in list(self.processes.items()):
                current = self.store.get_job(job_id)
                # The queue worker owns the transition from a finished child to
                # the final job result.  Removing the process here creates a race:
                # the second loop sees a still-"running" database row with no
                # tracked process and briefly marks a successful/failed job as
                # interrupted.  Only reap entries whose database row is already
                # terminal; leave just-finished children tracked until _finish_job.
                if current is None or current["status"] not in {"queued", "running", "cancelling"}:
                    if process.poll() is None:
                        process.terminate()
                    self.processes.pop(job_id, None)
            tracked_job_ids = set(self.processes)
        self.store.clear_terminal_job_pids()
        for job in self.store.list_jobs(limit=10000):
            if job["status"] == "running" and job["id"] not in tracked_job_ids:
                # The in-memory map is diagnostic state, not the source of
                # truth for process liveness.  A maintenance sweep can race
                # with process registration/finish handling; never label a
                # task interrupted while its recorded Windows PID still
                # exists.
                if self._pid_is_running(int(job.get("pid") or 0)):
                    continue
                self.store.update_job(
                    job["id"], status="interrupted", pid=None, exit_code=-1,
                    error="后台维护检测到运行进程已不存在，任务已安全标记为异常中断",
                )
                self.store.add_task_event(
                    job["id"], "job_orphaned_process_cleaned", {"previous_pid": job.get("pid")},
                )

    def _cleanup_history(self) -> None:
        raw_days = os.environ.get("LIVE_CLIP_HISTORY_RETENTION_DAYS", "7").strip()
        try:
            retention_days = max(1.0, float(raw_days))
        except ValueError:
            retention_days = 7.0
        cutoff = (datetime.now(timezone.utc) - timedelta(days=retention_days)).isoformat()
        try:
            jobs = self.store.prune_terminal_jobs(cutoff, limit=50)
        except Exception:
            jobs = []
        try:
            self.store.prune_watch_seen(cutoff)
        except Exception:
            pass
        for job in jobs:
            task_value = str(job.get("task_path") or "")
            log_value = str(job.get("log_path") or "")
            try:
                task_path = Path(task_value).resolve()
                task_path.relative_to(self.tasks_dir.resolve())
                if task_path != self.tasks_dir.resolve() and task_path.is_dir():
                    shutil.rmtree(task_path)
            except (OSError, ValueError):
                pass
            try:
                log_path = Path(log_value).resolve()
                if log_path.parent == self.logs_dir.resolve() and log_path.is_file():
                    log_path.unlink()
            except (OSError, ValueError):
                pass

    @staticmethod
    def _pid_is_running(pid: int) -> bool:
        if pid <= 0:
            return False
        if os.name != "nt":
            try:
                os.kill(pid, 0)
                return True
            except OSError:
                return False
        try:
            import ctypes
            from ctypes import wintypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            kernel32.OpenProcess.restype = wintypes.HANDLE
            kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
            kernel32.WaitForSingleObject.restype = wintypes.DWORD
            kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
            kernel32.CloseHandle.restype = wintypes.BOOL
            handle = kernel32.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
            if not handle:
                return False
            try:
                return kernel32.WaitForSingleObject(handle, 0) == 0x00000102  # WAIT_TIMEOUT
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return False

    def enqueue(
        self,
        video: Path,
        platform_name: str,
        mode: str,
        skill_path: Path,
        style_path: Path,
        manifest_path: Path,
        model_profile_path: Path | None = None,
        agent_session_id: str | None = None,
        edit_spec: dict[str, Any] | None = None,
        hotwords: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        source = video.expanduser().resolve()
        if not source.is_file() or source.suffix.lower() not in VIDEO_EXTENSIONS:
            raise ValueError(f"不是可用的视频文件：{source}")
        if platform_name not in {"windows", "macos"}:
            raise ValueError("平台必须是 windows 或 macos")
        if mode not in {"prepare", "production"}:
            raise ValueError("模式必须是 prepare 或 production")
        skill_path = self.current_skill_path(skill_path)
        style_path = self._resolve_config(style_path, "style_packs")
        manifest_path = self._resolve_config(manifest_path, "manifests")
        model_profile_path = self._resolve_config(
            model_profile_path or Path("qwen_default.json"), "model_profiles"
        )
        job_id = uuid.uuid4().hex
        skill = load_skill(skill_path)
        style_pack = load_style_pack(style_path)
        from live_clip_agent.editing_styles import compose_editing_style

        effective_skill = compose_editing_style(skill, style_pack)
        effective_skill, review_policy_snapshot = apply_review_policy(
            effective_skill,
            self.store.get_setting("review_policy", None),
            job_id,
        )
        # Make trusted cross-task subtitle corrections available to the real
        # ASR step.  The full bounded experience policy must be snapshotted as
        # well: legacy child processes (steps 3/6/7/8) read LIVE_CLIP_SKILL and
        # do not open knowledge.db themselves.  Without this call only Step 4,
        # which opens the database inside analyze_for_selection(), can learn
        # from paired original/finished references.
        feedback_store = FeedbackStore(self.tasks_dir / "knowledge.db")
        effective_skill = feedback_store.apply_feedback_calibration(
            effective_skill,
            effective_skill.get("skill_id") or effective_skill.get("id"),
            subject_id=job_id,
        )
        # Explicit corrections supplied for this task are retained and take
        # precedence over learned aliases.
        hotwords = feedback_store.feedback_hotwords(
            effective_skill.get("skill_id") or effective_skill.get("id"), base=hotwords
        ) or None
        profile = load_model_profile(model_profile_path)
        capability_errors = validate_profile_capabilities(profile)
        if capability_errors:
            raise ValueError("模型 Profile 能力不匹配：" + "；".join(capability_errors))
        log_path = self.logs_dir / f"{job_id}.log"
        snapshot_dir = self.tasks_dir / job_id / "config"
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        skill_snapshot = snapshot_dir / "skill.json"
        style_snapshot = snapshot_dir / "style_pack.json"
        manifest_snapshot = snapshot_dir / "manifest.json"
        model_snapshot = snapshot_dir / "model_profile.json"
        agent_context_snapshot = snapshot_dir / "agent_context.json"
        edit_spec_snapshot = snapshot_dir / "edit_spec.json"
        hotwords_snapshot = snapshot_dir / "hotwords.json"
        skill_snapshot.write_text(
            json.dumps(effective_skill, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        for source_path, target_path in (
            (style_path, style_snapshot),
            (manifest_path, manifest_snapshot),
            (model_profile_path, model_snapshot),
        ):
            shutil.copy2(source_path, target_path)
        context = self.store.agent_context(effective_skill["skill_id"], limit=20)
        context.update({
            "runtime": {
                "runtime_id": str(self.store.get_setting("global_agent_runtime", "model_api")),
                "intervention_mode": str(self.store.get_setting("global_agent_intervention", "full")),
            },
            "skill_id": effective_skill["skill_id"],
            "review_mode": review_policy_snapshot["mode"],
            "review_policy": review_policy_snapshot,
            "editing_style_id": style_pack.get("style_pack_id"),
            "model_profile_id": profile["profile_id"],
            "max_step_retries": int(self.store.get_setting("agent_max_step_retries", 2)),
        })
        if edit_spec is not None:
            context["edit_spec"] = edit_spec
        agent_context_snapshot.write_text(json.dumps(context, ensure_ascii=False, indent=2), encoding="utf-8")
        if edit_spec is not None:
            edit_spec_snapshot.write_text(json.dumps(edit_spec, ensure_ascii=False, indent=2), encoding="utf-8")
        if hotwords:
            hotwords_snapshot.write_text(json.dumps(hotwords, ensure_ascii=False, indent=2), encoding="utf-8")
        if getattr(sys, "frozen", False):
            command = [sys.executable, "--agent", str(source)]
        else:
            agent_entry = self.root / "Python脚本流程" / "run_live_clip_agent.py"
            command = [sys.executable, str(agent_entry), str(source)]
        command += [
            "--skill", str(skill_snapshot),
            "--style-pack", str(style_snapshot),
            "--manifest", str(manifest_snapshot),
            "--platform", platform_name,
            "--tasks-root", str(self.tasks_dir),
            "--task-id", job_id,
            "--official-dir", str(self.output_dir / "official"),
            "--failed-dir", str(self.output_dir / "failed"),
            "--model-profile", str(model_snapshot),
            "--agent-context", str(agent_context_snapshot),
        ]
        if edit_spec is not None:
            command += ["--edit-spec", str(edit_spec_snapshot)]
        if hotwords:
            command += ["--hotwords-json", str(hotwords_snapshot)]
        if mode == "prepare":
            command.append("--prepare-only")
        created = now_iso()
        job = {
            "id": job_id,
            "created_at": created,
            "updated_at": created,
            "status": "queued",
            "video_path": str(source),
            "platform": platform_name,
            "mode": mode,
            "skill_path": str(skill_snapshot),
            "style_path": str(style_snapshot),
            "manifest_path": str(manifest_snapshot),
            "model_profile_path": str(model_snapshot),
            "agent_session_id": agent_session_id,
            "skill_id": effective_skill["skill_id"],
            "skill_snapshot_path": str(skill_snapshot),
            "model_profile_id": profile["profile_id"],
            "model_snapshot_path": str(model_snapshot),
            "agent_context_path": str(agent_context_snapshot),
            "edit_spec_path": str(edit_spec_snapshot) if edit_spec is not None else None,
            "hotwords_path": str(hotwords_snapshot) if hotwords else None,
            "current_step": 0,
            "last_completed_step": 0,
            "next_action": "inspect_source",
            "media_export_status": "pending",
            "editor_cleanup_status": "pending",
            "command": command,
            "log_path": str(log_path),
        }
        if not agent_session_id and self.supervisor and bool(
            self.store.get_setting("global_agent_enabled", True)
        ):
            session_id = uuid.uuid4().hex
            created_session = now_iso()
            settings = {
                "enabled": True,
                "runtime_id": str(self.store.get_setting("global_agent_runtime", "model_api")),
                "intervention_mode": str(self.store.get_setting("global_agent_intervention", "supervise")),
                "reasoning_effort": str(self.store.get_setting("global_agent_reasoning_effort", "high")),
            }
            self.store.create_agent_session({
                "id": session_id, "created_at": created_session, "updated_at": created_session,
                "status": "executing", "title": source.name, "skill_path": str(skill_snapshot),
                "model_profile_path": str(model_snapshot), "video_path": str(source),
                "job_id": job_id, "runtime_id": settings["runtime_id"],
                "intervention_mode": settings["intervention_mode"],
                "reasoning_effort": settings["reasoning_effort"], "runtime_snapshot": settings,
            })
            self.store.add_agent_message(
                session_id, "assistant",
                "全局 Agent 已自动接管此导入任务。将持续读取检查点、日志和历史经验，"
                "任务失败时判断是否安全恢复或暂停。",
                {"automatic_supervision": True, "source": "queue_or_watch"},
            )
            self.store.add_agent_decision(
                session_id, "inspect_source", "新导入素材已进入全局监督范围。",
                {"job_id": job_id, "safe_actions": sorted({
                    "inspect_source", "classify_failure", "retry_step", "restore_checkpoint",
                    "recover_editor", "pause_task", "complete_task",
                })},
            )
            job["agent_session_id"] = session_id
        self.store.add_job(job)
        self.store.add_task_artifact(job_id, "skill_snapshot", str(skill_snapshot), file_sha256(skill_snapshot))
        self.store.add_task_artifact(job_id, "model_profile_snapshot", str(model_snapshot), file_sha256(model_snapshot))
        self.store.add_task_event(
            job_id, "job_queued",
            {"skill_id": effective_skill["skill_id"], "model_profile_id": profile["profile_id"],
             "editing_style_id": style_pack.get("style_pack_id"),
             "review_policy": review_policy_snapshot},
        )
        self.pending.put(job_id)
        return self.store.get_job(job_id) or job

    def enqueue_folder(
        self,
        folder: Path,
        platform_name: str,
        mode: str,
        skill_path: Path,
        style_path: Path,
        manifest_path: Path,
        model_profile_path: Path | None = None,
        agent_session_id: str | None = None,
    ) -> list[dict[str, Any]]:
        source = folder.expanduser().resolve()
        if not source.is_dir():
            raise ValueError(f"不是可用的文件夹：{source}")
        videos = sorted(
            path for path in source.iterdir()
            if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
        )
        if not videos:
            raise ValueError(f"文件夹中没有支持的视频：{source}")
        return [
            self.enqueue(
                video, platform_name, mode, skill_path, style_path, manifest_path,
                model_profile_path, agent_session_id,
            )
            for video in videos
        ]

    def sync_model_profile(self, profile_path: Path, profile: dict[str, Any]) -> dict[str, Any]:
        """Refresh model snapshots for jobs that have not started a process.

        A task keeps its own snapshot, but editing a Profile must not leave
        queued or paused work calling an obsolete model. Completed tasks remain
        immutable for reproducibility. A running child keeps its current model
        and picks up the refreshed snapshot on its next step.
        """
        profile_id = str(profile.get("profile_id", ""))
        if not profile_id:
            return {"updated": 0, "skipped": 0}
        syncable = {"queued", "paused", "interrupted", "recovery_pending", "failed"}
        updated = 0
        skipped = 0
        for job in self.store.list_jobs(limit=1000):
            if job.get("model_profile_id") != profile_id:
                continue
            if job.get("status") not in syncable:
                skipped += 1
                continue
            snapshot_value = job.get("model_snapshot_path") or job.get("model_profile_path")
            if not snapshot_value:
                skipped += 1
                continue
            snapshot = Path(str(snapshot_value)).resolve()
            if not snapshot.parent.is_dir():
                skipped += 1
                continue
            pending = snapshot.with_name(snapshot.name + ".sync.tmp")
            pending.write_text(
                json.dumps(profile, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            pending.replace(snapshot)
            digest = file_sha256(snapshot)
            self.store.update_job(
                job["id"],
                model_snapshot_path=str(snapshot),
            )
            self.store.add_task_artifact(
                job["id"], "model_profile_snapshot_updated", str(snapshot), digest
            )
            self.store.add_task_event(
                job["id"], "model_profile_snapshot_updated", {
                    "profile_id": profile_id,
                    "model_versions": resolved_model_versions(profile),
                    "source_profile": str(Path(profile_path).resolve()),
                },
            )
            updated += 1
        return {"updated": updated, "skipped": skipped}

    @staticmethod
    def expand_video_sources(sources: list[str | Path]) -> list[Path]:
        """Expand files and folders into a stable, de-duplicated video list."""
        videos: list[Path] = []
        seen: set[str] = set()
        for raw_source in sources:
            source = Path(raw_source).expanduser().resolve()
            if source.is_dir():
                candidates = sorted(
                    path.resolve() for path in source.iterdir()
                    if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
                )
            elif source.is_file() and source.suffix.lower() in VIDEO_EXTENSIONS:
                candidates = [source]
            else:
                raise ValueError(f"不是可用的视频或文件夹：{source}")
            for candidate in candidates:
                key = os.path.normcase(str(candidate))
                if key not in seen:
                    seen.add(key)
                    videos.append(candidate)
        if not videos:
            raise ValueError("所选来源中没有支持的视频")
        return videos

    def clear_recent_jobs(self) -> dict[str, Any]:
        """Clear terminal history while keeping actionable queue entries intact."""
        # Serialize with the queue's queued->running transition. Without this,
        # an API request can mark a queued test/user row terminal immediately
        # before the worker overwrites it as running, so the clear operation
        # nondeterministically reports zero deleted rows.
        with self._queue_gate_lock:
            with self._job_lifecycle_lock:
                terminal_ids = {
                    job["id"] for job in self.store.list_jobs(limit=10000)
                    if job["status"] in {"completed", "failed", "cancelled"}
                }
                self._pending_cancelled.update(terminal_ids)
                cleared = self.store.clear_recent_jobs()
        for job in cleared["jobs"]:
            task_path = Path(str(job.get("task_path") or ""))
            log_path = Path(str(job.get("log_path") or ""))
            try:
                if task_path.is_dir() and self.tasks_dir in task_path.resolve().parents:
                    shutil.rmtree(task_path)
            except OSError:
                pass
            try:
                if log_path.is_file() and log_path.parent.resolve() == self.logs_dir.resolve():
                    log_path.unlink()
            except OSError:
                pass
        return {
            "cleared_count": len(cleared["jobs"]),
            "jobs": self.store.list_jobs(),
            "queue": self.queue_status(),
        }

    def _resolve_config(self, path: Path, folder: str) -> Path:
        candidate = path.expanduser().resolve()
        bundled = (self.root / "config" / folder / path.name).resolve()
        if folder == "model_profiles":
            # A saved profile may intentionally override a bundled profile with
            # the same id.  Old browser controls can still submit the bundled
            # path after the override is saved, so resolve the id to the current
            # user copy before taking a task snapshot.
            source = candidate if candidate.is_file() else bundled
            if source.is_file():
                try:
                    profile_id = str(load_model_profile(source).get("profile_id") or "")
                except Exception:
                    profile_id = ""
                user_override = (self.data_dir / "model_profiles" / f"{profile_id}.json").resolve()
                if profile_id and user_override.is_file():
                    return user_override
        # Explicit existing paths are authoritative, including in a frozen
        # client.  Bundled files are only a relocation fallback.
        if candidate.is_file():
            return candidate
        if bundled.is_file():
            return bundled
        raise ValueError(f"配置文件不存在：{path}")

    def current_skill_path(self, path: Path) -> Path:
        """Resolve stale task/browser Skill paths to this client's package.

        A retry must keep the same Skill identity, but it must not keep running
        an older bundled implementation after the client was upgraded. User
        installed Skills remain authoritative because they live outside the
        bundled roots and are already discovered before built-ins.
        """
        candidate = self._resolve_config(path, "skills")
        data = load_skill(candidate)
        skill_id = str(data.get("skill_id") or "")
        current_candidates = []
        package_root = self.root / "skills"
        if package_root.is_dir():
            current_candidates.extend(sorted(package_root.glob("*/skill.json")))
        legacy_root = self.root / "config/skills"
        if legacy_root.is_dir():
            current_candidates.extend(sorted(legacy_root.glob("*.json")))
        for current in current_candidates:
            try:
                if str(load_skill(current).get("skill_id") or "") == skill_id:
                    return current.resolve()
            except (ContractError, OSError, json.JSONDecodeError):
                continue
        return candidate

    def current_style_path(self, path: Path) -> Path:
        """Resolve a task style snapshot to the current bundled style by id."""
        candidate = self._resolve_config(path, "style_packs")
        style_id = str(load_style_pack(candidate).get("style_pack_id") or "")
        root = self.root / "config/style_packs"
        if root.is_dir():
            for current in sorted(root.glob("*.json")):
                try:
                    if str(load_style_pack(current).get("style_pack_id") or "") == style_id:
                        return current.resolve()
                except Exception:
                    continue
        return self._resolve_config(candidate, "style_packs")

    @staticmethod
    def _load_optional_json(path: str | None) -> dict[str, Any] | None:
        if not path:
            return None
        source = Path(path).expanduser().resolve()
        if not source.is_file():
            return None
        try:
            payload = json.loads(source.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            return None
        return payload if isinstance(payload, dict) else None

    def cancel(self, job_id: str) -> bool:
        job = self.store.get_job(job_id)
        if not job or job["status"] in {"completed", "failed", "cancelled"}:
            return False
        with self._processes_lock:
            process = self.processes.get(job_id)
        self.store.update_job(job_id, status="cancelling")
        if process and process.poll() is None:
            self._terminate_process_tree(process)
        else:
            self.store.update_job(job_id, status="cancelled", exit_code=-1)
        return True

    def retry(self, job_id: str) -> dict[str, Any]:
        job = self.store.get_job(job_id)
        if not job:
            raise ValueError("任务不存在")
        retry_skill_path = Path(job["skill_path"])
        try:
            load_skill(retry_skill_path)
        except ContractError:
            # Migrate only a copied retry input from a pre-range snapshot. The
            # original task remains immutable and V1 keeps its strict range.
            raw_skill = self._load_optional_json(str(retry_skill_path))
            duration = (raw_skill or {}).get("duration")
            target_range = (
                duration.get("target_range_seconds")
                if isinstance(duration, dict)
                else None
            )
            if (
                not isinstance(raw_skill, dict)
                or not isinstance(target_range, dict)
                or (
                    raw_skill.get("skill_id") == "fashion_live_v1"
                    and not isinstance(raw_skill.get("editing_style"), dict)
                )
            ):
                raise
            minimum = float(duration.get("min_seconds", 0))
            target = float(duration.get("target_seconds", 0))
            maximum = float(duration.get("max_seconds", 0))
            target_min = float(target_range.get("min", target))
            target_max = float(target_range.get("max", target))
            if not minimum <= target_min <= target <= target_max <= maximum:
                duration.pop("target_range_seconds", None)
                if raw_skill.get("skill_id") == "fashion_live_v1":
                    raw_skill["skill_id"] = "fashion_live_legacy_review_retry"
                raw_skill["contract_profile"] = "legacy_review_retry"
                retry_skill_path = retry_skill_path.with_name(
                    "skill.retry-compatible.json"
                )
                retry_skill_path.write_text(
                    json.dumps(raw_skill, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            load_skill(retry_skill_path)
        return self.enqueue(
            Path(job["video_path"]), job["platform"], job["mode"], retry_skill_path,
            self.current_style_path(Path(job["style_path"])), Path(job["manifest_path"]),
            Path(job["model_profile_path"]) if job.get("model_profile_path") else None,
            job.get("agent_session_id"),
            edit_spec=self._load_optional_json(job.get("edit_spec_path")),
            hotwords=self._load_optional_json(job.get("hotwords_path")),
        )

    def resume(self, job_id: str) -> dict[str, Any]:
        job = self.store.get_job(job_id)
        if not job:
            raise ValueError("任务不存在")
        if job["status"] not in {"paused", "interrupted"}:
            raise ValueError("只有已暂停或异常中断的任务可以继续")
        self.store.update_job(job_id, status="queued", pid=None, error=None)
        self.store.add_task_event(job_id, "job_resumed_by_user", {"previous_status": job["status"]})
        self.pending.put(job_id)
        return self.store.get_job(job_id) or job

    def _refresh_frozen_job_command(self, job_id: str, job: dict[str, Any], event: str) -> list[str]:
        command = list(job.get("command") or [])
        if getattr(sys, "frozen", False) and command and command[0] != sys.executable:
            command[0] = sys.executable
            self.store.update_job_command(job_id, command)
            self.store.add_task_event(
                job_id,
                event,
                {"command": command, "runtime": sys.executable},
            )
        return command

    def review_plan(self, job_id: str) -> dict[str, Any]:
        job = self.store.get_job(job_id)
        if not job:
            raise ValueError("Job does not exist")
        if job["status"] != "awaiting_review":
            raise ValueError("The job is not waiting for whole-plan review")
        task_root = Path(job.get("task_path") or self.tasks_dir / job_id)
        path = task_root / "work" / "review_plan.json"
        if not path.is_file():
            raise ValueError("Whole-plan review data is missing")
        plan = json.loads(path.read_text(encoding="utf-8"))
        return {"job": job, "plan": plan}

    def approve_review_plan(self, job_id: str, changes: dict[str, Any]) -> dict[str, Any]:
        job = self.store.get_job(job_id)
        if not job:
            raise ValueError("Job does not exist")
        if job["status"] != "awaiting_review":
            raise ValueError("Only jobs awaiting review can be approved")

        task_root = Path(job.get("task_path") or self.tasks_dir / job_id)
        work_dir = task_root / "work"
        plan_path = work_dir / "review_plan.json"
        snapshot_path = work_dir / "approved_plan.snapshot.json"
        if snapshot_path.exists():
            raise ValueError("This review plan has already been approved")
        if not plan_path.is_file():
            raise ValueError("Whole-plan review data is missing")

        state_path = task_root / "task.json"
        if not state_path.is_file():
            raise ValueError("Task state is missing")
        state = json.loads(state_path.read_text(encoding="utf-8"))
        draft_value = state.get("draft") or (state.get("checkpoint") or {}).get("draft_path")
        draft = Path(str(draft_value or ""))
        if not draft.is_dir():
            raise ValueError("Jianying draft for the reviewed plan is missing")

        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        snapshot = create_approved_review_snapshot(plan, changes, snapshot_path)
        verify_approved_snapshot(snapshot_path)
        plan_feedback = build_plan_feedback(plan, snapshot, outcome="approved")
        feedback_store = FeedbackStore(self.tasks_dir / "knowledge.db")
        feedback_id = feedback_store.record_plan_feedback(
            task_id=job_id,
            source_plan_sha256=plan_feedback["source_plan_sha256"],
            final_plan_sha256=plan_feedback["final_plan_sha256"],
            operations=plan_feedback["operations"],
            skill_id=job.get("skill_id"),
            review_mode=str(job.get("review_mode") or "calibration"),
            outcome="approved",
            metadata=plan_feedback["metadata"],
        )
        materialize_approved_segments(snapshot, draft)

        task = TaskWorkspace(self.tasks_dir, task_id=job_id)
        graph = validate_execution_graph(
            state.get("execution_graph")
            or (state.get("checkpoint") or {}).get("execution_graph")
        )
        for node in graph["nodes"]:
            if int(node["step"]) < 4:
                node["status"] = "completed"
            else:
                node["status"] = "pending" if node["enabled"] else "skipped"
                node["attempts"] = 0
        graph["revision"] = int(graph.get("revision", 1)) + 1
        graph = task.update_execution_graph(graph, reason="whole_plan_review_approved")
        task.update(
            "review_approved",
            draft=str(draft),
            approved_snapshot=str(snapshot_path),
            approved_snapshot_sha256=snapshot["snapshot_sha256"],
            plan_feedback_id=feedback_id,
        )
        task.checkpoint(
            current_step=4,
            last_completed_step=3,
            next_action="rerun_approved_plan",
            draft_path=str(draft),
            approved_snapshot=str(snapshot_path),
            execution_graph=graph,
        )
        self.store.update_job(
            job_id,
            status="queued",
            pid=None,
            exit_code=None,
            error=None,
            current_step=4,
            last_completed_step=3,
            next_action="rerun_approved_plan",
        )
        self.store.add_task_artifact(
            job_id, "approved_plan_snapshot", str(snapshot_path), snapshot["snapshot_sha256"]
        )
        self.store.add_task_event(
            job_id,
            "whole_plan_feedback_recorded",
            {"plan_feedback_id": feedback_id, "operation_count": len(plan_feedback["operations"])},
        )
        self.store.add_task_event(
            job_id,
            "whole_plan_review_approved",
            {
                "snapshot_sha256": snapshot["snapshot_sha256"],
                "total_duration_ms": snapshot["total_duration_ms"],
                "item_count": len(snapshot["items"]),
            },
        )
        self._refresh_frozen_job_command(job_id, job, "whole_plan_approval_command_refreshed")
        self.pending.put(job_id)
        return {"job": self.store.get_job(job_id) or job, "snapshot": snapshot}

    def reject_review_plan(self, job_id: str, changes: dict[str, Any] | None = None) -> dict[str, Any]:
        """Return a reviewed plan to Step 4/6 for a fresh selection.

        This is intentionally different from cancel: the source task and its
        completed analysis checkpoints remain traceable, while the derived
        review plan is archived and the selection/matching steps are rerun.
        """
        job = self.store.get_job(job_id)
        if not job:
            raise ValueError("任务不存在")
        if job["status"] != "awaiting_review":
            raise ValueError("只有待审核任务可以退回重选")
        task_root = Path(job.get("task_path") or self.tasks_dir / job_id)
        work_dir = task_root / "work"
        plan_path = work_dir / "review_plan.json"
        if not plan_path.is_file():
            raise ValueError("整条方案审核数据不存在")
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        changes = changes or {}
        reselection_mode = str(changes.get("mode") or "reselect_all")
        preserved_items = changes.get("preserved_items") if isinstance(changes.get("preserved_items"), list) else []
        all_useful_audio = reselection_mode == "preserve_and_concat_useful"
        if reselection_mode in {"preserve_and_supplement", "preserve_and_concat_useful"}:
            preserved_items = [item for item in preserved_items if isinstance(item, dict) and item.get("src_start_ms") is not None and item.get("src_end_ms") is not None]
            if not preserved_items:
                raise ValueError("保留并补选至少需要保留一个语音片段")
            context = {
                "schema_version": 1,
                "mode": reselection_mode,
                "include_all_useful_audio": all_useful_audio,
                "source_plan_sha256": str(plan.get("plan_sha256") or ""),
                "preserved_items": preserved_items,
                "excluded_audio_ranges_ms": [
                    [int(item["src_start_ms"]), int(item["src_end_ms"])]
                    for item in preserved_items
                ],
            }
            (work_dir / "reselection_context.json").write_text(
                json.dumps(context, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        else:
            context_path = work_dir / "reselection_context.json"
            if context_path.exists():
                context_path.unlink()
        reason = str((changes or {}).get("reason") or "人工审核认为画面或音频方案需要重新选择")[:500]
        plan_feedback = build_plan_feedback(plan, outcome="rejected", reason=reason)
        if reselection_mode in {"preserve_and_supplement", "preserve_and_concat_useful"}:
            plan_feedback["operations"].append({
                "edit_type": "preserve_and_supplement",
                "preserved_item_ids": [str(item.get("item_id") or "") for item in preserved_items],
                "preserved_audio_ranges_ms": [
                    [int(item["src_start_ms"]), int(item["src_end_ms"])] for item in preserved_items
                ],
            })
            plan_feedback["metadata"].update({
                "reselection_mode": reselection_mode,
                "include_all_useful_audio": all_useful_audio,
                "preserved_items": [
                    {
                        "item_id": str(item.get("item_id") or ""),
                        "category": str(item.get("category") or (item.get("segment") or {}).get("category") or ""),
                        "structure": list((item.get("segment") or {}).get("structure") or []),
                        "audio_content_kind": str((item.get("segment") or {}).get("audio_content_kind") or ""),
                        "visual_sequence": item.get("visual_sequence") or [],
                    }
                    for item in preserved_items
                ],
            })
        feedback_store = FeedbackStore(self.tasks_dir / "knowledge.db")
        feedback_id = feedback_store.record_plan_feedback(
            task_id=job_id,
            source_plan_sha256=plan_feedback["source_plan_sha256"],
            final_plan_sha256=plan_feedback["final_plan_sha256"],
            operations=plan_feedback["operations"],
            skill_id=job.get("skill_id"),
            review_mode=str(job.get("review_mode") or "calibration"),
            outcome="rejected",
            metadata=plan_feedback["metadata"],
        )
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        archived_plan = work_dir / f"review_plan.rejected.{stamp}.json"
        plan_path.replace(archived_plan)
        override_path = work_dir / "step6_human_visual_overrides.json"
        if override_path.is_file():
            override_path.unlink()

        state_path = task_root / "task.json"
        if not state_path.is_file():
            raise ValueError("任务状态不存在")
        state = json.loads(state_path.read_text(encoding="utf-8"))
        graph = validate_execution_graph(
            state.get("execution_graph")
            or (state.get("checkpoint") or {}).get("execution_graph")
        )
        for node in graph["nodes"]:
            if int(node["step"]) < 4:
                node["status"] = "completed"
            else:
                node["status"] = "pending" if node["enabled"] else "skipped"
                node["attempts"] = 0
        graph["revision"] = int(graph.get("revision", 1)) + 1
        task = TaskWorkspace(self.tasks_dir, task_id=job_id)
        graph = task.update_execution_graph(graph, reason="whole_plan_review_rejected")
        task.update("review_rejected", review_rejection_reason=reason, archived_review_plan=str(archived_plan))
        task.checkpoint(
            current_step=4,
            last_completed_step=3,
            next_action="rerun_after_review_rejection",
            draft_path=str(state.get("draft") or (state.get("checkpoint") or {}).get("draft_path") or ""),
            execution_graph=graph,
        )
        self.store.update_job(
            job_id,
            status="queued",
            pid=None,
            exit_code=None,
            error=None,
            current_step=4,
            last_completed_step=3,
            next_action="rerun_after_review_rejection",
        )
        self.store.add_task_artifact(job_id, "rejected_review_plan", str(archived_plan), file_sha256(archived_plan))
        context_path = work_dir / "reselection_context.json"
        if context_path.is_file():
            self.store.add_task_artifact(job_id, "reselection_context", str(context_path), file_sha256(context_path))
        self.store.add_task_event(job_id, "whole_plan_review_rejected", {"reason": reason, "archived_plan": str(archived_plan), "plan_feedback_id": feedback_id, "mode": reselection_mode, "preserved_item_count": len(preserved_items) if reselection_mode == "preserve_and_supplement" else 0})
        self._refresh_frozen_job_command(job_id, job, "whole_plan_reselection_command_refreshed")
        self.pending.put(job_id)
        return {"job": self.store.get_job(job_id) or job, "archived_review_plan": str(archived_plan)}

    def recover(self, job_id: str) -> dict[str, Any]:
        job = self.store.get_job(job_id)
        if not job:
            raise ValueError("任务不存在")
        # ``recovery_pending`` is the legacy editor-cleanup path.  A failed
        # export-open attempt now enters the same recovery state directly so
        # the supervisor can reset/reopen Jianying without sending the task to
        # a manual-only dead end.
        failed_export_open = (
            job.get("status") in {"failed", "interrupted"}
            and (
                "export_open_timeout" in str(job.get("error") or "")
                or job.get("next_action") in {"open_export_dialog", "export_video"}
            )
            and int(job.get("current_step") or 0) >= 12
        )
        if not (
            (job["status"] == "recovery_pending" and job.get("next_action") == "recover_editor")
            or failed_export_open
        ):
            raise ValueError("该任务当前不需要恢复剪映编辑器")
        self.store.update_job(
            job_id,
            status="queued",
            pid=None,
            error=None,
            next_action="recover_editor",
        )
        self.store.add_task_event(
            job_id,
            "editor_recovery_queued",
            {"output_path": job.get("output_path"), "failed_export_open": failed_export_open},
        )
        self.pending.put(job_id)
        return self.store.get_job(job_id) or job

    def retry_from_checkpoint(self, job_id: str) -> dict[str, Any]:
        job = self.store.get_job(job_id)
        if not job:
            raise ValueError("任务不存在")
        if job["status"] not in {"failed", "interrupted"}:
            raise ValueError("只有失败或中断的任务可以从检查点重试")
        if int(job.get("current_step") or 0) <= 0:
            raise ValueError("任务尚未进入剪辑步骤，没有可恢复的检查点")
        command = list(job.get("command") or [])
        if getattr(sys, "frozen", False) and command and command[0] != sys.executable:
            # A checkpoint can outlive the executable that created it.  When
            # the user launches a repaired client from a new release folder,
            # retry the persisted task with this client's embedded Python
            # instead of the stale, possibly removed/locked executable.
            command[0] = sys.executable
            self.store.update_job_command(job_id, command)
            self.store.add_task_event(
                job_id,
                "agent_checkpoint_command_refreshed",
                {"command": command, "runtime": sys.executable},
            )
        self.store.update_job(job_id, status="queued", pid=None, exit_code=None, error=None)
        self.store.add_task_event(
            job_id, "agent_checkpoint_retry_queued",
            {"current_step": job.get("current_step"), "next_action": job.get("next_action")},
        )
        self.pending.put(job_id)
        return self.store.get_job(job_id) or job

    def _worker(self) -> None:
        while not self._stop.is_set():
            if not self._queue_enabled.wait(timeout=0.5):
                continue
            try:
                job_id = self.pending.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                with self._queue_gate_lock:
                    if not self._queue_enabled.is_set():
                        self.pending.put(job_id)
                        continue
                    if job_id in self._pending_cancelled:
                        self._pending_cancelled.discard(job_id)
                        continue
                    job = self.store.get_job(job_id)
                    if not job or job["status"] != "queued":
                        continue
                    log_path = Path(job["log_path"])
                    log_path.parent.mkdir(parents=True, exist_ok=True)
                    log = log_path.open("a", encoding="utf-8", errors="replace")
                    log.write(f"[{now_iso()}] start {' '.join(job['command'])}\n")
                    log.flush()
                    try:
                        process = self._start_process(job, log)
                    except OSError as error:
                        if (
                            os.name == "nt"
                            and self._is_winerror_8(error)
                            and self._allow_in_process_fallback(job)
                        ):
                            try:
                                process = self._start_in_process_agent(job, log)
                                self.store.add_task_event(
                                    job_id, "job_process_start_fallback",
                                    {"reason": str(error), "mode": "in_process"},
                                )
                            except Exception as fallback_error:
                                message = f"启动 Agent 子进程失败：{error}；进程内回退也失败：{fallback_error}"
                                log.write(f"[{now_iso()}] {message}\n")
                                log.flush()
                                log.close()
                                self.store.update_job(
                                    job_id, status="interrupted", pid=None, exit_code=-1, error=message,
                                )
                                self.store.add_task_event(
                                    job_id, "job_process_start_failed",
                                    {"error": message, "attempts": self.PROCESS_START_ATTEMPTS},
                                )
                                self._record_start_failure_experience(job_id, fallback_error)
                                continue
                        else:
                            message = f"启动 Agent 子进程失败：{error}"
                            log.write(f"[{now_iso()}] {message}\n")
                            log.flush()
                            log.close()
                            self.store.update_job(
                                job_id, status="interrupted", pid=None, exit_code=-1, error=message,
                            )
                            self.store.add_task_event(
                                job_id, "job_process_start_failed",
                                {"error": str(error), "attempts": self.PROCESS_START_ATTEMPTS},
                            )
                            self._record_start_failure_experience(job_id, error)
                            continue
                    with self._processes_lock:
                        self.processes[job_id] = process
                    if not self.store.transition_job_status(
                        job_id, "queued", "running", pid=process.pid, error=None
                    ):
                        with self._processes_lock:
                            self.processes.pop(job_id, None)
                        if process.poll() is None:
                            process.terminate()
                            try:
                                process.wait(timeout=3)
                            except subprocess.TimeoutExpired:
                                pass
                        log.close()
                        continue
                try:
                    exit_code = self._wait_for_process(process, job, log)
                finally:
                    log.close()
                if self._stop.is_set():
                    with self._job_lifecycle_lock:
                        with self._processes_lock:
                            self.processes.pop(job_id, None)
                        current = self.store.get_job(job_id)
                        if current and current["status"] in {"queued", "running", "cancelling"}:
                            self.store.update_job(
                                job_id,
                                status="interrupted",
                                pid=None,
                                exit_code=exit_code,
                                error="客户端关闭，任务已安全中断；重新打开后可手动继续。",
                            )
                            self.store.add_task_event(
                                job_id,
                                "job_interrupted_by_client_shutdown",
                                {"exit_code": exit_code},
                            )
                    continue
                with self._job_lifecycle_lock:
                    with self._processes_lock:
                        self.processes.pop(job_id, None)
                    self._finish_job(job, exit_code)
            except Exception as error:
                # A malformed job or an unexpected persistence error must not kill the
                # single queue worker and strand every later task indefinitely.
                if self._stop.is_set():
                    break
                with self._processes_lock:
                    self.processes.pop(job_id, None)
                current = self.store.get_job(job_id)
                if current and current["status"] in {"queued", "running"}:
                    message = f"队列 Worker 异常：{type(error).__name__}: {error}"
                    self.store.update_job(
                        job_id, status="interrupted", pid=None, exit_code=-1, error=message,
                    )
                    self.store.add_task_event(
                        job_id, "job_worker_error", {"error": message},
                    )
            finally:
                self.pending.task_done()

    @staticmethod
    def _is_winerror_8(error: OSError) -> bool:
        # Only trust the Windows-native field.  errno=8 is also used by
        # cross-platform tests and by unrelated POSIX-style OSError wrappers.
        return getattr(error, "winerror", None) == 8

    @classmethod
    def _job_timeout_seconds(cls, job: dict[str, Any]) -> float:
        raw = os.environ.get("LIVE_CLIP_JOB_TIMEOUT_SECONDS", "").strip()
        try:
            value = float(raw) if raw else float(cls.DEFAULT_JOB_TIMEOUT_SECONDS)
        except ValueError:
            value = float(cls.DEFAULT_JOB_TIMEOUT_SECONDS)
        return max(300.0, value)

    @staticmethod
    def _allow_in_process_fallback(job: dict[str, Any]) -> bool:
        # A Python thread cannot be force-killed. Keep this escape hatch only
        # for explicit diagnostics; production jobs must fail fast instead of
        # making the single-worker queue unkillable.
        configured = os.environ.get("LIVE_CLIP_ALLOW_IN_PROCESS_FALLBACK", "0")
        return configured.strip().lower() in {"1", "true", "yes", "on"}

    @classmethod
    def _terminate_process_tree(cls, process) -> None:
        if isinstance(process, _InProcessAgent):
            # There is no safe way to kill a Python thread. This mode is
            # disabled by default and remains an explicitly opt-in diagnostic
            # fallback; never interpret its parent PID as a child process.
            process.terminate()
            return
        try:
            pid = int(getattr(process, "pid", 0) or 0)
        except (TypeError, ValueError):
            pid = 0
        if pid <= 0:
            return
        if os.name == "nt":
            try:
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(pid)],
                    capture_output=True,
                    timeout=cls.PROCESS_TERMINATE_GRACE_SECONDS,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired):
                pass
            return
        try:
            os.killpg(pid, 15)
        except (AttributeError, OSError):
            try:
                process.terminate()
            except OSError:
                pass

    @classmethod
    def _wait_for_process(cls, process, job: dict[str, Any], log) -> int:
        timeout = cls._job_timeout_seconds(job)
        try:
            return int(process.wait(timeout=timeout))
        except subprocess.TimeoutExpired:
            message = f"任务超过硬超时 {timeout:.0f}s，正在终止 Agent 进程树"
            log.write(f"[{now_iso()}] {message}\n")
            log.flush()
            cls._terminate_process_tree(process)
            try:
                return int(process.wait(timeout=cls.PROCESS_TERMINATE_GRACE_SECONDS))
            except (subprocess.TimeoutExpired, OSError):
                try:
                    process.kill()
                except OSError:
                    pass
                return 124

    def _start_in_process_agent(self, job: dict[str, Any], log) -> _InProcessAgent:
        command = list(job["command"])
        if "--agent" in command:
            agent_args = command[command.index("--agent") + 1:]
        elif len(command) >= 2 and Path(command[1]).name.lower() == "run_live_clip_agent.py":
            agent_args = command[2:]
        else:
            raise RuntimeError("无法从任务命令解析 Agent 参数")

        def run_agent() -> int:
            import live_clip_agent.cli as agent_cli

            old_argv = sys.argv
            parent_environment = dict(os.environ)
            try:
                os.environ.update(self._provider_environment())
                sys.argv = ["run_live_clip_agent.py", *agent_args]
                log.write(f"[{now_iso()}] WinError 8：切换为进程内 Agent 执行\n")
                log.flush()
                return agent_cli.main()
            finally:
                sys.argv = old_argv
                # The legacy GPU preflight and individual steps may adjust PATH
                # or LIVE_CLIP_* variables.  An in-process fallback must not
                # leak those mutations into later desktop jobs.
                for name in set(os.environ) - set(parent_environment):
                    os.environ.pop(name, None)
                os.environ.update(parent_environment)

        return _InProcessAgent(run_agent, log)

    def _provider_environment(self) -> dict[str, str]:
        names = {
            "dashscope": "DASHSCOPE_BASE_URL",
            "deepseek": "DEEPSEEK_BASE_URL",
            "openai": "OPENAI_BASE_URL",
            "anthropic": "ANTHROPIC_BASE_URL",
            "openai_compatible": "OPENAI_COMPATIBLE_BASE_URL",
            "local": "LOCAL_BASE_URL",
        }
        result: dict[str, str] = {}
        for provider_id, config in self.store.provider_configs().items():
            base_url = str(config.get("base_url") or "").strip().rstrip("/")
            env_name = names.get(provider_id)
            if env_name and base_url:
                result[env_name] = base_url
        return result

    def _record_start_failure_experience(self, job_id: str, error: OSError) -> None:
        if not self.supervisor:
            return
        job = self.store.get_job(job_id)
        if not job or not job.get("agent_session_id"):
            return
        details = {
            "reason": f"启动 Agent 子进程失败：{error}",
            "log_tail": self._job_log_tail(job, 12000),
            "failure_phase": "process_start",
            "process_start_attempts": self.PROCESS_START_ATTEMPTS,
            "windows_error": getattr(error, "winerror", None) or getattr(error, "errno", None),
            "runtime_evidence": {
                "platform": job.get("platform"),
                "skill_id": job.get("skill_id"),
                "model_profile_id": job.get("model_profile_id"),
                "video_name": Path(str(job.get("video_path") or "")).name,
            },
        }
        try:
            self.supervisor.review_job_result(job, details, -1, "interrupted")
        except Exception as review_error:
            self.store.add_task_event(
                job_id, "agent_experience_record_failed", {"error": str(review_error)},
            )

    def _start_process(self, job: dict[str, Any], log) -> subprocess.Popen:
        creation_flags = 0
        if os.name == "nt":
            creation_flags = (
                getattr(subprocess, "CREATE_NO_WINDOW", 0)
                | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            )
        child_env = os.environ.copy()
        child_env["PYTHONUTF8"] = "1"
        child_env["PYTHONIOENCODING"] = "utf-8"
        child_env.update(self._provider_environment())
        # Keep native numeric/ML runtimes from creating a large thread pool in
        # every isolated Agent process. This also reduces Windows commit and
        # handle pressure during repeated jobs.
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            child_env.setdefault(name, "1")
        for attempt in range(1, self.PROCESS_START_ATTEMPTS + 1):
            try:
                # On Windows, close_fds=True uses an extended handle-list
                # CreateProcess path. Under transient desktop-heap/commit
                # pressure that path can fail with WinError 8 even though a
                # plain CreateProcess succeeds. Retry once with the simpler
                # inheritance path after cleaning dead runtime references.
                close_fds = not (os.name == "nt" and attempt > 1)
                return subprocess.Popen(
                    job["command"], cwd=self.root, stdout=log, stderr=subprocess.STDOUT,
                    text=True, creationflags=creation_flags, env=child_env,
                    close_fds=close_fds,
                    start_new_session=(os.name != "nt"),
                )
            except OSError as error:
                winerror = getattr(error, "winerror", None) or getattr(error, "errno", None)
                log.write(
                    f"[{now_iso()}] 子进程启动失败（{attempt}/{self.PROCESS_START_ATTEMPTS}，"
                    f"close_fds={close_fds}）：{error}\n"
                )
                log.flush()
                if attempt >= self.PROCESS_START_ATTEMPTS:
                    raise
                if winerror == 8:
                    self._cleanup_runtime_state()
                    gc.collect()
                time.sleep(self.PROCESS_START_RETRY_SECONDS[attempt - 1])
        raise RuntimeError("unreachable")

    def _finish_job(self, job: dict[str, Any], exit_code: int) -> None:
        job_id = job["id"]
        current = self.store.get_job(job_id)
        if current and current["status"] == "cancelling":
            self.store.update_job(job_id, status="cancelled", pid=None, exit_code=exit_code)
            return
        task_path = self.tasks_dir / job_id
        details = self._task_details(task_path)
        details["log_tail"] = self._job_log_tail(job, 12000)
        status = (
            "completed" if exit_code == 0 else
            "awaiting_review" if exit_code == 3 else
            "recovery_pending" if exit_code == 12 else
            "failed"
        )
        checkpoint = details.get("checkpoint", {}) if isinstance(details.get("checkpoint"), dict) else {}
        self.store.update_job(
            job_id,
            status=status,
            pid=None,
            exit_code=exit_code,
            task_path=str(task_path),
            output_path=details.get("output"),
            quality_report=details.get("quality_report"),
            current_step=checkpoint.get("current_step"),
            last_completed_step=checkpoint.get("last_completed_step"),
            next_action=checkpoint.get("next_action"),
            media_export_status=checkpoint.get("media_export_status"),
            editor_cleanup_status=checkpoint.get("editor_cleanup_status"),
            error=(
                None if exit_code in {0, 3} else
                "成片已完成，等待恢复剪映编辑器" if exit_code == 12 else
                details.get("reason", f"退出码 {exit_code}")
            ),
        )
        checkpoint_id = self.store.add_checkpoint(
            job_id,
            f"步骤 {checkpoint.get('current_step', 0)} · {checkpoint.get('next_action', 'unknown')}",
            checkpoint.get("current_step"),
            checkpoint,
        )
        self.store.update_job(job_id, checkpoint_id=checkpoint_id)
        self.store.add_task_event(
            job_id, "job_finished",
            {"status": status, "exit_code": exit_code, "checkpoint": checkpoint},
        )
        if details.get("output"):
            output_path = Path(str(details["output"]))
            self.store.add_task_artifact(
                job_id, "output", str(output_path),
                file_sha256(output_path) if output_path.is_file() else None,
            )
        delivery_evidence_path = task_path / "work" / "delivery_evidence.json"
        if delivery_evidence_path.is_file():
            self.store.add_task_artifact(
                job_id,
                "delivery_evidence",
                str(delivery_evidence_path),
                file_sha256(delivery_evidence_path),
            )
        strategy_comparison = self._record_strategy_comparison(job, task_path, details)
        if strategy_comparison:
            self.store.add_task_event(
                job_id,
                "strategy_evaluated",
                strategy_comparison,
            )
        session_id = current.get("agent_session_id") if current else None
        if session_id:
            if self.supervisor:
                self.supervisor.review_job_result(
                    self.store.get_job(job_id) or current, details, exit_code, status
                )
            else:
                self.store.update_agent_session(
                    session_id, status="completed" if status == "completed" else "failed"
                )

    def _record_strategy_comparison(
        self, job: dict[str, Any], task_path: Path, details: dict[str, Any]
    ) -> dict[str, Any] | None:
        """Persist gray-rollout scoring after a task produces a quality report."""
        report_path = Path(str(details.get("quality_report") or ""))
        timeline_path = task_path / "work" / "timeline.json"
        skill_path = task_path / "config" / "skill.json"
        if not report_path.is_file() or not timeline_path.is_file() or not skill_path.is_file():
            return None
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            timeline = json.loads(timeline_path.read_text(encoding="utf-8"))
            skill = json.loads(skill_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            return None
        strategy_info = skill.get("learning_strategy")
        if not isinstance(strategy_info, dict) or not strategy_info.get("selected"):
            return None
        feedback = FeedbackStore(self.tasks_dir / "knowledge.db")
        return feedback.record_timeline_strategy_comparison(
            task_id=str(job.get("id") or task_path.name),
            skill_id=str(job.get("skill_id") or skill.get("skill_id") or ""),
            strategy_info=strategy_info,
            timeline=timeline,
            quality_report=report,
        )

    def _task_details(self, task_path: Path | None) -> dict[str, Any]:
        if not task_path:
            return {}
        state = task_path / "task.json"
        if not state.is_file():
            return {}
        try:
            return json.loads(state.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}

    @staticmethod
    def _job_log_tail(job: dict[str, Any], limit: int) -> str:
        path = Path(str(job.get("log_path") or ""))
        if not path.is_file():
            return ""
        try:
            return path.read_text(encoding="utf-8", errors="replace")[-limit:]
        except OSError:
            return ""

    def _watcher(self) -> None:
        # Require several identical observations so a producer that pauses
        # while writing a video is not mistaken for a completed file.
        previous_sizes: dict[str, tuple[int, int, int]] = {}
        try:
            stable_scans_required = max(
                2, int(os.environ.get("LIVE_CLIP_WATCH_STABLE_SCANS", "3"))
            )
        except ValueError:
            stable_scans_required = 3
        temporary_suffixes = {".part", ".tmp", ".crdownload", ".download"}
        while not self._stop.wait(8):
            try:
                settings = self.store.all_settings()
            except Exception:
                # A transient SQLite/filesystem error must not permanently
                # kill the watch-folder thread.
                continue
            if not settings.get("watch_enabled"):
                continue
            watch_path = Path(settings.get("watch_path", ""))
            if not watch_path.is_dir():
                previous_sizes.clear()
                continue
            active_keys: set[str] = set()
            try:
                entries = sorted(watch_path.iterdir())
            except OSError:
                continue
            for path in entries:
                if (
                    not path.is_file()
                    or path.suffix.lower() not in VIDEO_EXTENSIONS
                    or path.suffix.lower() in temporary_suffixes
                ):
                    continue
                try:
                    stat = path.stat()
                    key = str(path.resolve())
                except OSError:
                    # The producer may have moved/deleted the file between
                    # iterdir() and stat(); retry on the next scan.
                    continue
                active_keys.add(key)
                old_size, old_mtime_ns, old_scans = previous_sizes.get(key, (-1, -1, 0))
                stable_scans = old_scans + 1 if (
                    old_size == stat.st_size and old_mtime_ns == stat.st_mtime_ns
                ) else 1
                previous_sizes[key] = (stat.st_size, stat.st_mtime_ns, stable_scans)
                if stable_scans < stable_scans_required:
                    continue
                if self.store.seen(path, stat.st_size, stat.st_mtime):
                    continue
                try:
                    self.enqueue(
                        path,
                        settings.get("default_platform", "windows"),
                        settings.get("watch_mode", "production"),
                        Path(settings["default_skill"]),
                        Path(settings["default_style"]),
                        Path(settings["default_manifest"]),
                        Path(settings.get("default_model_profile", "qwen_default.json")),
                    )
                    self.store.mark_seen(path, stat.st_size, stat.st_mtime)
                except Exception:
                    continue
            # Do not retain paths that have disappeared from a long-running
            # watch folder.
            previous_sizes = {
                key: value for key, value in previous_sizes.items() if key in active_keys
            }
