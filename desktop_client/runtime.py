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
from pathlib import Path
from typing import Any

from live_clip_agent.contracts import file_sha256, load_model_profile, load_skill
from live_clip_agent.model_runtime import validate_profile_capabilities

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
    MAINTENANCE_INTERVAL_SECONDS = 30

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
        """Reap process references and repair stale runtime state periodically."""
        while not self._stop.wait(self.MAINTENANCE_INTERVAL_SECONDS):
            self._cleanup_runtime_state()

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
    ) -> dict[str, Any]:
        source = video.expanduser().resolve()
        if not source.is_file() or source.suffix.lower() not in VIDEO_EXTENSIONS:
            raise ValueError(f"不是可用的视频文件：{source}")
        if platform_name not in {"windows", "macos"}:
            raise ValueError("平台必须是 windows 或 macos")
        if mode not in {"prepare", "production"}:
            raise ValueError("模式必须是 prepare 或 production")
        skill_path = self._resolve_config(skill_path, "skills")
        style_path = self._resolve_config(style_path, "style_packs")
        manifest_path = self._resolve_config(manifest_path, "manifests")
        model_profile_path = self._resolve_config(
            model_profile_path or Path("qwen_default.json"), "model_profiles"
        )
        skill = load_skill(skill_path)
        profile = load_model_profile(model_profile_path)
        capability_errors = validate_profile_capabilities(profile)
        if capability_errors:
            raise ValueError("模型 Profile 能力不匹配：" + "；".join(capability_errors))
        job_id = uuid.uuid4().hex
        log_path = self.logs_dir / f"{job_id}.log"
        snapshot_dir = self.tasks_dir / job_id / "config"
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        skill_snapshot = snapshot_dir / "skill.json"
        style_snapshot = snapshot_dir / "style_pack.json"
        manifest_snapshot = snapshot_dir / "manifest.json"
        model_snapshot = snapshot_dir / "model_profile.json"
        agent_context_snapshot = snapshot_dir / "agent_context.json"
        for source_path, target_path in (
            (skill_path, skill_snapshot),
            (style_path, style_snapshot),
            (manifest_path, manifest_snapshot),
            (model_profile_path, model_snapshot),
        ):
            shutil.copy2(source_path, target_path)
        context = self.store.agent_context(skill["skill_id"], limit=20)
        context.update({
            "runtime": {
                "runtime_id": str(self.store.get_setting("global_agent_runtime", "model_api")),
                "intervention_mode": str(self.store.get_setting("global_agent_intervention", "full")),
            },
            "skill_id": skill["skill_id"],
            "model_profile_id": profile["profile_id"],
            "max_step_retries": int(self.store.get_setting("agent_max_step_retries", 2)),
        })
        agent_context_snapshot.write_text(json.dumps(context, ensure_ascii=False, indent=2), encoding="utf-8")
        if getattr(sys, "frozen", False):
            command = [sys.executable, "--agent", str(source)]
        else:
            command = [sys.executable, str(self.root / "run_live_clip_agent.py"), str(source)]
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
            "skill_id": skill["skill_id"],
            "skill_snapshot_path": str(skill_snapshot),
            "model_profile_id": profile["profile_id"],
            "model_snapshot_path": str(model_snapshot),
            "agent_context_path": str(agent_context_snapshot),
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
            {"skill_id": skill["skill_id"], "model_profile_id": profile["profile_id"]},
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
        if getattr(sys, "frozen", False) and bundled.is_file():
            return bundled
        if candidate.is_file():
            return candidate
        if bundled.is_file():
            return bundled
        raise ValueError(f"配置文件不存在：{path}")

    def cancel(self, job_id: str) -> bool:
        job = self.store.get_job(job_id)
        if not job or job["status"] in {"completed", "failed", "cancelled"}:
            return False
        with self._processes_lock:
            process = self.processes.get(job_id)
        self.store.update_job(job_id, status="cancelling")
        if process and process.poll() is None:
            process.terminate()
        else:
            self.store.update_job(job_id, status="cancelled", exit_code=-1)
        return True

    def retry(self, job_id: str) -> dict[str, Any]:
        job = self.store.get_job(job_id)
        if not job:
            raise ValueError("任务不存在")
        return self.enqueue(
            Path(job["video_path"]), job["platform"], job["mode"], Path(job["skill_path"]),
            Path(job["style_path"]), Path(job["manifest_path"]),
            Path(job["model_profile_path"]) if job.get("model_profile_path") else None,
            job.get("agent_session_id"),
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

    def recover(self, job_id: str) -> dict[str, Any]:
        job = self.store.get_job(job_id)
        if not job:
            raise ValueError("任务不存在")
        if job["status"] != "recovery_pending" or job.get("next_action") != "recover_editor":
            raise ValueError("该任务当前不需要恢复剪映编辑器")
        self.store.update_job(job_id, status="queued", pid=None, error=None)
        self.store.add_task_event(job_id, "editor_recovery_queued", {"output_path": job.get("output_path")})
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
                        if os.name == "nt" and self._is_winerror_8(error):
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
                    exit_code = process.wait()
                finally:
                    log.close()
                with self._job_lifecycle_lock:
                    with self._processes_lock:
                        self.processes.pop(job_id, None)
                    self._finish_job(job, exit_code)
            except Exception as error:
                # A malformed job or an unexpected persistence error must not kill the
                # single queue worker and strand every later task indefinitely.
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
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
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
        status = "completed" if exit_code == 0 else ("recovery_pending" if exit_code == 12 else "failed")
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
                None if exit_code == 0 else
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
        previous_sizes: dict[str, int] = {}
        while not self._stop.wait(8):
            settings = self.store.all_settings()
            if not settings.get("watch_enabled"):
                continue
            watch_path = Path(settings.get("watch_path", ""))
            if not watch_path.is_dir():
                continue
            for path in sorted(watch_path.iterdir()):
                if not path.is_file() or path.suffix.lower() not in VIDEO_EXTENSIONS:
                    continue
                stat = path.stat()
                key = str(path.resolve())
                stable = previous_sizes.get(key) == stat.st_size
                previous_sizes[key] = stat.st_size
                if not stable or self.store.seen(path, stat.st_size, stat.st_mtime):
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
