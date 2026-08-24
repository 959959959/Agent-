"""任务状态、版本锁和审计记录。"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .contracts import file_sha256, lock_versions
from .execution_graph import default_execution_graph, validate_execution_graph


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class TaskWorkspace:
    MAX_EVENTS = 500
    MAX_AGENT_DECISIONS = 200
    _WRITE_LOCK = threading.RLock()
    _WRITE_RETRIES = 8
    _WRITE_RETRY_DELAY_SECONDS = 0.15

    def __init__(self, root: Path, task_id: str | None = None):
        self.task_id = task_id or uuid.uuid4().hex
        self.root = root.resolve() / self.task_id
        self.input_dir = self.root / "input"
        self.work_dir = self.root / "work"
        self.reports_dir = self.root / "reports"
        self.config_dir = self.root / "config"
        for directory in (self.input_dir, self.work_dir, self.reports_dir, self.config_dir):
            directory.mkdir(parents=True, exist_ok=True)
        self.state_path = self.root / "task.json"

    def load_state(self) -> dict[str, Any] | None:
        if not self.state_path.is_file():
            return None
        data = json.loads(self.state_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None

    def create(
        self,
        video: Path,
        skill_path: Path,
        style_pack_path: Path,
        manifest_path: Path,
        adapter_version: str,
        model_versions: dict[str, str],
        model_profile_path: Path | None = None,
        edit_spec_path: Path | None = None,
    ) -> dict[str, Any]:
        source = video.resolve()
        staged_video = self.input_dir / source.name
        if not staged_video.exists():
            shutil.copy2(source, staged_video)
        snapshots = {}
        for label, source_path in (
            ("skill", skill_path),
            ("style_pack", style_pack_path),
            ("manifest", manifest_path),
        ):
            source_config = Path(source_path).resolve()
            destination = self.config_dir / f"{label}.json"
            if source_config != destination.resolve():
                shutil.copy2(source_config, destination)
            snapshots[label] = str(destination)
        if model_profile_path:
            source_profile = Path(model_profile_path).resolve()
            destination = self.config_dir / "model_profile.json"
            if source_profile != destination.resolve():
                shutil.copy2(source_profile, destination)
            snapshots["model_profile"] = str(destination)
        if edit_spec_path:
            source_spec = Path(edit_spec_path).resolve()
            if not source_spec.is_file():
                raise ValueError(f"EditSpec 不存在：{source_spec}")
            destination = self.config_dir / "edit_spec.json"
            if source_spec != destination.resolve():
                shutil.copy2(source_spec, destination)
            snapshots["edit_spec"] = str(destination)
        state = {
            "schema_version": 1,
            "task_id": self.task_id,
            "status": "created",
            "created_at": utc_now(),
            "updated_at": utc_now(),
            "source": {"path": str(staged_video), "sha256": file_sha256(staged_video)},
            "versions": lock_versions(
                skill_path, style_pack_path, manifest_path, adapter_version, model_versions
            ),
            "config_snapshots": snapshots,
            "attempt": 0,
            "events": [],
            "checkpoint": {
                "last_completed_step": 0,
                "current_step": 0,
                "next_action": "start",
                "media_export_status": "pending",
                "editor_cleanup_status": "pending",
                "execution_graph": default_execution_graph(),
            },
            "execution_graph": default_execution_graph(),
        }
        self.write_state(state)
        return state

    def write_state(self, state: dict[str, Any]) -> None:
        state["updated_at"] = utc_now()
        # Keep a bounded recent audit trail. The full task directory remains
        # available until retention cleanup, but one pathological retry loop
        # must not make every checkpoint rewrite grow without limit.
        events = state.get("events")
        if isinstance(events, list) and len(events) > self.MAX_EVENTS:
            state["events"] = events[-self.MAX_EVENTS:]
        decisions = state.get("agent_decisions")
        if isinstance(decisions, list) and len(decisions) > self.MAX_AGENT_DECISIONS:
            state["agent_decisions"] = decisions[-self.MAX_AGENT_DECISIONS:]
        payload = json.dumps(state, ensure_ascii=False, indent=2)
        # A fixed task.json.tmp allowed two checkpoint writers to target the
        # same temporary file. Use a per-process/thread temp name and serialize
        # the replace; Windows may also briefly deny replacement while the
        # desktop queue is reading task.json, so retry the atomic swap.
        temporary = self.state_path.with_name(
            f"{self.state_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        )
        with self._WRITE_LOCK:
            temporary.write_text(payload, encoding="utf-8")
            last_error: OSError | None = None
            for attempt in range(self._WRITE_RETRIES):
                try:
                    os.replace(temporary, self.state_path)
                    last_error = None
                    break
                except PermissionError as exc:
                    last_error = exc
                    if attempt + 1 >= self._WRITE_RETRIES:
                        break
                    time.sleep(self._WRITE_RETRY_DELAY_SECONDS * (attempt + 1))
            if last_error is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass
                raise last_error

    def update(self, status: str, **details: Any) -> dict[str, Any]:
        state = json.loads(self.state_path.read_text(encoding="utf-8"))
        state["status"] = status
        state.update(details)
        state.setdefault("events", []).append({"at": utc_now(), "status": status, "details": details})
        self.write_state(state)
        return state

    def checkpoint(
        self,
        *,
        current_step: int,
        last_completed_step: int | None = None,
        next_action: str,
        **details: Any,
    ) -> dict[str, Any]:
        state = json.loads(self.state_path.read_text(encoding="utf-8"))
        checkpoint = state.setdefault("checkpoint", {})
        checkpoint["current_step"] = current_step
        if last_completed_step is not None:
            checkpoint["last_completed_step"] = last_completed_step
        checkpoint["next_action"] = next_action
        checkpoint.update(details)
        if "execution_graph" in details:
            checkpoint["execution_graph"] = validate_execution_graph(details["execution_graph"])
            state["execution_graph"] = checkpoint["execution_graph"]
        state.setdefault("events", []).append(
            {"at": utc_now(), "status": "checkpoint", "details": dict(checkpoint)}
        )
        self.write_state(state)
        return state

    def execution_graph(self) -> dict[str, Any]:
        state = json.loads(self.state_path.read_text(encoding="utf-8"))
        graph = state.get("execution_graph") or state.get("checkpoint", {}).get("execution_graph")
        if not graph:
            graph = default_execution_graph()
            state["execution_graph"] = graph
            self.write_state(state)
        return validate_execution_graph(graph)

    def update_execution_graph(self, graph: dict[str, Any], *, reason: str = "") -> dict[str, Any]:
        state = json.loads(self.state_path.read_text(encoding="utf-8"))
        checked = validate_execution_graph(graph)
        state["execution_graph"] = checked
        state.setdefault("events", []).append({
            "at": utc_now(), "status": "execution_graph_updated",
            "details": {"reason": reason, "revision": checked["revision"]},
        })
        self.write_state(state)
        return checked

    def restore_draft_checkpoint(self, backup: str | Path, draft: str | Path) -> Path:
        source = Path(backup).expanduser().resolve()
        target = Path(draft).expanduser().resolve()
        if not source.is_dir() or not target.is_dir() or source == target:
            raise ValueError("草稿检查点路径无效")
        allowed = {"draft_content.json", "draft_info.json", "template-2.tmp", "step4_segments.json", "step4_audio_boundary_overrides.json", "step6_human_visual_overrides.json", "reselection_context.json", "recovery_plan.json", "asr_result.json", "asr_result_v2.json", "vision_events.json", "candidates.json", "ranked_candidates.json", "candidate_reviews.json", "hotwords.json", "edit_spec.json", "字幕.txt"}
        for name in allowed:
            candidate = source / name
            if candidate.is_file():
                shutil.copy2(candidate, target / name)
        self.update("draft_checkpoint_restored", restored_from=str(source), draft=str(target))
        return target

    def deterministic_seed(self) -> int:
        return int(hashlib.sha256(self.task_id.encode("ascii")).hexdigest()[:16], 16)

    def agent_decision(
        self, decision: dict[str, Any], *, evidence: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        state = json.loads(self.state_path.read_text(encoding="utf-8"))
        record = {
            "at": utc_now(), "decision": dict(decision), "evidence": dict(evidence or {}),
        }
        state.setdefault("agent_decisions", []).append(record)
        state.setdefault("events", []).append(
            {"at": record["at"], "status": "agent_decision", "details": record}
        )
        self.write_state(state)
        return state
