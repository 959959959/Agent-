"""无人值守直播切片 Agent 命令行入口。"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import sys
import threading
from pathlib import Path

from .contracts import (
    ContractError,
    load_manifest,
    load_model_profile,
    load_skill,
    load_style_pack,
    resolved_model_versions,
)
from .model_runtime import validate_profile_capabilities
from .jianying_subagent import EditorNotReadyError
from .platforms import create_adapter
from .quality import promote_output, run_quality_gates
from .recut import repair_actions, run_recut_loop
from .selector import select_segments
from .task import TaskWorkspace
from .timeline import build_timeline
from .transcription import transcribe
from .agentic_execution import AgentExecutionController, STEP_SEQUENCE
from .analysis_pipeline import analyze_for_selection
from .editing_styles import compose_editing_style
from .execution_graph import EDITING_TOOLS, next_pending_node, validate_execution_graph
from .review_plan import (
    build_review_plan,
    create_policy_decision_snapshot,
    materialize_decision_segments,
    materialize_approved_segments,
    validate_materialized_approved_segments,
    verify_approved_snapshot,
)
from .delivery_evidence import collect_delivery_evidence, require_draft_export_readiness


ROOT = Path(__file__).resolve().parents[2]


def _quality_failure_reason(report: dict) -> str | None:
    if report.get("passed"):
        return None
    reasons: list[str] = []
    for gate in report.get("gates", []):
        if gate.get("passed"):
            continue
        details = gate.get("details") if isinstance(gate.get("details"), dict) else {}
        specific = details.get("failure_reasons")
        if isinstance(specific, list) and specific:
            reasons.extend(str(item) for item in specific)
        else:
            reasons.append(str(gate.get("gate") or "quality_gate"))
    suffix = ", ".join(dict.fromkeys(reasons))
    return "quality_gate_failed" + (f": {suffix}" if suffix else "")


def _review_policy_mode(skill: dict) -> str:
    policy = skill.get("review_policy") if isinstance(skill.get("review_policy"), dict) else {}
    mode = str(policy.get("mode") or "calibration")
    return mode if mode in {"calibration", "selective", "automatic"} else "calibration"


def _load_review_route(work_dir: Path) -> dict:
    path = work_dir / "review_route.json"
    if not path.is_file():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _should_wait_for_plan_review(skill: dict, work_dir: Path) -> bool:
    """Production desktop runs are fully automatic; never pause for review."""
    if bool((skill.get("review_policy") or {}).get("disable_human_review", False)):
        return False
    if _review_policy_mode(skill) == "calibration":
        return True
    if _review_policy_mode(skill) == "automatic":
        route = _load_review_route(work_dir)
        return bool(route.get("hard_failures"))
    route = _load_review_route(work_dir)
    return str(route.get("effective_route")) != "AUTO_CONTINUE"


def _automatic_policy_route(skill: dict, work_dir: Path) -> dict:
    """Return an AUTO_CONTINUE-compatible route for automatic export."""
    route = _load_review_route(work_dir)
    if _review_policy_mode(skill) != "automatic":
        return route
    if route.get("hard_failures"):
        return route
    if str(route.get("effective_route")) == "AUTO_CONTINUE":
        return route
    return {
        **route,
        "recommendation": "AUTO_CONTINUE",
        "effective_route": "AUTO_CONTINUE",
        "automatic_review_bypassed": True,
    }


def _export_with_live_status(task: TaskWorkspace, adapter, draft: Path, output: Path, retries: int) -> Path:
    """Mirror the exporter sidecar into task.json while Jianying is busy.

    The desktop client already refreshes task.json frequently; previously the
    file was not updated until the blocking export call returned, which made a
    healthy export look frozen. The sidecar is written atomically by the
    Windows exporter, so a short polling thread gives the UI phase-level
    feedback without touching the UI automation thread.
    """
    try:
        from auto_exporter import default_export_path, read_export_status

        status_path = default_export_path(draft).with_suffix(".export-status.json")
    except Exception:
        return adapter.export(draft, output, retries=retries)

    stop = threading.Event()
    baseline_mtime = status_path.stat().st_mtime_ns if status_path.is_file() else 0
    seen_status: str | None = None
    status_map = {
        "opening_export_dialog": ("pending", "open_export_dialog"),
        "export_path_verified": ("pending", "export_video"),
        "export_dialog_opened": ("pending", "confirm_export"),
        "export_dispatched": ("running", "wait_for_export"),
        "export_started": ("running", "wait_for_export"),
        "export_click_failed": ("failed", "inspect_export"),
        "media_completed_editor_pending": ("completed", "recover_editor"),
        "editor_not_ready": ("completed", "recover_editor"),
        "completed": ("completed", "quality_check"),
    }

    def sync_once() -> None:
        nonlocal seen_status
        try:
            stat = status_path.stat()
            if stat.st_mtime_ns <= baseline_mtime:
                return
            status = read_export_status(status_path)
            phase = str(status.get("status") or "")
            if not phase or phase == seen_status:
                return
            seen_status = phase
            media_status, next_action = status_map.get(
                phase, (str(status.get("media_export_status") or "pending"), "export_video")
            )
            editor_status = str(status.get("editor_cleanup_status") or "pending")
            task.update(
                "quality_check" if phase == "completed" else "exporting",
                export_status=phase,
                export_status_updated_at=status.get("updated_at"),
            )
            task.checkpoint(
                current_step=13,
                last_completed_step=12,
                next_action=next_action,
                draft_path=str(draft),
                media_export_status=media_status,
                editor_cleanup_status=editor_status,
                output_detected=bool(
                    status.get("output_detected", status.get("output_verified"))
                ),
                exported_output=status.get("output"),
            )
        except (OSError, ValueError, json.JSONDecodeError):
            return

    def monitor() -> None:
        while not stop.wait(0.25):
            sync_once()

    watcher = threading.Thread(target=monitor, daemon=True, name="jianying-export-status")
    watcher.start()
    try:
        return adapter.export(draft, output, retries=retries)
    finally:
        stop.set()
        watcher.join(timeout=1)
        sync_once()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="无人值守直播切片 Agent")
    parser.add_argument("video", type=Path, nargs="?", help="直播视频")
    parser.add_argument("--skill", type=Path, required=True)
    parser.add_argument("--style-pack", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model-profile", type=Path)
    parser.add_argument("--tasks-root", type=Path, default=ROOT / "AgentTasks")
    parser.add_argument("--task-id", help="由桌面客户端提供的稳定任务 ID")
    parser.add_argument("--official-dir", type=Path, default=ROOT / "AgentOutput" / "official")
    parser.add_argument("--failed-dir", type=Path, default=ROOT / "AgentOutput" / "failed")
    parser.add_argument("--platform", choices=("windows", "macos"), default="windows")
    parser.add_argument("--asr-json", type=Path, help="使用已有 ASR 结果生成统一时间线")
    parser.add_argument("--vision-json", type=Path, help="选片前生成的视觉事件 JSON")
    parser.add_argument("--hotwords-json", type=Path, help="本场商品热词和显式纠错 JSON")
    parser.add_argument("--rendered-output", type=Path, help="对已有导出文件执行正式质量门禁")
    parser.add_argument("--prepare-only", action="store_true", help="只校验配置并创建锁定任务")
    parser.add_argument("--check", action="store_true", help="只进行环境和配置检查")
    parser.add_argument("--agent-context", type=Path, help="全局 Agent Runtime 与历史经验快照")
    parser.add_argument("--edit-spec", type=Path, help="结构化剪辑需求 EditSpec")
    return parser.parse_args()


def preflight(args: argparse.Namespace) -> list[str]:
    errors: list[str] = []
    try:
        load_skill(args.skill)
        load_style_pack(args.style_pack)
        load_manifest(args.manifest)
        if args.model_profile:
            errors.extend(validate_profile_capabilities(load_model_profile(args.model_profile)))
    except ContractError as exc:
        errors.append(str(exc))
    production_check = args.check or not args.prepare_only
    if production_check and args.platform == "windows" and platform.system() != "Windows":
        errors.append("Windows 适配器只能在 Windows 运行")
    if production_check and args.platform == "windows":
        from auto_run import preflight as windows_preflight

        errors.extend(windows_preflight(require_api=True, skill_path=str(args.skill)))
    if production_check and args.platform == "macos":
        errors.extend(create_adapter("macos", ROOT).preflight())
    if production_check:
        for command in ("ffmpeg", "ffprobe"):
            if shutil.which(command) is None:
                errors.append(f"缺少命令：{command}")
    if not args.check and (args.video is None or not args.video.is_file()):
        errors.append("必须提供存在的直播视频")
    return errors


def main() -> int:
    args = parse_args()
    errors = preflight(args)
    for error in errors:
        print(f"[错误] {error}", file=sys.stderr)
    if args.check:
        print("[通过] 配置与环境检查完成" if not errors else "[失败] 配置或环境不满足生产要求")
        return 0 if not errors else 1
    if errors:
        return 2

    assert args.video is not None
    raw_skill = load_skill(args.skill)
    style_pack = load_style_pack(args.style_pack)
    skill = compose_editing_style(raw_skill, style_pack)
    model_profile = load_model_profile(args.model_profile) if args.model_profile else None
    adapter = create_adapter(args.platform, ROOT)
    task = TaskWorkspace(args.tasks_root, task_id=args.task_id)
    os.environ["LIVE_CLIP_TASK_WORK_DIR"] = str(task.work_dir)
    os.environ["LIVE_CLIP_MODEL_USAGE_LOG"] = str(task.work_dir / "model_usage.jsonl")
    agent = AgentExecutionController(
        model_profile, task, args.agent_context,
        max_step_retries=int(
            AgentExecutionController._load_context(args.agent_context).get("max_step_retries", 2)
        ),
    )
    recovery_plan_path = task.work_dir / "recovery_plan.json"
    if recovery_plan_path.is_file():
        try:
            recovery_plan = json.loads(recovery_plan_path.read_text(encoding="utf-8"))
            if isinstance(recovery_plan, dict):
                # Keep the stage in the child context so its duplicate-failure
                # signature changes when the supervisor deliberately upgrades
                # the recovery strategy.
                agent.context["recovery_plan"] = recovery_plan
        except (OSError, UnicodeError, json.JSONDecodeError):
            pass
    existing_state = task.load_state()
    if existing_state is None:
        effective_skill_path = task.config_dir / "skill.json"
        effective_skill_path.write_text(
            json.dumps(skill, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        task.create(
            args.video,
            effective_skill_path,
            args.style_pack,
            args.manifest,
            adapter.version,
            resolved_model_versions(model_profile) if model_profile else {
                "asr": "whisperx-configured", "reasoning": "qwen-plus"
            },
            model_profile_path=args.model_profile,
            edit_spec_path=args.edit_spec,
        )
        task.update("prepared")
        task.checkpoint(current_step=0, last_completed_step=0, next_action="inspect_source")
    else:
        effective_skill_path = task.config_dir / "skill.json"
        skill = load_skill(effective_skill_path)
        task.update("resuming", resumed_from=existing_state.get("checkpoint", {}))
        existing_checkpoint = existing_state.get("checkpoint", {})
        approved_snapshot_path = task.work_dir / "approved_plan.snapshot.json"
        policy_snapshot_path = task.work_dir / "plan_decision.snapshot.json"
        if (
            existing_checkpoint.get("next_action") == "await_plan_review"
            and not approved_snapshot_path.is_file()
            and not policy_snapshot_path.is_file()
        ):
            task.update(
                "awaiting_review",
                review_stage="whole_plan_before_draft_export",
                review_plan=str(task.work_dir / "review_plan.json"),
            )
            return 3
        decision_snapshot_path = (
            approved_snapshot_path if approved_snapshot_path.is_file() else policy_snapshot_path
        )
        if decision_snapshot_path.is_file():
            approved_snapshot = verify_approved_snapshot(decision_snapshot_path)
            approved_draft_value = (
                existing_checkpoint.get("draft_path") or existing_state.get("draft")
            )
            approved_draft = Path(str(approved_draft_value or ""))
            if not approved_draft.is_dir():
                raise RuntimeError("Approved plan cannot resume without its Jianying draft")
            materialize_decision_segments(approved_snapshot, approved_draft)
    edit_spec_data = None
    edit_spec_candidate = args.edit_spec or (task.config_dir / "edit_spec.json")
    if edit_spec_candidate and Path(edit_spec_candidate).is_file():
        try:
            edit_spec_data = json.loads(Path(edit_spec_candidate).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            edit_spec_data = None
    print(f"任务目录：{task.root}")
    if args.prepare_only:
        return 0

    state = task.load_state() or {}
    checkpoint = state.get("checkpoint", {})
    if (
        args.platform == "windows"
        and checkpoint.get("media_export_status") == "completed"
        and checkpoint.get("editor_cleanup_status") == "failed"
    ):
        draft = Path(str(checkpoint.get("draft_path") or state.get("draft", "")))
        output = Path(str(state.get("output", "")))
        timeline_path = task.work_dir / "timeline.json"
        if not draft.is_dir() or not output.is_file() or not timeline_path.is_file():
            task.update("failed", reason="恢复编辑器所需的草稿、成片或时间线缺失")
            return 2
        task.update("recovering_editor", draft=str(draft), output=str(output))
        task.checkpoint(current_step=13, next_action="recover_editor")
        try:
            recovered_output = adapter.export(draft, output, retries=2)
            timeline = json.loads(timeline_path.read_text(encoding="utf-8"))
            delivery_evidence = collect_delivery_evidence(draft, task.work_dir, timeline)
            report = run_quality_gates(
                recovered_output, timeline, skill, edit_spec=edit_spec_data,
                delivery_evidence=delivery_evidence,
            )
            report_path = task.reports_dir / "quality.json"
            report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            destination = promote_output(recovered_output, report, args.official_dir, args.failed_dir)
            task.update(
                "completed" if report["passed"] else "failed",
                output=str(destination), quality_report=str(report_path),
                reason=_quality_failure_reason(report),
                recovered_without_reexport=True,
            )
            task.checkpoint(
                current_step=14, last_completed_step=14,
                next_action="complete_task" if report["passed"] else "pause_task",
                media_export_status="completed", editor_cleanup_status="completed", output_detected=True,
            )
            return 0 if report["passed"] else 1
        except EditorNotReadyError as exc:
            task.update("editor_cleanup_required", reason="editor_cleanup_failed", output=str(exc.output))
            return 12

    asr_path = args.asr_json
    if args.platform == "macos" and not asr_path and not args.prepare_only:
        task.update("transcribing")
        task.checkpoint(current_step=3, next_action="transcribe")
        try:
            transcription_hotwords = (
                json.loads(args.hotwords_json.read_text(encoding="utf-8"))
                if args.hotwords_json and args.hotwords_json.is_file() else None
            )
            asr_path = transcribe(
                args.video.resolve(), task.work_dir / "transcription", ROOT,
                hotwords=transcription_hotwords,
            )
        except Exception as exc:
            task.update("failed", reason=str(exc))
            print(exc, file=sys.stderr)
            return 1

    if asr_path:
        asr = json.loads(asr_path.read_text(encoding="utf-8"))
        vision = json.loads(args.vision_json.read_text(encoding="utf-8")) if args.vision_json else None
        hotwords = json.loads(args.hotwords_json.read_text(encoding="utf-8")) if args.hotwords_json else None
        segments, artifacts = analyze_for_selection(
            asr, skill, task.work_dir, vision=vision, hotwords=hotwords,
            video=args.video.resolve() if args.vision_json is None else None,
            feedback_db=args.tasks_root / "knowledge.db", session_id=task.task_id,
            skill_id=skill.get("skill_id"),
            edit_spec=edit_spec_data,
        )
        timeline = build_timeline(task.task_id, segments)
        timeline_path = task.work_dir / "timeline.json"
        timeline_path.write_text(json.dumps(timeline, ensure_ascii=False, indent=2), encoding="utf-8")
        task.update(
            "timeline_ready", timeline=str(timeline_path),
            analysis_artifacts={key: str(path) for key, path in artifacts.items()},
        )
        task.checkpoint(current_step=4, last_completed_step=4, next_action="build_draft")
    else:
        timeline_path = task.work_dir / "timeline.json"

    if args.rendered_output:
        if not timeline_path.is_file():
            print("质量门禁需要 --asr-json 生成的统一时间线", file=sys.stderr)
            task.update("failed", reason="missing_timeline")
            return 2
        timeline = json.loads(timeline_path.read_text(encoding="utf-8"))
        report = run_quality_gates(args.rendered_output, timeline, skill, edit_spec=edit_spec_data)
        report_path = task.reports_dir / "quality.json"
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        destination = promote_output(args.rendered_output, report, args.official_dir, args.failed_dir)
        task.update(
            "completed" if report["passed"] else "failed",
            quality_report=str(report_path), output=str(destination),
            reason=_quality_failure_reason(report),
        )
        return 0 if report["passed"] else 1

    if args.platform == "macos" and asr_path and not args.rendered_output:
        style_pack = load_style_pack(args.style_pack)
        project = adapter.create_project(timeline, args.video.resolve(), style_pack, task.task_id)
        output = task.work_dir / f"{task.task_id}.mp4"
        task.update("exporting", project=str(project), output=str(output))
        try:
            output = adapter.export(project, output, retries=2)
            report = run_quality_gates(output, timeline, skill, edit_spec=edit_spec_data)
            report_path = task.reports_dir / "quality.json"
            report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            destination = promote_output(output, report, args.official_dir, args.failed_dir)
            task.update(
                "completed" if report["passed"] else "failed",
                output=str(destination),
                quality_report=str(report_path),
                reason=_quality_failure_reason(report),
            )
            return 0 if report["passed"] else 1
        except Exception as exc:
            task.update("failed", reason=str(exc))
            print(exc, file=sys.stderr)
            return 1

    if not asr_path:
        task.update("agent_running", controller="global_agent", execution_mode="stepwise")
        graph = agent.load_graph()
        graph_state = (existing_state or {}).get("execution_graph") if existing_state else None
        if graph_state:
            graph = validate_execution_graph(graph_state)
        if not existing_state or not any(node.get("status") == "completed" for node in graph["nodes"]):
            agent.decide_graph(
                source={"video": str(args.video.resolve()), "task_id": task.task_id},
                skill=skill,
                graph=graph,
            )
            graph = agent.load_graph()
        required_delivery_tools = {
            "subtitle": "subtitles",
            "transition": "transitions",
            "bgm": "bgm",
        }
        required_features = set(
            (skill.get("packaging_rules") or {}).get("required_features") or []
        )
        tools_that_must_run = {
            required_delivery_tools[feature]
            for feature in required_features
            if feature in required_delivery_tools
        }
        if (
            bool((skill.get("human_review") or {}).get("required", False))
            or _review_policy_mode(skill) in {"selective", "automatic"}
        ):
            tools_that_must_run.add("visual_match")
        if bool((skill.get("quality_gates") or {}).get("forbid_flower_text", False)):
            tools_that_must_run.add("flower_text_sfx")
        if tools_that_must_run:
            changed = False
            for graph_node in graph["nodes"]:
                if graph_node["tool"] in tools_that_must_run and (
                    not graph_node["enabled"] or graph_node["status"] == "skipped"
                ):
                    graph_node["enabled"] = True
                    graph_node["status"] = "pending"
                    changed = True
            if changed:
                graph["revision"] = int(graph.get("revision", 1)) + 1
                graph = task.update_execution_graph(
                    graph, reason="required_v1_delivery_evidence_tools"
                )
        task.checkpoint(current_step=1, next_action="run_pipeline_step", execution_graph=graph)
        try:
            checkpoint_state = (existing_state or {}).get("checkpoint", {})
            draft_value = checkpoint_state.get("draft_path") or (existing_state or {}).get("draft")
            draft = Path(str(draft_value)).resolve() if draft_value and Path(str(draft_value)).is_dir() else None
            parameters = dict(graph.get("parameters") or {"bgm_level": 10})
            while True:
                graph = agent.load_graph()
                node = next_pending_node(graph)
                if node is None:
                    break
                step_number = int(node["step"])
                step_name = str(node["name"])
                if not node["enabled"]:
                    agent.mark_node(node["id"], status="skipped", evidence={"reason": "disabled_by_agent"})
                    continue
                attempt = 0
                while True:
                    agent.mark_node(node["id"], status="running", evidence={"attempt": attempt + 1})
                    task.update(
                        "agent_executing_step", current_step=step_number,
                        current_action=f"run_step_{step_number}", parameters=dict(parameters),
                    )
                    task.checkpoint(
                        current_step=step_number,
                        last_completed_step=max(0, step_number - 1),
                        next_action=f"agent_decide_step_{step_number}",
                        draft_path=str(draft) if draft else None,
                    )
                    backup_before_step = None
                    try:
                        draft = adapter.run_agent_step(
                            step_number, args.video.resolve(), effective_skill_path.resolve(),
                            draft=draft, bgm=int(parameters["bgm_level"]),
                            result_json=task.work_dir / f"step_{step_number:02d}_result.json",
                            model_profile_path=args.model_profile,
                        )
                        decision_snapshot_path = (
                            task.work_dir / "approved_plan.snapshot.json"
                            if (task.work_dir / "approved_plan.snapshot.json").is_file()
                            else task.work_dir / "plan_decision.snapshot.json"
                        )
                        if step_number == 4 and decision_snapshot_path.is_file():
                            approved_snapshot = verify_approved_snapshot(decision_snapshot_path)
                            validate_materialized_approved_segments(approved_snapshot, draft)
                        decision = agent.decide_step(
                            step_number, step_name, success=True, attempt=attempt,
                            evidence={
                                "draft": str(draft),
                                "draft_content_exists": (draft / "draft_content.json").is_file(),
                                "result": str(task.work_dir / f"step_{step_number:02d}_result.json"),
                            },
                            parameters=parameters,
                        )
                        if decision["action"] not in {"retry_step", "modify_parameters"}:
                            agent.mark_node(node["id"], status="completed", evidence={"draft": str(draft)})
                    except Exception as step_exc:
                        result_file = task.work_dir / f"step_{step_number:02d}_result.json"
                        if result_file.is_file():
                            try:
                                payload = json.loads(result_file.read_text(encoding="utf-8"))
                                backup_before_step = payload.get("last_backup")
                            except (OSError, json.JSONDecodeError):
                                backup_before_step = None
                        if backup_before_step and draft:
                            try:
                                task.restore_draft_checkpoint(backup_before_step, draft)
                            except Exception as restore_exc:
                                step_exc = RuntimeError(f"步骤失败且无法恢复草稿检查点：{restore_exc}")
                        agent.mark_node(node["id"], status="failed", evidence={"error": str(step_exc)})
                        decision = agent.decide_step(
                            step_number, step_name, success=False, attempt=attempt,
                            evidence={"error": str(step_exc), "draft": str(draft) if draft else None},
                            parameters=parameters,
                        )
                    parameters.update(decision.get("parameter_updates") or {})
                    if decision["action"] == "pause_task":
                        raise RuntimeError(f"Agent 暂停步骤 {step_number}：{decision['reason']}")
                    if decision["action"] in {"retry_step", "modify_parameters"}:
                        attempt += 1
                        continue
                    break
                task.checkpoint(
                    current_step=step_number, last_completed_step=step_number,
                    next_action="agent_decide_next_step", draft_path=str(draft),
                    parameters=dict(parameters),
                    execution_graph=agent.load_graph(),
                )
                if (
                    step_number == 6
                    and _should_wait_for_plan_review(skill, task.work_dir)
                    and not (task.work_dir / "approved_plan.snapshot.json").is_file()
                    and not (task.work_dir / "plan_decision.snapshot.json").is_file()
                ):
                    assert draft is not None
                    review_plan = build_review_plan(task.task_id, draft, task.work_dir)
                    task.update(
                        "awaiting_review",
                        draft=str(draft),
                        review_stage="whole_plan_before_draft_export",
                        review_plan=str(task.work_dir / "review_plan.json"),
                        product_match=review_plan.get("product_match"),
                    )
                    task.checkpoint(
                        current_step=6,
                        last_completed_step=6,
                        next_action="await_plan_review",
                        draft_path=str(draft),
                        review_plan=str(task.work_dir / "review_plan.json"),
                        execution_graph=agent.load_graph(),
                    )
                    return 3
                if (
                    step_number == 6
                    and not _should_wait_for_plan_review(skill, task.work_dir)
                    and not (task.work_dir / "approved_plan.snapshot.json").is_file()
                    and not (task.work_dir / "plan_decision.snapshot.json").is_file()
                ):
                    assert draft is not None
                    review_plan = build_review_plan(task.task_id, draft, task.work_dir)
                    route = _automatic_policy_route(skill, task.work_dir)
                    policy_snapshot_path = task.work_dir / "plan_decision.snapshot.json"
                    policy_snapshot = create_policy_decision_snapshot(
                        review_plan, route, policy_snapshot_path
                    )
                    materialize_decision_segments(policy_snapshot, draft)
                    task.update(
                        "policy_decision_approved",
                        draft=str(draft),
                        decision_source="policy_auto_skip",
                        decision="AUTO_CONTINUE",
                        decision_snapshot=str(policy_snapshot_path),
                        decision_snapshot_sha256=policy_snapshot["snapshot_sha256"],
                        automation_confidence=(route.get("automation_confidence")),
                        review_skipped=True,
                    )
                    task.checkpoint(
                        current_step=6,
                        last_completed_step=6,
                        next_action="run_after_policy_decision",
                        draft_path=str(draft),
                        decision_snapshot=str(policy_snapshot_path),
                        execution_graph=agent.load_graph(),
                    )
            assert draft is not None
            segment_path = draft / "step4_segments.json"
            if not segment_path.is_file():
                raise RuntimeError("草稿缺少 step4_segments.json，无法建立来源追溯")
            legacy_segments = json.loads(segment_path.read_text(encoding="utf-8"))
            timeline = build_timeline(task.task_id, legacy_segments)
            timeline_path.write_text(json.dumps(timeline, ensure_ascii=False, indent=2), encoding="utf-8")
            task.update("draft_ready", draft=str(draft), timeline=str(timeline_path))
            task.checkpoint(
                current_step=12, last_completed_step=12, next_action="export_video",
                draft_path=str(draft), checkpoint_path=str(task.state_path),
            )
            # Portable operations can temporarily stop at the verified draft
            # boundary without rewriting every queued task's EditSpec.  The
            # environment switch is inherited by each isolated queue worker,
            # so an existing batch continues one video at a time while never
            # entering the Jianying export UI.
            draft_only_env = os.environ.get("LIVE_CLIP_DRAFT_ONLY", "").strip().lower()
            draft_only = draft_only_env in {"1", "true", "yes", "on"} or bool(
                isinstance(edit_spec_data, dict)
                and isinstance(edit_spec_data.get("output"), dict)
                and edit_spec_data["output"].get("draft_only")
            )
            if draft_only:
                task.update(
                    "completed", draft=str(draft), output=None,
                    reason="steps_1_12_completed_export_skipped",
                    media_export_status="skipped",
                    editor_cleanup_status="completed",
                )
                task.checkpoint(
                    current_step=12, last_completed_step=12,
                    next_action="draft_ready_for_review",
                    draft_path=str(draft),
                    media_export_status="skipped",
                    editor_cleanup_status="completed",
                    output_detected=False,
                )
                print(f"草稿模式完成（未导出）：{draft}")
                return 0
            output = task.work_dir / f"{task.task_id}.mp4"
            task.update("exporting", output=str(output))
            task.checkpoint(
                current_step=13, last_completed_step=12, next_action="open_export_dialog",
                draft_path=str(draft), media_export_status="pending",
                editor_cleanup_status="pending", output_detected=False,
                export_status="opening_export_dialog",
            )
            require_draft_export_readiness(draft, task.work_dir, timeline, skill)
            output = _export_with_live_status(task, adapter, draft, output, retries=2)
            task.update(
                "quality_check",
                output=str(output),
                export_status="completed",
                media_export_status="completed",
                editor_cleanup_status="completed",
            )
            task.checkpoint(
                current_step=13, last_completed_step=13, next_action="quality_check",
                draft_path=str(draft), media_export_status="completed",
                editor_cleanup_status="completed", output_detected=True,
                exported_output=str(output),
            )
            delivery_evidence = collect_delivery_evidence(draft, task.work_dir, timeline)
            report = run_quality_gates(
                output, timeline, skill, edit_spec=edit_spec_data,
                delivery_evidence=delivery_evidence,
            )
            latest_timeline = timeline

            def repair(round_number, actions, previous_report):
                nonlocal draft, latest_timeline, output
                timeline_before_repair = latest_timeline
                task.update("recutting", attempt=round_number, repair_actions=actions)
                recut_result = task.work_dir / f"recut_{round_number}_result.json"
                try:
                    draft = adapter.recut(
                        draft,
                        effective_skill_path.resolve(),
                        actions,
                        recut_result,
                        model_profile_path=args.model_profile,
                        bgm=int(parameters["bgm_level"]),
                    )
                    segment_path = draft / "step4_segments.json"
                    refreshed_segments = json.loads(segment_path.read_text(encoding="utf-8"))
                    latest_timeline = build_timeline(task.task_id, refreshed_segments)
                    timeline_path.write_text(
                        json.dumps(latest_timeline, ensure_ascii=False, indent=2), encoding="utf-8"
                    )
                    require_draft_export_readiness(
                        draft, task.work_dir, latest_timeline, skill
                    )
                    task.update(
                        "recut_candidate_committed",
                        draft=str(draft),
                        attempt=round_number,
                        repair_actions=actions,
                    )
                    task.checkpoint(
                        current_step=12,
                        last_completed_step=12,
                        next_action="export_video",
                        draft_path=str(draft),
                        execution_graph=agent.load_graph(),
                    )
                    output = _export_with_live_status(task, adapter, draft, output, retries=2)
                    task.update(
                        "quality_check",
                        output=str(output),
                        export_status="completed",
                        media_export_status="completed",
                        editor_cleanup_status="completed",
                    )
                    repaired_delivery_evidence = collect_delivery_evidence(
                        draft, task.work_dir, latest_timeline
                    )
                    return run_quality_gates(
                        output, latest_timeline, skill, edit_spec=edit_spec_data,
                        delivery_evidence=repaired_delivery_evidence,
                    )
                except Exception as exc:
                    rolled_back = adapter.rollback_recut(
                        draft, recut_result, reason=f"repair_failed:{type(exc).__name__}"
                    )
                    latest_timeline = timeline_before_repair
                    timeline_path.write_text(
                        json.dumps(latest_timeline, ensure_ascii=False, indent=2), encoding="utf-8"
                    )
                    task.update(
                        "recut_failed_rolled_back" if rolled_back else "recut_failed",
                        draft=str(draft),
                        attempt=round_number,
                        repair_actions=actions,
                        reason=str(exc),
                    )
                    task.checkpoint(
                        current_step=13,
                        last_completed_step=13,
                        next_action="quality_check",
                        draft_path=str(draft),
                        media_export_status="completed",
                        editor_cleanup_status="completed",
                        execution_graph=agent.load_graph(),
                    )
                    raise

            # Automatic re-cutting is bounded by the Skill policy.  A second
            # guard below stops a repair that makes the reference-fit score
            # materially worse, which protects against "fix one gate, break
            # the edit" regressions.
            failure_policy = skill.get("failure_policy", {})
            auto_recut = bool(failure_policy.get("auto_recut_after_quality_gate", False))
            max_recut_rounds = (
                min(int(failure_policy.get("max_recut_rounds", 0)), 3)
                if auto_recut else 0
            )
            agent_attempts = []
            previous_strategy_score = None
            initial_comparison = report.get("strategy_comparison") or {}
            initial_selected = initial_comparison.get("selected") or {}
            if initial_selected.get("score") is not None:
                try:
                    previous_strategy_score = float(initial_selected["score"])
                except (TypeError, ValueError):
                    previous_strategy_score = None
            for round_number in range(0, max_recut_rounds + 1):
                quality_decision = agent.decide_quality(report, round_number, max_recut_rounds)
                if (
                    auto_recut
                    and not report.get("passed")
                    and round_number < max_recut_rounds
                    and quality_decision.get("action") != "recut"
                ):
                    forced_actions = repair_actions(report)
                    if forced_actions != ["stop_and_report"]:
                        quality_decision = {
                            **quality_decision,
                            "action": "recut",
                            "repair_actions": forced_actions,
                            "reason": "质量门禁未通过，按自动重剪策略执行定向修复。",
                        }
                if quality_decision["action"] == "complete_task":
                    break
                if quality_decision["action"] != "recut":
                    break
                actions = quality_decision["repair_actions"]
                previous_report = report
                previous_timeline = latest_timeline
                previous_output = task.work_dir / f"best_before_recut_{round_number + 1}.mp4"
                if Path(output).is_file():
                    shutil.copy2(output, previous_output)
                repaired_report = repair(round_number + 1, actions, report)
                repaired_comparison = repaired_report.get("strategy_comparison") or {}
                repaired_selected = repaired_comparison.get("selected") or {}
                repaired_score = None
                if repaired_selected.get("score") is not None:
                    try:
                        repaired_score = float(repaired_selected["score"])
                    except (TypeError, ValueError):
                        repaired_score = None
                regression = (
                    previous_strategy_score is not None
                    and repaired_score is not None
                    and repaired_score < previous_strategy_score - 0.08
                )
                if regression:
                    if previous_output.is_file():
                        output = previous_output
                    adapter.rollback_recut(
                        draft,
                        task.work_dir / f"recut_{round_number + 1}_result.json",
                        reason="strategy_score_regression",
                    )
                    latest_timeline = previous_timeline
                    timeline_path.write_text(
                        json.dumps(latest_timeline, ensure_ascii=False, indent=2), encoding="utf-8"
                    )
                    task.update(
                        "recut_regression_rolled_back",
                        draft=str(draft),
                        attempt=round_number + 1,
                        repair_actions=actions,
                    )
                    report = dict(previous_report)
                    report["passed"] = False
                    report["regression_guard"] = {
                        "passed": False,
                        "reason": "重剪后的对标策略评分明显低于上一轮，停止继续放大回归风险。",
                        "previous_score": round(previous_strategy_score, 4),
                        "repaired_score": round(repaired_score, 4),
                        "threshold": 0.08,
                    }
                    agent_attempts.append({
                        "round_number": round_number + 1,
                        "actions": actions,
                        "passed": False,
                        "regression_guard": True,
                        "agent_reason": quality_decision["reason"],
                    })
                    break
                report = repaired_report
                if repaired_score is not None:
                    previous_strategy_score = repaired_score
                agent_attempts.append({
                    "round_number": round_number + 1, "actions": actions,
                    "passed": bool(report.get("passed")),
                    "agent_reason": quality_decision["reason"],
                })
            report["recut_attempts"] = agent_attempts
            report_path = task.reports_dir / "quality.json"
            report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            destination = promote_output(output, report, args.official_dir, args.failed_dir)
            task.update(
                "completed" if report["passed"] else "failed",
                output=str(destination),
                quality_report=str(report_path),
                reason=_quality_failure_reason(report),
            )
            task.checkpoint(
                current_step=14, last_completed_step=14,
                next_action="complete_task" if report["passed"] else "pause_task",
                media_export_status="completed",
                editor_cleanup_status="completed",
                output_detected=True,
            )
            return 0 if report["passed"] else 1
        except EditorNotReadyError as exc:
            task.update(
                "editor_cleanup_required",
                reason="editor_cleanup_failed",
                output=str(exc.output),
            )
            task.checkpoint(
                current_step=13, last_completed_step=12, next_action="recover_editor",
                media_export_status="completed", editor_cleanup_status="failed",
                output_detected=True,
            )
            print(str(exc), file=sys.stderr)
            return 12
        except Exception as exc:
            task.update("failed", reason=str(exc))
            print(exc, file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
