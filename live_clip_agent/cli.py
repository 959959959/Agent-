"""无人值守直播切片 Agent 命令行入口。"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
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
from .recut import run_recut_loop
from .selector import select_segments
from .task import TaskWorkspace
from .timeline import build_timeline
from .transcription import transcribe
from .agentic_execution import AgentExecutionController, STEP_SEQUENCE
from .analysis_pipeline import analyze_for_selection
from .execution_graph import EDITING_TOOLS, next_pending_node, validate_execution_graph


ROOT = Path(__file__).resolve().parents[1]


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
    skill = load_skill(args.skill)
    model_profile = load_model_profile(args.model_profile) if args.model_profile else None
    adapter = create_adapter(args.platform, ROOT)
    task = TaskWorkspace(args.tasks_root, task_id=args.task_id)
    agent = AgentExecutionController(
        model_profile, task, args.agent_context,
        max_step_retries=int(
            AgentExecutionController._load_context(args.agent_context).get("max_step_retries", 2)
        ),
    )
    existing_state = task.load_state()
    if existing_state is None:
        task.create(
            args.video,
            args.skill,
            args.style_pack,
            args.manifest,
            adapter.version,
            resolved_model_versions(model_profile) if model_profile else {
                "asr": "whisperx-configured", "reasoning": "qwen-plus"
            },
            model_profile_path=args.model_profile,
        )
        task.update("prepared")
        task.checkpoint(current_step=0, last_completed_step=0, next_action="inspect_source")
    else:
        task.update("resuming", resumed_from=existing_state.get("checkpoint", {}))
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
            report = run_quality_gates(recovered_output, timeline, skill)
            report_path = task.reports_dir / "quality.json"
            report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            destination = promote_output(recovered_output, report, args.official_dir, args.failed_dir)
            task.update(
                "completed" if report["passed"] else "failed",
                output=str(destination), quality_report=str(report_path),
                reason=None if report["passed"] else "quality_gate_failed",
                recovered_without_reexport=True,
            )
            task.checkpoint(
                current_step=14, last_completed_step=14,
                next_action="complete_task" if report["passed"] else "inspect_step_result",
                media_export_status="completed", editor_cleanup_status="completed", output_verified=True,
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
            asr_path = transcribe(args.video.resolve(), task.work_dir / "transcription", ROOT)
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
        report = run_quality_gates(args.rendered_output, timeline, skill)
        report_path = task.reports_dir / "quality.json"
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        destination = promote_output(args.rendered_output, report, args.official_dir, args.failed_dir)
        task.update("completed" if report["passed"] else "failed", quality_report=str(report_path), output=str(destination))
        return 0 if report["passed"] else 1

    if args.platform == "macos" and asr_path and not args.rendered_output:
        style_pack = load_style_pack(args.style_pack)
        project = adapter.create_project(timeline, args.video.resolve(), style_pack, task.task_id)
        output = task.work_dir / f"{task.task_id}.mp4"
        task.update("exporting", project=str(project), output=str(output))
        try:
            output = adapter.export(project, output, retries=2)
            report = run_quality_gates(output, timeline, skill)
            report_path = task.reports_dir / "quality.json"
            report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            destination = promote_output(output, report, args.official_dir, args.failed_dir)
            task.update(
                "completed" if report["passed"] else "failed",
                output=str(destination),
                quality_report=str(report_path),
                reason=None if report["passed"] else "quality_gate_failed",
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
                            step_number, args.video.resolve(), args.skill.resolve(),
                            draft=draft, bgm=int(parameters["bgm_level"]),
                            result_json=task.work_dir / f"step_{step_number:02d}_result.json",
                            model_profile_path=args.model_profile,
                        )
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
            output = task.work_dir / f"{task.task_id}.mp4"
            task.update("exporting", output=str(output))
            task.checkpoint(
                current_step=13, last_completed_step=12, next_action="export_video",
                draft_path=str(draft), media_export_status="pending",
                editor_cleanup_status="pending", output_verified=False,
            )
            output = adapter.export(draft, output, retries=2)
            task.checkpoint(
                current_step=13, last_completed_step=13, next_action="verify_output",
                draft_path=str(draft), media_export_status="completed",
                editor_cleanup_status="completed", output_verified=True,
                exported_output=str(output),
            )
            report = run_quality_gates(output, timeline, skill)
            latest_timeline = timeline

            def repair(round_number, actions, previous_report):
                nonlocal latest_timeline, output
                task.update("recutting", attempt=round_number, repair_actions=actions)
                adapter.recut(
                    draft,
                    args.skill.resolve(),
                    actions,
                    task.work_dir / f"recut_{round_number}_result.json",
                    model_profile_path=args.model_profile,
                    bgm=int(parameters["bgm_level"]),
                )
                refreshed_segments = json.loads(segment_path.read_text(encoding="utf-8"))
                latest_timeline = build_timeline(task.task_id, refreshed_segments)
                timeline_path.write_text(
                    json.dumps(latest_timeline, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                output = adapter.export(draft, output, retries=2)
                return run_quality_gates(output, latest_timeline, skill)

            max_recut_rounds = min(int(skill["failure_policy"]["max_recut_rounds"]), 3)
            agent_attempts = []
            for round_number in range(0, max_recut_rounds + 1):
                quality_decision = agent.decide_quality(report, round_number, max_recut_rounds)
                if quality_decision["action"] == "complete_task":
                    break
                if quality_decision["action"] != "recut":
                    break
                actions = quality_decision["repair_actions"]
                report = repair(round_number + 1, actions, report)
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
            )
            task.checkpoint(
                current_step=14, last_completed_step=14,
                next_action="complete_task" if report["passed"] else "inspect_step_result",
                media_export_status="completed",
                editor_cleanup_status="completed",
                output_verified=True,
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
                output_verified=True,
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
