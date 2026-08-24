"""Auditable supervisor sessions that translate chat requests into safe queued jobs."""

from __future__ import annotations

import copy
import json
import re
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Any

from live_clip_agent.contracts import load_model_profile, load_skill, load_style_pack
from live_clip_agent.edit_spec import compile_edit_spec, validate_edit_spec
from live_clip_agent.model_runtime import ModelRouter, resolve_role
from live_clip_agent.feedback_store import FeedbackStore
from live_clip_agent.skill_packages import discover_skill_packages

from .store import ClientStore, now_iso


SAFE_AGENT_ACTIONS = {
    "inspect_source",
    "load_skill",
    "create_edit_plan",
    "run_pipeline_step",
    "inspect_step_result",
    "create_checkpoint",
    "restore_checkpoint",
    "classify_failure",
    "retry_step",
    "switch_step_model",
    "open_draft",
    "export_video",
    "recover_editor",
    "verify_output",
    "pause_task",
    "complete_task",
}

FAILURE_CODES = {
    "material_missing", "asr_incomplete", "model_invalid_output", "model_coverage_low",
    "skill_material_mismatch", "draft_invalid", "export_media_failed", "export_open_timeout",
    "editor_cleanup_failed", "quality_gate_failed", "provider_unavailable",
    "system_resource_exhausted", "audio_boundary_failed", "human_decision_required",
}


# Recovery is deliberately an ordered plan, not an unconstrained retry loop.
# The first failure gets a bounded, local repair; only a failed verification
# advances to the next strategy.  The plan is persisted with the task so the
# decision remains auditable after a client restart.
RECOVERY_POLICIES: dict[str, tuple[dict[str, Any], ...]] = {
    "export_open_timeout": (
        {
            "action": "recover_editor",
            "strategy": "restart_editor_and_reopen_draft",
            "verify": "editor_identity_and_export",
            "reason": "剪映首页未完成草稿打开，先恢复编辑器状态并重新打开当前草稿。",
        },
        {
            "action": "retry_step",
            "strategy": "retry_export_from_checkpoint",
            "verify": "export_output_and_quality_gate",
            "reason": "编辑器恢复后仍未完成导出，从步骤13检查点再执行一次导出。",
        },
    ),
    "audio_boundary_failed": (
        {
            "action": "retry_step",
            "strategy": "reselect_audio_boundaries",
            "verify": "all_selected_boundaries_passed",
            "reason": "音频边界复听未达成一致，重新选择候选切口并复核边界。",
        },
        {
            "action": "retry_step",
            "strategy": "reselect_required_audio",
            "verify": "required_audio_gate_passed",
            "reason": "边界重选仍失败，回到必需音频候选池重新组合并验证。",
        },
    ),
    "skill_material_mismatch": (
        {
            "action": "retry_step",
            "strategy": "reselect_required_audio",
            "verify": "required_categories_and_boundaries_passed",
            "reason": "步骤4候选未满足 Skill 合同，回到全量候选池执行一次受控重选。",
        },
        {
            "action": "retry_step",
            "strategy": "fallback_required_audio_boundaries",
            "verify": "required_categories_present_with_bounded_fallback",
            "reason": "閲嶉€夊悗浠嶇己灏戝繀闇€鍒嗙被锛屽惎鐢ㄥ閫夎闊冲拰鏈€灏忓崌绾х殑杈圭晫瀹藉厑銆?",
        },
    ),
    "model_invalid_output": (
        {
            "action": "retry_step",
            "strategy": "retry_with_structured_contract",
            "verify": "structured_output_validated",
            "reason": "模型输出合同无效，使用同一检查点进行一次结构化重试。",
        },
        {
            "action": "switch_step_model",
            "strategy": "switch_declared_fallback_model",
            "verify": "fallback_model_output_validated",
            "reason": "结构化重试仍失败，切换已声明的步骤备用模型。",
        },
    ),
    "asr_incomplete": (
        {
            "action": "retry_step",
            "strategy": "retry_asr_with_audio_recovery",
            "verify": "timestamp_coverage_and_sentence_integrity",
            "reason": "ASR 覆盖或句子完整性不足，执行一次音频恢复重试。",
        },
    ),
    "model_coverage_low": (
        {
            "action": "switch_step_model",
            "strategy": "switch_declared_fallback_model",
            "verify": "classification_coverage_gate",
            "reason": "分类覆盖率不足，先切换已声明备用模型并验证覆盖率。",
        },
    ),
    "draft_invalid": (
        {
            "action": "restore_checkpoint",
            "strategy": "restore_last_valid_draft_checkpoint",
            "verify": "draft_identity_and_required_files",
            "reason": "草稿证据无效，恢复最近有效检查点后验证草稿身份。",
        },
    ),
}


def validate_agent_decision(decision: dict[str, Any]) -> dict[str, Any]:
    action = str(decision.get("action", ""))
    if action not in SAFE_AGENT_ACTIONS:
        raise ValueError(f"Agent 动作不在允许列表：{action}")
    confidence = float(decision.get("confidence", 0.0))
    if not 0 <= confidence <= 1:
        raise ValueError("Agent confidence 必须在 0 到 1 之间")
    reason = str(decision.get("reason", "")).strip()
    if not reason:
        raise ValueError("Agent 决策必须包含 reason")
    return {**decision, "action": action, "reason": reason, "confidence": confidence}


def classify_failure(exit_code: int, details: dict[str, Any]) -> str:
    reason = (str(details.get("reason", "")) + "\n" + str(details.get("log_tail", ""))).lower()
    checkpoint = details.get("checkpoint", {}) if isinstance(details.get("checkpoint"), dict) else {}
    if (
        "winerror 8" in reason or "insufficient memory" in reason
        or "内存资源不足" in reason or "createprocess" in reason
    ):
        return "system_resource_exhausted"
    if exit_code == 12 or checkpoint.get("editor_cleanup_status") == "failed":
        return "editor_cleanup_failed"
    if "provider" in reason or "api key" in reason or "模型接口" in reason or "未配置 api" in reason:
        return "provider_unavailable"
    if (
        "结构化输出" in reason or "invalid json" in reason or "jsondecode" in reason
        or "schema" in reason or "模型输出无效" in reason
    ):
        return "model_invalid_output"
    # Prefer the terminal step error over informational ASR coverage warnings
    # that may appear earlier in the same log.  Otherwise a genuine
    # Skill/material mismatch is mislabeled as a model-coverage failure and the
    # supervisor may retry an input that cannot produce a semantic candidate.
    if any(marker in reason for marker in (
        "未生成满足最短时长与语义连续性的候选片段",
        "未找到连续的服装展示画面",
        "候选评分后没有达到 skill 要求的可用片段",
        "skill 未选择出任何可用片段",
        "缺少语义完整、句首句尾干净的必需音频",
        "缺少语义完整",
    )):
        return "skill_material_mismatch"
    if any(marker in reason for marker in (
        "最终音频切口复听未达成一致",
        "导出前音频切口复听未通过",
        "边界复听完成后仍缺少",
        "boundary_search_exhausted",
    )):
        return "audio_boundary_failed"
    if "覆盖率" in reason or "coverage" in reason or "分类不足" in reason:
        return "model_coverage_low"
    # A step-4 log normally mentions the completed ASR step.  That alone is
    # not evidence that ASR failed, so only accept explicit ASR error signals.
    explicit_asr_failure = any(
        marker in reason
        for marker in (
            "asr 没有生成逐词时间戳",
            "asr 结果覆盖率不足",
            "asr 空",
            "asr 过滤后为空",
            "转写失败",
            "转写结果无法生成句子",
            "没有生成逐词时间戳",
            "asr_incomplete",
        )
    )
    if explicit_asr_failure:
        return "asr_incomplete"
    if (
        "export_open_timeout" in reason
        or ("open_draft" in reason and ("timeout" in reason or "timed out" in reason))
        or "打开剪映草稿超时" in reason
    ):
        return "export_open_timeout"
    if "draft" in reason or "草稿" in reason:
        return "draft_invalid"
    if "quality" in reason or "门禁" in reason:
        return "quality_gate_failed"
    if "export" in reason or "导出" in reason:
        return "export_media_failed"
    if "missing" in reason or "缺少" in reason or "不存在" in reason:
        return "material_missing"
    return "human_decision_required"


class AgentCoordinator:
    def __init__(self, root: Path, store: ClientStore, runtime):
        self.root = root.resolve()
        self.store = store
        self.runtime = runtime

    def _configured_model_profile(self, profile: dict[str, Any]) -> dict[str, Any]:
        """Attach persisted provider endpoints without copying credentials into profiles."""
        configured = copy.deepcopy(profile)
        providers = self.store.provider_configs()

        def attach(spec: Any) -> None:
            if not isinstance(spec, dict):
                return
            provider_id = str(spec.get("provider") or "")
            base_url = str((providers.get(provider_id) or {}).get("base_url") or "").strip()
            if provider_id and base_url and not spec.get("base_url"):
                spec["base_url"] = base_url.rstrip("/")
            attach(spec.get("fallback"))

        attach(configured.get("supervisor"))
        for spec in (configured.get("steps") or {}).values():
            attach(spec)
        return configured

    def submit(
        self,
        message: str,
        video_path: str,
        skill_path: str,
        model_profile_path: str,
        style_path: str,
        manifest_path: str,
        platform: str = "windows",
        mode: str = "production",
        hotwords: dict[str, Any] | None = None,
        edit_spec: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        text = message.strip()
        video = Path(video_path).expanduser().resolve()
        if not video.is_file():
            raise ValueError(f"视频不存在：{video}")
        # A description-only request may omit an explicit Skill. In that case
        # use the configured default Skill; a slash command still takes
        # precedence inside _resolve_skill, and an explicitly selected Skill
        # continues to work alongside the description.
        selected_skill = skill_path or str(self.store.get_setting("default_skill", ""))
        if not selected_skill:
            raise ValueError("请描述剪辑任务或选择一个 Skill")
        skill = self._resolve_skill(text, Path(selected_skill))
        # The Agent composer supports three equivalent request forms:
        # description only (use the selected default Skill), Skill only (the
        # selected Skill or /command is the objective), and both together.
        # Keep a non-empty objective in the persisted plan even for Skill-only
        # submissions so the downstream pipeline and audit trail remain clear.
        if not text:
            text = skill["command"]
        style = load_style_pack(Path(style_path).expanduser().resolve())
        auto_compile_edit_spec = bool(
            style.get("workflow", {}).get("auto_compile_edit_spec", True)
        )
        profile_path = Path(model_profile_path).expanduser().resolve()
        profile = load_model_profile(profile_path)
        agent_settings = {
            "enabled": bool(self.store.get_setting("global_agent_enabled", True)),
            "runtime_id": str(self.store.get_setting("global_agent_runtime", "model_api")),
            "intervention_mode": str(self.store.get_setting("global_agent_intervention", "supervise")),
            "reasoning_effort": str(self.store.get_setting("global_agent_reasoning_effort", "high")),
        }
        session_id = uuid.uuid4().hex
        created = now_iso()
        session = self.store.create_agent_session(
            {
                "id": session_id,
                "created_at": created,
                "updated_at": created,
                "status": "planning",
                "title": video.name,
                "skill_path": str(skill["path"]),
                "model_profile_path": str(profile_path),
                "video_path": str(video),
                "job_id": None,
                "runtime_id": agent_settings["runtime_id"],
                "intervention_mode": agent_settings["intervention_mode"],
                "reasoning_effort": agent_settings["reasoning_effort"],
                "runtime_snapshot": agent_settings,
            }
        )
        self.store.add_agent_message(session_id, "user", text)
        plan = self._create_plan(
            text,
            skill,
            profile,
            agent_settings,
            edit_spec_override=edit_spec,
            auto_compile_edit_spec=auto_compile_edit_spec,
        )
        self.store.add_agent_message(
            session_id,
            "assistant",
            plan["summary"],
            {
                "plan": plan, "skill": skill["command"], "model": profile["supervisor"],
                "global_agent": agent_settings,
            },
        )
        self.store.add_agent_decision(
            session_id,
            "run_pipeline_step",
            "用户目标、Skill 和模型能力已完成预检。Agent 将持续读取步骤证据和历史经验，"
            "并在流水线失败后选择安全恢复、重试或暂停。",
            {"plan": plan, "safe_actions": sorted(SAFE_AGENT_ACTIONS)},
        )
        job = self.runtime.enqueue(
            video,
            platform,
            mode,
            Path(skill["path"]),
            Path(style_path),
            Path(manifest_path),
            profile_path,
            session_id,
            edit_spec=plan["edit_spec"],
            hotwords=hotwords,
        )
        self.store.update_agent_session(session_id, status="executing", job_id=job["id"])
        self.store.add_checkpoint(
            job["id"], "Agent 执行前", 0,
            {
                "plan": plan, "skill": skill, "model_profile": profile,
                "global_agent": agent_settings, "message": text,
            },
        )
        return self.store.get_agent_session(session_id) or session

    def submit_batch(
        self, message: str, items: list[dict[str, Any]], model_profile_path: str,
        style_path: str, manifest_path: str, platform: str = "windows",
        mode: str = "production",
    ) -> dict[str, Any]:
        """Create one Agent session and one independently locked job per material/Skill."""
        if not items:
            raise ValueError("批量 Agent 任务至少需要一个素材")
        normalized = []
        for item in items:
            if not isinstance(item, dict):
                raise ValueError("批量素材项必须是对象")
            video_path = str(item.get("video_path") or "")
            skill_path = str(item.get("skill_path") or "")
            if not video_path or not skill_path:
                raise ValueError("每个素材必须指定 video_path 和 skill_path")
            normalized.append((video_path, skill_path, item.get("edit_spec")))
        first_video = Path(normalized[0][0]).expanduser().resolve()
        session_id = uuid.uuid4().hex
        created = now_iso()
        profile_path = Path(model_profile_path).expanduser().resolve()
        profile = load_model_profile(profile_path)
        style = load_style_pack(Path(style_path).expanduser().resolve())
        auto_compile_edit_spec = bool(
            style.get("workflow", {}).get("auto_compile_edit_spec", True)
        )
        skill_records = [self._resolve_skill(message, Path(skill_path)) for _, skill_path, _ in normalized]
        session = self.store.create_agent_session({
            "id": session_id, "created_at": created, "updated_at": created,
            "status": "planning", "title": f"{first_video.name} 等 {len(normalized)} 个素材",
            "skill_path": json.dumps([item["path"] for item in skill_records], ensure_ascii=False),
            "model_profile_path": str(profile_path), "video_path": json.dumps([video for video, _, _ in normalized], ensure_ascii=False),
            "job_id": None, "runtime_id": str(self.store.get_setting("global_agent_runtime", "model_api")),
            "intervention_mode": str(self.store.get_setting("global_agent_intervention", "supervise")),
            "reasoning_effort": str(self.store.get_setting("global_agent_reasoning_effort", "high")),
            "runtime_snapshot": {"batch": True, "count": len(normalized)},
        })
        batch_message = message.strip() or "按每个素材选择的 Skill 执行"
        self.store.add_agent_message(session_id, "user", batch_message, {"batch_items": normalized})
        plans = []
        jobs = []
        for (video_path, _, item_edit_spec), skill in zip(normalized, skill_records):
            plan = self._create_plan(
                batch_message,
                skill,
                profile,
                {"enabled": True, "runtime_id": session["runtime_id"], "intervention_mode": session["intervention_mode"]},
                edit_spec_override=item_edit_spec,
                auto_compile_edit_spec=auto_compile_edit_spec,
            )
            plans.append({"video_path": video_path, "skill": skill["command"], "plan": plan})
            job = self.runtime.enqueue(
                Path(video_path), platform, mode, Path(skill["path"]), Path(style_path),
                Path(manifest_path), profile_path, session_id,
                edit_spec=plan["edit_spec"],
            )
            jobs.append(job)
        self.store.update_agent_session(session_id, status="executing", job_id=jobs[0]["id"] if jobs else None)
        self.store.add_agent_decision(session_id, "compose_skills", "Agent 已为每个素材锁定对应 Skill、模型快照和独立执行任务。", {"plans": plans})
        return self.store.get_agent_session(session_id) or session

    def review_job_result(
        self, job: dict[str, Any], details: dict[str, Any], exit_code: int, status: str
    ) -> dict[str, Any]:
        """Turn a pipeline result into an auditable decision and a safe next action."""
        session_id = job.get("agent_session_id")
        if not session_id:
            return {"action": "complete_task" if status == "completed" else "pause_task"}
        checkpoint = details.get("checkpoint", {}) if isinstance(details.get("checkpoint"), dict) else {}
        evidence = {
            "job_id": job["id"], "exit_code": exit_code, "status": status,
            "checkpoint": checkpoint, "reason": details.get("reason") or job.get("error"),
        }
        for key in (
            "failure_phase", "process_start_attempts", "windows_error", "runtime_evidence",
        ):
            if key in details:
                evidence[key] = details[key]
        if status == "awaiting_review":
            decision = validate_agent_decision({
                "action": "pause_task",
                "reason": "The edit plan is ready and is waiting for the required pre-export human review.",
                "confidence": 1.0,
            })
            self._record_supervisor_decision(session_id, decision, evidence, [])
            self.store.update_agent_session(session_id, status="awaiting_review")
            return decision
        if status == "completed":
            # A completed run after a queued recovery is the verification
            # phase of the same recovery plan.  Keep it explicit in both the
            # event stream and the supervisor decision instead of collapsing
            # it into an ordinary successful task.
            prior_recoveries = self.store.agent_recovery_attempts(job["id"])
            if prior_recoveries:
                verification = {
                    "phase": "verify",
                    "verified": True,
                    "verified_by": ["pipeline_exit_code_0", "completion_callback"],
                    "recovery_attempts": prior_recoveries,
                }
                self.store.add_task_event(job["id"], "agent_recovery_verified", verification)
            else:
                verification = None
            self.store.resolve_agent_experiences(job["id"], "succeeded")
            decision = validate_agent_decision({
                "action": "complete_task", "reason": "质量门禁通过，导入、剪辑和导出结果已验证。",
                "confidence": 1.0,
            })
            if verification:
                decision["recovery_phase"] = "verify"
                decision["recovery_verification"] = verification
            self.store.add_agent_experience(
                job_id=job["id"], session_id=session_id, skill_id=job.get("skill_id"),
                model_profile_id=job.get("model_profile_id"), failure_code=None,
                action="complete_task", outcome="completed",
                summary="本次素材处理成功；当前 Skill 与模型组合完成了完整流水线。",
                evidence=evidence,
            )
            self._record_supervisor_decision(session_id, decision, evidence, [])
            self.store.update_agent_session(session_id, status="completed")
            return decision

        failure_code = classify_failure(exit_code, details)
        evidence["failure_code"] = failure_code
        child_decisions = details.get("agent_decisions") if isinstance(details.get("agent_decisions"), list) else []
        latest_child_decision = (
            child_decisions[-1].get("decision", {})
            if child_decisions and isinstance(child_decisions[-1], dict)
            else {}
        )
        child_retry_suppressed = bool(latest_child_decision.get("retry_suppressed"))
        evidence["child_retry_suppressed"] = child_retry_suppressed
        if latest_child_decision.get("failure_signature"):
            evidence["failure_signature"] = latest_child_decision["failure_signature"]
        checkpoint_step = int(checkpoint.get("current_step") or job.get("current_step") or 0)
        has_recoverable_checkpoint = checkpoint_step > 0
        evidence["recoverable_checkpoint"] = has_recoverable_checkpoint
        history = self.store.similar_agent_experiences(failure_code, job.get("skill_id"), limit=5)
        attempts = self.store.agent_recovery_attempts(job["id"])
        max_attempts = max(0, int(self.store.get_setting("agent_max_recovery_attempts", 2)))
        recovery_plan = self._build_recovery_plan(
            failure_code, evidence, attempts, max_attempts, has_recoverable_checkpoint
        )
        evidence["recovery_plan"] = recovery_plan
        self._persist_recovery_plan(job, recovery_plan)
        fallback = self._fallback_recovery_decision(
            failure_code, attempts, max_attempts, history, recovery_plan
        )
        decision = self._model_recovery_decision(job, evidence, history, fallback, recovery_plan)
        decision = validate_agent_decision(decision)
        decision["failure_code"] = failure_code
        decision["attempt"] = attempts + 1 if decision["action"] in {"retry_step", "recover_editor"} else attempts
        decision["max_attempts"] = max_attempts

        allowed_by_failure = {
            "editor_cleanup_failed": {"recover_editor", "pause_task"},
            "asr_incomplete": {"retry_step", "switch_step_model", "pause_task"},
            "model_invalid_output": {"retry_step", "switch_step_model", "pause_task"},
            "model_coverage_low": {"retry_step", "switch_step_model", "pause_task"},
            "draft_invalid": {"restore_checkpoint", "retry_step", "pause_task"},
            "export_media_failed": {"pause_task"},
            "export_open_timeout": {"recover_editor", "retry_step", "pause_task"},
            "audio_boundary_failed": {"retry_step", "pause_task"},
            "skill_material_mismatch": {"retry_step", "pause_task"},
        }.get(failure_code, {"pause_task"})
        if decision["action"] not in allowed_by_failure:
            decision = validate_agent_decision({
                "action": "pause_task",
                "reason": f"模型建议的动作不适用于 {failure_code}，已按安全策略暂停并等待人工处理。",
                "confidence": 1.0,
            })
            decision["failure_code"] = failure_code
        if decision["action"] in {"retry_step", "restore_checkpoint"} and not has_recoverable_checkpoint:
            decision = validate_agent_decision({
                "action": "pause_task",
                "reason": "任务尚未进入任何剪辑步骤，没有可恢复的检查点；已停止无效循环重试。",
                "confidence": 1.0,
            })
            decision["failure_code"] = failure_code
        if attempts >= max_attempts and decision["action"] != "pause_task":
            decision = validate_agent_decision({
                "action": "pause_task",
                "reason": f"已达到每任务 {max_attempts} 次自动恢复上限，停止循环并等待人工处理。",
                "confidence": 1.0,
            })
            decision["failure_code"] = failure_code
        # A child-level duplicate signature only suppresses another identical
        # child retry.  It must not suppress a different desktop recovery
        # stage (for example resetting Jianying after export_open_timeout).
        if (
            child_retry_suppressed
            and decision["action"] != "pause_task"
            and recovery_plan.get("stage_index", 0) == 0
            and failure_code not in {"export_open_timeout", "audio_boundary_failed", "skill_material_mismatch"}
        ):
            decision = validate_agent_decision({
                "action": "pause_task",
                "reason": "子流程已确认相同模型、参数和输入重复产生同一错误；停止桌面级检查点嵌套重试。",
                "confidence": 1.0,
            })
            decision["failure_code"] = failure_code
            decision["retry_suppressed"] = True

        decision["recovery_phase"] = "escalate" if decision["action"] == "pause_task" else "recover"
        decision["recovery_plan"] = recovery_plan
        self._record_supervisor_decision(session_id, decision, evidence, history)
        self.store.add_task_event(
            job["id"],
            "agent_recovery_escalated" if decision["action"] == "pause_task" else "agent_recovery_started",
            {
                "phase": decision["recovery_phase"],
                "failure_code": failure_code,
                "action": decision["action"],
                "strategy": recovery_plan.get("strategy"),
                "stage_index": recovery_plan.get("stage_index"),
                "verify": recovery_plan.get("verify"),
            },
        )
        action = decision["action"]
        outcome = "paused"
        if action == "recover_editor":
            self.runtime.recover(job["id"])
            outcome = "recovery_queued"
            self.store.update_agent_session(session_id, status="recovering")
        elif action in {"retry_step", "restore_checkpoint", "switch_step_model"}:
            self.runtime.retry_from_checkpoint(job["id"])
            outcome = "retrying"
            self.store.update_agent_session(session_id, status="recovering")
            if action == "switch_step_model":
                self.store.add_task_event(
                    job["id"],
                    "agent_recovery_model_switch_requested",
                    {
                        "failure_code": failure_code,
                        "strategy": recovery_plan.get("strategy"),
                        "verify": recovery_plan.get("verify"),
                    },
                )
        else:
            self.store.update_agent_session(session_id, status="failed")
        self.store.add_agent_experience(
            job_id=job["id"], session_id=session_id, skill_id=job.get("skill_id"),
            model_profile_id=job.get("model_profile_id"), failure_code=failure_code,
            action=action, outcome=outcome, summary=decision["reason"],
            evidence={**evidence, "similar_cases": len(history), "attempts_before": attempts},
        )
        return decision

    def _build_recovery_plan(
        self,
        failure_code: str,
        evidence: dict[str, Any],
        attempts: int,
        max_attempts: int,
        has_recoverable_checkpoint: bool,
    ) -> dict[str, Any]:
        """Build the deterministic judgment/recovery/verification/escalation plan."""
        policies = RECOVERY_POLICIES.get(failure_code, ())
        if not has_recoverable_checkpoint:
            return {
                "schema_version": 1,
                "phase": "escalate",
                "failure_code": failure_code,
                "stage_index": attempts,
                "action": "pause_task",
                "strategy": "no_recoverable_checkpoint",
                "verify": "none",
                "escalate": "human_review",
                "reason": "没有可恢复的检查点，禁止无上下文重跑。",
            }
        if attempts >= max_attempts or attempts >= len(policies):
            return {
                "schema_version": 1,
                "phase": "escalate",
                "failure_code": failure_code,
                "stage_index": attempts,
                "action": "pause_task",
                "strategy": "recovery_policy_exhausted",
                "verify": "none",
                "escalate": "human_review",
                "reason": "当前失败类型的自动恢复策略已用尽，保留现场并升级。",
            }
        stage = dict(policies[attempts])
        stage.update({
            "schema_version": 1,
            "phase": "judge",
            "failure_code": failure_code,
            "stage_index": attempts,
            "max_attempts": max_attempts,
            "escalate": "next_recovery_stage_or_human_review",
            "evidence_summary": {
                "step": (evidence.get("checkpoint") or {}).get("current_step"),
                "reason": str(evidence.get("reason") or "")[-500:],
            },
        })
        return stage

    @staticmethod
    def _persist_recovery_plan(job: dict[str, Any], plan: dict[str, Any]) -> None:
        raw_task_path = str(job.get("task_path") or "").strip()
        if not raw_task_path:
            return
        task_path = Path(raw_task_path)
        work_dir = task_path / "work"
        try:
            work_dir.mkdir(parents=True, exist_ok=True)
            (work_dir / "recovery_plan.json").write_text(
                json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except OSError:
            # The decision and event are already persisted in SQLite; a plan
            # file is a useful execution hint, not a reason to lose the audit.
            return

    def _fallback_recovery_decision(
        self, failure_code: str, attempts: int, max_attempts: int,
        history: list[dict[str, Any]], recovery_plan: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if recovery_plan and recovery_plan.get("action") == "pause_task":
            return {
                "action": "pause_task",
                "reason": str(recovery_plan.get("reason") or "自动恢复策略已升级。"),
                "confidence": 1.0,
                "recovery_plan": recovery_plan,
            }
        if recovery_plan and recovery_plan.get("action") in SAFE_AGENT_ACTIONS:
            return {
                "action": str(recovery_plan["action"]),
                "reason": str(recovery_plan.get("reason") or "按结构化恢复计划执行。"),
                "confidence": 0.9,
                "recovery_plan": recovery_plan,
            }
        successful_actions = [item["action"] for item in history if item["outcome"] in {"succeeded", "completed"}]
        learned = successful_actions[0] if successful_actions else None
        if attempts >= max_attempts:
            return {"action": "pause_task", "reason": "自动恢复次数已达上限。", "confidence": 1.0}
        if failure_code == "editor_cleanup_failed":
            return {"action": "recover_editor", "reason": "成片已受保护，仅恢复剪映编辑器，不重复导出。", "confidence": 0.98}
        if failure_code == "system_resource_exhausted":
            return {
                "action": "pause_task",
                "reason": (
                    "Windows 在启动 Agent 子进程时报告资源耗尽；该问题属于主机运行环境，"
                    "与当前视频内容无关。保留任务现场，避免重复执行素材流水线。"
                ),
                "confidence": 0.99,
            }
        if failure_code == "export_open_timeout":
            return {
                "action": "pause_task",
                "reason": (
                    "打开剪映草稿超时，当前草稿和剪辑结果已保留；"
                    "该故障需要确认剪映进程和草稿状态，停止自动重复导出。"
                ),
                "confidence": 0.99,
            }
        if failure_code == "export_media_failed":
            return {
                "action": "pause_task",
                "reason": (
                    "剪映导出交互失败，当前草稿和编辑器现场已保留；"
                    "停止检查点嵌套重试，等待人工检查导出界面。"
                ),
                "confidence": 0.98,
            }
        if failure_code in {"asr_incomplete", "model_invalid_output", "model_coverage_low", "draft_invalid"}:
            action = learned if learned in {"retry_step", "restore_checkpoint"} else "retry_step"
            return {
                "action": action,
                "reason": f"{failure_code} 属于可从检查点恢复的问题；参考 {len(history)} 条相似经验后执行受控重试。",
                "confidence": 0.82 if history else 0.72,
            }
        return {
            "action": "pause_task",
            "reason": f"{failure_code} 不适合自动重试，已暂停并保留现场证据。",
            "confidence": 0.95,
        }

    def _model_recovery_decision(
        self, job: dict[str, Any], evidence: dict[str, Any], history: list[dict[str, Any]],
        fallback: dict[str, Any], recovery_plan: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        session = self.store.get_agent_session(str(job.get("agent_session_id"))) or {}
        intervention = session.get("intervention_mode") or self.store.get_setting("global_agent_intervention", "supervise")
        if intervention not in {"supervise", "full"}:
            return fallback
        profile_path = Path(str(job.get("model_snapshot_path") or job.get("model_profile_path") or ""))
        if not profile_path.is_file() or evidence.get("failure_code") in {
            "provider_unavailable", "system_resource_exhausted",
        }:
            return fallback
        prompt = (
            "你是剪辑任务监督 Agent。根据当前失败证据和历史经验选择一个安全动作。"
            "只能输出 JSON：action、reason、confidence。允许动作：retry_step、restore_checkpoint、"
            "recover_editor、pause_task。不得绕过质量门禁，不得删除已验证成片。\n"
            f"当前证据：{json.dumps(evidence, ensure_ascii=False)}\n"
            f"历史相似经验：{json.dumps(history[:5], ensure_ascii=False)}\n"
            f"当前结构化恢复计划（动作不可越级）：{json.dumps(recovery_plan or {}, ensure_ascii=False)}\n"
            f"规则建议：{json.dumps(fallback, ensure_ascii=False)}"
        )
        try:
            profile = self._configured_model_profile(load_model_profile(profile_path))
            raw = ModelRouter(profile).structured_text("supervisor", prompt)
            match = re.search(r"\{[\s\S]*\}", raw)
            if match:
                decision = validate_agent_decision(json.loads(match.group(0)))
                if recovery_plan and decision.get("action") != recovery_plan.get("action"):
                    # The model may explain or rank a strategy, but it cannot
                    # skip the deterministic stage or jump directly to an
                    # unsafe action.  The plan is the policy boundary.
                    decision = {
                        **fallback,
                        "model_recommendation": decision.get("action"),
                        "model_reason": decision.get("reason"),
                    }
                decision["agent_runtime"] = "model_api"
                decision["supervisor_model"] = resolve_role(profile, "supervisor")
                return decision
        except Exception as exc:
            fallback = dict(fallback)
            fallback["reason"] += f" 总控模型暂不可用，采用安全规则判断（{str(exc)[:120]}）。"
            fallback["agent_runtime"] = "model_api_fallback"
            fallback["model_error"] = str(exc)[:240]
        return fallback

    def _record_supervisor_decision(
        self, session_id: str, decision: dict[str, Any], evidence: dict[str, Any],
        history: list[dict[str, Any]],
    ) -> None:
        enriched = {
            **evidence, "confidence": decision.get("confidence"),
            "similar_experiences": [
                {"action": item["action"], "outcome": item["outcome"], "summary": item["summary"]}
                for item in history[:5]
            ],
        }
        self.store.add_agent_decision(session_id, decision["action"], decision["reason"], enriched)
        action_labels = {
            "retry_step": "从最近检查点重试", "restore_checkpoint": "恢复检查点后重试",
            "recover_editor": "仅恢复剪映编辑器", "pause_task": "暂停并等待人工处理",
            "complete_task": "确认任务完成", "switch_step_model": "切换步骤模型后重试",
        }
        phase_labels = {
            "judge": "判断", "recover": "恢复", "verify": "验证", "escalate": "升级",
        }
        self.store.add_agent_message(
            session_id, "assistant",
            f"监督闭环·{phase_labels.get(str(decision.get('recovery_phase') or 'judge'), '判断')}："
            f"{action_labels.get(decision['action'], decision['action'])}\n"
            f"原因：{decision['reason']}\n"
            f"置信度：{float(decision.get('confidence', 0)):.0%}；参考相似经验 {len(history)} 条。",
            {"decision": decision, "evidence": evidence, "experience_count": len(history)},
        )

    def _resolve_skill(self, message: str, fallback: Path) -> dict[str, Any]:
        skills = discover_skill_packages(
            self.root / "skills", self.root / "config/skills",
            self.runtime.data_dir / "skills", self.store.skill_states(),
        )
        command_match = re.search(r"/(?:[a-zA-Z0-9][a-zA-Z0-9-]*)", message)
        if command_match:
            command = command_match.group(0).lower()
            match = next((item for item in skills if item["command"] == command), None)
            if not match:
                raise ValueError(f"未安装或未启用 Skill：{command}")
            if not match.get("enabled", True):
                raise ValueError(f"Skill 已禁用：{command}")
            self.store.set_skill_state(match["id"], increment_use=True)
            return match
        fallback_resolved = fallback.expanduser().resolve()
        match = next((item for item in skills if Path(item["path"]) == fallback_resolved), None)
        if match:
            if not match.get("enabled", True):
                raise ValueError(f"Skill 已禁用：{match['command']}")
            self.store.set_skill_state(match["id"], increment_use=True)
            return match
        data = load_skill(fallback_resolved)
        current = next((item for item in skills if item["id"] == data["skill_id"]), None)
        if current:
            if not current.get("enabled", True):
                raise ValueError(f"Skill 已禁用：{current['command']}")
            self.store.set_skill_state(current["id"], increment_use=True)
            return current
        return {
            "id": data["skill_id"], "name": data["name"], "command": "/" + data["skill_id"],
            "path": str(fallback_resolved), "duration": data["duration"],
            "required_categories": [item["label"] for item in data["categories"] if item.get("required")],
        }

    def _create_plan(
        self, message: str, skill: dict[str, Any], profile: dict[str, Any],
        agent_settings: dict[str, Any] | None = None,
        edit_spec_override: dict[str, Any] | None = None,
        auto_compile_edit_spec: bool = True,
    ) -> dict[str, Any]:
        if edit_spec_override is not None:
            edit_spec = validate_edit_spec(edit_spec_override)
        elif auto_compile_edit_spec:
            edit_spec = validate_edit_spec(compile_edit_spec(message, skill["path"]))
        else:
            # Some editing styles are complete, tested workflows whose Skill
            # must remain authoritative.  Do not let a generic task message
            # compile a second, base-Skill EditSpec that silently narrows the
            # candidate pool.  Explicit review corrections still arrive via
            # edit_spec_override and therefore remain supported.
            edit_spec = None
        human_review_context = self._human_review_context(skill)
        deterministic = {
            "objective": message,
            "edit_spec": edit_spec,
            "skill": skill["command"],
            "required_categories": skill.get("required_categories", []),
            "target_duration_seconds": skill.get("duration", {}).get("target_seconds"),
            "steps": [
                "分析素材并建立检查点",
                "转写音频并对齐时间戳",
                "按 Skill 分类和生成可追溯时间线",
                "构建并验证剪映草稿",
                "导出成片并恢复编辑器",
                "运行音视频与内容质量门禁",
            ],
            "supervisor": resolve_role(profile, "supervisor"),
            "global_agent": dict(agent_settings or {}),
            "human_review_context": human_review_context,
        }
        # Live planning is opt-in because it consumes API quota. The safe deterministic
        # plan remains the fallback and keeps preview/prepare mode fully functional.
        settings = agent_settings or {}
        runtime_id = settings.get("runtime_id", "model_api")
        intervention = settings.get("intervention_mode", "supervise")
        use_external_runtime = (
            settings.get("enabled", True)
            and runtime_id in {"codex", "claude_code"}
            and intervention in {"planning", "supervise", "full"}
        )
        use_model_api = (
            settings.get("enabled", True)
            and settings.get("runtime_id", "model_api") == "model_api"
            and settings.get("intervention_mode", "supervise") in {"planning", "supervise", "full"}
        )
        if use_external_runtime:
            try:
                proposal = self._external_plan(runtime_id, message, skill, settings)
                if isinstance(proposal.get("steps"), list):
                    deterministic["steps"] = [str(item) for item in proposal["steps"][:12]]
                deterministic["risks"] = [str(item) for item in proposal.get("risks", [])[:8]]
                deterministic["external_runtime_used"] = runtime_id
            except Exception as exc:
                deterministic["planning_fallback"] = f"{runtime_id}: {exc}"
        elif profile.get("live_planning") or use_model_api:
            prompt = (
                "你是视频剪辑总控 Agent。只能输出 JSON 对象，字段为 summary、steps、risks。"
                "不得请求任意命令或绕过质量门禁。\n"
                f"用户目标：{message}\nSkill：{json.dumps(skill, ensure_ascii=False)}"
            )
            try:
                configured_profile = self._configured_model_profile(profile)
                prompt += "\nHuman review history (JSON): " + json.dumps(human_review_context, ensure_ascii=False)
                raw = ModelRouter(configured_profile).structured_text("supervisor", prompt)
                match = re.search(r"\{[\s\S]*\}", raw)
                if match:
                    proposal = json.loads(match.group(0))
                    if isinstance(proposal.get("steps"), list):
                        deterministic["steps"] = [str(item) for item in proposal["steps"][:12]]
                    deterministic["risks"] = [str(item) for item in proposal.get("risks", [])[:8]]
                    deterministic["model_api_used"] = True
                    deterministic["supervisor_model"] = resolve_role(configured_profile, "supervisor")
            except Exception as exc:
                deterministic["planning_fallback"] = str(exc)
                deterministic["model_api_used"] = False
        deterministic["summary"] = (
            f"已引用 {skill['command']}，全局 Agent 为 "
            f"{settings.get('runtime_id', 'model_api')} / {settings.get('intervention_mode', 'supervise')}，总控模型为 "
            f"{profile['supervisor']['provider']} / {profile['supervisor']['model']}。"
            f"Agent 将监视转写、选片、草稿、导出和质量门禁；发现可恢复错误时按受控策略重试。"
        )
        return deterministic

    def _human_review_context(self, skill: dict[str, Any]) -> dict[str, Any]:
        """Expose bounded, explainable human preferences to the planning Agent."""
        try:
            tasks_dir = getattr(self.runtime, "tasks_dir", None) or getattr(self.runtime, "data_dir")
            feedback = FeedbackStore(Path(tasks_dir) / "knowledge.db")
            skill_id = str(skill.get("id") or skill.get("skill_id") or "") or None
            calibration = feedback.feedback_calibration(skill_id, limit=100)
            return {
                "sample_count": int(calibration.get("sample_count") or 0),
                "status_counts": calibration.get("status_counts", {}),
                "reason_counts": calibration.get("reason_counts", {}),
                "start_phrases": calibration.get("start_phrases", [])[:12],
                "end_phrases": calibration.get("end_phrases", [])[:12],
                "subtitle_correction_count": int(calibration.get("subtitle_correction_count") or 0),
                "subtitle_corrections": calibration.get("subtitle_corrections", [])[:20],
                "learned_subtitle_corrections": calibration.get("learned_subtitle_corrections", [])[:20],
                "confidence": calibration.get("confidence"),
            }
        except Exception:
            return {"sample_count": 0, "status_counts": {}, "reason_counts": {}}

    def _external_plan(
        self, runtime_id: str, message: str, skill: dict[str, Any], settings: dict[str, Any]
    ) -> dict[str, Any]:
        executable_name = "codex" if runtime_id == "codex" else "claude"
        executable = shutil.which(executable_name)
        if not executable:
            raise RuntimeError(f"未找到 {executable_name} 可执行文件")
        prompt = (
            "你是视频剪辑全局总控 Agent。只做规划和风险分析，不能执行命令、删除文件、"
            "控制鼠标或绕过质量门禁。只输出一个 JSON 对象，字段为 summary、steps、risks。\n"
            f"介入级别：{settings.get('intervention_mode')}\n"
            f"推理强度：{settings.get('reasoning_effort')}\n"
            f"用户目标：{message}\nSkill：{json.dumps(skill, ensure_ascii=False)}"
        )
        if runtime_id == "codex":
            command = [
                executable, "exec", "--skip-git-repo-check", "--sandbox", "read-only",
                "--json", prompt,
            ]
        else:
            command = [executable, "-p", prompt, "--output-format", "json"]
        result = subprocess.run(
            command, cwd=self.root, capture_output=True, text=True, timeout=180,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if result.returncode:
            raise RuntimeError((result.stderr or result.stdout).strip()[-1000:] or "外部 Agent 调用失败")
        return self._extract_plan_json(result.stdout)

    @staticmethod
    def _extract_plan_json(output: str) -> dict[str, Any]:
        try:
            direct = json.loads(output)
            if isinstance(direct, dict):
                if isinstance(direct.get("result"), str):
                    output = direct["result"]
                elif isinstance(direct.get("content"), str):
                    output = direct["content"]
                else:
                    return direct
        except json.JSONDecodeError:
            pass
        candidates = re.findall(r"\{[\s\S]*?\}", output)
        for raw in reversed(candidates):
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict) and isinstance(parsed.get("steps"), list):
                return parsed
        raise RuntimeError("外部 Agent 未返回有效规划 JSON")
