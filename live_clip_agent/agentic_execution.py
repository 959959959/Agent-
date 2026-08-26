"""Agent-owned execution policy for stepwise editing and quality recovery."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .model_runtime import ModelRouter
from .recut import REPAIR_ACTIONS, repair_actions
from .execution_graph import (
    apply_graph_patch,
    default_execution_graph,
    next_pending_node,
    sanitize_parameters,
    validate_execution_graph,
)


STEP_SEQUENCE = [
    (1, "导入视频"), (2, "分离音频"), (3, "ASR 文本与时间戳对齐"),
    (4, "选片、切割和排序"), (5, "淡入淡出"), (6, "画面匹配"),
    (7, "字幕校正"), (8, "转场特效"), (10, "添加 BGM"),
    (11, "水印策略"), (12, "字体样式"), (9, "花字和音效"),
]


class AgentExecutionController:
    """Makes and persists the next decision after every editing tool call."""

    def __init__(
        self, profile: dict[str, Any] | None, task, context_path: Path | None = None,
        max_step_retries: int = 2,
    ):
        self.profile = profile
        self.task = task
        self.max_step_retries = max(0, min(int(max_step_retries), 3))
        self.context = self._load_context(context_path)

    def load_graph(self) -> dict[str, Any]:
        try:
            return self.task.execution_graph()
        except Exception:
            return default_execution_graph()

    def decide_graph(self, *, source: dict[str, Any], skill: dict[str, Any], graph: dict[str, Any]) -> dict[str, Any]:
        """Let the Agent change the executable plan before and during a task."""
        graph = validate_execution_graph(graph)
        fallback = {"order": [node["id"] for node in graph["nodes"]], "nodes": [], "parameters": {}}
        prompt = (
            "你是视频剪辑客户端的执行 Agent。你拥有已注册的剪辑工具，但只能输出结构化执行图修改，"
            "不能调用任意 Shell、鼠标或绕过质量门禁。可修改工具顺序、禁用可选工具和参数。"
            "必需工具不能禁用，工具依赖必须满足。只输出 JSON：order、nodes、parameters、reason、confidence。\n"
            f"素材上下文：{json.dumps(source, ensure_ascii=False)[:5000]}\n"
            f"Skill：{json.dumps(skill, ensure_ascii=False)[:7000]}\n"
            f"当前执行图：{json.dumps(graph, ensure_ascii=False)[:9000]}\n"
            f"历史经验：{json.dumps(self.context.get('experience', {}), ensure_ascii=False)[:9000]}\n"
            f"默认建议：{json.dumps(fallback, ensure_ascii=False)}"
        )
        result = self._ask_agent(prompt, {**fallback, "reason": "采用当前执行图", "confidence": 0.7})
        try:
            patched = apply_graph_patch(graph, result)
        except Exception as exc:
            patched = graph
            result = {"order": [node["id"] for node in graph["nodes"]], "nodes": [], "parameters": {},
                      "reason": f"Agent 图修改不符合依赖约束，保留当前图：{exc}", "confidence": 1.0}
        self.task.update_execution_graph(patched, reason=str(result.get("reason", "Agent 更新执行图")))
        decision = {**result, "action": "modify_execution_graph", "execution_graph": patched}
        self.task.agent_decision(decision, evidence={"source": source, "skill_id": skill.get("skill_id")})
        return decision

    def next_node(self) -> dict[str, Any] | None:
        return next_pending_node(self.load_graph())

    def mark_node(self, tool: str, *, status: str, evidence: dict[str, Any] | None = None) -> dict[str, Any]:
        graph = self.load_graph()
        for node in graph["nodes"]:
            if node["id"] == tool:
                node["status"] = status
                if status == "running":
                    node["attempts"] += 1
                break
        graph["revision"] += 1
        graph = validate_execution_graph(graph)
        self.task.update_execution_graph(graph, reason=f"{tool}:{status}")
        self.task.agent_decision(
            {"action": "run_editing_tool", "tool": tool, "status": status},
            evidence=evidence or {},
        )
        return graph

    @staticmethod
    def _load_context(path: Path | None) -> dict[str, Any]:
        if not path or not path.is_file():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def decide_step(
        self, step: int, name: str, *, success: bool, attempt: int,
        evidence: dict[str, Any], parameters: dict[str, Any],
    ) -> dict[str, Any]:
        fallback = {
            "action": "continue" if success else (
                "retry_step" if attempt < self.max_step_retries else "pause_task"
            ),
            "reason": (
                f"步骤 {step} 的草稿证据验证通过，继续下一步。" if success else
                f"步骤 {step} 执行失败，保留检查点并进行第 {attempt + 1} 次受控重试。"
                if attempt < self.max_step_retries else
                f"步骤 {step} 已达到自动重试上限，暂停并保留失败现场。"
            ),
            "confidence": 0.9 if success else 0.78,
            "parameter_updates": {},
        }
        prompt = (
            "你是整个视频剪辑客户端的执行 Agent。你刚调用了一个确定性剪辑工具，现在必须决定下一动作。"
            "只输出 JSON：action、reason、confidence、parameter_updates。"
            "action 只能是 continue、retry_step、modify_parameters、pause_task。"
            "parameter_updates 只能使用已注册参数范围，不得伪造成功或绕过证据验证。\n"
            f"步骤：{step} {name}\n成功：{success}\n尝试次数：{attempt}\n"
            f"当前参数：{json.dumps(parameters, ensure_ascii=False)}\n"
            f"执行证据：{json.dumps(evidence, ensure_ascii=False)}\n"
            f"历史经验：{json.dumps(self.context.get('experience', {}), ensure_ascii=False)[:6000]}\n"
            f"安全规则建议：{json.dumps(fallback, ensure_ascii=False)}"
        )
        decision = self._ask_agent(prompt, fallback)
        allowed = {"continue", "retry_step", "modify_parameters", "pause_task"}
        if decision.get("action") not in allowed:
            decision = fallback
        if not success and decision["action"] == "continue":
            decision = fallback
        updates = decision.get("parameter_updates")
        clean_updates = sanitize_parameters(updates if isinstance(updates, dict) else {})
        decision["parameter_updates"] = clean_updates
        decision.update({"step": step, "step_name": name, "attempt": attempt, "success": success})
        self.task.agent_decision(decision, evidence=evidence)
        return decision

    def decide_quality(
        self, report: dict[str, Any], round_number: int, max_rounds: int
    ) -> dict[str, Any]:
        if report.get("passed"):
            decision = {
                "action": "complete_task", "repair_actions": [],
                "reason": "所有质量门禁均有通过证据，确认成片完成。", "confidence": 1.0,
                "quality_round": round_number,
            }
            self.task.agent_decision(decision, evidence={"quality_report": report})
            return decision
        safe_repairs = repair_actions(report)
        fallback_action = "recut" if round_number < max_rounds and safe_repairs != ["stop_and_report"] else "pause_task"
        fallback = {
            "action": fallback_action,
            "repair_actions": safe_repairs if fallback_action == "recut" else [],
            "reason": (
                f"质量门禁未通过，针对失败项执行第 {round_number + 1} 轮受控重剪。"
                if fallback_action == "recut" else
                "质量门禁没有可安全自动修复的路径或已达到重剪上限，暂停并保留报告。"
            ),
            "confidence": 0.88,
        }
        prompt = (
            "你是负责剪映成片质量的执行 Agent。依据门禁证据决定重剪或暂停。"
            "只输出 JSON：action、repair_actions、reason、confidence。action 只能是 recut 或 pause_task。"
            f"允许的修复动作：{json.dumps(sorted(set(REPAIR_ACTIONS.values())), ensure_ascii=False)}。"
            "不能把失败门禁改成通过。\n"
            f"当前轮次：{round_number}/{max_rounds}\n报告：{json.dumps(report, ensure_ascii=False)[:9000]}\n"
            f"历史经验：{json.dumps(self.context.get('experience', {}), ensure_ascii=False)[:5000]}\n"
            f"规则建议：{json.dumps(fallback, ensure_ascii=False)}"
        )
        decision = self._ask_agent(prompt, fallback)
        allowed_repairs = set(REPAIR_ACTIONS.values())
        actions = decision.get("repair_actions", [])
        decision["repair_actions"] = [str(item) for item in actions if str(item) in allowed_repairs]
        if decision.get("action") not in {"recut", "pause_task"}:
            decision = fallback
        if decision["action"] == "recut" and (round_number >= max_rounds or not decision["repair_actions"]):
            decision = fallback
        decision["quality_round"] = round_number
        self.task.agent_decision(decision, evidence={"quality_report": report})
        return decision

    def _ask_agent(self, prompt: str, fallback: dict[str, Any]) -> dict[str, Any]:
        runtime_id = str(self.context.get("runtime", {}).get("runtime_id", "model_api"))
        try:
            if runtime_id in {"codex", "claude_code"}:
                try:
                    raw = self._ask_external(runtime_id, prompt)
                except (OSError, RuntimeError) as external_error:
                    if not self.profile:
                        raise
                    # Microsoft Store app aliases can be discoverable through
                    # PATH while still rejecting direct CreateProcess with
                    # WinError 5. The configured model profile is the safe,
                    # equivalent supervisor fallback for that condition.
                    raw = ModelRouter(self.profile).structured_text("supervisor", prompt)
                    runtime_id = f"model_api_fallback:{runtime_id}"
            elif runtime_id == "deepseek_harness" and self.profile:
                # The first rollout intentionally uses Harness for planning only.
                # Per-step decisions keep the proven model router until a
                # persistent Windows-safe Harness transport has been validated.
                raw = ModelRouter(self.profile).structured_text("supervisor", prompt)
                runtime_id = "model_api:deepseek_harness_planning_canary"
            elif self.profile:
                raw = ModelRouter(self.profile).structured_text("supervisor", prompt)
            else:
                return dict(fallback)
            match = re.search(r"\{[\s\S]*\}", raw)
            parsed = json.loads(match.group(0) if match else raw)
            if isinstance(parsed, dict) and parsed.get("reason"):
                parsed["confidence"] = min(1.0, max(0.0, float(parsed.get("confidence", 0.5))))
                parsed["agent_runtime"] = runtime_id
                return parsed
        except Exception as exc:
            safe = dict(fallback)
            safe["reason"] += f" Agent Runtime 暂不可用，采用本地安全经验策略（{str(exc)[:120]}）。"
            safe["agent_runtime"] = "safe_fallback"
            return safe
        return dict(fallback)

    @staticmethod
    def _ask_external(runtime_id: str, prompt: str) -> str:
        executable_name = "codex" if runtime_id == "codex" else "claude"
        executable = shutil.which(executable_name)
        if not executable:
            raise RuntimeError(f"未找到 {executable_name}")
        command = (
            [executable, "exec", "--skip-git-repo-check", "--sandbox", "read-only", "--json", prompt]
            if runtime_id == "codex" else
            [executable, "-p", prompt, "--output-format", "json"]
        )
        result = subprocess.run(command, capture_output=True, text=True, timeout=180)
        if result.returncode:
            raise RuntimeError((result.stderr or result.stdout)[-1000:])
        return result.stdout
