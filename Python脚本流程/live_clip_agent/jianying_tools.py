"""Auditable tool capabilities exposed to the client Agent."""

from __future__ import annotations

from typing import Any

from .execution_graph import registered_tool_manifest


CLIENT_AGENT_TOOLS: dict[str, dict[str, Any]] = {
    "inspect_source": {"mutates": False, "description": "读取素材元数据和历史经验"},
    "compose_skills": {"mutates": False, "description": "为一个或多个素材选择或组合 Skill"},
    "modify_execution_graph": {"mutates": True, "description": "修改待执行步骤、顺序和参数"},
    "run_editing_tool": {"mutates": True, "description": "调用一个已注册剪辑步骤"},
    "inspect_draft": {"mutates": False, "description": "验证草稿结构与证据"},
    "restore_draft_checkpoint": {"mutates": True, "description": "恢复失败步骤前的草稿版本"},
    "open_draft": {"mutates": True, "description": "在剪映中打开锁定草稿"},
    "export_video": {"mutates": True, "description": "操作剪映导出锁定草稿"},
    "recover_editor": {"mutates": True, "description": "只恢复剪映收尾，不重复渲染"},
    "run_quality_gates": {"mutates": False, "description": "运行内容、字幕、音视频和追溯门禁"},
    "modify_quality_policy": {"mutates": True, "description": "在 Skill 安全边界内调整门禁阈值"},
    "recut": {"mutates": True, "description": "依据失败门禁定向修改草稿"},
    "switch_step_model": {"mutates": True, "description": "为待执行模型步骤选择兼容模型"},
    "pause_task": {"mutates": True, "description": "安全暂停并保留现场"},
    "complete_task": {"mutates": True, "description": "仅在全部强制门禁通过后完成任务"},
}


def agent_tool_manifest() -> dict[str, Any]:
    return {
        "client_tools": [{"id": key, **value} for key, value in CLIENT_AGENT_TOOLS.items()],
        "editing_tools": registered_tool_manifest(),
        "constraints": {
            "arbitrary_shell": False,
            "arbitrary_mouse": False,
            "quality_gate_bypass": False,
            "overwrite_verified_output": False,
            "automatic_purchase": False,
        },
    }
