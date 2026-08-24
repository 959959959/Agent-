"""Agent-owned, persistent execution graph for the editing client."""

from __future__ import annotations

import copy
from typing import Any


EDITING_TOOLS: dict[str, dict[str, Any]] = {
    "import_video": {"step": 1, "name": "导入视频", "required": True},
    "separate_audio": {"step": 2, "name": "分离音频", "required": True},
    "align_asr": {"step": 3, "name": "ASR 文本与时间戳对齐", "required": True},
    "select_and_sort": {"step": 4, "name": "选片、切割和排序", "required": True},
    "fade": {"step": 5, "name": "淡入淡出", "required": False},
    "visual_match": {"step": 6, "name": "画面匹配", "required": False},
    "subtitles": {"step": 7, "name": "字幕校正", "required": True},
    "transitions": {"step": 8, "name": "转场特效", "required": False},
    "bgm": {"step": 10, "name": "添加 BGM", "required": False},
    "watermark": {"step": 11, "name": "水印策略", "required": False},
    # Subtitle highlighting is part of the deliverable contract. Keep it
    # required so an Agent graph cannot silently omit the user's requested
    # highlighted captions.
    "font_style": {"step": 12, "name": "字体样式", "required": True},
    "flower_text_sfx": {"step": 9, "name": "花字和音效", "required": False},
}

TOOL_DEPENDENCIES = {
    "separate_audio": {"import_video"},
    "align_asr": {"separate_audio"},
    "select_and_sort": {"align_asr"},
    "fade": {"select_and_sort"},
    "visual_match": {"select_and_sort"},
    "subtitles": {"select_and_sort"},
    "transitions": {"select_and_sort"},
    "bgm": {"select_and_sort"},
    "watermark": {"select_and_sort"},
    # Flower/SFX writes additional text materials. Run font styling after it
    # so the final draft always has highlighted subtitles.
    "font_style": {"subtitles", "flower_text_sfx"},
    "flower_text_sfx": {"select_and_sort"},
}

DEFAULT_TOOL_ORDER = [
    "import_video", "separate_audio", "align_asr", "select_and_sort", "fade",
    "visual_match", "subtitles", "transitions", "bgm", "watermark",
    "flower_text_sfx", "font_style",
]
PARAMETER_RULES = {
    "bgm_level": (0, 10),
    # 86400 is only a compatibility ceiling for clients that require a
    # numeric value. Product logic treats 8 seconds as the sole hard bound.
    "max_duration_seconds": (8, 86400),
    "target_duration_seconds": (8, 86400),
    "max_transitions": (0, 20),
    "max_flower_texts": (0, 30),
    "subtitle_max_chars": (6, 40),
}


def registered_tool_manifest() -> list[dict[str, Any]]:
    return [
        {"id": tool, **spec, "dependencies": sorted(TOOL_DEPENDENCIES.get(tool, set()))}
        for tool, spec in EDITING_TOOLS.items()
    ]


def default_execution_graph(parameters: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "revision": 1,
        "parameters": sanitize_parameters(parameters or {"bgm_level": 10}),
        "nodes": [
            {
                "id": tool,
                "tool": tool,
                "step": EDITING_TOOLS[tool]["step"],
                "name": EDITING_TOOLS[tool]["name"],
                "required": EDITING_TOOLS[tool]["required"],
                "enabled": True,
                "status": "pending",
                "attempts": 0,
                "parameters": {},
            }
            for tool in DEFAULT_TOOL_ORDER
        ],
    }


def sanitize_parameters(parameters: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, limits in PARAMETER_RULES.items():
        if key not in parameters:
            continue
        try:
            value = int(parameters[key])
        except (TypeError, ValueError):
            continue
        result[key] = min(limits[1], max(limits[0], value))
    if "watermark_enabled" in parameters:
        result["watermark_enabled"] = bool(parameters["watermark_enabled"])
    if "style_pack_id" in parameters and str(parameters["style_pack_id"]).strip():
        result["style_pack_id"] = str(parameters["style_pack_id"]).strip()[:120]
    return result


def validate_execution_graph(graph: dict[str, Any]) -> dict[str, Any]:
    checked = copy.deepcopy(graph)
    nodes = checked.get("nodes")
    if not isinstance(nodes, list) or not nodes:
        raise ValueError("Agent 执行图必须包含节点")
    seen: set[str] = set()
    normalized = []
    for raw in nodes:
        if not isinstance(raw, dict):
            raise ValueError("Agent 执行图节点必须是对象")
        tool = str(raw.get("tool") or raw.get("id") or "")
        if tool not in EDITING_TOOLS or tool in seen:
            raise ValueError(f"Agent 执行图包含未知或重复工具：{tool}")
        seen.add(tool)
        spec = EDITING_TOOLS[tool]
        enabled = bool(raw.get("enabled", True))
        status = str(raw.get("status", "pending"))
        if status not in {"pending", "running", "completed", "failed", "skipped"}:
            status = "pending"
        # Graphs persisted before subtitle styling became a hard requirement
        # may still carry font_style=false/skipped. Migrate those graphs so a
        # resumed task receives the same final-caption guarantee as new tasks.
        if spec["required"] and not enabled:
            if tool != "font_style":
                raise ValueError(f"必需工具不能禁用：{tool}")
            enabled = True
            if status == "skipped":
                status = "pending"
        normalized.append({
            "id": tool, "tool": tool, "step": spec["step"], "name": spec["name"],
            "required": spec["required"], "enabled": enabled, "status": status,
            "attempts": max(0, int(raw.get("attempts", 0))),
            "parameters": sanitize_parameters(raw.get("parameters") or {}),
        })
    missing_required = [tool for tool, spec in EDITING_TOOLS.items() if spec["required"] and tool not in seen]
    if missing_required:
        raise ValueError("Agent 执行图缺少必需工具：" + ", ".join(missing_required))
    positions = {node["tool"]: index for index, node in enumerate(normalized)}
    for node in normalized:
        if not node["enabled"]:
            continue
        for dependency in TOOL_DEPENDENCIES.get(node["tool"], set()):
            if dependency not in positions or positions[dependency] >= positions[node["tool"]]:
                raise ValueError(f"工具依赖顺序无效：{dependency} 必须先于 {node['tool']}")
    checked["nodes"] = normalized
    checked["parameters"] = sanitize_parameters(checked.get("parameters") or {})
    checked["schema_version"] = 1
    checked["revision"] = max(1, int(checked.get("revision", 1)))
    return checked


def apply_graph_patch(graph: dict[str, Any], patch: dict[str, Any] | None) -> dict[str, Any]:
    if not patch:
        return validate_execution_graph(graph)
    candidate = copy.deepcopy(graph)
    candidate["parameters"].update(sanitize_parameters(patch.get("parameters") or {}))
    by_id = {node["id"]: node for node in candidate["nodes"]}
    for update in patch.get("nodes", []) if isinstance(patch.get("nodes"), list) else []:
        if not isinstance(update, dict) or str(update.get("id")) not in by_id:
            continue
        node = by_id[str(update["id"])]
        if "enabled" in update and not node["required"]:
            node["enabled"] = bool(update["enabled"])
            if not node["enabled"] and node["status"] == "pending":
                node["status"] = "skipped"
        node["parameters"].update(sanitize_parameters(update.get("parameters") or {}))
    order = patch.get("order")
    if isinstance(order, list):
        requested = [str(item) for item in order if str(item) in by_id]
        tail = [node["id"] for node in candidate["nodes"] if node["id"] not in requested]
        candidate["nodes"] = [by_id[item] for item in requested + tail]
    candidate["revision"] = int(candidate.get("revision", 1)) + 1
    return validate_execution_graph(candidate)


def next_pending_node(graph: dict[str, Any]) -> dict[str, Any] | None:
    # A disabled optional tool is persisted as ``skipped``.  Downstream tools
    # must treat that terminal state as dependency satisfaction; otherwise a
    # required node (notably font_style after disabled flower_text_sfx) stays
    # pending forever and the pipeline incorrectly proceeds to export.
    completed = {
        node["id"]
        for node in graph["nodes"]
        if node["status"] in {"completed", "skipped"}
    }
    for node in graph["nodes"]:
        if not node["enabled"] or node["status"] in {"completed", "skipped"}:
            continue
        dependencies = TOOL_DEPENDENCIES.get(node["tool"], set())
        if dependencies.issubset(completed):
            return node
    return None
