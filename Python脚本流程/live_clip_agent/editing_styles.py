"""Compose a selectable editing style with a business Skill.

Style packs originally described only visual colors and fonts.  Windows
production steps, however, are driven by the locked Skill snapshot.  A style
may therefore carry a bounded ``workflow.skill_overrides`` object.  The
overrides are merged into the per-task snapshot only; source Skills remain
immutable and other styles keep their existing behaviour.
"""

from __future__ import annotations

import copy
from typing import Any


def compose_editing_style(
    skill: dict[str, Any], style_pack: dict[str, Any]
) -> dict[str, Any]:
    """Return the effective task Skill for ``style_pack``.

    Lists intentionally replace the base list.  Category order and keyword
    sets are part of an editing style's contract and must not be appended to a
    different style accidentally.
    """
    result = copy.deepcopy(skill)
    workflow = style_pack.get("workflow")
    if not isinstance(workflow, dict):
        return result
    style_id = str(style_pack.get("style_pack_id") or "").strip()
    applied = result.get("editing_style")
    same_style_snapshot = bool(
        isinstance(applied, dict) and applied.get("style_pack_id") == style_id
    )
    # Review regeneration starts from the previous task's immutable effective
    # Skill.  Only the explicitly declared bounded upgrade is allowed to cross
    # that version boundary; applying the complete current style would silently
    # replace selection, ranking and packaging decisions that the user did not
    # ask to change.
    base_skill_id = str(
        applied.get("base_skill_id")
        if isinstance(applied, dict) and applied.get("base_skill_id")
        else skill.get("skill_id") or ""
    )
    overrides = workflow.get(
        "snapshot_upgrade_overrides" if same_style_snapshot else "skill_overrides"
    )
    if same_style_snapshot and not isinstance(overrides, dict):
        return result
    if isinstance(overrides, dict):
        result = _deep_merge(result, overrides)
    result["editing_style"] = {
        "style_pack_id": style_id,
        "name": str(style_pack.get("name") or style_id),
        "workflow_version": str(workflow.get("version") or style_pack.get("version") or "1"),
        "base_skill_id": base_skill_id,
        "open_editor_between_steps": False,
    }
    return result


def _deep_merge(base: Any, override: Any) -> Any:
    if not isinstance(base, dict) or not isinstance(override, dict):
        return copy.deepcopy(override)
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged
