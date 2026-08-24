"""Validated client-side rollout policy for review automation."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from typing import Any


DEFAULT_REVIEW_POLICY = {
    "mode": "calibration",
    "auto_continue_threshold": 0.92,
    "review_threshold": 0.75,
    "audit_sample_rate": 1.0,
    "max_auto_share": 0.0,
    "min_feedback_samples": 30,
    "min_samples_per_scenario": 3,
    "critical_error_tolerance": 0,
    "fallback_mode": "calibration",
}


def validate_review_policy(value: dict[str, Any] | None) -> dict[str, Any]:
    raw = {**DEFAULT_REVIEW_POLICY, **(value or {})}
    mode = str(raw.get("mode") or "calibration")
    if mode not in {"calibration", "selective", "automatic"}:
        raise ValueError("审核模式必须是 calibration、selective 或 automatic")
    auto_threshold = _rate(raw.get("auto_continue_threshold"), "自动通过阈值")
    review_threshold = _rate(raw.get("review_threshold"), "人工审核阈值")
    if review_threshold > auto_threshold:
        raise ValueError("人工审核阈值不能高于自动通过阈值")
    result = {
        "mode": mode,
        "auto_continue_threshold": auto_threshold,
        "review_threshold": review_threshold,
        "audit_sample_rate": _rate(raw.get("audit_sample_rate"), "抽检率"),
        "max_auto_share": _rate(raw.get("max_auto_share"), "自动放量比例"),
        "min_feedback_samples": _non_negative_int(raw.get("min_feedback_samples"), "最低反馈样本数"),
        "min_samples_per_scenario": _non_negative_int(raw.get("min_samples_per_scenario"), "场景最低样本数"),
        "critical_error_tolerance": _non_negative_int(raw.get("critical_error_tolerance"), "关键错误容忍数"),
        "fallback_mode": str(raw.get("fallback_mode") or "calibration"),
    }
    if result["fallback_mode"] not in {"calibration", "selective"}:
        raise ValueError("回退模式必须是 calibration 或 selective")
    if mode == "calibration":
        result["max_auto_share"] = 0.0
        result["audit_sample_rate"] = 1.0
    return result


def apply_review_policy(
    skill: dict[str, Any], policy: dict[str, Any] | None, task_id: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return an immutable per-task policy snapshot and effective Skill copy."""
    requested = validate_review_policy(policy)
    requested_mode = requested["mode"]
    rollout_selected = (
        requested_mode != "calibration"
        and _stable_fraction(task_id, "rollout") < requested["max_auto_share"]
    )
    audit_selected = (
        rollout_selected
        and _stable_fraction(task_id, "audit") < requested["audit_sample_rate"]
    )
    effective_mode = (
        requested_mode if rollout_selected and not audit_selected else "calibration"
    )
    policy_snapshot = {
        **requested,
        "requested_mode": requested_mode,
        "mode": effective_mode,
        "rollout_selected": rollout_selected,
        "audit_selected": audit_selected,
    }
    canonical = json.dumps(policy_snapshot, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    policy_snapshot["policy_version"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    effective = deepcopy(skill)
    effective["review_policy"] = policy_snapshot
    human_required = effective_mode == "calibration"
    effective.setdefault("human_review", {})["required"] = human_required
    effective.setdefault("quality_gates", {})["require_human_review"] = human_required
    return effective, policy_snapshot


def rollback_review_policy() -> dict[str, Any]:
    return validate_review_policy(DEFAULT_REVIEW_POLICY)


def _stable_fraction(task_id: str, salt: str) -> float:
    digest = hashlib.sha256(f"{task_id}:{salt}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(2**64)


def _rate(value: Any, label: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label}必须是 0 到 1 之间的数字") from exc
    if not 0 <= result <= 1:
        raise ValueError(f"{label}必须在 0 到 1 之间")
    return result


def _non_negative_int(value: Any, label: str) -> int:
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label}必须是非负整数") from exc
    if result < 0:
        raise ValueError(f"{label}必须是非负整数")
    return result
