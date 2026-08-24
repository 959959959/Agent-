"""Reference-derived editing strategy snapshots and bounded evaluation.

The strategy layer is intentionally deterministic.  It summarizes approved
reference clips, gives a produced timeline a comparable score, and exposes
small helpers for gray rollout decisions.  It does not rewrite a Skill or a
model profile in place; promotion and rollback are persisted by FeedbackStore.
"""

from __future__ import annotations

import hashlib
import json
from statistics import median
from typing import Any


def _number(value: Any, fallback: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return fallback


def _median(values: Any) -> float | None:
    numbers = []
    for value in values or []:
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if number > 0:
            numbers.append(number)
    return round(float(median(numbers)), 3) if numbers else None


def _top_counts(values: Any, limit: int = 12) -> dict[str, int]:
    if not isinstance(values, dict):
        return {}
    result = {}
    for key, value in sorted(values.items(), key=lambda item: (-_number(item[1]), str(item[0]))):
        if _number(value) <= 0:
            continue
        result[str(key)] = int(_number(value))
        if len(result) >= limit:
            break
    return result


def _profile_hash(profile: dict[str, Any]) -> str:
    payload = {key: value for key, value in profile.items() if key not in {"profile_hash", "strategy_id"}}
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]


def build_strategy_profile(calibration: dict[str, Any] | None) -> dict[str, Any]:
    """Compress reference calibration into a versionable editing strategy."""
    calibration = calibration if isinstance(calibration, dict) else {}
    audio = calibration.get("audio_preferences") or {}
    profile = {
        "schema_version": 1,
        "source": "approved_reference_samples",
        "sample_count": int(calibration.get("sample_count") or 0),
        "confidence": round(min(1.0, int(calibration.get("sample_count") or 0) / 5), 3),
        "preferred_opening_state": calibration.get("preferred_opening_state"),
        "preferred_ending_state": calibration.get("preferred_ending_state"),
        "preferred_opening_structure": audio.get("preferred_opening_structure"),
        "preferred_ending_structure": audio.get("preferred_ending_structure"),
        "target_clip_duration_ms": _median(calibration.get("product_durations_ms")),
        "target_segment_duration_ms": audio.get("duration_median_ms"),
        "target_display_coverage_ratio": calibration.get("display_coverage_ratio_median"),
        "target_smoothness_score": audio.get("smoothness_score_median"),
        "target_pacing_fit": audio.get("pacing_fit_median"),
        "preferred_structure_counts": _top_counts(audio.get("structure_counts")),
        "preferred_content_kind_counts": _top_counts(audio.get("content_kind_counts")),
        "preferred_structure_transitions": _top_counts(audio.get("structure_transitions")),
        "preferred_content_kind_transitions": _top_counts(audio.get("content_kind_transitions")),
        "negative_structure_counts": _top_counts(audio.get("negative_structure_counts")),
        "continuous_product_display_preferred": bool(calibration.get("continuous_product_display_preferred")),
    }
    profile["profile_hash"] = _profile_hash(profile)
    return profile


def _closeness(value: float | None, target: float | None, tolerance: float) -> float:
    if value is None or target is None or target <= 0:
        return 0.5
    return round(max(0.0, min(1.0, 1.0 - abs(value - target) / max(tolerance, target * 0.25))), 4)


def _sequence_fit(values: list[str], preferred: dict[str, int]) -> float:
    if not preferred or not values:
        return 0.5
    observed = set(values)
    total = sum(max(0, int(value)) for value in preferred.values())
    if not total:
        return 0.5
    return round(max(0.0, min(1.0, sum(preferred.get(item, 0) for item in observed) / total)), 4)


def score_timeline_against_strategy(
    timeline: dict[str, Any] | None,
    quality_report: dict[str, Any] | None,
    strategy: dict[str, Any] | None,
) -> dict[str, Any]:
    """Score a produced timeline against a reference-derived strategy.

    This is a comparison signal, not a replacement for hard quality gates.
    A failed technical/content gate keeps the final score bounded below the
    promotion threshold even when its style happens to match references.
    """
    timeline = timeline if isinstance(timeline, dict) else {}
    strategy = strategy if isinstance(strategy, dict) else {}
    clips = [item for item in (timeline.get("clips") or []) if isinstance(item, dict)]
    duration_ms = _number(timeline.get("duration_ms"), 0.0)
    segment_durations = [
        _number(item.get("duration_ms"), _number(item.get("source_end_ms"), 0) - _number(item.get("source_start_ms"), 0))
        for item in clips
    ]
    segment_durations = [value for value in segment_durations if value > 0]
    structures = []
    kinds = []
    for item in clips:
        values = [str(value) for value in (item.get("structure") or item.get("roles") or []) if str(value)]
        if values:
            structures.append(values[0])
        kind = str(item.get("content_kind") or item.get("category") or "")
        if kind:
            kinds.append(kind)
    structure_transitions = [f"{left}->{right}" for left, right in zip(structures, structures[1:])]
    kind_transitions = [f"{left}->{right}" for left, right in zip(kinds, kinds[1:])]
    gates = (quality_report or {}).get("gates") if isinstance(quality_report, dict) else []
    gate_passed = {str(item.get("gate")): bool(item.get("passed")) for item in gates if isinstance(item, dict)}
    hard_pass = bool((quality_report or {}).get("passed"))
    duration_score = _closeness(duration_ms, _number(strategy.get("target_clip_duration_ms"), 0) or None, 5000)
    segment_score = _closeness(
        float(median(segment_durations)) if segment_durations else None,
        _number(strategy.get("target_segment_duration_ms"), 0) or None,
        1200,
    )
    structure_score = _sequence_fit(structure_transitions, strategy.get("preferred_structure_transitions") or {})
    kind_score = _sequence_fit(kind_transitions, strategy.get("preferred_content_kind_transitions") or {})
    opening_score = 0.5
    ending_score = 0.5
    if structures and strategy.get("preferred_opening_structure"):
        opening_score = 1.0 if structures[0] == str(strategy["preferred_opening_structure"]) else 0.0
    if structures and strategy.get("preferred_ending_structure"):
        ending_score = 1.0 if structures[-1] == str(strategy["preferred_ending_structure"]) else 0.0
    technical_score = 1.0 if hard_pass else 0.35
    if gate_passed.get("technical_media") is False:
        technical_score = 0.0
    score = (
        0.30 * technical_score
        + 0.20 * duration_score
        + 0.15 * segment_score
        + 0.15 * structure_score
        + 0.08 * kind_score
        + 0.06 * opening_score
        + 0.06 * ending_score
    )
    if not hard_pass:
        score = min(score, 0.69)
    return {
        "score": round(max(0.0, min(1.0, score)), 4),
        "passed_quality_gates": hard_pass,
        "dimensions": {
            "technical": round(technical_score, 4),
            "duration": duration_score,
            "segment_pacing": segment_score,
            "structure_transition": structure_score,
            "content_kind_transition": kind_score,
            "opening": round(opening_score, 4),
            "ending": round(ending_score, 4),
        },
        "observed": {
            "duration_ms": int(duration_ms),
            "segment_count": len(clips),
            "structures": structures,
            "structure_transitions": structure_transitions,
        },
    }


def canary_bucket(subject_id: str, strategy_id: str) -> int:
    digest = hashlib.sha256(f"{subject_id}:{strategy_id}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % 100
