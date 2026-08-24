"""Explainable shadow routing for human review versus automatic continuation."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from .candidate_ranker import experience_export_eligible


ROUTES = {"AUTO_CONTINUE", "HUMAN_REVIEW", "REJECT_OR_RETRY"}


def route_selection_plan(
    selection_plan: dict[str, Any],
    ranked_candidates: list[dict[str, Any]],
    skill: dict[str, Any],
    *,
    feedback_calibration: dict[str, Any] | None = None,
    task_id: str | None = None,
) -> dict[str, Any]:
    """Return a policy recommendation without changing the current pipeline.

    The function deliberately computes a recommendation independently of the
    legacy ``human_review.required`` flag.  In calibration mode the effective
    route remains human review, while the recommendation is retained as shadow
    evidence for later promotion to selective mode.
    """
    policy = skill.get("review_policy") if isinstance(skill.get("review_policy"), dict) else {}
    mode = str(policy.get("mode") or "calibration")
    auto_threshold = _bounded_float(policy.get("auto_continue_threshold"), 0.92)
    review_threshold = _bounded_float(policy.get("review_threshold"), 0.75)
    calibration = feedback_calibration or skill.get("feedback_calibration") or {}
    sample_count = int(calibration.get("sample_count") or 0)
    minimum_samples = max(0, int(policy.get("min_feedback_samples") or 0))

    selected_ids = [
        str(item.get("candidate_id") or "")
        for item in selection_plan.get("segments", [])
        if str(item.get("candidate_id") or "")
    ]
    by_id = {str(item.get("candidate_id") or ""): item for item in ranked_candidates}
    reasons: list[str] = []
    hard_failures: list[str] = []
    confidence_parts: list[float] = []

    duration_decision = str(selection_plan.get("duration_decision") or "review")
    if duration_decision == "block":
        hard_failures.append("duration_over_maximum")
    elif duration_decision != "pass":
        reasons.append("duration_requires_review")

    identity_status = str(selection_plan.get("product_identity_status") or "review")
    if identity_status == "conflict":
        hard_failures.append("product_identity_conflict")
    elif identity_status != "known":
        reasons.append("product_identity_uncertain")

    if not selected_ids:
        reasons.append("no_selected_segments")
    for candidate_id in selected_ids:
        candidate = by_id.get(candidate_id)
        if not candidate:
            reasons.append("selected_candidate_missing")
            continue
        if candidate.get("experience_rescued") or "model_local_experience_conflict" in set(
            candidate.get("risk_flags") or []
        ):
            # A local success sample may rescue a model discard, but the first
            # such conflict must remain visible to a person instead of being
            # silently promoted into automatic production.
            reasons.append(f"model_local_experience_conflict:{candidate_id}")
        multimodal = candidate.get("multimodal_review") or {}
        multimodal_reasons = {
            str(reason).strip().lower()
            for reason in (multimodal.get("reasons") or [])
            if str(reason).strip()
        }
        audio_uncertain_reasons = {
            "subtitle_incorrect", "asr_incorrect", "audio_transcript_mismatch",
            "audio_unintelligible", "filler_or_irrelevant_speech",
            "semantic_incomplete", "hook_invalid",
        }
        unverified_audio_reject = bool(
            multimodal.get("audio_evidence_available") is not True
            and multimodal_reasons & audio_uncertain_reasons
        )
        auto_review = candidate.get("auto_review") or {}
        auto_status = str(auto_review.get("status") or "needs_review")
        if auto_status == "rejected":
            if unverified_audio_reject:
                reasons.append(f"audio_evidence_uncertain:{candidate_id}")
            else:
                hard_failures.append(f"candidate_rejected:{candidate_id}")
        elif auto_status != "approved":
            reasons.extend(
                f"candidate_review:{reason}"
                for reason in (auto_review.get("reasons") or ["candidate_uncertain"])
            )
        confidence_parts.append(_bounded_float(auto_review.get("confidence"), 0.0))

        visual_decision = str(multimodal.get("decision") or "")
        if visual_decision in {"reject", "block", "conflict"}:
            if unverified_audio_reject:
                reasons.append(f"audio_evidence_uncertain:{candidate_id}")
            else:
                hard_failures.append(f"visual_match_failed:{candidate_id}")
        elif visual_decision and visual_decision not in {"approve", "pass"}:
            reasons.append(f"visual_match_uncertain:{candidate_id}")
        if multimodal.get("confidence") is not None:
            confidence_parts.append(_bounded_float(multimodal.get("confidence"), 0.0))

    if minimum_samples and sample_count < minimum_samples:
        reasons.append("insufficient_feedback_samples")
    confidence = min(confidence_parts) if confidence_parts else 0.0
    if confidence < review_threshold:
        reasons.append("confidence_below_review_threshold")

    selection = skill.get("selection") if isinstance(skill.get("selection"), dict) else {}
    experience_policy = selection.get("experience_assisted_export") if isinstance(selection, dict) else {}
    experience_fast_path = bool(
        isinstance(experience_policy, dict)
        and experience_policy.get("enabled", False)
        and selected_ids
        and all(experience_export_eligible(by_id.get(candidate_id, {}), selection) for candidate_id in selected_ids)
        and not hard_failures
    )
    if experience_fast_path:
        confidence = max(confidence, min(
            float((by_id[candidate_id].get("experience_export") or {}).get("reference_similarity", 0.0))
            for candidate_id in selected_ids
        ))
        reasons.append("experience_assisted_export")

    if hard_failures:
        recommendation = "REJECT_OR_RETRY"
    elif experience_fast_path:
        recommendation = "AUTO_CONTINUE"
    elif reasons or confidence < auto_threshold:
        recommendation = "HUMAN_REVIEW"
    else:
        recommendation = "AUTO_CONTINUE"

    # Calibration is intentionally non-invasive: it records the recommendation
    # but still routes every non-blocked task through the existing review pause.
    if recommendation == "REJECT_OR_RETRY":
        effective_route = recommendation
    elif mode == "calibration" and not experience_fast_path:
        effective_route = "HUMAN_REVIEW"
    elif mode == "automatic" and not hard_failures:
        effective_route = "AUTO_CONTINUE"
    else:
        effective_route = recommendation

    calibration_version = hashlib.sha256(
        json.dumps(calibration, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:16]
    return {
        "schema_version": 1,
        "task_id": str(task_id or ""),
        "mode": mode,
        "recommendation": recommendation,
        "effective_route": effective_route,
        "automation_confidence": round(confidence, 4),
        "auto_continue_threshold": auto_threshold,
        "review_threshold": review_threshold,
        "feedback_sample_count": sample_count,
        "feedback_model_version": calibration_version,
        "selected_candidate_ids": selected_ids,
        "reasons": sorted(set(reasons)),
        "hard_failures": sorted(set(hard_failures)),
        "experience_assisted_export": experience_fast_path,
        "shadow_only": mode == "calibration",
    }


def _bounded_float(value: Any, fallback: float) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return fallback
