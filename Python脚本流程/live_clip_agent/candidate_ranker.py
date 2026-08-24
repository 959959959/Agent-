"""Explainable candidate scoring, deduplication and final planning."""

from __future__ import annotations

import re
import os
from typing import Any, Iterable


DEFAULT_WEIGHTS = {
    "hook": 0.14, "product": 0.13, "visual": 0.10, "price": 0.08,
    "emotion": 0.06, "information_density": 0.08, "semantic_complete": 0.08,
    "av_consistency": 0.05, "case_similarity": 0.04,
    "reference_ranker": 0.14, "lighthouse_shadow": 0.05,
    "commercial_signal": 0.05,
}

_AUDIO_BLOCKING_REVIEW_REASONS = {
    "subtitle_incorrect",
    "asr_incorrect",
    "audio_transcript_mismatch",
    "audio_unintelligible",
    "filler_or_irrelevant_speech",
    "semantic_incomplete",
    "hook_invalid",
}


def _looks_like_quote_continuation(candidate: dict[str, Any]) -> bool:
    """Return True for quote-like lines that look truncated, but are still useful.

    These are often short attitude / value statements that end on a comma or
    similar soft stop.  They should stay reviewable, but a standalone
    "hook_invalid" should not hard-block them from the automatic pool.
    """
    text = re.sub(r"\s+", "", str(candidate.get("text") or ""))
    if len(text) < 8:
        return False
    structure = {str(item) for item in candidate.get("structure", [])}
    roles = {str(item) for item in candidate.get("roles", [])}
    if "quote" in structure or "quote" in roles:
        return True
    if not text.endswith(("，", ",", "、", "；", ";")):
        return False
    return any(
        token in text
        for token in (
            "不是", "就是", "应该", "值得", "选择", "态度", "实力", "硬气",
            "我觉得", "我认为", "其实", "所以", "真的", "真心", "品牌",
            "金句", "观点",
        )
    )


def experience_export_eligible(candidate: dict[str, Any], selection: dict[str, Any] | None) -> bool:
    """Allow a strong paired-reference match on the fast-export path only."""
    policy = (selection or {}).get("experience_assisted_export", {})
    if policy is True:
        policy = {}
    if not isinstance(policy, dict) or not policy.get("enabled", False):
        return False
    if candidate.get("hard_reject") or candidate.get("selection_forced_discard"):
        return False
    local = candidate.get("local_experience") or {}
    if isinstance(local, list):
        local = next((item for item in local if isinstance(item, dict)), {})
    positive = float(local.get("positive_similarity", 0.0) or 0.0)
    reference_fit = float(candidate.get("reference_audio_fit", 0.0) or 0.0)
    try:
        minimum = float(policy.get("minimum_reference_similarity", 0.65))
    except (TypeError, ValueError):
        minimum = 0.65
    reasons = {
        str(item).strip().lower()
        for review in (candidate.get("auto_review") or {}, candidate.get("multimodal_review") or {})
        for item in (review.get("reasons") or [])
        if str(item).strip()
    }
    disallowed = {"audio_unintelligible", "filler_or_irrelevant_speech", "audio_transcript_mismatch"}
    return max(positive, reference_fit) >= max(0.0, min(1.0, minimum)) and not (reasons & disallowed)


def _apply_experience_export_score(candidate: dict[str, Any], selection: dict[str, Any]) -> dict[str, Any]:
    """Promote local paired-reference evidence without hiding base evidence."""
    if not experience_export_eligible(candidate, selection):
        return candidate
    policy = selection.get("experience_assisted_export") or {}
    local = candidate.get("local_experience") or {}
    if isinstance(local, list):
        local = next((item for item in local if isinstance(item, dict)), {})
    experience_score = max(float(local.get("positive_similarity", 0.0) or 0.0), float(candidate.get("reference_audio_fit", 0.0) or 0.0))
    try:
        weight = float(policy.get("experience_weight", 0.45))
    except (TypeError, ValueError):
        weight = 0.45
    weight = max(0.0, min(0.7, weight))
    base_score = float(candidate.get("content_score", 0.0) or 0.0)
    score = max(0.0, min(1.0, base_score * (1.0 - weight) + experience_score * weight))
    return {
        **candidate,
        "content_score": round(score, 4),
        "experience_export": {"eligible": True, "reference_similarity": round(experience_score, 4), "base_score": round(base_score, 4), "weight": round(weight, 4)},
        "selection_reason": str(candidate.get("selection_reason") or "") + "；本地配对经验优先",
    }


def audio_selection_block_reason(
    candidate: dict[str, Any],
    feedback_calibration: dict[str, Any] | None = None,
    *,
    allow_non_opening_supplement: bool = False,
) -> str | None:
    """Return the audited reason that forbids using this candidate's audio.

    Visual uncertainty remains reviewable.  Audio that the multimodal model
    explicitly identifies as mistranscribed, unintelligible, filler, or an
    invalid hook must never become the opening merely because its picture is
    attractive.
    """
    review = candidate.get("multimodal_review") or {}
    reasons = {
        str(item).strip().lower()
        for item in (review.get("reasons") or [])
        if str(item).strip()
    }
    auto = candidate.get("auto_review") or {}
    reasons.update(
        str(item).strip().lower()
        for item in (auto.get("reasons") or [])
        if str(item).strip()
    )
    matched = sorted(reasons & _AUDIO_BLOCKING_REVIEW_REASONS)
    grounded_sentences = [
        item for item in (candidate.get("sentences") or []) if isinstance(item, dict)
    ]
    if (
        candidate.get("temporal_shadow_candidate")
        and grounded_sentences
        and all(bool(item.get("audio_verified")) for item in grounded_sentences)
    ):
        # Step 3 has already listened to these exact source ranges. A visual
        # multimodal pass frequently labels Chinese subtitle text as incorrect
        # while reporting that no audio evidence was available. That must not
        # erase a grounded, reference-ranked sales window.
        matched = [
            reason for reason in matched
            if reason not in {"subtitle_incorrect", "asr_incorrect", "audio_transcript_mismatch"}
        ]
    # A supplement is appended after a human-locked segment.  It does not
    # need to work as the opening hook of the finished clip.  Keep genuine
    # transcript/audio errors blocked, but do not reject a usable continuation
    # merely because the multimodal model says it is a poor standalone hook.
    if allow_non_opening_supplement:
        matched = [reason for reason in matched if reason != "hook_invalid"]
    elif "hook_invalid" in matched and _looks_like_quote_continuation(candidate):
        # Quote-like lines that read as an unfinished attitude statement are
        # often the exact kind of gold句 the editor wants to keep.  They stay
        # reviewable, but they should not hard-block automatic selection.
        matched = [reason for reason in matched if reason != "hook_invalid"]
    learned_false_positives = (
        feedback_calibration.get("model_false_positive_counts", {})
        if isinstance(feedback_calibration, dict)
        else {}
    )
    # Three independent human confirmations are the minimum calibration
    # sample before a repeated model false-positive reason is downgraded. The
    # candidate still remains reviewable; this only prevents the same warning
    # from emptying every future candidate pool.
    matched = [
        reason for reason in matched
        if int(learned_false_positives.get(reason, 0) or 0) < 3
    ]
    return matched[0] if matched else None


def audio_selection_reviewable(candidate: dict[str, Any], reason: str | None = None) -> bool:
    """Whether a blocked candidate can be handed to human review safely."""
    reason = reason or audio_selection_block_reason(candidate)
    if not reason:
        return False
    review = candidate.get("multimodal_review") or {}
    if str(review.get("decision") or "needs_human_review") != "reject":
        return True
    audio_reasons = {
        "subtitle_incorrect", "asr_incorrect", "audio_transcript_mismatch",
        "audio_unintelligible", "filler_or_irrelevant_speech", "semantic_incomplete",
    }
    return reason in audio_reasons and review.get("audio_evidence_available") is not True


def score_candidate(
    candidate: dict[str, Any],
    weights: dict[str, float] | None = None,
    edit_spec: dict[str, Any] | None = None,
    feedback_calibration: dict[str, Any] | None = None,
) -> dict[str, Any]:
    weights = {**DEFAULT_WEIGHTS, **(weights or {})}
    structure = set(candidate.get("structure", []))
    roles = set(candidate.get("roles", []))
    text = str(candidate.get("text", ""))
    events = candidate.get("visual_events", [])
    known_events = [event for event in events if event.get("state") != "unknown"]
    product_events = [event for event in known_events if event.get("product_visible")]
    price_events = [event for event in known_events if event.get("price_visible")]
    details = {
        "hook": 1.0 if roles & {"hook"} or structure & {"hook", "pain"} else 0.25,
        "product": min(1.0, (1.0 if "product_demo" in structure else 0.2) + min(0.4, len(structure) * 0.1)),
        "visual": _average([event.get("visual_quality", 0) for event in product_events]) if product_events else (0.5 if not known_events else 0.0),
        "price": 1.0 if "price_cta" in structure and (price_events or not known_events) else (0.6 if "price_cta" in structure else 0.0),
        "emotion": min(1.0, 0.25 + text.count("！") * 0.2 + sum(token in text for token in ("太", "真", "绝", "一定", "赶紧")) * 0.1),
        "information_density": (
            max(0.0, min(1.0, float(candidate.get("audio_pool_information_density", 0) or 0) / 10.0))
            if candidate.get("full_audio_pool_reviewed")
            else min(1.0, len(set(structure)) / 4 + min(len(text) / max(candidate.get("duration_ms", 1) / 1000, 1) / 8, 0.5))
        ),
        "semantic_complete": (
            0.65 if candidate.get("audio_pool_boundary_needs_repair")
            else 1.0 if candidate.get("full_audio_pool_reviewed")
            else 1.0 if candidate.get("context_complete") else 0.2
        ),
        "av_consistency": _av_consistency(candidate, known_events),
        "case_similarity": max(0.0, min(1.0, float(candidate.get("case_similarity", 0.5)))),
    }
    strategy_profile = (
        (feedback_calibration or {}).get("strategy_profile", {})
        if isinstance(feedback_calibration, dict)
        else {}
    )
    preferred_structures = strategy_profile.get("preferred_structure_counts", {})
    structure_total = sum(max(0, int(value)) for value in preferred_structures.values())
    structure_fit = (
        max((int(preferred_structures.get(item, 0)) for item in structure), default=0) / structure_total
        if structure_total else 0.5
    )
    target_duration = strategy_profile.get("target_segment_duration_ms")
    duration_ms = float(candidate.get("duration_ms") or 0)
    duration_fit = 0.5
    if target_duration and duration_ms > 0:
        duration_fit = max(0.0, min(1.0, 1.0 - abs(duration_ms - float(target_duration)) / max(1200.0, float(target_duration) * 0.5)))
    strategy_fit = max(0.0, min(1.0, 0.65 * structure_fit + 0.35 * duration_fit))
    details["strategy_fit"] = round(strategy_fit, 4)
    human_visual_fit, visual_evidence = _human_visual_fit(candidate, feedback_calibration or {})
    details["human_visual_fit"] = human_visual_fit
    reference_audio_fit, audio_evidence = _reference_audio_fit(
        candidate, feedback_calibration or {}
    )
    details["reference_audio_fit"] = reference_audio_fit
    details["reference_ranker"] = max(0.0, min(1.0, float(
        candidate.get("reference_ranker_score", audio_evidence.get("lightweight_ranker_score", reference_audio_fit))
        or 0.0
    )))
    lighthouse_value = candidate.get("lighthouse_shadow_score")
    details["lighthouse_shadow"] = (
        max(0.0, min(1.0, float(lighthouse_value)))
        if lighthouse_value not in (None, 0, 0.0) else 0.5
    )
    commercial_value = candidate.get("commercial_signal_score")
    details["commercial_signal"] = (
        max(0.0, min(1.0, float(commercial_value)))
        if commercial_value is not None else 0.5
    )
    plan_preferences = (
        feedback_calibration.get("plan_preferences", {})
        if isinstance(feedback_calibration, dict)
        else {}
    )
    if (
        isinstance(feedback_calibration, dict)
        and feedback_calibration.get("selection_training_source") == "program_reference_samples_only"
    ):
        # User-approved program reference samples are the sole selection
        # training source. Historical task drafts/review operations must not
        # influence automatic audio ranking.
        plan_preferences = {}
    preserved_structures = plan_preferences.get("preserved_structure_counts", {})
    preserved_kinds = plan_preferences.get("preserved_content_kind_counts", {})
    plan_preference_fit = 0.5
    plan_preference_used = False
    if int(plan_preferences.get("supplement_plan_count", 0) or 0) > 0:
        observed = set(structure)
        structure_total = sum(max(0, int(value)) for value in preserved_structures.values())
        kind = str(candidate.get("audio_content_kind") or "")
        kind_total = sum(max(0, int(value)) for value in preserved_kinds.values())
        structure_fit = (
            max((int(preserved_structures.get(item, 0)) for item in observed), default=0) / structure_total
            if structure_total else 0.5
        )
        kind_fit = (int(preserved_kinds.get(kind, 0)) / kind_total) if kind_total and kind else 0.5
        plan_preference_fit = max(0.0, min(1.0, 0.7 * structure_fit + 0.3 * kind_fit))
        plan_preference_used = bool(observed or kind)
    details["plan_preference"] = plan_preference_fit
    penalties: dict[str, float] = {}
    risks = set(candidate.get("risk_flags", []))
    if "context_incomplete" in risks:
        penalties["context_incomplete"] = 0.12
    if "unverified_number_or_price" in risks:
        penalties["unverified_number_or_price"] = 0.12
    if known_events and not product_events and "product_demo" in structure:
        penalties["no_product_visual"] = 0.15
        risks.add("no_product_visual")
    if "multiple_products" in risks:
        penalties["multiple_products"] = 0.15
    if "product_identity_uncertain" in risks:
        penalties["product_identity_uncertain"] = 0.08
    if "product_display_uncertain" in risks:
        penalties["product_display_uncertain"] = 0.08
    if "partially_invalid_product_display" in risks:
        penalties["partially_invalid_product_display"] = 0.2
    if "product_identity_conflict" in risks:
        penalties["product_identity_conflict"] = 1.0
    if "invalid_product_display" in risks:
        penalties["invalid_product_display"] = 1.0
    if _repetition_ratio(text) > 0.35:
        penalties["repeated_expression"] = 0.10
        risks.add("repeated_expression")
    must_preserve = {str(item) for item in (edit_spec or {}).get("intent", {}).get("must_preserve", [])}
    visual_only = bool(
        candidate.get("visual_only")
        or (candidate.get("boundary_evidence") or {}).get("visual_only")
    )
    if visual_only:
        # Visual-only candidates cannot prove ASR-only categories such as a
        # spoken price CTA. Keep only constraints represented by the visual
        # candidate itself; the required Skill structure is checked later.
        must_preserve &= set(candidate.get("structure", []))
    must_avoid = {str(item) for item in (edit_spec or {}).get("intent", {}).get("must_avoid", [])}
    missing_preserve = sorted(must_preserve - structure)
    if missing_preserve:
        # ``must_preserve`` is a whole-plan contract.  Product detail and the
        # price/CTA are commonly separate, non-overlapping source units; no
        # individual candidate is expected to contain every required unit.
        # Keep the penalty/risk for ranking and review, then let the planner
        # prove that the composed timeline covers the complete requirement.
        penalties["missing_must_preserve"] = 0.55
        risks.add("missing_must_preserve")
    if "post_cta" in must_avoid and candidate.get("post_cta_included"):
        penalties["post_cta_included"] = 1.0
        risks.add("post_cta_included")
    if must_avoid.intersection(structure):
        penalties["must_avoid_category"] = 1.0
        risks.add("must_avoid_category")
    weighted = sum(details[name] * weight for name, weight in weights.items() if name in details)
    variant_bonus = {"strict_sales_take": 0.03, "product_price_focus": 0.015, "cta_focus": 0.005}.get(
        str(candidate.get("variant")), 0.0
    )
    calibration_bonus = (human_visual_fit - 0.5) * 0.16 if visual_evidence.get("used") else 0.0
    audio_bonus = (
        (reference_audio_fit - 0.5) * 0.08 * float(audio_evidence.get("confidence") or 0.0)
        if audio_evidence.get("used") else 0.0
    )
    plan_bonus = (plan_preference_fit - 0.5) * 0.05 if plan_preference_used else 0.0
    strategy_bonus = (strategy_fit - 0.5) * 0.08 if strategy_profile else 0.0
    total = max(0.0, min(1.0, weighted + variant_bonus + calibration_bonus + audio_bonus + plan_bonus + strategy_bonus - sum(penalties.values())))
    hard_reject = bool({
        "post_cta_included", "must_avoid_category",
        "product_identity_conflict", "invalid_product_display",
    } & risks)
    strongest = sorted(details, key=details.get, reverse=True)[:2]
    reason_labels = {
        "hook": "开头钩子",
        "product": "商品卖点",
        "visual": "商品画面",
        "price": "价格行动",
        "emotion": "情绪",
        "information_density": "信息密度",
        "semantic_complete": "语义完整",
        "av_consistency": "视听一致",
        "case_similarity": "案例匹配",
        "human_visual_fit": "人工视觉偏好",
        "reference_ranker": "程序内对标模型",
        "lighthouse_shadow": "时序影子召回",
        "commercial_signal": "带货结构",
    }
    reason = "、".join(reason_labels.get(key, key) for key in strongest)
    return {
        **candidate,
        "score_breakdown": {key: round(value, 4) for key, value in details.items()},
        "penalties": penalties,
        "content_score": round(total, 4),
        "hook_score": round(details["hook"], 4),
        "visual_score": round(details["visual"], 4),
        "risk_flags": sorted(risks),
        "hard_reject": hard_reject,
        "visual_boundary_evidence": visual_evidence,
        "reference_audio_evidence": audio_evidence,
        "human_visual_fit": round(human_visual_fit, 4),
        "reference_audio_fit": round(reference_audio_fit, 4),
        "strategy_fit": round(strategy_fit, 4),
        "strategy_profile_hash": strategy_profile.get("profile_hash"),
        "feedback_calibration_applied": bool(
            visual_evidence.get("used") or audio_evidence.get("used")
        ),
        "selection_reason": f"{reason}证据较强",
    }


def rank_candidates(
    candidates: Iterable[dict[str, Any]],
    skill: dict[str, Any],
    edit_spec: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    weights = skill.get("ranking", {}).get("weights", {}) if isinstance(skill.get("ranking"), dict) else {}
    selection = skill.get("selection", {}) if isinstance(skill.get("selection"), dict) else {}
    ranked = sorted(
        (_apply_experience_export_score(score_candidate(item, weights, edit_spec, skill.get("feedback_calibration")), selection) for item in candidates),
        key=lambda item: (item.get("hard_reject", False), -item["content_score"], item["start_ms"], item["candidate_id"]),
    )
    unique: list[dict[str, Any]] = []
    for candidate in ranked:
        if any(_similarity(candidate.get("text", ""), kept.get("text", "")) >= 0.82 for kept in unique):
            continue
        unique.append(candidate)
    for index, item in enumerate(unique, 1):
        item["rank"] = index
    return unique


def plan_segments(
    ranked: list[dict[str, Any]],
    skill: dict[str, Any],
    edit_spec: dict[str, Any] | None = None,
    *,
    supplement_only: bool = False,
) -> list[dict[str, Any]]:
    """Choose non-overlapping candidates while preserving required structure."""
    content_policy = skill.get("content_policy")
    if (
        isinstance(content_policy, dict)
        and content_policy.get("strategy") == "audio_first_live_refinement"
    ):
        return _plan_audio_first_segments(
            ranked, skill, edit_spec, supplement_only=supplement_only
        )
    return _plan_legacy_segments(
        ranked, skill, edit_spec, supplement_only=supplement_only
    )


def plan_segments_with_report(
    ranked: list[dict[str, Any]],
    skill: dict[str, Any],
    edit_spec: dict[str, Any] | None = None,
    *,
    supplement_only: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    segments = plan_segments(
        ranked, skill, edit_spec, supplement_only=supplement_only
    )
    return segments, selection_plan_report(segments, skill)


def _plan_legacy_segments(
    ranked: list[dict[str, Any]],
    skill: dict[str, Any],
    edit_spec: dict[str, Any] | None = None,
    *,
    supplement_only: bool = False,
) -> list[dict[str, Any]]:
    if not ranked:
        return []
    max_total = int(float(skill["duration"]["max_seconds"]) * 1000)
    target = int(float(skill["duration"]["target_seconds"]) * 1000)
    min_score = float(skill.get("output", {}).get("min_content_score", 0.0))
    required = {item["id"] for item in skill["categories"] if item.get("required")}
    required.update(str(item) for item in (edit_spec or {}).get("intent", {}).get("must_preserve", []))
    selection = skill.get("selection", {}) if isinstance(skill.get("selection"), dict) else {}
    clothing_display_only = bool(selection.get("enforce_clothing_display_only", False))
    allowed_category_ids = {
        str(item) for item in (selection.get("allowed_category_ids") or []) if str(item)
    } if not clothing_display_only else set()
    if (
        selection.get("product_demo_only")
        and not clothing_display_only
        and os.environ.get("LIVE_CLIP_PRODUCT_DEMO_ONLY") == "1"
    ):
        allowed_category_ids = {"product_demo"}
    require_end_anchor = bool(selection.get("require_end_anchor", False))
    allow_blocked_for_human_review = bool(
        selection.get("allow_blocked_audio_for_human_review", False)
    )
    allow_experience_export = bool(
        isinstance(selection.get("experience_assisted_export"), dict)
        and selection["experience_assisted_export"].get("enabled", False)
    )
    allow_multimodal_below_min = bool(
        selection.get("allow_multimodal_approved_below_min_score", False)
    )
    allow_non_opening_supplement = bool(
        supplement_only or selection.get("supplement_only")
    )
    requested_count = (edit_spec or {}).get("output", {}).get("requested_count")
    desired_count = int(requested_count) if requested_count else None
    ranked = [_promote_visual_product_demo(item, selection, skill) for item in ranked]
    selected: list[dict[str, Any]] = []
    covered: set[str] = set()
    category_limits = {
        str(item["id"]): max(0, int(item.get("max_count", 0)))
        for item in skill["categories"]
    }
    category_counts = {category_id: 0 for category_id in category_limits}
    duration = 0
    pool = sorted(ranked, key=lambda item: (-(len(required & _coverage_units(item))), -item["content_score"], item["start_ms"]))
    for candidate in pool:
        if candidate.get("hard_reject"):
            continue
        if candidate.get("auto_review", {}).get("status") == "rejected":
            continue
        if allowed_category_ids and not set(candidate.get("structure", [])).issubset(allowed_category_ids):
            continue
        if require_end_anchor and not candidate.get("has_end_anchor"):
            continue
        coverage = _coverage_units(candidate)
        candidate_categories = _category_limit_units(candidate) & set(category_limits)
        # A multi-purpose segment may contain an already-covered hook while
        # adding a new price or product demonstration.  Reject it only when
        # every category it contributes has reached its limit; otherwise the
        # saturated role must not hide useful continuous footage.
        if candidate_categories and all(
            category_counts[category_id] >= category_limits[category_id]
            for category_id in candidate_categories
        ):
            continue
        adds_required = bool((required - covered) & coverage)
        multimodal_approved = (
            allow_multimodal_below_min
            and str((candidate.get("multimodal_review") or {}).get("decision")) == "approve"
        )
        if candidate["content_score"] < min_score and not adds_required and not multimodal_approved:
            continue
        if duration + int(candidate["duration_ms"]) > max_total:
            continue
        if any(_overlap(candidate, prior) for prior in selected):
            continue
        selected.append(candidate)
        duration += int(candidate["duration_ms"])
        covered.update(coverage)
        for category_id in candidate_categories:
            if category_counts[category_id] < category_limits[category_id]:
                category_counts[category_id] += 1
        if desired_count and len(selected) >= desired_count:
            break
        if not desired_count and duration >= target and required <= covered:
            break
    if str(selection.get("timeline_order") or "") == "source_time":
        selected.sort(key=lambda item: (item["start_ms"], item["end_ms"], -item["content_score"]))
    elif str(selection.get("order_within_category") or "score") == "source_time":
        selected.sort(key=lambda item: (_structure_order(item), item["start_ms"], -item["content_score"]))
    else:
        selected.sort(key=lambda item: (_structure_order(item), -item["content_score"], item["start_ms"]))
    return [candidate_to_segment(item) for item in selected]


def _plan_audio_first_segments(
    ranked: list[dict[str, Any]],
    skill: dict[str, Any],
    edit_spec: dict[str, Any] | None = None,
    *,
    supplement_only: bool = False,
) -> list[dict[str, Any]]:
    """Build one bounded audio plan using complete, approved content units.

    A small beam search avoids the old greedy failure where a long low-priority
    unit could prevent a better target-range combination. Rejected Step-3
    content is never eligible for the search.
    """
    if not ranked:
        return []
    duration_policy = skill.get("duration", {})
    maximum_ms = int(float(duration_policy.get("max_seconds", 0)) * 1000)
    target_ms = int(float(duration_policy.get("target_seconds", 0)) * 1000)
    target_range = duration_policy.get("target_range_seconds") or {}
    target_min_ms = int(float(target_range.get("min", duration_policy.get("min_seconds", 0))) * 1000)
    target_max_ms = int(float(target_range.get("max", duration_policy.get("max_seconds", 0))) * 1000)
    accepted_min_ms = int(float(duration_policy.get("min_seconds", 0)) * 1000)
    min_score = float(skill.get("output", {}).get("min_content_score", 0.0))
    required = {item["id"] for item in skill["categories"] if item.get("required")}
    required.update(str(item) for item in (edit_spec or {}).get("intent", {}).get("must_preserve", []))
    selection = skill.get("selection", {}) if isinstance(skill.get("selection"), dict) else {}
    content_policy = skill.get("content_policy", {})
    logic_complete_over_duration = bool(
        content_policy.get("logic_complete_over_duration", False)
    )
    allowed_priority = [str(item) for item in content_policy.get("priority", [])]
    clothing_display_only = bool(selection.get("enforce_clothing_display_only", False))
    allowed_category_ids = {
        str(item) for item in (selection.get("allowed_category_ids") or []) if str(item)
    } if not clothing_display_only else set()
    require_end_anchor = bool(selection.get("require_end_anchor", False))
    allow_blocked_for_human_review = bool(
        selection.get("allow_blocked_audio_for_human_review", False)
    )
    allow_experience_export = bool(
        isinstance(selection.get("experience_assisted_export"), dict)
        and selection["experience_assisted_export"].get("enabled", False)
    )
    allow_non_opening_supplement = bool(
        supplement_only or selection.get("supplement_only")
    )
    allow_multimodal_below_min = bool(
        selection.get("allow_multimodal_approved_below_min_score", False)
    )
    requested_count = (edit_spec or {}).get("output", {}).get("requested_count")
    desired_count = int(requested_count) if requested_count else None
    category_limits = {
        str(item["id"]): max(0, int(item.get("max_count", 0)))
        for item in skill["categories"]
    }

    pool: list[dict[str, Any]] = []
    for raw in ranked:
        candidate = _promote_visual_product_demo(raw, selection, skill)
        if candidate.get("hard_reject") or candidate.get("selection_forced_discard"):
            continue
        if any(item.get("selection_forced_discard") for item in candidate.get("sentences", [])):
            continue
        experience_fast_path = allow_experience_export and experience_export_eligible(candidate, selection)
        if (
            candidate.get("auto_review", {}).get("status") == "rejected"
            and not allow_blocked_for_human_review
            and not experience_fast_path
        ):
            continue
        block_reason = audio_selection_block_reason(
            candidate,
            skill.get("feedback_calibration"),
            allow_non_opening_supplement=allow_non_opening_supplement,
        )
        if block_reason and (
            not experience_fast_path
            and (not allow_blocked_for_human_review or not audio_selection_reviewable(candidate, block_reason))
        ):
            continue
        structure = set(candidate.get("structure", []))
        if allowed_category_ids and not structure.issubset(allowed_category_ids):
            continue
        if require_end_anchor and not candidate.get("has_end_anchor"):
            continue
        coverage = _coverage_units(candidate)
        adds_required = bool(required & coverage)
        multimodal_approved = (
            allow_multimodal_below_min
            and str((candidate.get("multimodal_review") or {}).get("decision")) == "approve"
        )
        # A paired-reference rescue is intentionally reviewable evidence, not
        # an automatic approval. Keep it in the plan even when the model score
        # is below the ordinary output floor; otherwise the experience layer
        # can never recover exactly the kind of model discard it was designed
        # to correct.
        experience_reviewable = bool(candidate.get("experience_rescued"))
        if (
            float(candidate.get("content_score", 0)) < min_score
            and not adds_required
            and not multimodal_approved
            and not experience_reviewable
        ):
            continue
        duration_ms = int(candidate.get("duration_ms", 0))
        if duration_ms <= 0 or duration_ms > maximum_ms:
            continue
        kind = _audio_content_kind(candidate)
        if allowed_priority and kind not in allowed_priority:
            continue
        item = dict(candidate)
        item["audio_content_kind"] = kind
        item["content_priority"] = (
            allowed_priority.index(kind) if kind in allowed_priority else len(allowed_priority)
        )
        pool.append(item)

    # ``required`` is a coverage target, not a reason to fail material that
    # genuinely does not contain one of the categories.  Reduce the hard
    # planner set only after all safe candidates have been collected: every
    # required category that is available must still be selected, while an
    # absent category is reported later by the analysis pipeline.
    allow_source_absence = bool(
        selection.get("allow_missing_required_when_source_absent")
        or skill.get("allow_missing_required_when_source_absent")
    )
    if allow_source_absence:
        available_required = {
            category
            for candidate in pool
            for category in _coverage_units(candidate)
        }
        required = required & available_required

    pool.sort(key=lambda item: (
        int(item.get("content_priority", 99)),
        -len(required & _coverage_units(item)),
        -float(item.get("content_score", 0)),
        int(item.get("start_ms", 0)),
    ))
    states: list[dict[str, Any]] = [{
        "selected": [], "duration_ms": 0, "covered": set(),
        "category_counts": {category_id: 0 for category_id in category_limits},
    }]
    for candidate in pool:
        additions: list[dict[str, Any]] = []
        candidate_duration = int(candidate["duration_ms"])
        candidate_categories = _category_limit_units(candidate) & set(category_limits)
        for state in states:
            selected = state["selected"]
            if desired_count and len(selected) >= desired_count:
                continue
            if state["duration_ms"] + candidate_duration > maximum_ms:
                continue
            if any(_overlap(candidate, prior) for prior in selected):
                continue
            if not _product_scope_valid([*selected, candidate], skill, edit_spec):
                continue
            if candidate_categories and all(
                state["category_counts"][category_id] >= category_limits[category_id]
                for category_id in candidate_categories
            ):
                continue
            counts = dict(state["category_counts"])
            for category_id in candidate_categories:
                if counts[category_id] < category_limits[category_id]:
                    counts[category_id] += 1
            additions.append({
                "selected": [*selected, candidate],
                "duration_ms": state["duration_ms"] + candidate_duration,
                "covered": set(state["covered"]) | _coverage_units(candidate),
                "category_counts": counts,
            })
        states.extend(additions)
        states.sort(
            key=lambda state: _audio_plan_state_score(
                state, required, accepted_min_ms, target_min_ms, target_max_ms, target_ms,
                skill.get("feedback_calibration"), logic_complete_over_duration
            ),
            reverse=True,
        )
        states = states[:512]

    complete = [state for state in states if state["selected"] and required <= state["covered"]]
    if not complete:
        return []
    best = max(
        complete,
        key=lambda state: _audio_plan_state_score(
            state, required, accepted_min_ms, target_min_ms, target_max_ms, target_ms,
            skill.get("feedback_calibration"), logic_complete_over_duration
        ),
    )
    selected = sorted(
        (dict(item) for item in best["selected"]),
        key=lambda item: (int(item["start_ms"]), int(item["end_ms"]), -float(item.get("content_score", 0))),
    )
    intended = list(selected)
    if content_policy.get("allow_late_hook_to_front"):
        hook_candidates = [
            item for item in selected
            if item.get("context_complete")
            and ("hook" in set(item.get("roles", [])) or "hook" in set(item.get("structure", [])))
            and str((item.get("multimodal_review") or {}).get("decision")) == "approve"
            and float((item.get("multimodal_review") or {}).get("confidence", 0.0)) >= 0.75
            and not audio_selection_block_reason(
                item,
                skill.get("feedback_calibration"),
                allow_non_opening_supplement=allow_non_opening_supplement,
            )
        ]
        if hook_candidates:
            hook = max(
                hook_candidates,
                key=lambda item: (float(item.get("hook_score", 0)), float(item.get("content_score", 0))),
            )
            intended = [hook, *[item for item in selected if item is not hook]]
            if selected and hook is not selected[0]:
                hook["move_to_front"] = True
    intended_ids = {id(item): index for index, item in enumerate(intended)}
    for item in selected:
        item["plan_order"] = intended_ids[id(item)]
    return [candidate_to_segment(item) for item in selected]


def _audio_plan_state_score(
    state: dict[str, Any],
    required: set[str],
    accepted_min_ms: int,
    target_min_ms: int,
    target_max_ms: int,
    target_ms: int,
    feedback_calibration: dict[str, Any] | None = None,
    logic_complete_over_duration: bool = False,
) -> float:
    duration_ms = int(state["duration_ms"])
    required_bonus = 1_000_000 * len(required & set(state["covered"]))
    weighted_content = 0.0
    weights = {"product_detail": 4.0, "quote": 3.0, "price": 2.0, "cta": 1.0}
    for item in state["selected"]:
        # Reward enough duration to carry a complete thought, but do not let a
        # long low-confidence ASR block beat a shorter, much cleaner required
        # candidate merely because it contains more milliseconds.
        scored_duration_ms = min(3000, int(item.get("duration_ms", 0)))
        weighted_content += scored_duration_ms * weights.get(
            str(item.get("audio_content_kind")), 0.5
        )
        weighted_content += float(item.get("content_score", 0) or 0) * 2000
        weighted_content += float(item.get("subtitle_confidence", 0) or 0) * 2000
    flow_bonus = 0.0
    flow_preferences = (
        (feedback_calibration or {}).get("reference_audio_preferences") or {}
        if isinstance(feedback_calibration, dict) else {}
    )
    transition_counts = flow_preferences.get("content_kind_transitions") or {}
    if len(state["selected"]) > 1 and transition_counts:
        observed = 0
        total = sum(max(0, int(value)) for value in transition_counts.values()) or 1
        for previous, current in zip(state["selected"], state["selected"][1:]):
            pair = f"{previous.get('audio_content_kind') or _audio_content_kind(previous)}->{current.get('audio_content_kind') or _audio_content_kind(current)}"
            observed += max(0, int(transition_counts.get(pair, 0)))
        flow_bonus = 2500.0 * observed / max(1, total * (len(state["selected"]) - 1))
    # The paired-success library also records how long one coherent thought
    # normally holds and how smooth its sequence is.  Apply this only while
    # comparing multi-segment plans; it is a bounded preference, never a
    # reason to discard a currently grounded/required claim.
    if len(state["selected"]) > 1:
        try:
            target_segment_ms = int(flow_preferences.get("duration_median_ms") or 0)
        except (TypeError, ValueError):
            target_segment_ms = 0
        try:
            smoothness_target = max(0.0, min(1.0, float(
                flow_preferences.get("smoothness_score_median") or 0.0
            )))
        except (TypeError, ValueError):
            smoothness_target = 0.0
        try:
            pacing_target = max(0.0, min(1.0, float(
                flow_preferences.get("pacing_fit_median") or 0.0
            )))
        except (TypeError, ValueError):
            pacing_target = 0.0
        durations = [max(1, int(item.get("duration_ms") or 0)) for item in state["selected"]]
        average_duration = sum(durations) / len(durations)
        if target_segment_ms > 0:
            pacing_fit = max(0.0, 1.0 - abs(average_duration - target_segment_ms) / max(1000, target_segment_ms))
            flow_bonus += 900.0 * pacing_target * pacing_fit
        if average_duration > 0 and smoothness_target > 0:
            mean_deviation = sum(abs(value - average_duration) for value in durations) / len(durations)
            duration_stability = max(0.0, 1.0 - mean_deviation / average_duration)
            flow_bonus += 700.0 * smoothness_target * duration_stability
    if logic_complete_over_duration and duration_ms >= accepted_min_ms:
        # Once the eight-second floor is met, duration itself must not punish
        # a plan for retaining additional complete, relevant explanation.
        # Content quality and category limits decide where the story ends.
        duration_bonus = 8_000
    elif target_min_ms <= duration_ms <= target_max_ms:
        duration_bonus = 8_000 - abs(duration_ms - target_ms) * 0.1
    elif accepted_min_ms <= duration_ms < target_min_ms:
        duration_bonus = 3_000 - abs(duration_ms - target_ms) * 0.1
    elif duration_ms > target_max_ms:
        duration_bonus = -(duration_ms - target_max_ms) * 4.5
    else:
        duration_bonus = -max(0, accepted_min_ms - duration_ms) * 0.25
    return required_bonus + weighted_content + duration_bonus + flow_bonus


def _audio_content_kind(candidate: dict[str, Any]) -> str:
    structure = set(candidate.get("structure", []))
    if "product_demo" in structure or "main" in structure:
        return "product_detail"
    if "quote" in structure or "hook" in structure or "pain" in structure:
        return "quote"
    if "price_cta" in structure:
        text = re.sub(r"\s+", "", str(candidate.get("text", "")))
        return "price" if re.search(r"(?:\d|元|块|到手|价格|开价|只要)", text) else "cta"
    return "other"


def _product_scope_valid(
    candidates: list[dict[str, Any]],
    skill: dict[str, Any],
    edit_spec: dict[str, Any] | None = None,
) -> bool:
    """Reject known cross-product mixes unless one outfit relation proves them."""
    product_ids = {
        str(item.get("product_id") or "").strip()
        for item in candidates
        if str(item.get("product_id") or "").strip()
    }
    if len(product_ids) <= 1:
        return True
    modes = skill.get("output_modes", {}) if isinstance(skill.get("output_modes"), dict) else {}
    requested_mode = str(
        (edit_spec or {}).get("output", {}).get("mode")
        or (edit_spec or {}).get("intent", {}).get("output_mode")
        or modes.get("default")
        or "auto"
    )
    if requested_mode == "single_product":
        return False
    outfit = modes.get("outfit_bundle", {}) if isinstance(modes.get("outfit_bundle"), dict) else {}
    maximum_items = max(1, int(outfit.get("max_items", 1)))
    if len(product_ids) > maximum_items or outfit.get("allow_unrelated_items", True):
        return False
    known_product_candidates = [
        item for item in candidates if str(item.get("product_id") or "").strip()
    ]
    group_ids = {
        str(item.get("outfit_group_id") or "").strip()
        for item in known_product_candidates
    }
    if len(group_ids) == 1 and "" not in group_ids:
        return True
    declared_sets = [
        {
            str(product_id).strip()
            for product_id in (item.get("outfit_product_ids") or [])
            if str(product_id).strip()
        }
        for item in known_product_candidates
    ]
    return bool(declared_sets) and all(product_ids <= declared for declared in declared_sets)


def selection_plan_report(
    segments: list[dict[str, Any]], skill: dict[str, Any]
) -> dict[str, Any]:
    duration = skill.get("duration", {})
    actual_ms = sum(
        max(0, int(item.get("src_end_ms", 0)) - int(item.get("src_start_ms", 0)))
        for item in segments
    )
    minimum_ms = int(float(duration.get("min_seconds", 0)) * 1000)
    maximum_ms = int(float(duration.get("max_seconds", 0)) * 1000)
    target_range = duration.get("target_range_seconds") or {}
    target_min_ms = int(float(target_range.get("min", duration.get("target_seconds", 0))) * 1000)
    target_max_ms = int(float(target_range.get("max", duration.get("target_seconds", 0))) * 1000)
    if actual_ms < minimum_ms:
        decision = "review"
        reason = f"有效内容不足 {minimum_ms / 1000:g} 秒，不能生成正式成片"
    elif actual_ms > maximum_ms:
        decision = "block"
        reason = f"完整语义单元总时长超过 {maximum_ms / 1000:g} 秒，需要删除低优先级单元"
    else:
        decision = "pass"
        reason = f"音频方案已达到 {minimum_ms / 1000:g} 秒最低成片要求"
    def plan_order(item: dict[str, Any], fallback: int) -> int:
        value = item.get("plan_order")
        return fallback if value is None else int(value)

    ordered = sorted(segments, key=lambda item: plan_order(item, 10_000))
    product_ids = sorted({
        str(item.get("product_id") or "").strip()
        for item in segments
        if str(item.get("product_id") or "").strip()
    })
    visual_events = [
        event for item in segments
        for event in (item.get("visual_events") or [])
        if isinstance(event, dict)
    ]
    identity_states = {
        str(event.get("product_identity") or "unknown")
        for event in visual_events
        if event.get("analysis_mode") == "scene_sequence"
    }
    display_states = {
        str(event.get("display_validity") or "unknown")
        for event in visual_events
        if event.get("analysis_mode") == "scene_sequence"
    }
    if "conflict" in identity_states:
        identity_status = "conflict"
    elif identity_states and identity_states <= {"matched"} and product_ids:
        identity_status = "known"
    elif not identity_states and product_ids:
        identity_status = "known"
    else:
        identity_status = "review"
    if "valid" in display_states and "invalid" not in display_states:
        display_status = "valid"
    elif "invalid" in display_states and "valid" not in display_states:
        display_status = "invalid"
    else:
        display_status = "review"
    return {
        "schema_version": 1,
        "strategy": str((skill.get("content_policy") or {}).get("strategy") or "legacy"),
        "duration_decision": decision,
        "reason": reason,
        "actual_duration_ms": actual_ms,
        "accepted_range_ms": {"min": minimum_ms, "max": maximum_ms},
        "target_range_ms": {"min": target_min_ms, "max": target_max_ms},
        "within_target_range": target_min_ms <= actual_ms <= target_max_ms,
        "requires_human_review": bool((skill.get("human_review") or {}).get("required", False)),
        "output_mode": "outfit_bundle" if len(product_ids) > 1 else "single_product",
        "product_ids": product_ids,
        "product_identity_status": identity_status,
        "display_validity_status": display_status,
        "segments": [
            {
                "candidate_id": item.get("candidate_id"),
                "plan_order": plan_order(item, index),
                "audio_content_kind": item.get("audio_content_kind"),
                "text": item.get("text", ""),
                "src_start_ms": int(item.get("src_start_ms", 0)),
                "src_end_ms": int(item.get("src_end_ms", 0)),
            }
            for index, item in enumerate(ordered)
        ],
    }


def _coverage_units(candidate: dict[str, Any]) -> set[str]:
    return set(candidate.get("structure", [])) | set(candidate.get("roles", []))


def _category_limit_units(candidate: dict[str, Any]) -> set[str]:
    """Count a hook limit only for the actual opening role or primary hook."""
    structure = list(candidate.get("structure", []))
    units = set(structure)
    if (
        "hook" in units
        and "hook" not in set(candidate.get("roles", []))
        and (not structure or structure[0] != "hook")
    ):
        units.remove("hook")
    return units


def _promote_visual_product_demo(
    candidate: dict[str, Any],
    selection: dict[str, Any],
    skill: dict[str, Any],
) -> dict[str, Any]:
    """Let approved, continuous garment footage count as product demonstration."""
    if not selection.get("enforce_clothing_display_only"):
        return candidate
    review = candidate.get("multimodal_review") or {}
    if str(review.get("decision")) != "approve":
        return candidate
    events = [
        event for event in (candidate.get("visual_events") or [])
        if event.get("product_visible")
    ]
    if not events:
        return candidate
    start = int(candidate.get("start_ms", 0))
    end = int(candidate.get("end_ms", start))
    visible_ms = sum(
        max(0, min(end, int(event.get("end_ms", 0))) - max(start, int(event.get("start_ms", 0))))
        for event in events
    )
    minimum_ratio = max(0.0, min(1.0, float(selection.get("min_visual_audio_coverage_ratio", 0.65))))
    if end <= start or min(end - start, visible_ms) / (end - start) < minimum_ratio:
        return candidate
    structure = list(candidate.get("structure", []))
    if "product_demo" not in structure:
        structure.append("product_demo")
    labels = {
        str(item.get("id")): str(item.get("label"))
        for item in skill.get("categories", [])
    }
    categories = list(candidate.get("categories", []))
    product_label = labels.get("product_demo", "product_demo")
    if product_label not in categories:
        categories.append(product_label)
    return {
        **candidate,
        "structure": structure,
        "categories": categories,
        "visual_product_demo_promoted": True,
        "selection_reason": (
            str(candidate.get("selection_reason") or "")
            + "；多模态确认连续商品展示"
        ).strip("；"),
    }


def candidate_to_segment(candidate: dict[str, Any]) -> dict[str, Any]:
    first = (candidate.get("sentences") or [{}])[0]
    categories = candidate.get("categories") or [first.get("category", "unknown")]
    return {
        "category": categories[0],
        "category_id": (candidate.get("structure") or [first.get("category_id", "unknown")])[0],
        "purpose": " / ".join(categories),
        "text": candidate.get("text", ""),
        "src_start_ms": int(candidate["start_ms"]),
        "src_end_ms": int(candidate["end_ms"]),
        "source": "ranked_candidate",
        "candidate_id": candidate.get("candidate_id"),
        "structure": candidate.get("structure", []),
        "content_score": candidate.get("content_score"),
        "hook_score": candidate.get("hook_score"),
        "visual_score": candidate.get("visual_score"),
        "subtitle_confidence": candidate.get("subtitle_confidence"),
        "product_id": candidate.get("product_id"),
        "outfit_group_id": candidate.get("outfit_group_id"),
        "outfit_product_ids": candidate.get("outfit_product_ids", []),
        "risk_flags": candidate.get("risk_flags", []),
        "selection_reason": candidate.get("selection_reason", ""),
        "score_breakdown": candidate.get("score_breakdown", {}),
        "visual_events": candidate.get("visual_events", []),
        "boundary_evidence": candidate.get("boundary_evidence", {}),
        "roles": candidate.get("roles", []),
        "has_end_anchor": bool(candidate.get("has_end_anchor")),
        "variant": candidate.get("variant"),
        "hard_reject": bool(candidate.get("hard_reject")),
        "visual_boundary_evidence": candidate.get("visual_boundary_evidence", {}),
        "human_visual_fit": candidate.get("human_visual_fit"),
        "feedback_calibration_applied": bool(candidate.get("feedback_calibration_applied")),
        "experience_rescued": bool(candidate.get("experience_rescued")),
        "local_experience": candidate.get("local_experience", {}),
        "step3_experience_evidence": candidate.get("step3_experience_evidence", {}),
        "multimodal_review": candidate.get("multimodal_review", {}),
        "visual_product_demo_promoted": bool(candidate.get("visual_product_demo_promoted")),
        "audio_content_kind": candidate.get("audio_content_kind"),
        "content_priority": candidate.get("content_priority"),
        "plan_order": candidate.get("plan_order"),
        "move_to_front": bool(candidate.get("move_to_front")),
        "context_complete": bool(candidate.get("context_complete")),
        "full_audio_pool_reviewed": bool(candidate.get("full_audio_pool_reviewed")),
        "full_audio_pool_reviews": candidate.get("full_audio_pool_reviews", []),
        "full_audio_pool_category_ids": candidate.get("full_audio_pool_category_ids", []),
        "audio_pool_information_density": candidate.get("audio_pool_information_density"),
        "audio_pool_boundary_needs_repair": bool(
            candidate.get("audio_pool_boundary_needs_repair")
        ),
        "full_audio_pool_original_range_ms": [
            int(candidate["start_ms"]), int(candidate["end_ms"])
        ] if candidate.get("full_audio_pool_reviewed") else None,
    }


def _average(values: list[Any]) -> float:
    known = [float(value) for value in values if value is not None]
    return sum(known) / len(known) if known else 0.0


def _av_consistency(candidate: dict[str, Any], events: list[dict[str, Any]]) -> float:
    if not events:
        return 0.5
    structure = set(candidate.get("structure", []))
    product_ok = "product_demo" not in structure or any(item.get("product_visible") for item in events)
    price_ok = "price_cta" not in structure or any(item.get("price_visible") for item in events)
    return (float(product_ok) + float(price_ok)) / 2


def _repetition_ratio(text: str) -> float:
    tokens = re.findall(r"[\u4e00-\u9fff]{2,}|[A-Za-z0-9]+", text)
    return 0.0 if not tokens else 1 - len(set(tokens)) / len(tokens)


def _similarity(left: str, right: str) -> float:
    def grams(value: str) -> set[str]:
        compact = re.sub(r"\s+", "", value)
        return {compact[index:index + 2] for index in range(max(0, len(compact) - 1))}
    a, b = grams(left), grams(right)
    return len(a & b) / len(a | b) if a and b else 0.0


def _overlap(left: dict[str, Any], right: dict[str, Any]) -> bool:
    return int(left["start_ms"]) < int(right["end_ms"]) and int(left["end_ms"]) > int(right["start_ms"])


def _human_visual_fit(
    candidate: dict[str, Any], calibration: dict[str, Any]
) -> tuple[float, dict[str, Any]]:
    """Compare candidate boundary events with visual states chosen by people."""
    preferences = calibration.get("visual_preferences") if isinstance(calibration, dict) else None
    reference_preferences = calibration.get("reference_visual_preferences") if isinstance(calibration, dict) else None
    if isinstance(reference_preferences, dict):
        preferences = _merge_visual_preferences(preferences, reference_preferences)
    if not isinstance(preferences, dict):
        return 0.5, {"used": False, "reason": "no_visual_history"}
    opening_states = preferences.get("opening_states") or {}
    ending_states = preferences.get("ending_states") or {}
    if not opening_states and not ending_states:
        return 0.5, {"used": False, "reason": "no_visual_history"}
    events = [item for item in (candidate.get("visual_events") or []) if isinstance(item, dict)]
    if not events:
        return 0.5, {"used": False, "reason": "vision_unavailable"}
    events.sort(key=lambda item: int(item.get("start_ms", 0)))
    start = int(candidate.get("start_ms", 0))
    end = int(candidate.get("end_ms", start + 1))

    def boundary(timestamp: int, prefer_last: bool) -> dict[str, Any]:
        matches = [
            item for item in events
            if int(item.get("start_ms", 0)) <= timestamp < int(item.get("end_ms", 0))
        ]
        if matches:
            return matches[-1] if prefer_last else matches[0]
        return min(events, key=lambda item: abs(int(item.get("start_ms", 0)) - timestamp))

    opening = boundary(start, False)
    ending = boundary(max(start, end - 1), True)

    def state_fit(item: dict[str, Any], counts: dict[str, Any]) -> float:
        if not counts:
            return 0.5
        total = sum(max(0, int(value)) for value in counts.values()) or 1
        state = str(item.get("state") or "unknown")
        if state in {"unknown", "invalid"}:
            return 0.2
        return float(counts.get(state, 0)) / total if state in counts else 0.15

    opening_fit = state_fit(opening, opening_states)
    ending_fit = state_fit(ending, ending_states)
    quality_values: list[float] = []
    for item, target in (
        (opening, preferences.get("opening_quality_median")),
        (ending, preferences.get("ending_quality_median")),
    ):
        if target is not None and item.get("visual_quality") is not None:
            quality_values.append(max(0.0, 1.0 - abs(float(item["visual_quality"]) - float(target))))
    quality_fit = sum(quality_values) / len(quality_values) if quality_values else 0.5
    continuity_fit = 0.5
    if preferences.get("continuous_product_display_preferred"):
        visible_ranges = sorted(
            (
                int(item.get("start_ms", 0)),
                int(item.get("end_ms", 0)),
            )
            for item in events
            if bool(item.get("product_visible"))
            and int(item.get("end_ms", 0)) > int(item.get("start_ms", 0))
        )
        merged_ranges: list[tuple[int, int]] = []
        for range_start, range_end in visible_ranges:
            if merged_ranges and range_start <= merged_ranges[-1][1]:
                merged_ranges[-1] = (merged_ranges[-1][0], max(merged_ranges[-1][1], range_end))
            else:
                merged_ranges.append((range_start, range_end))
        covered_ms = sum(range_end - range_start for range_start, range_end in merged_ranges)
        continuity_fit = max(0.0, min(1.0, covered_ms / max(1, end - start)))
    fit_values = [opening_fit, ending_fit, quality_fit]
    if preferences.get("continuous_product_display_preferred"):
        fit_values.append(continuity_fit)
    fit = max(0.0, min(1.0, sum(fit_values) / len(fit_values)))
    return fit, {
        "used": True,
        "opening_state": str(opening.get("state") or "unknown"),
        "ending_state": str(ending.get("state") or "unknown"),
        "preferred_opening_state": preferences.get("preferred_opening_state"),
        "preferred_ending_state": preferences.get("preferred_ending_state"),
        "opening_fit": round(opening_fit, 4),
        "ending_fit": round(ending_fit, 4),
        "quality_fit": round(quality_fit, 4),
        "continuity_fit": round(continuity_fit, 4),
        "confidence": round(min(1.0, float(calibration.get("confidence") or 0.0)), 4),
    }


def _reference_audio_fit(
    candidate: dict[str, Any], calibration: dict[str, Any]
) -> tuple[float, dict[str, Any]]:
    """Score a candidate against successful audio structures with a bounded bonus."""
    preferences = (
        calibration.get("reference_audio_preferences")
        if isinstance(calibration, dict) else None
    )
    if not isinstance(preferences, dict) or int(preferences.get("sample_count") or 0) <= 0:
        return 0.5, {"used": False, "reason": "no_success_audio_history"}
    from .reference_temporal_ranker import score_reference_text, train_reference_model

    structures = [str(item) for item in (candidate.get("structure") or []) if str(item)]
    kind = str(candidate.get("audio_content_kind") or "").strip()
    category = str(candidate.get("category_id") or "").strip()
    if not category and len(structures) == 1:
        category = structures[0]

    def count_fit(values: list[str], counts: dict[str, Any]) -> float:
        total = sum(max(0, int(value)) for value in counts.values()) if counts else 0
        if not total or not values:
            return 0.5
        return max((max(0, int(counts.get(value, 0))) / total for value in values), default=0.0)

    structure_fit = count_fit(structures, preferences.get("structure_counts") or {})
    category_fit = count_fit([category] if category else [], preferences.get("category_counts") or {})
    kind_fit = count_fit([kind] if kind else [], preferences.get("content_kind_counts") or {})
    learned_terms = {
        str(term) for term, value in (preferences.get("key_term_counts") or {}).items()
        if int(value or 0) > 0
    }
    candidate_terms = set(re.findall(r"[\u4e00-\u9fff]{2,}|[A-Za-z][A-Za-z0-9]{1,}", str(candidate.get("text") or "")))
    term_fit = (
        len(candidate_terms & learned_terms) / max(1, len(candidate_terms))
        if learned_terms and candidate_terms else 0.5
    )
    term_fit = max(0.0, min(1.0, term_fit))
    negative_terms = {
        str(term) for term, value in (preferences.get("negative_key_term_counts") or {}).items()
        if int(value or 0) > 0
    }
    negative_overlap = (
        len(candidate_terms & negative_terms) / max(1, len(candidate_terms))
        if negative_terms and candidate_terms else 0.0
    )
    negative_structure_counts = preferences.get("negative_structure_counts") or {}
    negative_structure_hit = max(
        (int(negative_structure_counts.get(item, 0)) for item in structures), default=0
    )
    negative_structure_total = sum(max(0, int(value)) for value in negative_structure_counts.values()) or 1
    negative_structure_fit = min(1.0, negative_structure_hit / negative_structure_total)
    duration = int(candidate.get("duration_ms") or 0)
    duration_targets = preferences.get("duration_median_by_structure_ms") or {}
    target = next(
        (int(duration_targets[item]) for item in structures if duration_targets.get(item)),
        int(preferences.get("duration_median_ms") or 0),
    )
    duration_fit = (
        max(0.0, 1.0 - abs(duration - target) / max(1000, target))
        if duration > 0 and target > 0 else 0.5
    )
    text = str(candidate.get("text") or "")
    speech_density = len(text) / max(0.001, duration / 1000) if duration > 0 else 0.0
    density_target = float(preferences.get("speech_density_median") or 0.0)
    density_fit = (
        max(0.0, 1.0 - abs(speech_density - density_target) / max(1.0, density_target))
        if speech_density > 0 and density_target > 0 else 0.5
    )
    semantic_target = float(preferences.get("semantic_complete_ratio_median") or 0.0)
    semantic_fit = 1.0 if candidate.get("context_complete") else max(0.0, 1.0 - semantic_target)
    lightweight_model = train_reference_model({
        "temporal_ranker": {
            "positive_phrases": preferences.get("phrase_examples") or [],
            "negative_phrases": preferences.get("negative_phrase_examples") or [],
        }
    })
    lightweight_score = score_reference_text(text, lightweight_model)
    fit = max(0.0, min(1.0,
        0.20 * structure_fit + 0.10 * category_fit + 0.05 * kind_fit
        + 0.10 * duration_fit + 0.05 * density_fit + 0.10 * semantic_fit + 0.05 * term_fit
        + 0.35 * lightweight_score
        - 0.10 * negative_overlap - 0.10 * negative_structure_fit
    ))
    confidence = max(0.0, min(1.0, float(preferences.get("confidence") or 0.0)))
    return fit, {
        "used": True,
        "sample_count": int(preferences.get("sample_count") or 0),
        "confidence": round(confidence, 4),
        "structure_fit": round(structure_fit, 4),
        "category_fit": round(category_fit, 4),
        "content_kind_fit": round(kind_fit, 4),
        "duration_fit": round(duration_fit, 4),
        "speech_density_fit": round(density_fit, 4),
        "semantic_fit": round(semantic_fit, 4),
        "key_term_fit": round(term_fit, 4),
        "negative_term_overlap": round(negative_overlap, 4),
        "negative_structure_fit": round(negative_structure_fit, 4),
        "lightweight_ranker_score": round(lightweight_score, 4),
        "lightweight_ranker_positive_count": int(lightweight_model.get("positive_count") or 0),
        "lightweight_ranker_negative_count": int(lightweight_model.get("negative_count") or 0),
        "target_duration_ms": target or None,
    }


def _merge_visual_preferences(
    reviewed: dict[str, Any] | None,
    references: dict[str, Any],
) -> dict[str, Any]:
    """Combine human reviews with positive reference-video evidence."""
    result = dict(reviewed or {})
    for key in ("opening_states", "ending_states"):
        counts: dict[str, int] = {}
        for source in (reviewed or {}, references):
            for state, value in (source.get(key) or {}).items():
                try:
                    counts[str(state)] = counts.get(str(state), 0) + max(0, int(value))
                except (TypeError, ValueError):
                    continue
        result[key] = counts
        preferred_key = "preferred_opening_state" if key == "opening_states" else "preferred_ending_state"
        result[preferred_key] = max(counts, key=lambda state: (counts[state], state)) if counts else None
    result["sample_count"] = int((reviewed or {}).get("sample_count") or 0) + int(
        references.get("sample_count") or 0
    )
    # Preserve executable visual policies learned from positive reference
    # clips. These are intentionally explicit constraints rather than opaque
    # score adjustments, so downstream selection can enforce them.
    for key in (
        "display_coverage_ratio_median",
        "display_run_count_median",
        "visual_state_changes_median",
        "continuous_product_display_preferred",
        "duplicate_source_intervals",
        "allow_source_reuse",
        "transition_style",
    ):
        if key in references:
            result[key] = references[key]
    return result


def _structure_order(item: dict[str, Any]) -> int:
    structure = item.get("structure", [])
    for index, category in enumerate(("hook", "pain", "product_demo", "main", "quote", "price_cta")):
        if category in structure:
            return index
    return 99
