"""Automatic candidate review before human confirmation."""

from __future__ import annotations

from typing import Any


def review_candidate(
    candidate: dict[str, Any],
    skill: dict[str, Any],
    edit_spec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Attach an explainable automatic review without hiding uncertainty."""
    reasons: list[str] = []
    risks = {str(item) for item in candidate.get("risk_flags", [])}
    structure = {str(item) for item in candidate.get("structure", [])}
    # Hook is an editing role and may be attached to a product-demo take.
    # Treat roles as coverage so a valid hook+product candidate is not rejected
    # merely because "hook" is absent from its content categories.
    coverage = structure | {str(item) for item in candidate.get("roles", [])}
    spec_required = {
        str(item) for item in (edit_spec or {}).get("intent", {}).get("must_preserve", [])
    }
    skill_required = {
        str(item["id"]) for item in skill.get("categories", []) if item.get("required")
    }
    required = spec_required | skill_required
    selection = skill.get("selection", {}) if isinstance(skill.get("selection"), dict) else {}
    # A product-demo-only candidate is intentionally built from visual
    # continuity.  Do not hard-reject it for an ASR-only category such as
    # price_cta; that would make the visual fallback impossible whenever the
    # spoken CTA is generic or absent.
    visual_only = bool(
        candidate.get("visual_only")
        or (candidate.get("boundary_evidence") or {}).get("visual_only")
    )
    if selection.get("product_demo_only") and visual_only:
        allowed = {str(item) for item in (selection.get("allowed_category_ids") or [])}
        if allowed:
            required &= allowed
    missing = sorted(required - coverage)
    missing_spec = sorted(spec_required - coverage)
    if missing:
        reasons.append("missing_required_content")
    if "context_incomplete" in risks:
        reasons.append("context_incomplete")
    if "multiple_products" in risks:
        reasons.append("multiple_products")
    if "product_identity_conflict" in risks:
        reasons.append("product_identity_conflict")
    elif "product_identity_uncertain" in risks:
        reasons.append("product_identity_uncertain")
    if "invalid_product_display" in risks:
        reasons.append("invalid_product_display")
    elif "product_display_uncertain" in risks:
        reasons.append("product_display_uncertain")
    if "partially_invalid_product_display" in risks:
        reasons.append("partially_invalid_product_display")
    if "post_cta_included" in risks or candidate.get("post_cta_included"):
        reasons.append("post_cta_filler")
    if "no_product_visual" in risks:
        reasons.append("product_visual_mismatch")
    min_score = float(skill.get("output", {}).get("min_content_score", 0.0))
    score = float(candidate.get("content_score") or 0.0)
    if score < min_score:
        reasons.append("low_content_score")
    known_events = [item for item in candidate.get("visual_events", []) if item.get("state") != "unknown"]
    if not known_events:
        reasons.append("vision_unavailable")
    visual_fit = candidate.get("human_visual_fit")
    visual_evidence = candidate.get("visual_boundary_evidence") or {}
    if visual_evidence.get("used") and visual_fit is not None and float(visual_fit) < 0.35:
        reasons.append("human_visual_preference_mismatch")
    # Skill-required and EditSpec must-preserve categories are whole-timeline
    # contracts. A product-detail candidate and a price/CTA candidate may be
    # separate source units; the composed timeline is validated after
    # planning. Missing units therefore require review but do not hard-reject
    # an otherwise usable candidate.
    hard_reject = (
        bool(candidate.get("hard_reject"))
        or "post_cta_filler" in reasons
    )
    status = "rejected" if hard_reject else ("needs_review" if reasons else "approved")
    return {
        "status": status,
        "reasons": sorted(set(reasons)),
        "confidence": round(max(0.0, min(1.0, score)), 4),
        "automatic": True,
        "human_visual_fit": visual_fit,
        "visual_boundary_evidence": visual_evidence,
    }


def review_candidates(
    candidates: list[dict[str, Any]],
    skill: dict[str, Any],
    edit_spec: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    return [{**candidate, "auto_review": review_candidate(candidate, skill, edit_spec)} for candidate in candidates]
