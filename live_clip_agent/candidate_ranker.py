"""Explainable candidate scoring, deduplication and final planning."""

from __future__ import annotations

import re
from typing import Any, Iterable


DEFAULT_WEIGHTS = {
    "hook": 0.20, "product": 0.15, "visual": 0.15, "price": 0.10,
    "emotion": 0.10, "information_density": 0.10, "semantic_complete": 0.10,
    "av_consistency": 0.05, "case_similarity": 0.05,
}


def score_candidate(candidate: dict[str, Any], weights: dict[str, float] | None = None) -> dict[str, Any]:
    weights = {**DEFAULT_WEIGHTS, **(weights or {})}
    structure = set(candidate.get("structure", []))
    text = str(candidate.get("text", ""))
    events = candidate.get("visual_events", [])
    known_events = [event for event in events if event.get("state") != "unknown"]
    product_events = [event for event in known_events if event.get("product_visible")]
    price_events = [event for event in known_events if event.get("price_visible")]
    details = {
        "hook": 1.0 if structure & {"hook", "pain"} else 0.25,
        "product": min(1.0, (1.0 if "product_demo" in structure else 0.2) + min(0.4, len(structure) * 0.1)),
        "visual": _average([event.get("visual_quality", 0) for event in product_events]) if product_events else (0.5 if not known_events else 0.0),
        "price": 1.0 if "price_cta" in structure and (price_events or not known_events) else (0.6 if "price_cta" in structure else 0.0),
        "emotion": min(1.0, 0.25 + text.count("！") * 0.2 + sum(token in text for token in ("太", "真", "绝", "一定", "赶紧")) * 0.1),
        "information_density": min(1.0, len(set(structure)) / 4 + min(len(text) / max(candidate.get("duration_ms", 1) / 1000, 1) / 8, 0.5)),
        "semantic_complete": 1.0 if candidate.get("context_complete") else 0.2,
        "av_consistency": _av_consistency(candidate, known_events),
        "case_similarity": max(0.0, min(1.0, float(candidate.get("case_similarity", 0.5)))),
    }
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
    if _repetition_ratio(text) > 0.35:
        penalties["repeated_expression"] = 0.10
        risks.add("repeated_expression")
    weighted = sum(details[name] * weight for name, weight in weights.items())
    total = max(0.0, min(1.0, weighted - sum(penalties.values())))
    strongest = sorted(details, key=details.get, reverse=True)[:2]
    reason = "、".join({"hook": "开头钩子", "product": "商品卖点", "visual": "商品画面", "price": "价格行动", "emotion": "情绪", "information_density": "信息密度", "semantic_complete": "语义完整", "av_consistency": "视听一致", "case_similarity": "案例匹配"}[key] for key in strongest)
    return {
        **candidate,
        "score_breakdown": {key: round(value, 4) for key, value in details.items()},
        "penalties": penalties,
        "content_score": round(total, 4),
        "hook_score": round(details["hook"], 4),
        "visual_score": round(details["visual"], 4),
        "risk_flags": sorted(risks),
        "selection_reason": f"{reason}证据较强",
    }


def rank_candidates(candidates: Iterable[dict[str, Any]], skill: dict[str, Any]) -> list[dict[str, Any]]:
    weights = skill.get("ranking", {}).get("weights", {}) if isinstance(skill.get("ranking"), dict) else {}
    ranked = sorted((score_candidate(item, weights) for item in candidates), key=lambda item: (-item["content_score"], item["start_ms"], item["candidate_id"]))
    unique: list[dict[str, Any]] = []
    for candidate in ranked:
        if any(_similarity(candidate.get("text", ""), kept.get("text", "")) >= 0.82 for kept in unique):
            continue
        unique.append(candidate)
    for index, item in enumerate(unique, 1):
        item["rank"] = index
    return unique


def plan_segments(ranked: list[dict[str, Any]], skill: dict[str, Any]) -> list[dict[str, Any]]:
    """Choose non-overlapping candidates while preserving required structure."""
    if not ranked:
        return []
    max_total = int(float(skill["duration"]["max_seconds"]) * 1000)
    target = int(float(skill["duration"]["target_seconds"]) * 1000)
    min_score = float(skill.get("output", {}).get("min_content_score", 0.0))
    required = {item["id"] for item in skill["categories"] if item.get("required")}
    selected: list[dict[str, Any]] = []
    covered: set[str] = set()
    duration = 0
    pool = sorted(ranked, key=lambda item: (-(len(required & set(item.get("structure", [])))), -item["content_score"], item["start_ms"]))
    for candidate in pool:
        adds_required = bool((required - covered) & set(candidate.get("structure", [])))
        if candidate["content_score"] < min_score and not adds_required:
            continue
        if duration + int(candidate["duration_ms"]) > max_total:
            continue
        if any(_overlap(candidate, prior) for prior in selected):
            continue
        selected.append(candidate)
        duration += int(candidate["duration_ms"])
        covered.update(candidate.get("structure", []))
        if duration >= target and required <= covered:
            break
    selected.sort(key=lambda item: (_structure_order(item), -item["content_score"], item["start_ms"]))
    return [candidate_to_segment(item) for item in selected]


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
        "risk_flags": candidate.get("risk_flags", []),
        "selection_reason": candidate.get("selection_reason", ""),
        "score_breakdown": candidate.get("score_breakdown", {}),
        "visual_events": candidate.get("visual_events", []),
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


def _structure_order(item: dict[str, Any]) -> int:
    structure = item.get("structure", [])
    for index, category in enumerate(("hook", "pain", "product_demo", "main", "quote", "price_cta")):
        if category in structure:
            return index
    return 99
