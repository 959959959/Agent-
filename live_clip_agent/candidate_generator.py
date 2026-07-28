"""Generate complete, continuous sales-event candidates before editing."""

from __future__ import annotations

from typing import Any, Callable

from .selector import classify_by_skill, normalize_model_classifications
from .vision_analysis import overlapping_events


def generate_candidates(
    sentences: list[dict[str, Any]],
    skill: dict[str, Any],
    vision_events: list[dict[str, Any]] | None = None,
    classifier: Callable | None = None,
) -> list[dict[str, Any]]:
    minimum_ms = int(skill.get("selection", {}).get("min_segment_ms", 1000))
    usable = [item for item in sentences if int(item.get("end_ms", item.get("end", 0))) - int(item.get("start_ms", item.get("start", 0))) >= minimum_ms]
    if not usable:
        return []
    raw = classifier(usable, skill) if classifier else classify_by_skill(usable, skill)
    classified = normalize_model_classifications(raw, usable, skill) if classifier else raw
    labels = {index: label for index, label in classified}
    category_by_label = {item["label"]: item for item in skill["categories"]}
    max_gap = int(skill.get("selection", {}).get("candidate_max_gap_ms", 2_000))
    max_duration = int(float(skill["duration"].get("max_seconds", 90)) * 1000)
    groups: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for index, sentence in enumerate(usable):
        label = labels.get(index, "discard")
        if label == "discard":
            continue
        start = int(sentence.get("cut_start_ms", sentence.get("start_ms", sentence.get("start", 0))))
        end = int(sentence.get("cut_end_ms", sentence.get("end_ms", sentence.get("end", 0))))
        item = {**sentence, "start_ms": start, "end_ms": end, "category": label, "category_id": category_by_label[label]["id"]}
        if current and (start - int(current[-1]["end_ms"]) > max_gap or end - int(current[0]["start_ms"]) > max_duration):
            groups.append(current)
            current = []
        current.append(item)
        if item["category_id"] == "price_cta":
            groups.append(current)
            current = []
    if current:
        groups.append(current)

    candidates: list[dict[str, Any]] = []
    for group in groups:
        start, end = int(group[0]["start_ms"]), int(group[-1]["end_ms"])
        structure = list(dict.fromkeys(item["category_id"] for item in group))
        risks = sorted({flag for item in group for flag in item.get("risk_flags", [])})
        product_ids = {str(item["product_id"]) for item in group if item.get("product_id")}
        events = overlapping_events(vision_events or [], start, end)
        if len(product_ids) > 1:
            risks.append("multiple_products")
        context_complete = structure[0] in {"hook", "pain", "product_demo", "main"} and not _starts_with_context_dependency(group[0].get("text", ""))
        if not context_complete:
            risks.append("context_incomplete")
        candidates.append({
            "candidate_id": f"candidate_{len(candidates) + 1:05d}",
            "start_ms": start,
            "end_ms": end,
            "duration_ms": end - start,
            "product_id": next(iter(product_ids), None),
            "sentences": group,
            "visual_events": events,
            "structure": structure,
            "categories": list(dict.fromkeys(item["category"] for item in group)),
            "context_complete": context_complete,
            "text": "".join(str(item.get("text", "")) for item in group),
            "subtitle_confidence": _average([item.get("confidence") for item in group]),
            "risk_flags": sorted(set(risks)),
        })
    return candidates


def _average(values: list[Any]) -> float | None:
    known = [float(value) for value in values if value is not None]
    return round(sum(known) / len(known), 4) if known else None


def _starts_with_context_dependency(text: str) -> bool:
    compact = str(text).lstrip("，。！？,.!? ")
    return compact.startswith(("这个", "那个", "它", "这款呢", "所以呢", "然后呢", "刚才"))
