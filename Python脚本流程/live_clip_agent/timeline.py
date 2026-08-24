"""平台无关的统一时间线。"""

from __future__ import annotations

from typing import Any, Iterable

from .contracts import ContractError


def build_timeline(source_id: str, segments: Iterable[dict[str, Any]], packaging=None) -> dict[str, Any]:
    clips = []
    cursor = 0
    for index, segment in enumerate(segments):
        start = int(segment["src_start_ms"])
        end = int(segment["src_end_ms"])
        if end <= start:
            raise ContractError(f"片段 {index} 的结束时间必须大于开始时间")
        duration = end - start
        clip = {
                "clip_id": f"clip_{index:03d}",
                "source_id": source_id,
                "source_start_ms": start,
                "source_end_ms": end,
                "timeline_start_ms": cursor,
                "timeline_end_ms": cursor + duration,
                "category": segment.get("category", "unknown"),
                "purpose": segment.get("purpose", segment.get("category", "unknown")),
                "text": segment.get("text", ""),
                "evidence": {
                    "origin": segment.get("source", "asr"),
                    "asr_start_ms": start,
                    "asr_end_ms": end,
                    "candidate_id": segment.get("candidate_id"),
                    "score_breakdown": segment.get("score_breakdown", {}),
                    "visual_events": segment.get("visual_events", []),
                    "boundary_evidence": segment.get("boundary_evidence", {}),
                    "multimodal_review": segment.get("multimodal_review", {}),
                },
            }
        for field in (
            "content_score", "hook_score", "visual_score", "subtitle_confidence",
            "product_id", "risk_flags", "selection_reason", "structure",
            "roles", "outfit_group_id", "outfit_product_ids",
            "audio_content_kind", "content_priority", "plan_order",
        ):
            if field in segment:
                clip[field] = segment[field]
        clips.append(clip)
        cursor += duration
    timeline = {
        "schema_version": 1,
        "source_id": source_id,
        "duration_ms": cursor,
        "clips": clips,
        "packaging": list(packaging or []),
    }
    validate_timeline(timeline)
    return timeline


def validate_timeline(timeline: dict[str, Any]) -> None:
    if timeline.get("schema_version") != 1:
        raise ContractError("统一时间线 schema_version 必须是 1")
    clips = timeline.get("clips")
    if not isinstance(clips, list) or not clips:
        raise ContractError("统一时间线至少需要一个片段")
    expected_start = 0
    source_ranges: dict[str, list[tuple[int, int]]] = {}
    for index, clip in enumerate(clips):
        start = int(clip.get("source_start_ms", -1))
        end = int(clip.get("source_end_ms", -1))
        timeline_start = int(clip.get("timeline_start_ms", -1))
        timeline_end = int(clip.get("timeline_end_ms", -1))
        if start < 0 or end <= start:
            raise ContractError(f"统一时间线片段 {index} 的来源时间无效")
        if timeline_start != expected_start or timeline_end <= timeline_start:
            raise ContractError(f"统一时间线片段 {index} 不连续")
        if timeline_end - timeline_start != end - start:
            raise ContractError(f"统一时间线片段 {index} 的源/目标时长不一致")
        source_id = str(clip.get("source_id", timeline.get("source_id", "")))
        ranges = source_ranges.setdefault(source_id, [])
        if any(start < existing_end and end > existing_start for existing_start, existing_end in ranges):
            raise ContractError(f"统一时间线片段 {index} 与同源片段重叠")
        ranges.append((start, end))
        expected_start = timeline_end
    if int(timeline.get("duration_ms", -1)) != expected_start:
        raise ContractError("统一时间线总时长与片段不一致")
