"""Orchestrate the v1 precision-analysis artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from .asr_pipeline import normalize_asr_result
from .candidate_generator import generate_candidates
from .candidate_ranker import plan_segments, rank_candidates
from .contracts import ContractError
from .feedback_store import FeedbackStore
from .vision_analysis import analyze_candidate_windows, overlapping_events


def analyze_for_selection(
    raw_asr: dict[str, Any],
    skill: dict[str, Any],
    work_dir: str | Path,
    *,
    vision: dict[str, Any] | None = None,
    video: str | Path | None = None,
    hotwords: dict[str, Any] | None = None,
    classifier: Callable | None = None,
    feedback_db: str | Path | None = None,
    session_id: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Path]]:
    """Build normalized evidence and return ranked, planned timeline segments."""
    target = Path(work_dir)
    target.mkdir(parents=True, exist_ok=True)
    asr_v2 = normalize_asr_result(raw_asr, hotwords)
    vision_result = vision if isinstance(vision, dict) else {
        "schema_version": 1,
        "events": [],
        "status": "not_provided",
        "risk_flags": ["vision_unavailable"],
    }
    candidates = generate_candidates(asr_v2["sentences"], skill, vision_result.get("events", []), classifier)
    if video is not None and vision is None and candidates:
        vision_result = analyze_candidate_windows(video, candidates)
        for candidate in candidates:
            candidate["visual_events"] = overlapping_events(
                vision_result.get("events", []), candidate["start_ms"], candidate["end_ms"]
            )
    if not candidates:
        raise ContractError("未生成满足最短时长与语义连续性的候选片段")
    ranked = rank_candidates(candidates, skill)
    segments = plan_segments(ranked, skill)
    if not segments:
        raise ContractError("候选评分后没有达到 Skill 要求的可用片段")
    required = {item["id"] for item in skill["categories"] if item.get("required")}
    covered = {category for segment in segments for category in segment.get("structure", [])}
    missing = required - covered
    if missing:
        raise ContractError(f"候选片段缺少 Skill 必需结构：{', '.join(sorted(missing))}")
    artifacts = {
        "asr": _write(target / "asr_result_v2.json", asr_v2),
        "vision": _write(target / "vision_events.json", vision_result),
        "candidates": _write(target / "candidates.json", {"schema_version": 1, "candidates": candidates}),
        "ranked": _write(target / "ranked_candidates.json", {"schema_version": 1, "candidates": ranked}),
    }
    if feedback_db is not None:
        FeedbackStore(feedback_db).save_analysis(
            session_id or target.name,
            str(video or ""),
            asr_v2,
            vision_result,
            ranked,
        )
    return segments, artifacts


def _write(path: Path, payload: Any) -> Path:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
