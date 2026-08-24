"""Analyze successful finished clips and extract reusable audio/visual preferences."""

from __future__ import annotations

import statistics
import subprocess
import json
import re
import difflib
from pathlib import Path
from typing import Any

from .candidate_generator import generate_candidates, generate_visual_candidates
from .transcription import transcribe
from .vision_analysis import analyze_candidate_windows


def analyze_reference_video(
    video: str | Path,
    skill: dict[str, Any],
    *,
    analyzer=None,
    analyze_audio: bool = False,
    work_dir: str | Path | None = None,
    root: str | Path | None = None,
) -> dict[str, Any]:
    """Return a reusable profile for one externally edited successful clip.

    Audio analysis is opt-in so callers that only need visual calibration keep
    their previous lightweight behaviour.  The learned profile deliberately
    contains relative structure/duration evidence, not source timestamps or a
    copy of the transcript.
    """
    source = Path(video).expanduser().resolve()
    duration_ms = _probe_duration_ms(source)
    if duration_ms is None:
        raise ValueError(f"无法读取参考视频时长：{source}")
    vision = analyze_candidate_windows(
        source,
        [{"start_ms": 0, "end_ms": duration_ms}],
        analyzer=analyzer,
    )
    candidates = generate_visual_candidates([], skill, vision.get("events", []))
    product_durations = [int(item["duration_ms"]) for item in candidates]
    display_events = [
        item for item in vision.get("events", [])
        if isinstance(item, dict) and bool(item.get("product_visible"))
    ]
    display_ranges = _merge_ranges(
        (int(item.get("start_ms", 0)), min(duration_ms, int(item.get("end_ms", 0))))
        for item in display_events
    )
    display_coverage_ms = sum(end - start for start, end in display_ranges)
    state_changes = sum(
        1 for previous, current in zip(display_events, display_events[1:])
        if str(previous.get("state") or "") != str(current.get("state") or "")
    )
    first = candidates[0] if candidates else None
    last = candidates[-1] if candidates else None

    def boundary(candidate: dict[str, Any] | None, side: str) -> dict[str, Any]:
        events = list((candidate or {}).get("visual_events") or [])
        # Vision can legitimately produce no product-display candidate (for
        # example when the provider is unavailable or every observation is
        # ``unknown``).  A reference sample still contains useful audio
        # evidence in that case, so degrade only its visual boundary instead
        # of aborting the entire paired-learning job with ``events[0]``.
        event = (events[0] if side == "opening" else events[-1]) if events else None
        if not event:
            return {"state": "unknown"}
        return {
            "state": str(event.get("state") or "unknown"),
            "product_visible": bool(event.get("product_visible")),
            "product_display": event.get("product_display"),
            "price_visible": bool(event.get("price_visible")),
            "visual_quality": _float_or_none(event.get("visual_quality")),
            "confidence": _float_or_none(event.get("confidence")),
        }

    profile = {
        "opening": boundary(first, "opening"),
        "ending": boundary(last, "ending"),
        "candidate_count": len(candidates),
        "duration_ms": duration_ms,
    }
    result = {
        "schema_version": 2,
        "source_type": "external_finished_clip",
        "learning_precision": "inferred",
        "source_path": str(source),
        "duration_ms": duration_ms,
        "visual_profile": profile,
        "product_durations_ms": product_durations,
        "event_count": len(vision.get("events", [])),
        "product_candidate_count": len(candidates),
        "display_coverage_ms": display_coverage_ms,
        "display_coverage_ratio": round(display_coverage_ms / max(1, duration_ms), 4),
        "display_run_count": len(display_ranges),
        "visual_state_changes": state_changes,
        "duplicate_source_intervals": 0,
        "selection_policy": {
            "product_visible_required": True,
            "complete_display_runs": True,
            "allow_source_reuse": False,
            "transition_style": "flash_black",
        },
        "vision_status": vision.get("status", "analyzed"),
    }
    if analyze_audio:
        if work_dir is None or root is None:
            raise ValueError("audio reference analysis requires work_dir and root")
        try:
            asr_path = transcribe(source, Path(work_dir), Path(root))
            asr = _read_json(asr_path, {})
            sentences = list(asr.get("sentences") or []) if isinstance(asr, dict) else []
            audio_candidates = generate_candidates(sentences, skill)
            if not audio_candidates:
                audio_candidates = [_sentence_as_success_segment(item) for item in sentences]
            result["audio_profile"] = build_audio_success_profile(audio_candidates)
            result["asr_sentence_count"] = len(sentences)
        except Exception as exc:
            # A missing ASR provider must not discard the useful visual signal;
            # the sample remains visible as partial and can be retried later.
            result["audio_profile"] = {"segment_count": 0, "error": f"{type(exc).__name__}: {exc}"}
            result["audio_error"] = f"{type(exc).__name__}: {exc}"
        result["flow_profile"] = build_flow_profile(result.get("audio_profile"), result)
        result["learning_summary"] = _learning_summary(result)
    return result


def analyze_success_task(
    task_root: str | Path,
    output_video: str | Path,
    skill: dict[str, Any],
    *,
    analyzer=None,
) -> dict[str, Any]:
    """Analyze a completed task using its exact human-approved source evidence."""
    task = Path(task_root).expanduser().resolve()
    output = Path(output_video).expanduser().resolve()
    if not task.is_dir() or not output.is_file():
        raise ValueError("completed task artifacts or output video are missing")
    result = analyze_reference_video(output, skill, analyzer=analyzer)
    segments, evidence_sources = _task_success_segments(task)
    if not segments:
        raise ValueError("completed task has no approved audio segments to learn")
    result.update({
        "schema_version": 3,
        "source_type": "completed_task",
        "learning_precision": "high",
        "task_id": task.name,
        "audio_profile": build_audio_success_profile(segments),
        "evidence_sources": evidence_sources,
        "learning_summary": {},
    })
    result["flow_profile"] = build_flow_profile(result.get("audio_profile"), result)
    result["learning_summary"] = _learning_summary(result)
    return result


def analyze_paired_success_sample(
    original_video: str | Path,
    finished_video: str | Path,
    skill: dict[str, Any],
    *,
    work_dir: str | Path,
    root: str | Path,
    analyzer=None,
) -> dict[str, Any]:
    """Automatically align an untouched source with its successful final clip.

    High-confidence matches become positive audio evidence.  Source sentences
    that are confidently absent from the final clip become negative evidence;
    uncertain alignment is retained for optional human review instead of being
    allowed to poison the learning store.
    """
    original = Path(original_video).expanduser().resolve()
    finished = Path(finished_video).expanduser().resolve()
    if not original.is_file() or not finished.is_file():
        raise ValueError("原素材或成功成片不存在")
    root_path = Path(root).resolve()
    workspace = Path(work_dir).resolve()
    original_asr_path = transcribe(original, workspace / "original", root_path)
    # A finished reference can intentionally end with silent product shots,
    # music, or a logo. Keep the production/source ASR gate at 70%, but use a
    # reference-only floor that still detects genuinely truncated transcripts.
    finished_asr_path = transcribe(
        finished, workspace / "finished", root_path, min_coverage=0.50
    )
    original_asr = _read_json(original_asr_path, {})
    finished_asr = _read_json(finished_asr_path, {})
    original_sentences = list(original_asr.get("sentences") or [])
    finished_sentences = list(finished_asr.get("sentences") or [])
    alignment = align_audio_sentences(original_sentences, finished_sentences)
    # `align_audio_sentences` is deliberately finished-led.  Add the reverse
    # view here so a source sentence omitted by the finished clip cannot
    # silently disappear from learning.  It is a review item, not an
    # automatic negative: an edit may have merged or paraphrased it.
    aligned_original = {
        int(item["original_index"])
        for item in alignment
        if item.get("original_index") is not None
    }
    for original_index, source in enumerate(original_sentences):
        if original_index in aligned_original:
            continue
        alignment.append({
            "finished_index": None,
            "original_index": original_index,
            "confidence": 0.0,
            "finished_text": "",
            "original_text": str(source.get("text") or ""),
            "finished_start_ms": 0,
            "finished_end_ms": 0,
            "original_start_ms": _first_int(source, "start_ms", "start") or 0,
            "original_end_ms": _first_int(source, "end_ms", "end") or 0,
            "status": "source_only",
            "review_reason": "source_not_aligned_to_finished",
        })
    matched_original = {int(item["original_index"]) for item in alignment if item.get("confidence", 0) >= 0.75}
    negative_learning_deferred = not alignment or any(
        float(item.get("confidence", 0) or 0) < 0.75 for item in alignment
    )
    positive = [_sentence_as_success_segment(item) for item in finished_sentences]
    negative = [] if negative_learning_deferred else [
        _sentence_as_success_segment(item)
        for index, item in enumerate(original_sentences)
        if index not in matched_original and _sentence_is_learnable(item)
    ]
    positive_candidates = generate_candidates(positive, skill) or positive
    # Keep every confidently unmatched source sentence as negative evidence;
    # running the normal selector here could discard precisely the filler we
    # need to remember as a future exclusion.
    negative_candidates = negative
    visual = analyze_reference_video(finished, skill, analyzer=analyzer)
    positive_profile = build_audio_success_profile(positive_candidates)
    negative_profile = build_audio_success_profile(negative_candidates)
    flow = build_flow_profile(positive_profile, visual)
    confidence_counts = {
        "high": sum(1 for item in alignment if item.get("confidence", 0) >= 0.75),
        "medium": sum(1 for item in alignment if 0.5 <= item.get("confidence", 0) < 0.75),
        "low": sum(1 for item in alignment if item.get("confidence", 0) < 0.5),
    }
    return {
        **visual,
        "schema_version": 4,
        "source_type": "paired_original_and_finished",
        "learning_precision": "paired_inferred",
        "source_path": str(finished),
        "original_source_path": str(original),
        "audio_profile": positive_profile,
        "negative_audio_profile": negative_profile,
        "flow_profile": flow,
        "alignment": alignment[:300],
        "alignment_summary": {
            "original_sentence_count": len(original_sentences),
            "finished_sentence_count": len(finished_sentences),
            "matched_high_confidence": confidence_counts["high"],
            "matched_medium_confidence": confidence_counts["medium"],
            "unmatched_source_sentences": len(negative),
            "review_required": bool(confidence_counts["medium"] or confidence_counts["low"]),
            "negative_learning_deferred": negative_learning_deferred,
            "auto_commit_allowed": confidence_counts["high"] > 0,
        },
        "learning_summary": {
            "audio_segments_learned": positive_profile.get("segment_count", 0),
            "negative_audio_segments_learned": negative_profile.get("segment_count", 0),
            "visual_segments_learned": visual.get("product_candidate_count", 0),
            "smoothness_score": flow.get("smoothness_score"),
        },
    }


def align_audio_sentences(
    original: list[dict[str, Any]], finished: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Monotonic fuzzy alignment with explicit confidence for safe automation."""
    result: list[dict[str, Any]] = []
    cursor = 0
    for finished_index, target in enumerate(finished):
        target_text = _normalized_sentence_text(target)
        if not target_text:
            continue
        best_index = None
        best_score = 0.0
        # Speech is generally retained in order; a bounded look-ahead avoids
        # accidentally matching repeated sales phrases much later in the source.
        for original_index in range(cursor, min(len(original), cursor + 12)):
            source_text = _normalized_sentence_text(original[original_index])
            if not source_text:
                continue
            score = difflib.SequenceMatcher(None, source_text, target_text).ratio()
            if source_text in target_text or target_text in source_text:
                score = max(score, 0.82)
            if score > best_score:
                best_index, best_score = original_index, score
        if best_index is not None:
            result.append({
                "finished_index": finished_index,
                "original_index": best_index,
                "confidence": round(best_score, 4),
                "finished_text": str(target.get("text") or ""),
                "original_text": str(original[best_index].get("text") or ""),
                "finished_start_ms": _first_int(target, "start_ms", "start") or 0,
                "finished_end_ms": _first_int(target, "end_ms", "end") or 0,
                "original_start_ms": _first_int(original[best_index], "start_ms", "start") or 0,
                "original_end_ms": _first_int(original[best_index], "end_ms", "end") or 0,
                "status": "matched" if best_score >= 0.5 else "uncertain",
            })
            cursor = best_index + 1
        else:
            result.append({
                "finished_index": finished_index,
                "original_index": None,
                "confidence": 0.0,
                "finished_text": str(target.get("text") or ""),
                "original_text": "",
                "finished_start_ms": _first_int(target, "start_ms", "start") or 0,
                "finished_end_ms": _first_int(target, "end_ms", "end") or 0,
                "status": "unmatched",
            })
    return result


def apply_paired_reference_review(
    profile: dict[str, Any],
    decisions: list[dict[str, Any]],
    original_sentences: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Apply only explicit decisions for uncertain source/finished matches."""
    updated = dict(profile or {})
    alignment = [dict(item) for item in (updated.get("alignment") or []) if isinstance(item, dict)]
    original = list(original_sentences or [])
    review_log = dict(updated.get("review_decisions") or {})
    for decision in decisions or []:
        try:
            alignment_index = int(decision.get("alignment_index"))
        except (TypeError, ValueError):
            continue
        if alignment_index < 0 or alignment_index >= len(alignment):
            continue
        value = str(decision.get("decision") or "").strip().lower()
        if value not in {"keep", "delete", "ignore"}:
            continue
        row = alignment[alignment_index]
        row["review_decision"] = value
        review_log[str(alignment_index)] = value
        source_index = row.get("original_index")
    # Rebuild manual negatives from the complete decision log.  This makes a
    # later "keep" or "ignore" click withdraw a previous explicit "delete"
    # instead of leaving stale negative evidence in the calibration store.
    negative_segments: list[dict[str, Any]] = []
    if review_log:
        for key, value in review_log.items():
            if value != "delete":
                continue
            try:
                alignment_index = int(key)
            except (TypeError, ValueError):
                continue
            if alignment_index < 0 or alignment_index >= len(alignment):
                continue
            row = alignment[alignment_index]
            source_index = row.get("original_index")
            try:
                source_index = int(source_index)
            except (TypeError, ValueError):
                source_index = None
            sentence = original[source_index] if source_index is not None and 0 <= source_index < len(original) else {
                "text": row.get("original_text", ""),
                "start_ms": row.get("original_start_ms", 0),
                "end_ms": row.get("original_end_ms", 0),
            }
            if _sentence_is_learnable(sentence):
                negative_segments.append(_sentence_as_success_segment(sentence))
    updated["alignment"] = alignment[:300]
    updated["review_decisions"] = review_log
    negative_profile = build_audio_success_profile(negative_segments)
    if review_log:
        updated["negative_audio_profile"] = negative_profile
    unresolved = any(
        row.get("original_index") is not None
        and float(row.get("confidence", 0) or 0) < 0.75
        and not row.get("review_decision")
        for row in alignment
    )
    summary = dict(updated.get("alignment_summary") or {})
    summary.update({
        "review_required": unresolved,
        "negative_learning_deferred": unresolved,
        "manual_reviewed_count": sum(1 for value in review_log.values() if value in {"keep", "delete", "ignore"}),
        "unmatched_source_sentences": negative_profile.get("segment_count", 0),
    })
    updated["alignment_summary"] = summary
    learning = dict(updated.get("learning_summary") or {})
    learning["negative_audio_segments_learned"] = int(
        (updated.get("negative_audio_profile") or {}).get("segment_count") or 0
    )
    updated["learning_summary"] = learning
    return updated


def build_audio_success_profile(segments: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate positive audio evidence without memorising absolute positions."""
    normalized: list[dict[str, Any]] = []
    key_term_counts: dict[str, int] = {}
    phrase_examples: list[str] = []
    for source in segments:
        if not isinstance(source, dict):
            continue
        segment = source.get("segment") if isinstance(source.get("segment"), dict) else source
        start = _first_int(segment, "src_start_ms", "start_ms", "start")
        end = _first_int(segment, "src_end_ms", "end_ms", "end")
        duration = _first_int(segment, "src_dur_ms", "duration_ms")
        if duration is None and start is not None and end is not None:
            duration = end - start
        if duration is None or duration <= 0:
            continue
        structure = [str(item) for item in (segment.get("structure") or []) if str(item)]
        category = str(segment.get("category_id") or "").strip()
        if category and category not in structure:
            structure.append(category)
        if not structure:
            structure = ["unknown"]
        kind = str(segment.get("audio_content_kind") or category or structure[0]).strip() or "unknown"
        text = str(
            segment.get("subtitle_text") or segment.get("confirmed_text")
            or segment.get("text") or ""
        ).strip()
        for token in re.findall(r"[\u4e00-\u9fff]{2,}|[A-Za-z][A-Za-z0-9]{1,}", text):
            key_term_counts[token] = key_term_counts.get(token, 0) + 1
        if text and text not in phrase_examples:
            phrase_examples.append(text[:80])
        semantic = bool(
            segment.get("context_complete") or source.get("context_complete")
            or (segment.get("audio_boundary_review") or {}).get("semantic_complete")
            or (source.get("audio_boundary_review") or {}).get("semantic_complete")
            or segment.get("human_review_item_id") or source.get("human_review_item_id")
        )
        normalized.append({
            "duration_ms": duration,
            "structure": structure,
            "category": category or structure[0],
            "kind": kind,
            "speech_density": len(text) / max(0.001, duration / 1000),
            "semantic_complete": semantic,
        })

    structure_counts: dict[str, int] = {}
    category_counts: dict[str, int] = {}
    kind_counts: dict[str, int] = {}
    structure_transitions: dict[str, int] = {}
    kind_transitions: dict[str, int] = {}
    durations_by_structure: dict[str, list[int]] = {}
    for item in normalized:
        for structure in item["structure"]:
            structure_counts[structure] = structure_counts.get(structure, 0) + 1
            durations_by_structure.setdefault(structure, []).append(item["duration_ms"])
        category_counts[item["category"]] = category_counts.get(item["category"], 0) + 1
        kind_counts[item["kind"]] = kind_counts.get(item["kind"], 0) + 1
    for previous, current in zip(normalized, normalized[1:]):
        previous_structure = previous["structure"][-1]
        current_structure = current["structure"][0]
        pair = f"{previous_structure}->{current_structure}"
        structure_transitions[pair] = structure_transitions.get(pair, 0) + 1
        kind_pair = f"{previous['kind']}->{current['kind']}"
        kind_transitions[kind_pair] = kind_transitions.get(kind_pair, 0) + 1
    return {
        "segment_count": len(normalized),
        "structure_counts": structure_counts,
        "category_counts": category_counts,
        "content_kind_counts": kind_counts,
        "structure_transitions": structure_transitions,
        "content_kind_transitions": kind_transitions,
        "key_term_counts": dict(sorted(key_term_counts.items(), key=lambda item: (-item[1], item[0]))[:60]),
        "phrase_examples": phrase_examples[:30],
        "opening_structures": [normalized[0]["structure"][0]] if normalized else [],
        "ending_structures": [normalized[-1]["structure"][-1]] if normalized else [],
        "duration_median_ms": _median_int([item["duration_ms"] for item in normalized]),
        "duration_median_by_structure_ms": {
            key: _median_int(values) for key, values in durations_by_structure.items()
        },
        "speech_density_median": _median_float(
            [item["speech_density"] for item in normalized]
        ),
        "semantic_complete_ratio": round(
            sum(1 for item in normalized if item["semantic_complete"]) / max(1, len(normalized)), 4
        ),
    }


def build_flow_profile(
    audio_profile: dict[str, Any] | None, visual_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Summarize whole-clip pacing and transition smoothness for positive learning."""
    audio = audio_profile if isinstance(audio_profile, dict) else {}
    visual = visual_data if isinstance(visual_data, dict) else {}
    segment_count = int(audio.get("segment_count") or 0)
    duration_ms = int(visual.get("duration_ms") or 0)
    duration_seconds = duration_ms / 1000 if duration_ms > 0 else 0.0
    median_segment = int(audio.get("duration_median_ms") or 0)
    # 1.5-7s is a deliberately broad, platform-neutral pacing band.  The
    # learned value is a soft preference; quality gates still decide validity.
    pacing_fit = (
        1.0 if 1500 <= median_segment <= 7000 else
        max(0.0, 1.0 - min(abs(median_segment - 1500), abs(median_segment - 7000)) / 5000)
        if median_segment else 0.5
    )
    semantic_fit = float(audio.get("semantic_complete_ratio") or 0.5)
    display_fit = float(visual.get("display_coverage_ratio") or 0.5)
    state_changes = int(visual.get("visual_state_changes") or 0)
    change_rate = state_changes / max(1.0, duration_seconds)
    transition_fit = max(0.0, min(1.0, 1.0 - max(0.0, change_rate - 0.8) / 2.0))
    score = round(max(0.0, min(1.0,
        0.30 * pacing_fit + 0.25 * semantic_fit + 0.25 * display_fit + 0.20 * transition_fit
    )), 4)
    return {
        "smoothness_score": score,
        "pacing_fit": round(pacing_fit, 4),
        "semantic_fit": round(semantic_fit, 4),
        "display_fit": round(display_fit, 4),
        "transition_fit": round(transition_fit, 4),
        "visual_state_changes": state_changes,
        "visual_change_rate_per_second": round(change_rate, 4),
        "median_segment_duration_ms": median_segment or None,
        "segment_count": segment_count,
        "structure_transitions": dict(audio.get("structure_transitions") or {}),
        "content_kind_transitions": dict(audio.get("content_kind_transitions") or {}),
    }


def _task_success_segments(task: Path) -> tuple[list[dict[str, Any]], list[str]]:
    snapshot_path = task / "work" / "approved_plan.snapshot.json"
    if snapshot_path.is_file():
        snapshot = _read_json(snapshot_path, {})
        items = snapshot.get("items") if isinstance(snapshot, dict) else None
        if isinstance(items, list) and items:
            return [item for item in items if isinstance(item, dict)], [str(snapshot_path)]

    state = _read_json(task / "task.json", {})
    draft_value = state.get("draft") or (state.get("checkpoint") or {}).get("draft_path")
    draft = Path(str(draft_value or ""))
    if draft.is_dir():
        segments_path = draft / "step4_segments.json"
        segments = _read_json(segments_path, [])
        if isinstance(segments, list) and segments:
            return [item for item in segments if isinstance(item, dict)], [str(segments_path)]

    ranked_path = task / "work" / "ranked_candidates.json"
    ranked = _read_json(ranked_path, {})
    candidates = ranked.get("candidates") if isinstance(ranked, dict) else None
    selected = [item for item in (candidates or []) if isinstance(item, dict) and item.get("selected")]
    return selected, [str(ranked_path)] if selected else []


def _sentence_as_success_segment(sentence: dict[str, Any]) -> dict[str, Any]:
    return {
        **sentence,
        "start_ms": _first_int(sentence, "start_ms", "start") or 0,
        "end_ms": _first_int(sentence, "end_ms", "end") or 0,
        "structure": ["unknown"],
        "context_complete": True,
    }


def _normalized_sentence_text(sentence: dict[str, Any]) -> str:
    text = str(sentence.get("text") or sentence.get("subtitle_text") or "")
    text = re.sub(r"\s+|[，。！？、,.!?：:；;（）()\[\]【】]", "", text).lower()
    return text


def _sentence_is_learnable(sentence: dict[str, Any]) -> bool:
    start = _first_int(sentence, "start_ms", "start") or 0
    end = _first_int(sentence, "end_ms", "end") or 0
    text = _normalized_sentence_text(sentence)
    return bool(text) and end > start and end - start >= 700


def _learning_summary(data: dict[str, Any]) -> dict[str, Any]:
    audio = data.get("audio_profile") or {}
    visual = data.get("visual_profile") or {}
    return {
        "audio_segments_learned": int(audio.get("segment_count") or 0),
        "visual_segments_learned": int(data.get("product_candidate_count") or 0),
        "preferred_opening_audio": list(audio.get("opening_structures") or []),
        "preferred_ending_audio": list(audio.get("ending_structures") or []),
        "preferred_opening_visual": (visual.get("opening") or {}).get("state"),
        "preferred_ending_visual": (visual.get("ending") or {}).get("state"),
    }


def _read_json(path: Path, fallback: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return fallback


def _first_int(source: dict[str, Any], *keys: str) -> int | None:
    for key in keys:
        value = source.get(key)
        if value in (None, ""):
            continue
        try:
            return int(value)
        except (TypeError, ValueError):
            continue
    return None


def _median_int(values: list[int]) -> int | None:
    return int(round(statistics.median(values))) if values else None


def _median_float(values: list[float]) -> float | None:
    return round(float(statistics.median(values)), 4) if values else None


def _probe_duration_ms(video: Path) -> int | None:
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(video)],
            capture_output=True, text=True, timeout=15,
        )
        seconds = float(result.stdout.strip())
        return max(1, round(seconds * 1000))
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _float_or_none(value: Any) -> float | None:
    try:
        return None if value is None else round(float(value), 4)
    except (TypeError, ValueError):
        return None


def _merge_ranges(ranges) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    normalized = sorted(
        (max(0, int(start)), max(0, int(end)))
        for start, end in ranges
        if int(end) > int(start)
    )
    for start, end in normalized:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged
