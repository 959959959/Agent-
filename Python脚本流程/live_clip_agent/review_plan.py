"""Pre-export whole-plan review and immutable approval snapshots."""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .contracts import file_sha256
from .candidate_ranker import candidate_to_segment


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _reviewed_subtitle_lines(value: Any, fallback: str) -> list[str]:
    """Normalize bounded human subtitle text and preserve intentional breaks.

    Long ASR units are common in live speech. They are display wrapping
    problems, not invalid subtitle content, so split them at punctuation (or
    the safe line limit) instead of rejecting the whole review plan.
    """
    raw = str(value if value is not None else fallback or "")
    lines = [re.sub(r"[ \t\r]+", "", line) for line in raw.split("\n")]
    lines = [line for line in lines if line]
    if not lines:
        raise ValueError("字幕文字不能为空")
    if sum(len(line) for line in lines) > 500:
        raise ValueError("字幕文字过长")
    wrapped: list[str] = []
    break_chars = set("\uFF0C\u3002\uFF01\uFF1F\uFF1B\u3001,.!?;")
    semantic_connectors = (
        "然后", "但是", "所以", "因为", "如果", "不过", "而且", "同时",
        "接下来", "也就是说", "其实", "现在", "最后",
    )
    for line in lines:
        remaining = line
        while len(remaining) > 80:
            split_at = 80
            punctuation = [
                index + 1
                for index, char in enumerate(remaining[:80])
                if char in break_chars
            ]
            if punctuation:
                split_at = punctuation[-1]
            else:
                # When ASR has no punctuation, prefer a clause boundary
                # before a connector instead of cutting through its meaning.
                connector_positions = [
                    index
                    for connector in semantic_connectors
                    for index in range(8, min(80, len(remaining) - len(connector)) + 1)
                    if remaining.startswith(connector, index)
                ]
                if connector_positions:
                    split_at = max(connector_positions)
            wrapped.append(remaining[:split_at])
            remaining = remaining[split_at:]
        if remaining:
            wrapped.append(remaining)
    return wrapped


def _review_source_duration_ms(work_dir: Path, product: dict[str, Any]) -> int:
    """Return a best-effort hard bound for human-entered visual ranges."""
    ends: list[int] = []
    asr_path = work_dir / "asr_result_v2.json"
    if asr_path.is_file():
        try:
            asr = json.loads(asr_path.read_text(encoding="utf-8"))
            for key in ("words", "sentences"):
                for item in asr.get(key, []):
                    for field in ("end_ms", "end", "cut_end_ms"):
                        if item.get(field) is not None:
                            ends.append(int(item[field]))
        except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError):
            pass
    for visual in product.get("selected_display_ranges", []):
        for option in [visual, *(visual.get("visual_candidate_ranges") or [])]:
            for value in (option.get("source_range_ms") or []):
                try:
                    ends.append(int(value))
                except (TypeError, ValueError):
                    pass
    return max(ends, default=0)


def build_review_plan(task_id: str, draft: Path, work_dir: Path) -> dict[str, Any]:
    segments_path = draft / "step4_segments.json"
    product_path = draft / "step6_product_match.json"
    if not segments_path.is_file() or not product_path.is_file():
        raise ValueError("Step 4 segments or Step 6 product evidence is missing")

    segments = json.loads(segments_path.read_text(encoding="utf-8"))
    product = json.loads(product_path.read_text(encoding="utf-8"))
    audio_plan_path = draft / "step4_audio_plan.json"
    audio_plan = (
        json.loads(audio_plan_path.read_text(encoding="utf-8"))
        if audio_plan_path.is_file()
        else {}
    )
    visual_by_audio: dict[int, list[dict[str, Any]]] = {}
    for visual in product.get("selected_display_ranges", []):
        visual_by_audio.setdefault(int(visual.get("audio_index", -1)), []).append(visual)

    items: list[dict[str, Any]] = []
    for index, segment in enumerate(segments):
        item_id = str(segment.get("candidate_id") or f"segment-{index}")
        selected_visuals = [
            visual
            for visual in visual_by_audio.get(index, [])
            if isinstance(visual.get("source_range_ms"), list)
            and len(visual["source_range_ms"]) == 2
            and int(visual["source_range_ms"][1]) - int(visual["source_range_ms"][0])
            > 0
        ]
        visual_sequence: list[dict[str, Any]] = []
        for visual in selected_visuals:
            selected_range = list(visual["source_range_ms"])
            options: list[dict[str, Any]] = []
            seen_ranges: set[tuple[int, int]] = set()
            for option in [visual, *(visual.get("visual_candidate_ranges") or [])]:
                if not isinstance(option, dict):
                    continue
                source_range = option.get("source_range_ms")
                if not isinstance(source_range, list) or len(source_range) != 2:
                    continue
                normalized_range = (int(source_range[0]), int(source_range[1]))
                if normalized_range in seen_ranges or normalized_range[1] <= normalized_range[0]:
                    continue
                seen_ranges.add(normalized_range)
                candidate = dict(option)
                candidate["source_range_ms"] = [*normalized_range]
                options.append(candidate)
                if len(options) >= 6:
                    break
            sequence_item = dict(visual)
            sequence_item["source_range_ms"] = selected_range
            sequence_item["visual_options"] = options
            sequence_item["selected_visual_index"] = 0
            visual_sequence.append(sequence_item)
        items.append(
            {
                "item_id": item_id,
                "original_index": index,
                "order": index,
                "enabled": True,
                "text": str(segment.get("text") or ""),
                "subtitle_text": str(
                    segment.get("subtitle_text")
                    or segment.get("confirmed_text")
                    or segment.get("text")
                    or ""
                ),
                "subtitle_breaks": list(segment.get("subtitle_breaks") or []),
                "category": str(segment.get("category") or ""),
                "category_id": str(segment.get("category_id") or ""),
                "product_id": segment.get("product_id"),
                "outfit_group_id": segment.get("outfit_group_id"),
                "src_start_ms": int(segment["src_start_ms"]),
                "src_end_ms": int(segment["src_end_ms"]),
                "original_src_start_ms": int(segment["src_start_ms"]),
                "original_src_end_ms": int(segment["src_end_ms"]),
                "segment": segment,
                # Step 6's selected_display_ranges are the ordered shots that
                # jointly cover this narration unit.  They are not mutually
                # exclusive replacement candidates.
                "visual_sequence": visual_sequence,
                "visual_options": [],
                "selected_visual_index": 0,
            }
        )

    # A preserve-and-supplement run can have useful candidates that the
    # automatic planner deliberately did not put into step4_segments.json
    # because the model marked their ASR/subtitle evidence as uncertain.  They
    # must still be visible to the human reviewer.  Previously they were only
    # written to selection_fallback.json, so the review page showed the
    # already-locked segment and silently hid every possible supplement.
    fallback_path = work_dir / "selection_fallback.json"
    reselection_path = work_dir / "reselection_context.json"
    ranked_path = work_dir / "ranked_candidates.json"
    fallback: dict[str, Any] = {}
    reselection: dict[str, Any] = {}
    ranked: list[dict[str, Any]] = []
    try:
        if fallback_path.is_file():
            value = json.loads(fallback_path.read_text(encoding="utf-8"))
            if isinstance(value, dict):
                fallback = value
        if reselection_path.is_file():
            value = json.loads(reselection_path.read_text(encoding="utf-8"))
            if isinstance(value, dict):
                reselection = value
        if ranked_path.is_file():
            value = json.loads(ranked_path.read_text(encoding="utf-8"))
            if isinstance(value, dict) and isinstance(value.get("candidates"), list):
                ranked = [item for item in value["candidates"] if isinstance(item, dict)]
    except (OSError, UnicodeError, json.JSONDecodeError, TypeError):
        # The normal plan remains usable if an older task has no fallback
        # artifacts or if an interrupted run left one of them incomplete.
        fallback = {}
        reselection = {}
        ranked = []

    supplement_mode = str(reselection.get("mode") or "") in {
        "preserve_and_supplement", "preserve_and_concat_useful"
    }
    fallback_mode = str(fallback.get("mode") or "")
    if supplement_mode or fallback_mode == "preserve_and_supplement":
        candidate_ids = [str(value) for value in (fallback.get("candidate_ids") or []) if str(value)]
        existing_ids = {str(item.get("item_id") or "") for item in items}
        preserved_ranges = [
            (int(item.get("src_start_ms", 0)), int(item.get("src_end_ms", 0)))
            for item in (reselection.get("preserved_items") or [])
            if isinstance(item, dict)
            and item.get("src_start_ms") is not None
            and item.get("src_end_ms") is not None
        ]
        for candidate in ranked:
            candidate_id = str(candidate.get("candidate_id") or "")
            if not candidate_id or candidate_id in existing_ids:
                continue
            if candidate_ids and candidate_id not in candidate_ids:
                continue
            start = int(candidate.get("start_ms", 0))
            end = int(candidate.get("end_ms", start))
            if end <= start or any(
                start < preserved_end and end > preserved_start
                for preserved_start, preserved_end in preserved_ranges
            ):
                continue
            segment = candidate_to_segment(candidate)
            segment.update({
                "review_supplement": True,
                "review_only_candidate": True,
                "human_preserved": False,
                "human_review_approved": False,
            })
            items.append({
                "item_id": candidate_id,
                "original_index": len(items),
                "order": len(items),
                # A supplement is an explicit opt-in.  The locked source
                # segment remains checked and cannot be replaced implicitly.
                "enabled": False,
                "review_only_candidate": True,
                # Keep reasons structured so the UI can render them clearly
                # and downstream review/learning code can consume them.
                "review_reason": list(
                    (candidate.get("multimodal_review") or {}).get("reasons")
                    or (candidate.get("auto_review") or {}).get("reasons")
                    or []
                ),
                "text": str(candidate.get("text") or ""),
                "subtitle_text": str(candidate.get("subtitle_text") or candidate.get("text") or ""),
                "subtitle_breaks": list(candidate.get("subtitle_breaks") or []),
                "category": str(candidate.get("category") or ((candidate.get("categories") or [""])[0])),
                "category_id": str((candidate.get("structure") or [""])[0]),
                "product_id": candidate.get("product_id"),
                "outfit_group_id": candidate.get("outfit_group_id"),
                "src_start_ms": start,
                "src_end_ms": end,
                "original_src_start_ms": start,
                "original_src_end_ms": end,
                "segment": segment,
                # Step 6 will match pictures after the reviewer opts in.
                "visual_sequence": [],
                "visual_options": [],
                "selected_visual_index": 0,
            })
            existing_ids.add(candidate_id)

    plan: dict[str, Any] = {
        "schema_version": 1,
        "task_id": task_id,
        "status": "awaiting_review",
        "created_at": _now(),
        "source_artifacts": {
            "step4_segments": {
                "path": str(segments_path),
                "sha256": file_sha256(segments_path),
            },
            "step6_product_match": {
                "path": str(product_path),
                "sha256": file_sha256(product_path),
            },
        },
        "product_match": {
            key: product.get(key)
            for key in (
                "decision",
                "output_mode",
                "expected_product_ids",
                "visible_verified_product_ids",
                "review_reasons",
                "detail_warnings",
            )
        },
        "source_duration_ms": _review_source_duration_ms(work_dir, product),
        "duration_mode": str(audio_plan.get("duration_mode") or "standard"),
        "accepted_range_ms": dict(
            audio_plan.get("accepted_range_ms") or {"min": 8_000, "max": 60_000}
        ),
        "target_range_ms": dict(
            audio_plan.get("target_range_ms") or {"min": 10_000, "max": 16_000}
        ),
        "items": items,
    }
    if items and any(bool(item.get("review_only_candidate")) for item in items):
        # The ranked candidate evidence is part of the review source.  This
        # prevents a candidate from changing between display and approval.
        if ranked_path.is_file():
            plan["source_artifacts"]["ranked_candidates"] = {
                "path": str(ranked_path),
                "sha256": file_sha256(ranked_path),
            }
        plan["supplement_review"] = {
            "mode": "preserve_and_supplement",
            "message": "以下为模型不确定但可人工决定的补选片段；勾选后才会加入，未勾选不会替换已锁定片段。",
            "candidate_ids": [
                str(item["item_id"]) for item in items if item.get("review_only_candidate")
            ],
        }
    plan["plan_sha256"] = hashlib.sha256(_canonical(plan)).hexdigest()
    path = work_dir / "review_plan.json"
    path.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    return plan


def approve_review_plan(
    plan: dict[str, Any], changes: dict[str, Any], snapshot_path: Path
) -> dict[str, Any]:
    verify_review_plan(plan)
    originals = {str(item["item_id"]): item for item in plan.get("items", [])}
    requested = changes.get("items")
    if not isinstance(requested, list) or not requested:
        raise ValueError("The reviewed plan must contain at least one item")

    approved_items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for order, patch in enumerate(requested):
        item_id = str(patch.get("item_id") or "")
        if item_id not in originals or item_id in seen:
            raise ValueError(
                f"The reviewed plan contains an unknown or duplicate item: {item_id}"
            )
        seen.add(item_id)
        if patch.get("enabled", True) is False:
            continue

        original = originals[item_id]
        start = int(patch.get("src_start_ms", original["src_start_ms"]))
        end = int(patch.get("src_end_ms", original["src_end_ms"]))
        if (
            start < int(original["original_src_start_ms"])
            or end > int(original["original_src_end_ms"])
        ):
            raise ValueError(
                "Review boundaries may only be trimmed inside the verified speech unit"
            )
        if end - start < 1000:
            raise ValueError("A reviewed speech unit cannot be shorter than one second")

        visual_options = original.get("visual_options") or []
        visual_sequence = original.get("visual_sequence") or []
        # Backward compatibility for review plans created before visual
        # sequences were named correctly. Distinct visual_slot_index values
        # mean these ranges are consecutive shots, not alternatives.
        if not visual_sequence and len(visual_options) > 1:
            slot_indices = [option.get("visual_slot_index") for option in visual_options]
            if all(value is not None for value in slot_indices) and len(set(slot_indices)) == len(slot_indices):
                visual_sequence = visual_options
                visual_options = []
        visual_index = int(
            patch.get("selected_visual_index", original.get("selected_visual_index", 0))
        )
        if visual_options and not 0 <= visual_index < len(visual_options):
            raise ValueError(
                "A visual replacement must come from Step 6 verified candidates"
            )

        selected_visuals: list[dict[str, Any]] = []
        if visual_sequence:
            requested_indices = patch.get("selected_visual_indices")
            if requested_indices is None:
                requested_indices = [
                    int(item.get("selected_visual_index", 0))
                    for item in visual_sequence
                ]
            if not isinstance(requested_indices, list) or len(requested_indices) != len(visual_sequence):
                raise ValueError("Each ordered picture slot must have one verified candidate")
            requested_ranges = patch.get("selected_visual_ranges")
            if requested_ranges is not None and (
                not isinstance(requested_ranges, list)
                or len(requested_ranges) != len(visual_sequence)
            ):
                raise ValueError("Each ordered picture slot must retain a verified source range")
            requested_overrides = patch.get("human_visual_overrides")
            if requested_overrides is None:
                requested_overrides = [False] * len(visual_sequence)
            if not isinstance(requested_overrides, list) or len(requested_overrides) != len(visual_sequence):
                raise ValueError("Each ordered picture slot must declare human customization")
            for sequence_item, raw_index in zip(visual_sequence, requested_indices):
                options = sequence_item.get("visual_options") or [sequence_item]
                option_index = int(raw_index)
                if not 0 <= option_index < len(options):
                    raise ValueError("A visual replacement must come from Step 6 verified candidates")
                selected = dict(options[option_index])
                option_range = list(selected.get("source_range_ms") or [])
                if len(option_range) != 2:
                    raise ValueError("A visual candidate is missing its verified source range")
                requested_range = (
                    requested_ranges[len(selected_visuals)]
                    if requested_ranges is not None
                    else option_range
                )
                if not isinstance(requested_range, list) or len(requested_range) != 2:
                    raise ValueError("A visual replacement has an invalid source range")
                requested_start, requested_end = map(int, requested_range)
                option_start, option_end = map(int, option_range)
                is_human_override = bool(requested_overrides[len(selected_visuals)])
                requested_duration = requested_end - requested_start
                option_duration = option_end - option_start
                # The legacy review page displayed seconds with two decimal
                # places. A verified range such as 14500–20395 ms was shown
                # as 14.50–20.39 and submitted back as 14500–20390, losing
                # only five milliseconds. Accept this bounded display-rounding
                # loss; larger shortening still remains blocked.
                rounding_tolerance_ms = 15
                outside_verified_range = (
                    requested_start < option_start - rounding_tolerance_ms
                    or requested_end > option_end + rounding_tolerance_ms
                    or requested_duration < option_duration - rounding_tolerance_ms
                )
                if outside_verified_range and not is_human_override:
                    raise ValueError(
                        "画面微调只能在已验证的同商品画面范围内，且不能缩短音频所需画面时长"
                    )
                if is_human_override:
                    source_duration_ms = int(plan.get("source_duration_ms") or 0)
                    if requested_start < 0 or requested_end <= requested_start or (
                        source_duration_ms and requested_end > source_duration_ms
                    ):
                        raise ValueError("人工画面范围必须位于原视频时长内，且结束时间要晚于开始时间")
                    # The editor fields are millisecond-precise, but older
                    # review pages sent two-decimal seconds.  Do not reject a
                    # verified candidate merely because that display path
                    # removed a few milliseconds; substantial shortening is
                    # still blocked.
                    if requested_duration < option_duration - rounding_tolerance_ms:
                        raise ValueError("人工画面范围不能短于当前画面槽位所需时长")
                selected["source_range_ms"] = [requested_start, requested_end]
                if is_human_override:
                    selected["human_visual_override"] = True
                    selected["product_identity_decision"] = "human_confirmed"
                    selected["product_identity_reason"] = "人工审核明确指定原视频画面时间范围"
                selected_visuals.append(selected)
        segment = dict(original["segment"])
        subtitle_lines = _reviewed_subtitle_lines(
            patch.get("subtitle_text"),
            str(original.get("subtitle_text") or original.get("text") or ""),
        )
        subtitle_text = "\n".join(subtitle_lines)
        segment.update(
            {
                "src_start_ms": start,
                "src_end_ms": end,
                "src_dur_ms": end - start,
                "plan_order": order,
                "human_review_approved": True,
                "human_preserved": True,
                "human_review_item_id": item_id,
                # Step 4 keeps a compact transcript for selection/product
                # matching, while Step 7 consumes the line-preserving field
                # so human sentence breaks survive all downstream steps.
                "confirmed_text": "".join(subtitle_lines),
                "subtitle_text": subtitle_text,
                "subtitle_breaks": subtitle_lines,
                "subtitle_reviewed": True,
            }
        )
        approved_items.append(
            {
                "item_id": item_id,
                "order": order,
                "src_start_ms": start,
                "src_end_ms": end,
                "selected_visual_index": visual_index,
                "selected_visual": visual_options[visual_index] if visual_options else None,
                "selected_visuals": selected_visuals or visual_sequence,
                "segment": segment,
                "human_preserved": True,
                "subtitle_text": subtitle_text,
                "subtitle_breaks": subtitle_lines,
            }
        )

    if not approved_items:
        raise ValueError("The whole plan cannot be deleted")

    total_ms = sum(
        item["src_end_ms"] - item["src_start_ms"] for item in approved_items
    )
    accepted_range = plan.get("accepted_range_ms") or {"min": 8_000, "max": 60_000}
    minimum_ms = int(accepted_range.get("min", 8_000))
    maximum_ms = int(accepted_range.get("max", 60_000))
    if total_ms > maximum_ms:
        raise ValueError(f"The approved effective audio cannot exceed {maximum_ms / 1000:g} seconds")
    if total_ms < minimum_ms:
        raise ValueError(f"The approved effective audio must be at least {minimum_ms / 1000:g} seconds")
    if not any(
        item["segment"].get("category_id") == "product_demo"
        or "product_demo" in (item["segment"].get("structure") or [])
        for item in approved_items
    ):
        raise ValueError("The whole plan must retain at least one product-demo unit")

    snapshot: dict[str, Any] = {
        "schema_version": 1,
        "task_id": plan["task_id"],
        "status": "approved",
        "approved_at": _now(),
        "source_plan_sha256": plan["plan_sha256"],
        "accept_short": False,
        "total_duration_ms": total_ms,
        "items": approved_items,
    }
    snapshot["snapshot_sha256"] = hashlib.sha256(_canonical(snapshot)).hexdigest()
    temporary = snapshot_path.with_suffix(snapshot_path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(snapshot_path)
    try:
        os.chmod(snapshot_path, 0o444)
    except OSError:
        pass
    return snapshot


def build_plan_feedback(
    plan: dict[str, Any],
    snapshot: dict[str, Any] | None = None,
    *,
    outcome: str = "approved",
    reason: str = "",
) -> dict[str, Any]:
    """Describe whole-plan edits without copying media artifacts."""
    if outcome not in {"approved", "rejected"}:
        raise ValueError("plan feedback outcome must be approved or rejected")
    originals = {str(item["item_id"]): item for item in plan.get("items", [])}
    final_items = {str(item["item_id"]): item for item in (snapshot or {}).get("items", [])}
    operations: list[dict[str, Any]] = []

    if outcome == "rejected":
        operations.append({"edit_type": "reject_plan", "reason": str(reason or "")[:500]})
    else:
        for item_id, original in originals.items():
            final = final_items.get(item_id)
            if final is None:
                operations.append({
                    "edit_type": "delete_segment",
                    "item_id": item_id,
                    "before": {"order": original.get("order"), "text": original.get("text", "")},
                })
                continue
            original_order = int(original.get("order", original.get("original_index", 0)))
            final_order = int(final.get("order", original_order))
            if original_order != final_order:
                operations.append({"edit_type": "reorder_segment", "item_id": item_id, "before": original_order, "after": final_order})
            before_range = [int(original.get("src_start_ms", 0)), int(original.get("src_end_ms", 0))]
            after_range = [int(final.get("src_start_ms", before_range[0])), int(final.get("src_end_ms", before_range[1]))]
            if before_range != after_range:
                if after_range[0] != before_range[0]:
                    operations.append({"edit_type": "trim_audio_start", "item_id": item_id, "before": before_range[0], "after": after_range[0]})
                if after_range[1] != before_range[1]:
                    operations.append({"edit_type": "trim_audio_end", "item_id": item_id, "before": before_range[1], "after": after_range[1]})
            before_product = (original.get("segment") or {}).get("product_id")
            after_product = (final.get("segment") or {}).get("product_id")
            if before_product != after_product:
                operations.append({"edit_type": "correct_product", "item_id": item_id, "before": before_product, "after": after_product})
            before_subtitle = str(
                original.get("subtitle_text")
                or (original.get("segment") or {}).get("confirmed_text")
                or original.get("text")
                or ""
            )
            after_subtitle = str(
                final.get("subtitle_text")
                or (final.get("segment") or {}).get("subtitle_text")
                or (final.get("segment") or {}).get("confirmed_text")
                or before_subtitle
            )
            before_compact = re.sub(r"\s+", "", before_subtitle)
            after_compact = re.sub(r"\s+", "", after_subtitle)
            if before_compact != after_compact:
                operations.append({
                    "edit_type": "correct_subtitle",
                    "item_id": item_id,
                    "before": before_compact[:500],
                    "after": after_compact[:500],
                })
            before_breaks = [line for line in before_subtitle.splitlines() if line]
            after_breaks = [line for line in after_subtitle.splitlines() if line]
            if before_breaks != after_breaks:
                operations.append({
                    "edit_type": "resegment_subtitle",
                    "item_id": item_id,
                    "before": before_breaks[:30],
                    "after": after_breaks[:30],
                })
            before_visuals = original.get("visual_sequence") or original.get("visual_options") or []
            after_visuals = final.get("selected_visuals") or ([final.get("selected_visual")] if final.get("selected_visual") else [])
            before_ranges = [item.get("source_range_ms") for item in before_visuals if isinstance(item, dict)]
            after_ranges = [item.get("source_range_ms") for item in after_visuals if isinstance(item, dict)]
            if before_ranges != after_ranges and after_ranges:
                operations.append({"edit_type": "replace_visual", "item_id": item_id, "before": before_ranges[:6], "after": after_ranges[:6]})
        if bool((snapshot or {}).get("accept_short")):
            operations.append({"edit_type": "accept_short", "after": True})

    return {
        "task_id": str(plan.get("task_id") or ""),
        "source_plan_sha256": str(plan.get("plan_sha256") or ""),
        "final_plan_sha256": str((snapshot or {}).get("snapshot_sha256") or plan.get("plan_sha256") or ""),
        "outcome": outcome,
        "operations": operations[:200],
        "metadata": {
            "source_item_count": len(originals),
            "final_item_count": len(final_items),
            "reason": str(reason or "")[:500],
        },
    }


def create_policy_decision_snapshot(
    plan: dict[str, Any], route: dict[str, Any], snapshot_path: Path
) -> dict[str, Any]:
    """Create an immutable execution snapshot for a policy-approved plan.

    This deliberately does not set ``human_review_approved``.  Automated
    execution gets the same traceable timeline input while keeping its source
    and evidence distinguishable from a human decision.
    """
    verify_review_plan(plan)
    if str(route.get("effective_route")) != "AUTO_CONTINUE":
        raise ValueError("Only AUTO_CONTINUE routes can create a policy snapshot")
    approved_items: list[dict[str, Any]] = []
    for order, original in enumerate(plan.get("items", [])):
        item_id = str(original.get("item_id") or "")
        segment = dict(original.get("segment") or {})
        subtitle_lines = _reviewed_subtitle_lines(
            original.get("subtitle_text"),
            str(original.get("text") or ""),
        )
        segment.update(
            {
                "src_start_ms": int(original["src_start_ms"]),
                "src_end_ms": int(original["src_end_ms"]),
                "src_dur_ms": int(original["src_end_ms"]) - int(original["src_start_ms"]),
                "plan_order": order,
                "policy_decision_approved": True,
                "decision_item_id": item_id,
                "confirmed_text": "".join(subtitle_lines),
                "subtitle_text": "\n".join(subtitle_lines),
                "subtitle_breaks": subtitle_lines,
                "subtitle_reviewed": False,
            }
        )
        visual_sequence = [dict(item) for item in (original.get("visual_sequence") or [])]
        for visual in visual_sequence:
            visual["source_range_ms"] = list(visual.get("source_range_ms") or [])
        approved_items.append(
            {
                "item_id": item_id,
                "order": order,
                "src_start_ms": int(original["src_start_ms"]),
                "src_end_ms": int(original["src_end_ms"]),
                "selected_visual_index": 0,
                "selected_visual": None if visual_sequence else (
                    (original.get("visual_options") or [None])[0]
                ),
                "selected_visuals": visual_sequence,
                "segment": segment,
                "subtitle_text": "\n".join(subtitle_lines),
                "subtitle_breaks": subtitle_lines,
            }
        )
    if not approved_items:
        raise ValueError("The policy-approved plan cannot be empty")
    total_ms = sum(item["src_end_ms"] - item["src_start_ms"] for item in approved_items)
    accepted_range = plan.get("accepted_range_ms") or {"min": 8_000, "max": 60_000}
    minimum_ms = int(accepted_range.get("min", 8_000))
    maximum_ms = int(accepted_range.get("max", 60_000))
    allow_short_auto_continue = str(route.get("effective_route") or "") == "AUTO_CONTINUE"
    if total_ms < minimum_ms or total_ms > maximum_ms:
        if not (
            allow_short_auto_continue
            and total_ms >= 3_000
            and any(
                item["segment"].get("category_id") == "product_demo"
                or "product_demo" in (item["segment"].get("structure") or [])
                for item in approved_items
            )
        ):
            raise ValueError(
                f"The policy-approved plan must be between {minimum_ms / 1000:g} "
                f"and {maximum_ms / 1000:g} seconds"
            )
    if not any(
        item["segment"].get("category_id") == "product_demo"
        or "product_demo" in (item["segment"].get("structure") or [])
        for item in approved_items
    ):
        raise ValueError("The policy-approved plan must retain a product-demo unit")
    snapshot: dict[str, Any] = {
        "schema_version": 2,
        "task_id": str(plan.get("task_id") or ""),
        "status": "approved",
        "decision_source": "policy",
        "decision": "AUTO_CONTINUE",
        "approved_at": _now(),
        "source_plan_sha256": plan["plan_sha256"],
        "policy_route": {
            "automation_confidence": route.get("automation_confidence"),
            "feedback_model_version": route.get("feedback_model_version"),
            "reasons": route.get("reasons") or [],
            "hard_failures": route.get("hard_failures") or [],
        },
        "total_duration_ms": total_ms,
        "items": approved_items,
    }
    snapshot["snapshot_sha256"] = hashlib.sha256(_canonical(snapshot)).hexdigest()
    temporary = snapshot_path.with_suffix(snapshot_path.suffix + ".tmp")
    temporary.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(snapshot_path)
    try:
        os.chmod(snapshot_path, 0o444)
    except OSError:
        pass
    return snapshot


def verify_review_plan(plan: dict[str, Any]) -> dict[str, Any]:
    candidate = dict(plan)
    expected = str(candidate.pop("plan_sha256", ""))
    actual = hashlib.sha256(_canonical(candidate)).hexdigest()
    if not expected or expected != actual:
        raise ValueError("Review plan verification failed")
    for artifact in (plan.get("source_artifacts") or {}).values():
        path = Path(str(artifact.get("path") or ""))
        expected_file_hash = str(artifact.get("sha256") or "")
        if not path.is_file() or file_sha256(path) != expected_file_hash:
            raise ValueError("Review source evidence changed after plan creation")
    return plan


def verify_approved_snapshot(snapshot_path: Path) -> dict[str, Any]:
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    expected = str(snapshot.pop("snapshot_sha256", ""))
    actual = hashlib.sha256(_canonical(snapshot)).hexdigest()
    if not expected or expected != actual:
        raise ValueError(
            "Approved snapshot verification failed; pipeline resume is forbidden"
        )
    snapshot["snapshot_sha256"] = expected
    return snapshot


def materialize_decision_segments(snapshot: dict[str, Any], draft: Path) -> Path:
    segments = [dict(item["segment"]) for item in snapshot.get("items", [])]
    path = draft / "step4_segments.json"
    path.write_text(json.dumps(segments, ensure_ascii=False, indent=2), encoding="utf-8")
    visual_overrides = {
        "schema_version": 1,
        "snapshot_sha256": snapshot["snapshot_sha256"],
        "items": [
            {
                "item_id": item["item_id"],
                "plan_order": item["order"],
                "selected_visual": item.get("selected_visual"),
                "selected_visuals": item.get("selected_visuals") or [],
            }
            for item in snapshot.get("items", [])
        ],
    }
    (draft / "step6_human_visual_overrides.json").write_text(
        json.dumps(
            {**visual_overrides, "decision_source": snapshot.get("decision_source", "human")},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return path


def materialize_approved_segments(snapshot: dict[str, Any], draft: Path) -> Path:
    """Backward-compatible name for materializing either decision source."""
    return materialize_decision_segments(snapshot, draft)


def validate_materialized_approved_segments(
    snapshot: dict[str, Any], draft: Path
) -> list[dict[str, Any]]:
    path = draft / "step4_segments.json"
    segments = json.loads(path.read_text(encoding="utf-8"))
    expected = snapshot.get("items", [])
    if len(segments) != len(expected):
        raise ValueError("Step 4 changed the number of human-approved units")
    for segment, item in zip(segments, expected):
        item_id = str(item["item_id"])
        actual_id = str(
            segment.get("human_review_item_id") or segment.get("candidate_id") or ""
        )
        if actual_id != item_id:
            raise ValueError("Step 4 changed the human-approved unit order")
        if (
            int(segment["src_start_ms"]) < int(item["src_start_ms"])
            or int(segment["src_end_ms"]) > int(item["src_end_ms"])
        ):
            raise ValueError("Step 4 expanded a human-approved boundary")
    return segments
