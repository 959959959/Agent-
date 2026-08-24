"""Generate complete, continuous sales-event candidates before editing."""

from __future__ import annotations

import difflib
import os
import re
from typing import Any, Callable, Iterable

from .selector import classify_by_skill, normalize_model_classifications
from .vision_analysis import overlapping_events


def _visual_gate_risks(
    events: Iterable[dict[str, Any]], structure: Iterable[str]
) -> set[str]:
    """Translate scene-level VLM decisions into planner-visible gate risks."""
    scene_events = [
        item for item in events
        if isinstance(item, dict) and item.get("analysis_mode") == "scene_sequence"
    ]
    if not scene_events:
        return set()
    risks: set[str] = set()
    identities = {str(item.get("product_identity") or "unknown") for item in scene_events}
    if "conflict" in identities:
        risks.add("product_identity_conflict")
    elif identities <= {"unknown"}:
        risks.add("product_identity_uncertain")
    validities = {str(item.get("display_validity") or "unknown") for item in scene_events}
    if "product_demo" in set(structure):
        if "valid" not in validities and "invalid" in validities:
            risks.add("invalid_product_display")
        elif "invalid" in validities:
            risks.add("partially_invalid_product_display")
        elif validities <= {"unknown"}:
            risks.add("product_display_uncertain")
    return risks


class CandidatePool(list):
    """Normal production candidates with a separate, non-selectable shadow pool."""

    def __init__(
        self, values: list[dict[str, Any]] | None = None,
        *, shadow_pool: list[dict[str, Any]] | None = None,
    ) -> None:
        super().__init__(values or [])
        self.shadow_pool = list(shadow_pool or [])


def generate_candidates(
    sentences: list[dict[str, Any]],
    skill: dict[str, Any],
    vision_events: list[dict[str, Any]] | None = None,
    classifier: Callable | None = None,
    edit_spec: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    spec = edit_spec if isinstance(edit_spec, dict) else None
    human_bounds = _resolve_human_review_bounds(sentences, spec)
    prepared: list[dict[str, Any]] = []
    for source in sentences:
        item = _apply_semantic_boundaries(source, skill)
        if spec:
            item = _apply_source_constraint(item, spec)
            if item is None:
                continue
            item = _apply_human_review_constraint(item, human_bounds)
            if item is None:
                continue
        prepared.append(item)
    sentences = prepared
    minimum_ms = int(skill.get("selection", {}).get("min_segment_ms", 1000))
    usable = [
        item for item in sentences
        if int(item.get("end_ms", item.get("end", 0))) - int(item.get("start_ms", item.get("start", 0))) >= minimum_ms
        or _short_sentence_can_merge_into_effective_block(item, skill)
        or _is_calibrated_keep_sentence(item, skill)
        or bool(item.get("experience_rescued"))
        or bool(item.get("selection_forced_discard"))
        or bool(item.get("selection_soft_completion"))
    ]
    if not usable:
        return []
    raw = classifier(usable, skill) if classifier else classify_by_skill(usable, skill)
    classified = normalize_model_classifications(raw, usable, skill) if classifier else raw
    labels = {index: label for index, label in classified}
    category_by_label = {item["label"]: item for item in skill["categories"]}
    selection_policy = skill.get("selection", {}) if isinstance(skill.get("selection"), dict) else {}
    clothing_display_only = bool(selection_policy.get("enforce_clothing_display_only", False))
    product_demo_only = bool(selection_policy.get("product_demo_only", False)) and not clothing_display_only and (
        bool((spec or {}).get("visual", {}).get("product_demo_only"))
        or os.environ.get("LIVE_CLIP_PRODUCT_DEMO_ONLY") == "1"
    )
    allowed_category_ids = {
        str(item) for item in (selection_policy.get("allowed_category_ids") or []) if str(item)
    } if not clothing_display_only else set()
    if product_demo_only:
        allowed_category_ids = {"product_demo"}
    feedback_policy = skill.get("feedback_calibration", {}) if isinstance(skill.get("feedback_calibration"), dict) else {}
    # A temporal gap alone is not enough to merge speech.  The old 2s rule
    # could bridge an unselected filler sentence and put that speech back into
    # the exported source range.  Only merge adjacent selected sentences and
    # keep the allowed silence gap deliberately small.
    max_gap = int(selection_policy.get("max_merge_silence_ms", 500))
    flow_gap = int(selection_policy.get("candidate_max_gap_ms", max_gap))
    preserve_continuous_flow = bool(selection_policy.get("preserve_continuous_product_flow", False))
    hard_boundary_on_discard = bool(selection_policy.get("hard_boundary_on_discard", True))
    merge_only_adjacent_selected = bool(selection_policy.get("merge_only_adjacent_selected", True))
    merge_only_same_category = bool(selection_policy.get("merge_only_same_category", False))
    split_reorderable_topics_min_ms = max(
        0, int(selection_policy.get("split_reorderable_topics_min_ms", 0))
    )
    keep_product_explanation_audio = bool(
        selection_policy.get("keep_product_explanation_audio", clothing_display_only)
    )
    keep_visual_product_demo_audio = bool(
        selection_policy.get("keep_visual_product_demo_audio", clothing_display_only)
    )
    min_visual_audio_coverage_ratio = max(
        0.0, min(1.0, float(selection_policy.get("min_visual_audio_coverage_ratio", 0.65)))
    )
    product_explanation_indexes = (
        _product_explanation_indexes(usable, flow_gap)
        if keep_product_explanation_audio else set()
    )
    feedback_start_shift_ms = int(feedback_policy.get("start_shift_ms") or 0)
    feedback_end_shift_ms = int(feedback_policy.get("end_shift_ms") or 0)
    feedback_end_shift_applies = bool(feedback_policy.get("end_shift_learned", False))
    hard_stop_after_cta = bool(feedback_policy.get("hard_stop_after_cta"))
    max_duration = int(float(skill["duration"].get("max_seconds", 90)) * 1000)
    opening_index = _opening_sentence_index(usable, skill)
    groups: list[list[dict[str, Any]]] = []
    shadow_sentences: list[dict[str, Any]] = []
    current: list[dict[str, Any]] = []
    last_selected_index: int | None = None
    terminal_closed = False
    terminal_end_ms: int | None = None
    for index, sentence in enumerate(usable):
        label = labels.get(index, "discard")
        model_label = label
        step3_category_id = {
            "爆点": "hook",
            "痛点": "pain",
            "商品讲解": "product_demo",
            "商品细节": "product_demo",
            "金句": "quote",
            "价格": "price_cta",
            "购买引导": "price_cta",
            "CTA": "price_cta",
        }.get(str(sentence.get("content_type") or ""))
        if not step3_category_id:
            # Unicode-escaped fallback protects Step-3 category ownership from
            # legacy Windows code-page corruption in older source literals.
            step3_category_id = {
                "\u7206\u70b9": "hook",
                "\u75db\u70b9": "pain",
                "\u5546\u54c1\u8bb2\u89e3": "product_demo",
                "\u5546\u54c1\u7ec6\u8282": "product_demo",
                "\u91d1\u53e5": "quote",
                "\u4ef7\u683c": "price_cta",
                "\u8d2d\u4e70\u5f15\u5bfc": "price_cta",
            }.get(str(sentence.get("content_type") or ""))
        step3_verified_category = bool(
            step3_category_id
            and not sentence.get("selection_forced_discard")
            and sentence.get("step3_recommended")
        )
        step3_verified_product = bool(
            step3_verified_category and step3_category_id == "product_demo"
        )
        local_experience = _reference_experience_evidence(sentence, skill)
        step3_experience_rescued = bool(sentence.get("experience_rescued"))
        experience_rescued = False
        forced_discard = bool(sentence.get("selection_forced_discard"))
        soft_completion = bool(sentence.get("selection_soft_completion"))
        model_topic_category_id = _category_id_for_label(label, skill) or str(label or "")
        forced_label = _calibrated_label(sentence, skill)
        # Step 3's explicit product decision is newer and more specific than
        # a learned opening/category phrase.  In particular, generic praise
        # such as "好漂亮" may have appeared as a historical hook, but when
        # Step 3 has verified it as product narration Step 4 must not turn it
        # back into a hook and then report that product_demo is missing.
        if step3_verified_category:
            label = _category_label(skill, step3_category_id) or label
            model_topic_category_id = step3_category_id
            forced_label = None
        elif forced_label:
            label = forced_label
        # Product narration is the audio source, not a visual-match decision.
        # Keep complete material/design/outfit explanations even when the text
        # classifier times out, splits a material name across two sentences,
        # or mistakes an original-price sentence for content to discard.
        classified_category_id = _category_id_for_label(label, skill) or str(label or "")
        product_audio_override = (
            not forced_discard
            and not step3_verified_category
            and index in product_explanation_indexes
            and (
            label == "discard"
            or (
                classified_category_id == "price_cta"
                and not _direct_product_explanation_signal(str(sentence.get("text") or ""))
            )
            )
        )
        if product_audio_override:
            label = _category_label(skill, "product_demo") or label
        visual_product_override = bool(
            not forced_discard
            and keep_visual_product_demo_audio
            and label == "discard"
            and _sentence_has_product_visual(
                sentence,
                vision_events or [],
                min_coverage_ratio=min_visual_audio_coverage_ratio,
            )
        )
        if visual_product_override:
            label = _category_label(skill, "product_demo") or label
        recovered_category_id = _recover_effective_category_id(sentence, label, skill)
        if recovered_category_id:
            label = _category_label(skill, recovered_category_id) or label
            model_topic_category_id = recovered_category_id
        if (
            label == "discard"
            and not forced_discard
            and forced_label is None
            and (local_experience.get("rescue") or step3_experience_rescued)
        ):
            rescued_category_id = str(local_experience.get("category_id") or "product_demo")
            rescued_label = _category_label(skill, rescued_category_id)
            if rescued_label:
                label = rescued_label
                model_topic_category_id = rescued_category_id
                experience_rescued = True
        if soft_completion:
            if current and start_gap_within_flow(sentence, current[-1], max(500, max_gap)):
                label = str(current[-1].get("category") or label)
            else:
                label = "discard"
        # A CTA phrase is terminal only when this sentence is classified as
        # the closing sales handoff. Product-demo speech may mention a link
        # and continue explaining the item.
        semantic_end = _is_terminal_end_anchor(sentence, label, skill)
        category_id = _category_id_for_label(label, skill) or str(label or "")
        if forced_discard:
            label = "discard"
            category_id = "discard"
        elif _matches_discard_policy(str(sentence.get("text") or ""), skill):
            label = "discard"
            category_id = "discard"
        elif not product_audio_override and _excluded_by_price_policy(
            str(sentence.get("text") or ""), category_id, skill
        ):
            label = "discard"
            category_id = "discard"
        if allowed_category_ids and category_id not in allowed_category_ids:
            label = "discard"
            category_id = "discard"
        # Human reviews can establish that a price/CTA sentence is the
        # terminal handoff even when ASR mangles the spoken CTA phrase.  The
        # learned stop must therefore not depend on `semantic_end` alone.
        feedback_terminal = bool(hard_stop_after_cta and category_id == "price_cta")
        if spec and _spec_avoids_label(label, spec, skill):
            label = "discard"
        if (
            hard_stop_after_cta
            and current
            and any(item.get("category_id") == "price_cta" for item in current)
            and not _is_new_product_claim(
                sentence,
                label,
                skill,
                int(current[-1].get("merge_end_ms", current[-1].get("end_ms", 0))),
            )
        ):
            # Human feedback can identify the CTA boundary even when ASR
            # splits a phrase such as "一号链接" across two sentences.
            # Close before the next non-product continuation so filler is not
            # bridged back into the exported source range.
            groups.append(current)
            current = []
            last_selected_index = None
            terminal_closed = True
            terminal_end_ms = int(groups[-1][-1].get("end_ms", 0))
            continue
        if (spec or hard_stop_after_cta) and terminal_closed:
            # A terminal product-explanation boundary closes the current take.
            # Only a later, explicit product claim can open a new candidate;
            # nearby speech is treated as post-CTA filler and never bridged.
            if _is_valid_content_after_terminal(sentence, label, skill, terminal_end_ms):
                terminal_closed = False
            else:
                continue
        if (
            preserve_continuous_flow
            and not product_demo_only
            and not forced_discard
            and not step3_verified_category
            and index == opening_index
        ):
            label = _category_label(skill, "hook") or label
        elif (
            preserve_continuous_flow
            and not product_demo_only
            and not forced_discard
            and opening_index is not None
            and index > opening_index
            and label == "discard"
            and current
            and start_gap_within_flow(sentence, current[-1], flow_gap)
            and (
                any(item.get("category_id") in {"product_demo", "price_cta"} for item in current)
                or _sentence_supports_product_flow(sentence, skill)
            )
        ):
            # Once the opening hook has started a product explanation, keep
            # nearby speech in the same take even when the classifier calls a
            # sentence filler or an intermediate CTA.
            label = _category_label(skill, "product_demo") or label
        if label == "discard":
            if model_label == "discard" and not forced_discard:
                shadow_sentences.append({
                    **sentence,
                    "model_label": model_label,
                    "local_experience": local_experience,
                    "shadow_reason": "model_discard_not_selected",
                })
            # An unselected sentence is a hard semantic boundary.  Do not
            # bridge it just because the timestamps happen to be close.
            if current and hard_boundary_on_discard:
                groups.append(current)
                current = []
            if hard_boundary_on_discard:
                last_selected_index = None
            continue
        start = int(sentence.get("cut_start_ms", sentence.get("start_ms", sentence.get("start", 0))))
        end = int(sentence.get("cut_end_ms", sentence.get("end_ms", sentence.get("end", 0))))
        if not current:
            learned_start = _learned_start_time(sentence, skill)
            if learned_start is not None:
                start = max(start, min(end - 1, learned_start))
        if spec and semantic_end:
            end = min(end, _edit_spec_end_ms(sentence, spec, skill) or end)
        if (semantic_end or feedback_terminal) and feedback_end_shift_ms and feedback_end_shift_applies:
            end = max(start + 1, end + feedback_end_shift_ms)
        if not current and feedback_start_shift_ms:
            start = max(start, min(end - 1, start + feedback_start_shift_ms))
        if end <= start:
            continue
        item = {
            **sentence,
            "start_ms": start,
            "end_ms": end,
            # Semantic boundaries may trim the exported range inside an ASR
            # sentence.  Keep the original sentence end for deciding whether
            # the next selected sentence is still part of this explanation.
            "merge_end_ms": int(sentence.get("end_ms", sentence.get("end", 0))),
            "text": _text_for_range(sentence, start, end),
            "category": label,
            "category_id": category_by_label[label]["id"],
            # Keep the model's semantic topic separate from an opening-role
            # override. The first product sentence may be promoted to a hook,
            # but that alone must not split a continuous product explanation.
            "topic_category_id": model_topic_category_id,
            "semantic_end": semantic_end,
            "visual_product_override": visual_product_override,
            "selection_soft_completion": soft_completion,
            "model_label": model_label,
        "experience_rescued": experience_rescued,
            "local_experience": local_experience,
            "step3_experience_evidence": sentence.get("experience_evidence") or {},
        }
        if experience_rescued:
            item["risk_flags"] = sorted(set([
                *(item.get("risk_flags") or []), "model_local_experience_conflict",
            ]))
        if feedback_terminal:
            item["feedback_boundary_applied"] = True
        if spec and semantic_end:
            item["text"] = _text_until_edit_spec_end(item["text"], spec, skill)
        previous_end = int(current[-1].get("merge_end_ms", current[-1]["end_ms"])) if current else 0
        is_adjacent = (
            not merge_only_adjacent_selected
            or (last_selected_index is not None and index == last_selected_index + 1)
        )
        allowed_gap = flow_gap if preserve_continuous_flow and opening_index is not None else max_gap
        topic_changed = bool(
            current
            and str(current[-1].get("topic_category_id")) != str(item.get("topic_category_id"))
        )
        current_topic_duration = (
            previous_end - int(current[0]["start_ms"]) if current else 0
        )
        split_long_topic = bool(
            topic_changed
            and split_reorderable_topics_min_ms
            and current_topic_duration >= split_reorderable_topics_min_ms
            and end - start >= split_reorderable_topics_min_ms
        )
        if current and (
            not is_adjacent
            or (
                _product_explanation_closes(str(current[-1].get("text") or ""))
                and not _continues_specific_product_detail(str(sentence.get("text") or ""))
            )
            or (
                topic_changed and (merge_only_same_category or split_long_topic)
            )
            or start - previous_end > allowed_gap
            or end - int(current[0]["start_ms"]) > max_duration
        ):
            groups.append(current)
            current = []
        current.append(item)
        last_selected_index = index
        if (semantic_end or feedback_terminal) and (spec or hard_stop_after_cta):
            groups.append(current)
            current = []
            last_selected_index = None
            terminal_closed = True
            terminal_end_ms = end
    if current:
        groups.append(current)

    candidates: list[dict[str, Any]] = []
    source_ceiling = max(
        (int(item.get("end_ms", item.get("end", 0))) for item in sentences),
        default=0,
    )
    product_display_boundary = feedback_policy.get("product_display_boundary", {})
    if not isinstance(product_display_boundary, dict):
        product_display_boundary = {}
    for group in groups:
        start = int(group[0]["start_ms"])
        # The end of a continuous product take is the end of its final
        # selected sentence.  An action word in the middle is evidence, not a
        # request to stop the video.
        end = int(group[-1]["end_ms"])
        structure = list(dict.fromkeys(item["category_id"] for item in group))
        display_boundary_applied = False
        if structure == ["product_demo"]:
            if product_display_boundary.get("start_shift_learned"):
                start = max(0, start + int(product_display_boundary.get("start_shift_ms") or 0))
                display_boundary_applied = True
            if product_display_boundary.get("end_shift_learned"):
                end = min(
                    source_ceiling or end,
                    max(start + 1, end + int(product_display_boundary.get("end_shift_ms") or 0)),
                )
                display_boundary_applied = True
        if any(item.get("semantic_end") for item in group) and "price_cta" not in structure and not product_demo_only:
            structure.append("price_cta")
        risks = sorted({flag for item in group for flag in item.get("risk_flags", [])})
        events = overlapping_events(vision_events or [], start, end)
        risks.extend(_visual_gate_risks(events, structure))
        product_ids = {str(item["product_id"]) for item in group if item.get("product_id")}
        product_ids.update(
            str(item["product_id"]) for item in events if item.get("product_id")
        )
        if len(product_ids) > 1:
            risks.append("multiple_products")
        context_complete = structure[0] in {"hook", "pain", "product_demo", "main"} and not _starts_with_context_dependency(group[0].get("text", ""))
        if not context_complete:
            risks.append("context_incomplete")
        selected_word_ids = [
            str(word.get("word_id") or f"{item['sentence_id']}:{word_index}")
            for item in group
            for word_index, word in enumerate(item.get("words") or [])
        ]
        roles = ["hook"] if _is_hook_role(group, structure, context_complete, events, skill) else []
        candidates.append({
            "candidate_id": f"candidate_{len(candidates) + 1:05d}",
            "start_ms": start,
            "end_ms": end,
            "duration_ms": end - start,
            "product_id": next(iter(product_ids)) if len(product_ids) == 1 else None,
            "sentences": group,
            "visual_events": events,
            "structure": structure,
            "categories": list(dict.fromkeys(item["category"] for item in group)),
            "context_complete": context_complete,
            "text": "".join(str(item.get("text", "")) for item in group),
            "subtitle_confidence": _average([item.get("confidence") for item in group]),
            "risk_flags": sorted(set(risks)),
            "roles": roles,
            "has_end_anchor": any(item.get("semantic_end") for item in group),
            "experience_rescued": any(item.get("experience_rescued") for item in group),
            "local_experience": [
                item.get("local_experience") for item in group
                if item.get("experience_rescued")
            ],
            "boundary_evidence": {
                "sentence_ids": [str(item.get("sentence_id", "")) for item in group],
                "word_ids": selected_word_ids,
                "max_merge_silence_ms": max_gap,
                "hard_boundary_on_discard": hard_boundary_on_discard,
                "merge_only_adjacent_selected": merge_only_adjacent_selected,
                "split_reorderable_topics_min_ms": split_reorderable_topics_min_ms,
                "semantic_end_sentence_ids": [
                    str(item.get("sentence_id", "")) for item in group if item.get("semantic_end")
                ],
                "product_display_feedback_applied": display_boundary_applied,
                "product_display_feedback_samples": int(product_display_boundary.get("sample_count") or 0),
            },
        })
    shadow_candidates: list[dict[str, Any]] = []
    for shadow_index, sentence in enumerate(shadow_sentences, start=1):
        start = int(sentence.get("cut_start_ms", sentence.get("start_ms", sentence.get("start", 0))))
        end = int(sentence.get("cut_end_ms", sentence.get("end_ms", sentence.get("end", start))))
        if end <= start:
            continue
        shadow_candidates.append({
            "candidate_id": f"shadow_{shadow_index:05d}",
            "start_ms": start,
            "end_ms": end,
            "duration_ms": end - start,
            "sentences": [sentence],
            "visual_events": [],
            "structure": [],
            "categories": ["discard"],
            "context_complete": False,
            "text": str(sentence.get("text") or ""),
            "subtitle_confidence": sentence.get("confidence"),
            "risk_flags": ["model_discard_shadow"],
            "roles": [],
            "has_end_anchor": False,
            "selection_shadow_only": True,
            "model_label": "discard",
            "local_experience": sentence.get("local_experience") or {},
            "shadow_reason": sentence.get("shadow_reason"),
            "boundary_evidence": {
                "sentence_ids": [str(sentence.get("sentence_id") or "")],
                "word_ids": [],
            },
        })
    # Keep the resolved reviewer boundaries on the candidate itself.  The
    # runtime edit spec may be regenerated from the original request before
    # quality checks, so the timeline must carry the authoritative evidence.
    if spec and isinstance(spec.get("human_review_constraints"), dict):
        review_evidence = {
            "resolved_start_ms": human_bounds.get("start_ms"),
            "resolved_end_ms": human_bounds.get("end_ms"),
        }
        for candidate in candidates:
            boundary_evidence = dict(candidate.get("boundary_evidence") or {})
            boundary_evidence["human_review_constraints"] = dict(review_evidence)
            candidate["boundary_evidence"] = boundary_evidence
    return CandidatePool(candidates, shadow_pool=shadow_candidates)


def _short_sentence_can_merge_into_effective_block(
    sentence: dict[str, Any], skill: dict[str, Any]
) -> bool:
    """Keep short high-value clauses until adjacent sentences are grouped.

    ``min_segment_ms`` is an exported audio-block floor, not a reason to lose
    a 1-second price CTA or garment measurement that sits next to another
    valid clause. The final Step-4 gate still drops any standalone block below
    the floor.
    """
    if sentence.get("selection_forced_discard"):
        return False
    text = re.sub(r"[\s，。！？、,.!?]", "", str(sentence.get("text") or ""))
    selection = skill.get("selection", {}) if isinstance(skill.get("selection"), dict) else {}
    if (
        selection.get("recover_allowed_price_cta")
        and any(token in text for token in ("上车", "上链接", "一号链接", "二号链接", "三号链接", "到手", "下单"))
        and not _excluded_by_price_policy(text, "price_cta", skill)
    ):
        return True
    if selection.get("recover_garment_specifications") and re.search(
        r"(?:衣长|胸围|腰围|肩宽|袖长|裤长|裙长|尺码|尺寸).{0,4}"
        r"(?:\d+(?:\.\d+)?|[零〇一二两三四五六七八九十百]+)",
        text,
    ):
        return True
    if _direct_product_explanation_signal(text):
        return True
    if re.fullmatch(
        r"(?:(?:这件|这款|这个|它)?(?:真的?|也|太|好|很)*)"
        r"(?:漂亮|好看|高级|有质感|显气质)(?:是吧|对吧|吧|啊|呀|呢|哦|哈)?",
        text,
    ):
        return True
    return bool(
        selection.get("recover_independent_value_statements")
        and _independent_value_statement(text)
    )


def _matches_discard_policy(text: str, skill: dict[str, Any]) -> bool:
    policy = skill.get("selection", {}) if isinstance(skill.get("selection"), dict) else {}
    compact = re.sub(r"[\s，。！？、,.!?]", "", text)
    return any(
        (
            compact == re.sub(r"[\s，。！？、,.!?]", "", str(keyword))
            or (
                len(re.sub(r"[\s，。！？、,.!?]", "", str(keyword))) >= 8
                and re.sub(r"[\s，。！？、,.!?]", "", str(keyword)) in compact
            )
        )
        for keyword in (policy.get("discard_keywords") or [])
        if str(keyword).strip()
    )


def _excluded_by_price_policy(
    text: str, category_id: str, skill: dict[str, Any]
) -> bool:
    if category_id != "price_cta":
        return False
    selection = skill.get("selection", {}) if isinstance(skill.get("selection"), dict) else {}
    policy = selection.get("price_policy", {})
    if not isinstance(policy, dict) or policy.get("drop_if_above_cny") is None:
        return False
    try:
        threshold = float(policy["drop_if_above_cny"])
    except (TypeError, ValueError):
        return False
    for match in re.finditer(
        r"(?<!\d)(\d+(?:\.\d+)?)\s*(来)?\s*(?:(?:元|块(?:钱)?)|(?=上车|上链接|链接|拍下|下单))",
        text,
    ):
        amount = float(match.group(1))
        approximate = bool(match.group(2))
        if amount > threshold or (
            approximate
            and amount >= threshold
            and bool(policy.get("drop_approximate_at_threshold", False))
        ):
            return True
    return False


def _recover_effective_category_id(
    sentence: dict[str, Any], label: str, skill: dict[str, Any]
) -> str | None:
    """Deterministically protect evidence-backed commercial content.

    Qwen remains the primary classifier.  These narrow rules prevent a model
    label of ``discard`` from deleting measurable garment specifications,
    supply/warehouse evidence, allowed price-link handoffs or complete value
    statements that the active Skill explicitly asks to retain.
    """
    if label != "discard" or sentence.get("selection_forced_discard"):
        return None
    selection = skill.get("selection", {}) if isinstance(skill.get("selection"), dict) else {}
    text = re.sub(r"[\s，。！？、,.!?]", "", str(sentence.get("text") or ""))
    available = {str(item.get("id")) for item in skill.get("categories", [])}
    if (
        bool(selection.get("recover_garment_specifications", False))
        and "product_demo" in available
        and re.search(r"(?:衣长|胸围|腰围|肩宽|袖长|裤长|裙长|尺码|尺寸).{0,4}(?:\d+(?:\.\d+)?|[零〇一二两三四五六七八九十百]+)", text)
    ):
        return "product_demo"
    if (
        bool(selection.get("recover_supply_chain_claims", False))
        and "hook" in available
        and any(token in text for token in ("中检仓", "仓库", "发货地", "发货", "货源", "供应链", "产地"))
    ):
        return "hook"
    if (
        bool(selection.get("recover_allowed_price_cta", False))
        and "price_cta" in available
        and any(token in text for token in ("上车", "上链接", "一号链接", "二号链接", "三号链接", "拍下", "下单", "到手"))
        and not _excluded_by_price_policy(text, "price_cta", skill)
    ):
        return "price_cta"
    if (
        bool(selection.get("recover_independent_value_statements", False))
        and "quote" in available
        and _independent_value_statement(text)
    ):
        return "quote"
    return None


def _independent_value_statement(text: str) -> bool:
    compact = re.sub(r"[\s，。！？、,.!?]", "", str(text or ""))
    if len(compact) < 10:
        return False
    if compact.startswith(("然后", "所以呢", "这个呢", "那个呢", "的话", "但是呢")):
        return False
    return any(
        token in compact
        for token in (
            "我觉得", "我认为", "我相信", "当你", "你自然", "值得", "选择",
            "品质", "态度", "世界", "生活", "变化", "潮起潮落", "就这么简单",
        )
    )


def generate_visual_candidates(
    sentences: list[dict[str, Any]],
    skill: dict[str, Any],
    vision_events: list[dict[str, Any]] | None = None,
    edit_spec: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Build product-display candidates from visual continuity first.

    The source audio remains on the same source range when these candidates
    are exported. ASR text is attached only as evidence/subtitle context and
    is not required to contain product keywords.
    """
    events = sorted(
        (item for item in (vision_events or []) if _is_product_display_event(item)),
        key=lambda item: int(item.get("start_ms", 0)),
    )
    if not events:
        return []
    selection = skill.get("selection", {}) if isinstance(skill.get("selection"), dict) else {}
    minimum_ms = max(
        int(selection.get("min_segment_ms", 1000)),
        int(selection.get("min_display_fragment_ms", 1000)),
    )
    max_gap = max(500, int(selection.get("max_merge_silence_ms", 1000)))
    groups: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for event in events:
        start = int(event.get("start_ms", 0))
        end = int(event.get("end_ms", start))
        if end <= start:
            continue
        if current and start - int(current[-1].get("end_ms", 0)) > max_gap:
            groups.append(current)
            current = []
        current.append(event)
    if current:
        groups.append(current)

    bounds = _resolve_human_review_bounds(sentences, edit_spec)
    candidates: list[dict[str, Any]] = []
    for index, group in enumerate(groups, start=1):
        start = int(group[0].get("start_ms", 0))
        end = int(group[-1].get("end_ms", start))
        if end - start < minimum_ms:
            continue
        synthetic = {
            "sentence_id": f"visual_{index:05d}",
            "text": "",
            "start_ms": start,
            "end_ms": end,
            "words": [],
        }
        constrained = _apply_source_constraint(synthetic, edit_spec) if edit_spec else synthetic
        if constrained is None:
            continue
        constrained = _apply_human_review_constraint(constrained, bounds)
        if constrained is None:
            continue
        start = int(constrained.get("cut_start_ms", start))
        end = int(constrained.get("cut_end_ms", end))
        if end - start < minimum_ms:
            continue
        overlapping_sentences = [
            item for item in sentences
            if int(item.get("end_ms", item.get("end", 0))) > start
            and int(item.get("start_ms", item.get("start", 0))) < end
        ]
        text = "".join(str(item.get("text", "")) for item in overlapping_sentences)
        confidence = _average([item.get("confidence") for item in overlapping_sentences])
        product_ids = {str(item.get("product_id")) for item in group if item.get("product_id")}
        visual_risks = _visual_gate_risks(group, ["product_demo"])
        candidates.append({
            "candidate_id": f"visual_candidate_{len(candidates) + 1:05d}",
            "start_ms": start,
            "end_ms": end,
            "duration_ms": end - start,
            "product_id": next(iter(product_ids), None),
            "sentences": overlapping_sentences or [synthetic],
            "visual_events": [dict(item) for item in group],
            "structure": ["product_demo"],
            "categories": [_category_label(skill, "product_demo") or "product_demo"],
            "context_complete": True,
            "text": text,
            "subtitle_confidence": confidence,
            "risk_flags": sorted(
                visual_risks
                | ({"visual_only_audio_alignment"} if not overlapping_sentences else set())
            ),
            "roles": [],
            "has_end_anchor": False,
            "boundary_evidence": {
                "visual_only": True,
                "audio_source_range": {"start_ms": start, "end_ms": end},
                "visual_event_ids": [str(item.get("event_id", "")) for item in group],
                "sentence_ids": [str(item.get("sentence_id", "")) for item in overlapping_sentences],
                "max_merge_silence_ms": max_gap,
            },
        })
    return candidates


def _is_product_display_event(event: dict[str, Any]) -> bool:
    state = str(event.get("state", ""))
    return bool(event.get("product_visible")) and state in {
        "product_appears", "product_pickup", "detail_demo", "effect_demo",
    }


def generate_candidate_variants(
    candidates: list[dict[str, Any]],
    edit_spec: dict[str, Any] | None,
    skill: dict[str, Any],
) -> list[dict[str, Any]]:
    """Create explainable, continuous alternatives for one source take.

    The timeline contract currently accepts one continuous source range per
    segment.  Variants therefore trim at sentence boundaries rather than
    pretending that a range with an internal gap is safe to export.
    """
    if not isinstance(edit_spec, dict):
        return candidates
    variants: list[dict[str, Any]] = []
    max_gap = int(skill.get("selection", {}).get("max_merge_silence_ms", 500))
    product_demo_only = bool(skill.get("selection", {}).get("product_demo_only", False)) and (
        bool(edit_spec.get("visual", {}).get("product_demo_only"))
        or os.environ.get("LIVE_CLIP_PRODUCT_DEMO_ONLY") == "1"
    )
    for candidate in candidates:
        base = dict(candidate)
        base["variant"] = "strict_sales_take"
        base["candidate_id"] = f"{candidate.get('candidate_id', 'candidate')}:strict"
        variants.append(base)
        group = list(candidate.get("sentences") or [])
        product_index = next(
            (index for index, item in enumerate(group) if item.get("category_id") == "product_demo"),
            None,
        )
        if product_index is not None and product_index > 0:
            focused = group[product_index:]
            if _is_continuous_group(focused, max_gap):
                variants.append(
                    _candidate_window_variant(
                        candidate, focused, "product_price_focus",
                    )
                )
        if product_demo_only:
            continue
        price_indices = [
            index for index, item in enumerate(group) if item.get("category_id") == "price_cta"
        ]
        if price_indices and "product_demo" not in set(edit_spec.get("intent", {}).get("must_preserve", [])):
            focused = group[price_indices[-1]:]
            if _is_continuous_group(focused, max_gap):
                variants.append(_candidate_window_variant(candidate, focused, "cta_focus"))
    return variants


def _candidate_window_variant(
    candidate: dict[str, Any],
    group: list[dict[str, Any]],
    variant: str,
) -> dict[str, Any]:
    start = int(group[0]["start_ms"])
    end = int(group[-1]["end_ms"])
    structure = list(dict.fromkeys(item.get("category_id") for item in group if item.get("category_id")))
    if any(item.get("semantic_end") for item in group) and "price_cta" not in structure:
        structure.append("price_cta")
    product_ids = {str(item["product_id"]) for item in group if item.get("product_id")}
    return {
        **candidate,
        "candidate_id": f"{candidate.get('candidate_id', 'candidate')}:{variant}",
        "variant": variant,
        "start_ms": start,
        "end_ms": end,
        "duration_ms": end - start,
        "sentences": group,
        "structure": structure,
        "categories": list(dict.fromkeys(item.get("category", "") for item in group)),
        "product_id": next(iter(product_ids), candidate.get("product_id")),
        "text": "".join(str(item.get("text", "")) for item in group),
        "has_end_anchor": any(item.get("semantic_end") for item in group),
        "boundary_evidence": {
            **dict(candidate.get("boundary_evidence", {})),
            "variant": variant,
            "sentence_ids": [str(item.get("sentence_id", "")) for item in group],
        },
    }


def _is_continuous_group(group: list[dict[str, Any]], max_gap: int) -> bool:
    return all(
        int(current.get("start_ms", 0)) - int(previous.get("end_ms", 0)) <= max_gap
        for previous, current in zip(group, group[1:])
    )


def _apply_source_constraint(sentence: dict[str, Any], edit_spec: dict[str, Any]) -> dict[str, Any] | None:
    ranges = edit_spec.get("source_constraints", {}).get("explicit_ranges_ms", [])
    if not ranges:
        return sentence
    source_start = int(sentence.get("start_ms", sentence.get("start", 0)))
    source_end = int(sentence.get("end_ms", sentence.get("end", 0)))
    overlaps = [
        (max(source_start, int(item.get("start_ms", 0))), min(source_end, int(item.get("end_ms", 0))))
        for item in ranges if isinstance(item, dict)
    ]
    overlaps = [(start, end) for start, end in overlaps if end > start]
    if not overlaps:
        return None
    item = dict(sentence)
    item["cut_start_ms"] = max(int(item.get("cut_start_ms", source_start)), min(start for start, _ in overlaps))
    item["cut_end_ms"] = min(int(item.get("cut_end_ms", source_end)), max(end for _, end in overlaps))
    item["boundary_evidence"] = {
        **dict(item.get("boundary_evidence", {})),
        "explicit_source_ranges_ms": ranges,
    }
    return item if item["cut_end_ms"] > item["cut_start_ms"] else None


def _resolve_human_review_bounds(
    sentences: list[dict[str, Any]], edit_spec: dict[str, Any] | None,
) -> dict[str, int | None]:
    """Resolve reviewer phrases once, before candidate grouping can bridge them."""
    constraints = (edit_spec or {}).get("human_review_constraints", {})
    if not isinstance(constraints, dict):
        return {"start_ms": None, "end_ms": None}
    start_ms = _find_phrase_time(sentences, constraints.get("start_phrase"), "start")
    end_ms = _find_phrase_time(sentences, constraints.get("end_phrase"), "end")
    if start_ms is None and not constraints.get("start_phrase"):
        start_ms = _optional_int(constraints.get("requested_start_ms"))
    if end_ms is None and not constraints.get("end_phrase"):
        end_ms = _optional_int(constraints.get("requested_end_ms"))
    if edit_spec is not None and constraints:
        constraints["resolved_start_ms"] = start_ms
        constraints["resolved_end_ms"] = end_ms
    return {"start_ms": start_ms, "end_ms": end_ms}


def _optional_int(value: Any) -> int | None:
    try:
        return None if value in (None, "") else int(value)
    except (TypeError, ValueError):
        return None


def _apply_human_review_constraint(
    sentence: dict[str, Any], bounds: dict[str, int | None],
) -> dict[str, Any] | None:
    start_bound = bounds.get("start_ms")
    end_bound = bounds.get("end_ms")
    source_start = int(sentence.get("start_ms", sentence.get("start", 0)))
    source_end = int(sentence.get("end_ms", sentence.get("end", 0)))
    if start_bound is not None and source_end <= start_bound:
        return None
    if end_bound is not None and source_start >= end_bound:
        return None
    item = dict(sentence)
    if start_bound is not None:
        item["cut_start_ms"] = max(int(item.get("cut_start_ms", source_start)), start_bound)
    if end_bound is not None:
        item["cut_end_ms"] = min(int(item.get("cut_end_ms", source_end)), end_bound)
    if item.get("cut_end_ms", source_end) <= item.get("cut_start_ms", source_start):
        return None
    item["boundary_evidence"] = {
        **dict(item.get("boundary_evidence", {})),
        "human_review_constraints": {
            "resolved_start_ms": start_bound,
            "resolved_end_ms": end_bound,
        },
    }
    return item


def _find_phrase_time(
    sentences: list[dict[str, Any]], phrase: Any, side: str,
) -> int | None:
    needle = str(phrase or "").strip()
    if not needle:
        return None
    for sentence in sentences:
        text = str(sentence.get("text", ""))
        if needle in text or needle in "".join(str(word.get("text", "")) for word in sentence.get("words") or []):
            timestamp = _anchor_time(sentence, needle, side)
            if timestamp is not None:
                return timestamp
            start = int(sentence.get("start_ms", sentence.get("start", 0)))
            end = int(sentence.get("end_ms", sentence.get("end", start)))
            index = text.find(needle)
            if index >= 0:
                offset = index + (len(needle) if side == "end" else 0)
                return start + round(offset / max(len(text), 1) * (end - start))
    # Handle ASR splitting a quoted phrase across adjacent sentences.
    compact = lambda value: "".join(str(value or "").split())
    needle_compact = compact(needle)
    if needle_compact:
        joined = "".join(compact(sentence.get("text", "")) for sentence in sentences)
        match_start = joined.find(needle_compact)
        if match_start >= 0:
            target = match_start if side == "start" else match_start + len(needle_compact) - 1
            cursor = 0
            for sentence in sentences:
                sentence_text = compact(sentence.get("text", ""))
                next_cursor = cursor + len(sentence_text)
                if cursor <= target < next_cursor:
                    start = int(sentence.get("start_ms", sentence.get("start", 0)))
                    end = int(sentence.get("end_ms", sentence.get("end", start)))
                    offset = target - cursor
                    return start + round(offset / max(len(sentence_text), 1) * (end - start))
                cursor = next_cursor
    return None


def _spec_avoids_label(label: str, edit_spec: dict[str, Any], skill: dict[str, Any]) -> bool:
    category_id = _category_id_for_label(label, skill) or str(label or "")
    avoided = {str(item) for item in edit_spec.get("intent", {}).get("must_avoid", [])}
    return category_id in avoided or category_id == "discard" and "filler" in avoided


def _is_new_product_claim(
    sentence: dict[str, Any],
    label: str,
    skill: dict[str, Any],
    previous_end_ms: int | None,
) -> bool:
    if previous_end_ms is not None:
        gap = int(sentence.get("start_ms", sentence.get("start", 0))) - previous_end_ms
        if gap < int(skill.get("selection", {}).get("candidate_max_gap_ms", 2000)):
            return False
    return _boundary_phrases(sentence, skill, "start_anchor_phrases") != [] or _category_id_for_label(label, skill) == "product_demo"


def _is_valid_content_after_terminal(
    sentence: dict[str, Any],
    label: str,
    skill: dict[str, Any],
    previous_end_ms: int | None,
) -> bool:
    if _is_new_product_claim(sentence, label, skill, previous_end_ms):
        return True
    selection = skill.get("selection", {}) if isinstance(skill.get("selection"), dict) else {}
    return bool(
        selection.get("allow_independent_quote_after_cta", False)
        and _category_id_for_label(label, skill) == "quote"
        and _independent_value_statement(str(sentence.get("text") or ""))
    )


def _category_id_for_label(label: str, skill: dict[str, Any]) -> str | None:
    for item in skill.get("categories", []):
        if str(item.get("label")) == str(label):
            return str(item.get("id"))
    return None


def _edit_spec_end_ms(sentence: dict[str, Any], edit_spec: dict[str, Any], skill: dict[str, Any]) -> int | None:
    phrases = [str(item) for item in edit_spec.get("boundaries", {}).get("end_anchor_phrases", []) if str(item)]
    if not phrases:
        phrases = [str(item) for item in skill.get("boundary_rules", {}).get("end_anchor_phrases", []) if str(item)]
    text = str(sentence.get("text", ""))
    matches = [(text.find(phrase), phrase) for phrase in phrases if phrase in text]
    if not matches:
        return None
    _, phrase = min(matches, key=lambda item: item[0])
    timestamp = _anchor_time(sentence, phrase, "end")
    if timestamp is None:
        start = int(sentence.get("start_ms", sentence.get("start", 0)))
        end = int(sentence.get("end_ms", sentence.get("end", start)))
        index = text.find(phrase)
        timestamp = start + round((index + len(phrase)) / max(len(text), 1) * (end - start))
    tail = int(edit_spec.get("boundaries", {}).get("tail_after_end_ms", 0))
    return min(int(sentence.get("end_ms", sentence.get("end", timestamp))), timestamp + tail)


def _text_until_edit_spec_end(text: str, edit_spec: dict[str, Any], skill: dict[str, Any]) -> str:
    phrases = [str(item) for item in edit_spec.get("boundaries", {}).get("end_anchor_phrases", []) if str(item)]
    if not phrases:
        phrases = [str(item) for item in skill.get("boundary_rules", {}).get("end_anchor_phrases", []) if str(item)]
    matches = [(text.find(phrase), phrase) for phrase in phrases if phrase in text]
    if not matches:
        return text
    index, phrase = min(matches, key=lambda item: item[0])
    return text[: index + len(phrase)]


def _apply_semantic_boundaries(sentence: dict[str, Any], skill: dict[str, Any]) -> dict[str, Any]:
    """Record sales anchors without changing the selected take boundaries."""
    rules = skill.get("boundary_rules", {}) if isinstance(skill.get("boundary_rules"), dict) else {}
    text = str(sentence.get("text", ""))
    if not text:
        return sentence
    item = dict(sentence)
    evidence: dict[str, Any] = {}

    calibration = _calibration_rules(skill)
    category_starts = calibration.get("category_start_phrases", {})
    if isinstance(category_starts, dict):
        matches: list[tuple[int, str, str]] = []
        for category_id, phrases in category_starts.items():
            for phrase in phrases if isinstance(phrases, list) else []:
                phrase = str(phrase)
                if phrase and phrase in text:
                    matches.append((text.find(phrase), str(category_id), phrase))
        if matches:
            _index, category_id, phrase = min(matches, key=lambda value: value[0])
            timestamp = _anchor_time(sentence, phrase, "start")
            if timestamp is not None:
                item["cut_start_ms"] = max(
                    int(item.get("start_ms", item.get("start", 0))), timestamp
                )
            evidence["category_start"] = {"category_id": category_id, "phrase": phrase}

    starts = [str(value) for value in rules.get("start_anchor_phrases", []) if str(value)]
    start_matches = [(text.find(phrase), phrase) for phrase in starts if phrase in text]
    if start_matches:
        _, start_phrase = min(start_matches, key=lambda value: value[0])
        # Hook discovery is intentionally descriptive.  Do not move the
        # opening of the selected hook to a later product keyword.
        evidence["start_anchor"] = start_phrase

    ends = [str(value) for value in rules.get("end_anchor_phrases", []) if str(value)]
    # A sentence can mention an action word while continuing with more
    # explanation.  Use the final occurrence so that the sentence's semantic
    # boundary does not cut the explanation at its first CTA.
    end_matches = [(text.rfind(phrase), phrase) for phrase in ends if phrase in text]
    if end_matches:
        _, end_phrase = max(end_matches, key=lambda value: value[0])
        evidence["end_anchor"] = end_phrase

    if evidence:
        item["boundary_evidence"] = {
            **dict(item.get("boundary_evidence", {})),
            "semantic_boundaries": evidence,
        }
    return item


def _anchor_time(sentence: dict[str, Any], phrase: str, side: str) -> int | None:
    """Map a semantic phrase to ASR word time when word timestamps exist."""
    words = sentence.get("words") or []
    if not words:
        return None
    text = str(sentence.get("text", ""))
    joined = "".join(str(word.get("text", "")) for word in words)
    index = joined.find(phrase)
    if index < 0:
        return None
    target = index + (len(phrase) if side == "end" else 0)
    cursor = 0
    for word in words:
        value = str(word.get("text", ""))
        next_cursor = cursor + len(value)
        if target <= next_cursor:
            key = "end_ms" if side == "end" else "start_ms"
            fallback = "end" if side == "end" else "start"
            return int(word.get(key, word.get(fallback, 0)))
        cursor = next_cursor
    return None


def _text_for_range(sentence: dict[str, Any], start_ms: int, end_ms: int) -> str:
    words = sentence.get("words") or []
    if not words:
        return str(sentence.get("text", ""))
    selected = [
        str(word.get("text", ""))
        for word in words
        if int(word.get("end_ms", word.get("end", 0))) > start_ms
        and int(word.get("start_ms", word.get("start", 0))) < end_ms
        and int(word.get("end_ms", word.get("end", 0))) <= end_ms
    ]
    return "".join(selected) or str(sentence.get("text", ""))


def _boundary_phrases(sentence: dict[str, Any], skill: dict[str, Any], key: str) -> list[str]:
    rules = skill.get("boundary_rules", {}) if isinstance(skill.get("boundary_rules"), dict) else {}
    text = str(sentence.get("text", ""))
    return [str(value) for value in rules.get(key, []) if str(value) and str(value) in text]


def _has_end_anchor(sentence: dict[str, Any], skill: dict[str, Any]) -> bool:
    return bool(_boundary_phrases(sentence, skill, "end_anchor_phrases"))


def _is_terminal_end_anchor(sentence: dict[str, Any], label: str, skill: dict[str, Any]) -> bool:
    """Treat a purchase phrase as the end of explanation only at a CTA."""
    if not _has_end_anchor(sentence, skill):
        return False
    category_id = _category_id_for_label(label, skill) or str(label or "")
    return category_id in {"price_cta", "purchase_cta"}


def _opening_sentence_index(sentences: list[dict[str, Any]], skill: dict[str, Any]) -> int | None:
    """Use the first complete sentence in the hook deadline as the take start."""
    policy = skill.get("hook", {}) if isinstance(skill.get("hook"), dict) else {}
    deadline_ms = int(float(policy.get("deadline_seconds", 4)) * 1000)
    for index, sentence in enumerate(sentences):
        if sentence.get("selection_forced_discard"):
            continue
        if int(sentence.get("start_ms", sentence.get("start", 0))) <= deadline_ms:
            return index
    return 0 if sentences else None


def start_gap_within_flow(sentence: dict[str, Any], previous: dict[str, Any], max_gap: int) -> bool:
    start = int(sentence.get("start_ms", sentence.get("start", 0)))
    previous_end = int(previous.get("merge_end_ms", previous.get("end_ms", previous.get("end", 0))))
    return start - previous_end <= max_gap


def _sentence_supports_product_flow(sentence: dict[str, Any], skill: dict[str, Any]) -> bool:
    text = str(sentence.get("text", ""))
    if _has_end_anchor(sentence, skill):
        return True
    category = next(
        (item for item in skill.get("categories", []) if item.get("id") == "product_demo"),
        {},
    )
    if any(str(keyword) and str(keyword) in text for keyword in category.get("keywords", [])):
        return True
    # ASR often describes the garment with ordinary nouns absent from the
    # Skill keyword list.  These keep the flow open at its first product line;
    # once a product line is selected, subsequent nearby speech is retained by
    # the caller even when it contains only descriptive language.
    return any(token in text for token in ("裙子", "衣服", "商品", "面料", "品质", "质量", "搭配", "版型", "材质", "上身", "穿"))


def _product_explanation_indexes(
    sentences: list[dict[str, Any]], max_gap_ms: int
) -> set[int]:
    """Find complete, contiguous product-explanation speech blocks.

    ASR frequently splits fabric names (for example ``来赛天`` + ``丝``)
    and puts an original-price clause between the material and outfit advice.
    Direct product signals establish the block; adjacent clauses between them
    are retained as narration. A clear show-and-tell closing phrase ends the
    block so a later generic sentence does not get joined accidentally.
    """
    if not sentences:
        return set()
    closing = ("看到吗", "看到没", "看到了吗", "看懂了吗", "这样去搭看到")
    direct: set[int] = {
        index for index, item in enumerate(sentences)
        if not item.get("selection_forced_discard")
        and _direct_product_explanation_signal(str(item.get("text") or ""))
    }
    # Mark both sides when a protected material name crosses an ASR boundary.
    for index in range(len(sentences) - 1):
        joined = (
            str(sentences[index].get("text") or "")
            + str(sentences[index + 1].get("text") or "")
        )
        if any(token in joined for token in ("天丝", "来赛天丝", "莱赛尔", "桑蚕丝")):
            direct.update((index, index + 1))
    if not direct:
        return set()

    result: set[int] = set()
    ordered = sorted(direct)
    block_start = block_end = ordered[0]
    for index in ordered[1:]:
        previous = sentences[block_end]
        current = sentences[index]
        previous_text = str(previous.get("text") or "")
        gap = int(current.get("start_ms", current.get("start", 0))) - int(
            previous.get("end_ms", previous.get("end", 0))
        )
        intervening = sentences[block_end + 1:index]
        continuous = all(
            int(right.get("start_ms", right.get("start", 0)))
            - int(left.get("end_ms", left.get("end", 0))) <= max_gap_ms
            for left, right in zip(
                sentences[block_end:index], sentences[block_end + 1:index + 1]
            )
        )
        if (
            not any(token in previous_text for token in closing)
            and gap <= max(8_000, max_gap_ms)
            and continuous
            and len(intervening) <= 3
        ):
            block_end = index
            continue
        result.update(range(block_start, block_end + 1))
        block_start = block_end = index
    result.update(range(block_start, block_end + 1))
    return result


def _sentence_has_product_visual(
    sentence: dict[str, Any],
    events: list[dict[str, Any]],
    *,
    min_coverage_ratio: float,
) -> bool:
    """Return true when a retained sentence is backed by continuous product video."""
    start = int(sentence.get("start_ms", sentence.get("start", 0)))
    end = int(sentence.get("end_ms", sentence.get("end", start)))
    if end <= start:
        return False
    ranges: list[tuple[int, int]] = []
    for event in events:
        if not event.get("product_visible"):
            continue
        event_start = max(start, int(event.get("start_ms", 0)))
        event_end = min(end, int(event.get("end_ms", 0)))
        if event_end > event_start:
            ranges.append((event_start, event_end))
    if not ranges:
        return False
    ranges.sort()
    merged: list[tuple[int, int]] = []
    for range_start, range_end in ranges:
        if merged and range_start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], range_end))
        else:
            merged.append((range_start, range_end))
    covered = sum(range_end - range_start for range_start, range_end in merged)
    return covered / max(1, end - start) >= min_coverage_ratio


def _product_explanation_closes(text: str) -> bool:
    return any(
        token in str(text or "")
        for token in ("看到吗", "看到没", "看到了吗", "看懂了吗", "这样去搭看到")
    )


def _direct_product_explanation_signal(text: str) -> bool:
    return any(
        token in str(text or "")
        for token in (
            "天丝", "莱赛尔", "来赛天丝", "亚麻", "真丝", "桑蚕丝", "棉", "羊毛",
            "面料", "材质", "版型", "剪裁", "做工", "细节", "搭配", "一整套",
            "整套", "套装", "连衣裙", "半身裙", "裙子", "上衣", "裤子", "衣服",
            "上身", "穿着", "商品", "这个位置", "那个位置", "这里", "看清楚",
        )
    )


def _continues_specific_product_detail(text: str) -> bool:
    return any(
        token in str(text or "")
        for token in (
            "吊牌", "内里", "里面", "面料", "材质", "版型", "剪裁", "做工", "细节",
            "搭配", "套装", "裙子", "上衣", "裤子", "天丝", "莱赛尔", "亚麻", "真丝",
            "这个位置", "那个位置", "这里", "看清楚",
        )
    )


def _category_label(skill: dict[str, Any], category_id: str) -> str | None:
    category = next((item for item in skill.get("categories", []) if item.get("id") == category_id), None)
    return str(category["label"]) if category else None


def _is_hook_role(
    group: list[dict[str, Any]],
    structure: list[str],
    context_complete: bool,
    events: list[dict[str, Any]],
    skill: dict[str, Any],
) -> bool:
    """Treat Hook as an editing role, not a mutually exclusive content class."""
    policy = skill.get("hook", {}) if isinstance(skill.get("hook"), dict) else {}
    eligible = set(policy.get("eligible_category_ids") or ("hook", "pain", "product_demo", "price_cta"))
    if not eligible.intersection(structure) or not context_complete:
        return False

    text = "".join(str(item.get("text", "")) for item in group)
    configured = [str(item) for item in policy.get("keywords", []) if str(item)]
    observed = (
        "细节工艺", "看清楚", "料子", "质感", "奢品", "代加工", "亚麻",
        "手工", "珠子", "成本", "上链接", "链接", "送出", "到手", "只要",
        "显瘦", "不挑人",
    )
    explicit_signal = any(token in text for token in configured + list(observed))
    price_signal = "price_cta" in structure and any(
        token in text for token in ("元", "块", "价格", "到手", "送出", "链接", "上车")
    )
    visual_signal = any(
        bool(event.get("product_visible")) or event.get("state") in {"detail_demo", "effect_demo", "price_visible"}
        for event in events
    )
    product_signal = "product_demo" in structure and (explicit_signal or visual_signal)
    return explicit_signal or price_signal or product_signal


def _calibration_rules(skill: dict[str, Any]) -> dict[str, Any]:
    rules = skill.get("calibration", {}) if isinstance(skill.get("calibration"), dict) else {}
    return rules


def _reference_experience_evidence(
    sentence: dict[str, Any], skill: dict[str, Any]
) -> dict[str, Any]:
    """Return bounded local evidence capable of rescuing a model discard.

    The remote classifier remains useful semantic evidence, but it is no
    longer an irreversible gate.  A rescue requires a close match to a
    successful paired sample, must beat negative experience by a margin, and
    is always marked as a model/local conflict for human review.
    """
    calibration = (
        skill.get("feedback_calibration")
        if isinstance(skill.get("feedback_calibration"), dict) else {}
    )
    preferences = (
        calibration.get("reference_audio_preferences")
        if isinstance(calibration.get("reference_audio_preferences"), dict) else {}
    )
    sample_count = int(preferences.get("sample_count") or 0)
    text = _experience_text(sentence.get("text"))
    if sample_count <= 0 or len(text) < 4:
        return {"used": False, "rescue": False, "sample_count": sample_count}

    positive_values = [
        *(preferences.get("phrase_examples") or []),
        *(preferences.get("key_term_counts") or {}).keys(),
    ]
    negative_values = [
        *(preferences.get("negative_phrase_examples") or []),
        *(preferences.get("negative_key_term_counts") or {}).keys(),
    ]
    positive_score, positive_match = _experience_match(text, positive_values)
    negative_score, negative_match = _experience_match(text, negative_values)
    confidence = max(0.0, min(1.0, float(preferences.get("confidence") or 0.0)))
    # One explicit paired sample is enough to offer a reviewable rescue, but
    # not enough to bypass review.  Negative evidence wins ties.
    rescue = bool(
        positive_score >= 0.72
        and positive_score >= negative_score + 0.12
        and negative_score < 0.78
    )
    category_id = _experience_category_id(sentence, skill, preferences)
    return {
        "used": bool(positive_values or negative_values),
        "rescue": rescue,
        "sample_count": sample_count,
        "confidence": round(confidence, 4),
        "positive_similarity": round(positive_score, 4),
        "negative_similarity": round(negative_score, 4),
        "positive_match": positive_match[:80],
        "negative_match": negative_match[:80],
        "category_id": category_id,
        "source": "local_reference_experience",
    }


def _experience_text(value: Any) -> str:
    return re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]+", "", str(value or "")).lower()


def _experience_match(text: str, values: list[Any]) -> tuple[float, str]:
    best_score = 0.0
    best_value = ""
    for raw in values[:120]:
        candidate = _experience_text(raw)
        if len(candidate) < 4:
            continue
        if text == candidate:
            score = 1.0
        elif text in candidate or candidate in text:
            ratio = min(len(text), len(candidate)) / max(len(text), len(candidate))
            score = 0.88 + 0.12 * ratio
        else:
            score = difflib.SequenceMatcher(None, text, candidate).ratio()
        if score > best_score:
            best_score, best_value = score, str(raw or "")
    return best_score, best_value


def _experience_category_id(
    sentence: dict[str, Any], skill: dict[str, Any], preferences: dict[str, Any]
) -> str:
    recovered = _recover_effective_category_id(sentence, "discard", skill)
    if recovered:
        return recovered
    available = {str(item.get("id")) for item in skill.get("categories", [])}
    counts = preferences.get("structure_counts") or {}
    # Product explanation is the safest default for a rescued successful
    # speech sample; explicit hook/CTA rules above still take precedence.
    priority = {"product_demo": 3, "hook": 2, "price_cta": 1}
    ranked = sorted(
        (
            (max(0, int(value)), priority.get(str(category_id), 0), str(category_id))
            for category_id, value in counts.items()
            if str(category_id) in available
        ),
        reverse=True,
    )
    if ranked:
        return ranked[0][2]
    return "product_demo" if "product_demo" in available else next(iter(available), "")


def _calibrated_label(sentence: dict[str, Any], skill: dict[str, Any]) -> str | None:
    """Apply explicit human-labeled phrases before model labels."""
    text = str(sentence.get("text", ""))
    rules = _calibration_rules(skill)
    for phrase in rules.get("discard_phrases", []):
        if str(phrase) and str(phrase) in text:
            return "discard"
    category_id = None
    category_starts = rules.get("category_start_phrases", {})
    if isinstance(category_starts, dict):
        for configured_category, phrases in category_starts.items():
            if any(str(phrase) and str(phrase) in text for phrase in phrases if isinstance(phrases, list)):
                category_id = str(configured_category)
                break
    for phrase in rules.get("keep_anchor_phrases", []):
        if category_id is not None:
            break
        if str(phrase) and str(phrase) in text:
            category_id = "product_demo"
            break
    if category_id is None:
        for phrase in rules.get("keep_product_phrases", []):
            if str(phrase) and str(phrase) in text:
                category_id = "product_demo"
                break
    if category_id is None:
        if _boundary_phrases(sentence, skill, "start_anchor_phrases"):
            category_id = "product_demo"
        elif _has_end_anchor(sentence, skill):
            category_id = "price_cta"
        else:
            return None
    return _category_label(skill, category_id)


def _learned_start_time(sentence: dict[str, Any], skill: dict[str, Any]) -> int | None:
    """Map a human-approved start phrase to its word timestamp."""
    rules = _calibration_rules(skill)
    text = str(sentence.get("text", ""))
    for phrase in rules.get("keep_anchor_phrases", []):
        phrase = str(phrase or "")
        if phrase and phrase in text:
            return _anchor_time(sentence, phrase, "start")
    return None


def _is_calibrated_keep_sentence(sentence: dict[str, Any], skill: dict[str, Any]) -> bool:
    return _calibrated_label(sentence, skill) not in (None, "discard")


def _average(values: list[Any]) -> float | None:
    known = [float(value) for value in values if value is not None]
    return round(sum(known) / len(known), 4) if known else None


def _starts_with_context_dependency(text: str) -> bool:
    compact = str(text).lstrip("，。！？,.!? ")
    return compact.startswith(("这个", "那个", "它", "这款呢", "所以呢", "然后呢", "刚才"))
