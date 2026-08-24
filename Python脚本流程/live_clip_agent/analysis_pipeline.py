"""Orchestrate the v1 precision-analysis artifacts."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any, Callable

from .asr_pipeline import normalize_asr_result
from .candidate_generator import (
    _is_hook_role,
    generate_candidate_variants,
    generate_candidates,
    generate_visual_candidates,
)
from .candidate_ranker import (
    audio_selection_block_reason,
    audio_selection_reviewable,
    candidate_to_segment,
    plan_segments_with_report,
    rank_candidates,
    selection_plan_report,
)
from .contracts import ContractError
from .feedback_store import FeedbackStore
from .edit_spec import validate_edit_spec
from .auto_review import review_candidates
from .vision_analysis import analyze_candidate_windows, overlapping_events
from .multimodal_review import review_candidates_multimodal
from .review_router import route_selection_plan


def attach_full_audio_pool_evidence(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Carry heard-audio validity, category and richness into ranking evidence.

    Once Step 4 has listened to every sentence, the heard category is the
    authoritative unit boundary.  A legacy temporal/variant candidate must not
    glue different category pools back together, otherwise a product sentence,
    quote and price sentence become one inseparable clip and cannot follow the
    configured commercial-story order.
    """
    result = []
    for raw in candidates or []:
        candidate = copy.deepcopy(raw)
        reviews = [
            sentence.get('full_audio_pool_review')
            for sentence in (candidate.get('sentences') or [])
            if isinstance(sentence.get('full_audio_pool_review'), dict)
        ]
        if not reviews:
            result.append(candidate)
            continue
        approved = [item for item in reviews if item.get('approved_for_selection_pool')]
        candidate['full_audio_pool_reviewed'] = True
        candidate['full_audio_pool_reviews'] = reviews
        candidate['audio_pool_information_density'] = max(
            (float(item.get('information_density', 0) or 0) for item in approved),
            default=0.0,
        )
        candidate['audio_pool_boundary_needs_repair'] = any(
            not item.get('start_complete', True)
            or not item.get('end_complete', True)
            or not item.get('final_word_complete', True)
            for item in approved
        )
        if not approved:
            candidate['selection_forced_discard'] = True
            candidate['hard_reject'] = True
            candidate.setdefault('risk_flags', []).append('full_audio_pool_rejected')
        else:
            heard_categories = {
                str(item.get('category_id') or '').strip()
                for item in approved
                if str(item.get('category_id') or '').strip()
            }
            candidate['full_audio_pool_category_ids'] = sorted(heard_categories)
            if len(heard_categories) > 1:
                candidate['selection_forced_discard'] = True
                candidate['hard_reject'] = True
                candidate.setdefault('risk_flags', []).append(
                    'full_audio_cross_category_merge'
                )
            elif heard_categories:
                heard_category = next(iter(heard_categories))
                candidate['category_id'] = heard_category
                candidate['structure'] = [heard_category]
                candidate['roles'] = (
                    [heard_category] if heard_category in {'hook', 'pain'} else []
                )
        result.append(candidate)
    return result


def build_full_audio_unit_candidates(
    sentences: list[dict[str, Any]], skill: dict[str, Any]
) -> list[dict[str, Any]]:
    """Build one candidate per listened semantic unit.

    This is the canonical Step-4 pool.  Selection may pick several units from
    one category, but it must not create broad source-time windows before the
    category order and boundary repair have been decided.
    """
    labels = {
        str(item.get('id') or ''): str(item.get('label') or item.get('id') or '')
        for item in (skill.get('categories') or [])
    }
    audio_kinds = {
        'hook': 'hook',
        'pain': 'pain',
        'quote': 'quote',
        'product_demo': 'product_detail',
        'price_cta': 'price',
    }
    result = []
    for sentence in sentences or []:
        review = sentence.get('full_audio_pool_review') or {}
        if not isinstance(review, dict) or not review.get('approved_for_selection_pool'):
            continue
        category_id = str(review.get('category_id') or '').strip()
        if category_id not in labels:
            continue
        start = int(sentence.get('start_ms', sentence.get('start', 0)) or 0)
        end = int(sentence.get('end_ms', sentence.get('end', start)) or start)
        if end <= start:
            continue
        text = str(
            review.get('transcript')
            or sentence.get('confirmed_text')
            or sentence.get('text')
            or ''
        ).strip()
        result.append({
            'candidate_id': f'full_audio_{category_id}_{start}_{end}',
            'start_ms': start,
            'end_ms': end,
            'duration_ms': end - start,
            'sentences': [sentence],
            'visual_events': [],
            'structure': [category_id],
            'categories': [labels[category_id]],
            'category_id': category_id,
            'category': labels[category_id],
            'audio_content_kind': audio_kinds.get(category_id),
            'context_complete': True,
            'text': text,
            'subtitle_confidence': sentence.get('confidence'),
            'risk_flags': list(sentence.get('risk_flags') or []),
            'roles': [category_id] if category_id in {'hook', 'pain'} else [],
            'has_end_anchor': category_id == 'price_cta',
            'product_id': sentence.get('product_id'),
            'boundary_evidence': {
                'source': 'full_audio_listened_unit',
                'sentence_ids': [str(sentence.get('sentence_id') or '')],
            },
        })
    return result


def apply_full_audio_pool_best_of_category(
    segments: list[dict[str, Any]],
    ranked: list[dict[str, Any]],
    skill: dict[str, Any],
) -> list[dict[str, Any]]:
    """Replace single-slot categories with their richest clean listened unit."""
    result = [copy.deepcopy(item) for item in segments]
    single_slot_ids = {
        str(item.get('id') or '')
        for item in (skill.get('categories') or [])
        if int(item.get('max_count', 0) or 0) == 1
    }

    def covers(item, category_id):
        return category_id in {
            str(value) for value in (
                list(item.get('structure') or [])
                + list(item.get('roles') or [])
                + list(item.get('merged_category_ids') or [])
                + [item.get('category_id')]
            ) if value
        }

    for category_id in single_slot_ids:
        pool = [
            item for item in ranked
            if item.get('full_audio_pool_reviewed')
            and not item.get('hard_reject')
            and not item.get('selection_forced_discard')
            and category_id in set(item.get('full_audio_pool_category_ids') or [])
        ]
        if not pool:
            continue

        def preference(item):
            reviews = item.get('full_audio_pool_reviews') or []
            clean = bool(reviews) and all(
                review.get('start_complete', True)
                and review.get('end_complete', True)
                and review.get('final_word_complete', True)
                for review in reviews
            )
            text = str(item.get('text') or '')
            concrete_price = bool(
                category_id == 'price_cta'
                and re.search(
                    r'(?:均价|到手价|上车价|改价|价格|'
                    r'[一二三四五六七八九十百千万\d]+(?:块钱|块|元))',
                    text,
                )
            )
            story_richness = (
                len(re.sub(r'\s+', '', text))
                if category_id in {'hook', 'quote'} else 0
            )
            return (
                int(clean), int(concrete_price),
                float(item.get('audio_pool_information_density', 0) or 0),
                story_richness,
                float(item.get('content_score', 0) or 0),
                int(item.get('duration_ms', 0) or 0),
            )

        best = max(pool, key=preference)
        existing = [item for item in result if covers(item, category_id)]
        if existing and any(
            str(item.get('candidate_id') or '') == str(best.get('candidate_id') or '')
            for item in existing
        ):
            continue
        result = [item for item in result if not covers(item, category_id)]
        replacement = candidate_to_segment(best)
        replacement['selection_reason'] = (
            '步骤4全量试听分类池按完整边界和信息密度择优'
        )
        replacement['full_audio_pool_best_of_category'] = True
        result.append(replacement)
    return result


_PRODUCT_CLAIM_PATTERNS = {
    'material_zhuma': re.compile(
        r'(?:百分百|100%|全)[^，。！？]{0,4}(?:苎麻|住吗|注码|入吗|竹麻)'
    ),
    'quality_and_texture': re.compile(r'(?:品质|质感)'),
}


def _product_claims(item: dict[str, Any]) -> set[str]:
    categories = {
        str(value) for value in (
            list(item.get('structure') or [])
            + list(item.get('full_audio_pool_category_ids') or [])
            + [item.get('category_id')]
        ) if value
    }
    if 'product_demo' not in categories:
        return set()
    text = re.sub(r'\s+', '', str(item.get('text') or ''))
    return {
        claim for claim, pattern in _PRODUCT_CLAIM_PATTERNS.items()
        if pattern.search(text)
    }


def _product_claim_preference(item: dict[str, Any]) -> tuple:
    text = re.sub(r'\s+', '', str(item.get('text') or ''))
    detail_count = sum(bool(re.search(pattern, text)) for pattern in (
        r'(?:工艺|做工|走线|剪裁)',
        r'(?:品质|质感|奢品)',
        r'(?:版型|显瘦|遮肉|上身)',
        r'(?:尺码|胸围|腰围|衣长|能穿到|\d+斤)',
    ))
    reviews = item.get('full_audio_pool_reviews') or []
    clean = bool(reviews) and all(
        review.get('start_complete', True)
        and review.get('end_complete', True)
        and review.get('final_word_complete', True)
        for review in reviews
    )
    return (
        detail_count,
        int(clean),
        float(item.get('audio_pool_information_density', 0) or 0),
        len(text),
        int(item.get('duration_ms', 0) or 0),
    )


def apply_full_audio_pool_best_product_claims(
    segments: list[dict[str, Any]], ranked: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Replace a selected repeated claim with the richest heard candidate."""
    result = [copy.deepcopy(item) for item in segments]
    claims = set().union(*(_product_claims(item) for item in result)) if result else set()
    for claim in claims:
        pool = [
            item for item in ranked
            if item.get('full_audio_pool_reviewed')
            and not item.get('hard_reject')
            and not item.get('selection_forced_discard')
            and claim in _product_claims(item)
        ]
        if not pool:
            continue
        best = max(pool, key=_product_claim_preference)
        best_id = str(best.get('candidate_id') or '')
        existing = [item for item in result if claim in _product_claims(item)]
        if len(existing) == 1 and str(existing[0].get('candidate_id') or '') == best_id:
            continue
        removed_ids = [str(item.get('candidate_id') or '') for item in existing]
        result = [item for item in result if claim not in _product_claims(item)]
        replacement = candidate_to_segment(best)
        replacement['selection_reason'] = '同一商品卖点在全量候选池按信息丰富度择优'
        replacement['full_audio_pool_best_product_claim'] = claim
        replacement['duplicate_product_claim_candidate_ids'] = removed_ids
        result.append(replacement)
    return result


def incomplete_required_audio_categories(
    segments: list[dict[str, Any]], selection_policy: dict[str, Any]
) -> list[str]:
    """Find mandatory Step-4 categories without one clean, complete utterance."""
    required_complete = {
        str(item)
        for item in selection_policy.get("required_complete_category_ids", [])
        if str(item)
    }
    minimums = selection_policy.get("required_complete_category_min_ms", {})
    minimums = minimums if isinstance(minimums, dict) else {}
    incomplete: list[str] = []
    for category_id in sorted(required_complete):
        qualifying = []
        for segment in segments:
            categories = set(segment.get("structure", [])) | {
                str(segment.get("category_id") or "")
            }
            if category_id not in categories:
                continue
            start_ms = int(segment.get("src_start_ms", 0) or 0)
            end_ms = int(segment.get("src_end_ms", start_ms) or start_ms)
            minimum_ms = max(0, int(minimums.get(category_id, 0) or 0))
            review = segment.get("audio_boundary_review")
            boundary_complete = bool(
                isinstance(review, dict)
                and review.get("clean") is True
                and review.get("semantic_complete") is True
                and review.get("starts_mid_sentence") is not True
                and review.get("ends_mid_sentence") is not True
                and review.get("final_word_acoustically_complete") is True
                and review.get("boundary_needs_review") is not True
            )
            if (
                end_ms - start_ms >= minimum_ms
                and segment.get("context_complete", True) is not False
                and boundary_complete
            ):
                qualifying.append(segment)
        if not qualifying:
            incomplete.append(category_id)
    return incomplete


def required_audio_gate_decision(
    segments: list[dict[str, Any]], selection_policy: dict[str, Any], *,
    boundary_review_complete: bool,
) -> dict[str, Any]:
    """Evaluate the required-audio gate at the correct pipeline phase."""
    incomplete = incomplete_required_audio_categories(segments, selection_policy)
    if not boundary_review_complete:
        return {
            "status": "deferred_until_post_boundary_review",
            "incomplete_categories": incomplete,
        }
    return {
        "status": "block" if incomplete else "pass",
        "incomplete_categories": incomplete,
    }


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
    skill_id: str | None = None,
    edit_spec: dict[str, Any] | None = None,
    excluded_audio_ranges_ms: list[list[int]] | None = None,
    satisfied_categories: set[str] | None = None,
    supplement_only: bool = False,
    recovery_mode: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Path]]:
    """Build normalized evidence and return ranked, planned timeline segments."""
    target = Path(work_dir)
    target.mkdir(parents=True, exist_ok=True)
    effective_skill = skill
    feedback_store = FeedbackStore(feedback_db) if feedback_db is not None else None
    if feedback_store is not None:
        # Human reviews are applied at runtime.  The source Skill file stays
        # immutable, and the learned policy is recorded in the artifacts.
        effective_skill = feedback_store.apply_feedback_calibration(skill, skill_id)
        # Reuse only repeatedly confirmed, bounded subtitle token corrections.
        # Explicit task hotwords remain authoritative over learned aliases.
        hotwords = feedback_store.feedback_hotwords(
            skill_id or skill.get("skill_id") or skill.get("id"),
            base=hotwords,
        ) or None
    if recovery_mode == "relaxed_required_audio":
        effective_skill = copy.deepcopy(effective_skill)
        boundary_policy = effective_skill.setdefault("selection", {}).setdefault(
            "audio_boundary_review", {}
        )
        # The fallback may search a wider acoustic window, but the final
        # waveform/semantic consensus gate remains mandatory.
        boundary_policy["max_start_shift_ms"] = max(
            int(boundary_policy.get("max_start_shift_ms", 6000) or 6000), 10000
        )
        boundary_policy["max_end_backtrack_ms"] = max(
            int(boundary_policy.get("max_end_backtrack_ms", 6000) or 6000), 10000
        )
        boundary_policy["max_end_extension_ms"] = max(
            int(boundary_policy.get("max_end_extension_ms", 6000) or 6000), 10000
        )
    edit_spec = _load_edit_spec(target, edit_spec, effective_skill)
    # During preserve-and-supplement, categories already covered by a human
    # preserved segment must not be required a second time from the remaining
    # audio pool. The preserved segment is part of the final plan.
    if satisfied_categories:
        covered = {str(value) for value in satisfied_categories if value}
        effective_skill = copy.deepcopy(effective_skill)
        for category in effective_skill.get("categories") or []:
            category_id = str(category.get("id") or "")
            category_label = str(category.get("label") or "")
            if category.get("required") and ({category_id, category_label} & covered):
                category["required"] = False
        required_complete = effective_skill.setdefault("selection", {}).get(
            "required_complete_category_ids"
        )
        if isinstance(required_complete, list):
            effective_skill["selection"]["required_complete_category_ids"] = [
                value for value in required_complete if str(value) not in covered
            ]
        if edit_spec:
            edit_spec = copy.deepcopy(edit_spec)
            intent = edit_spec.setdefault("intent", {})
            intent["must_preserve"] = [
                value for value in (intent.get("must_preserve") or [])
                if str(value) not in covered
            ]
    selection_policy = (
        effective_skill.get("selection", {})
        if isinstance(effective_skill.get("selection"), dict)
        else {}
    )
    if supplement_only:
        # The caller will merge these candidates after the locked human
        # segment.  They are continuations, not new openings.
        effective_skill = copy.deepcopy(effective_skill)
        effective_skill.setdefault("selection", {})["supplement_only"] = True
        # Keep uncertain but reviewable continuations in the next review plan;
        # hard transcript/audio failures remain blocked by the normal gate.
        effective_skill["selection"]["allow_blocked_audio_for_human_review"] = True
    asr_v2 = normalize_asr_result(
        raw_asr,
        hotwords,
        cut_padding_ms=max(0, int(selection_policy.get("cut_padding_ms", 150))),
    )
    vision_result = vision if isinstance(vision, dict) else {
        "schema_version": 1,
        "events": [],
        "status": "not_provided",
        "risk_flags": ["vision_unavailable"],
    }
    try:
        candidates = generate_candidates(
            asr_v2["sentences"], effective_skill, vision_result.get("events", []), classifier, edit_spec
        )
    except Exception as exc:
        if classifier is None or not _is_recoverable_classification_error(exc):
            raise
        # A transient classifier outage must not prevent the visual stage from
        # selecting a hook. Keyword classification only establishes candidate
        # windows; visual evidence remains the final hook signal below.
        print(
            f"[选片] 语义分类暂不可用（{type(exc).__name__}: {exc}），"
            "改用 Skill 关键词生成候选，继续画面匹配。",
            flush=True,
        )
        candidates = generate_candidates(
            asr_v2["sentences"], effective_skill, vision_result.get("events", []), None, edit_spec
        )
    shadow_candidates = list(getattr(candidates, "shadow_pool", []) or [])
    candidates = list(candidates)
    listen_full_audio = bool(
        (effective_skill.get('content_policy') or {}).get(
            'listen_full_audio_before_selection'
        )
    )
    # The temporal shadow pool predates full-audio classification and proposes
    # broad overlapping windows.  After every sentence has been heard and put
    # into an explicit category pool, those windows would undo the pool
    # boundaries and make fixed category ordering impossible.
    temporal_candidates = [] if listen_full_audio else _promote_temporal_candidates(
        raw_asr.get("temporal_candidates") or [],
        asr_v2.get("sentences") or [],
        effective_skill,
    )
    if temporal_candidates:
        candidates.extend(temporal_candidates)
        print(
            f"[选片] 对标时序影子池提升 {len(temporal_candidates)} 个重叠候选进入正式排序；"
            "最终删除仍由步骤4约束组合决定。",
            flush=True,
        )
    shadow_artifact = None
    if shadow_candidates:
        shadow_artifact = _write(target / "model_discard_shadow_pool.json", {
            "schema_version": 1,
            "purpose": "audit_and_local_experience_rescue",
            "candidate_count": len(shadow_candidates),
            "candidates": shadow_candidates,
        })
        print(
            f"[选片] 模型淘汰影子池保留 {len(shadow_candidates)} 条，"
            "不直接进入成片，可用于审计和后续经验纠错。",
            flush=True,
        )
    if video is not None and vision is None and candidates:
        vision_result = analyze_candidate_windows(video, candidates)
        for candidate in candidates:
            candidate["visual_events"] = overlapping_events(
                vision_result.get("events", []), candidate["start_ms"], candidate["end_ms"]
            )
            candidate["roles"] = (
                ["hook"]
                if _is_hook_role(
                    candidate.get("sentences", []),
                    candidate.get("structure", []),
                    bool(candidate.get("context_complete")),
                        candidate.get("visual_events", []),
                    effective_skill,
                )
                else []
            )
    if listen_full_audio:
        candidates = build_full_audio_unit_candidates(
            asr_v2.get('sentences') or [], effective_skill
        )
    else:
        candidates = generate_candidate_variants(candidates, edit_spec, effective_skill)
    candidates = attach_full_audio_pool_evidence(candidates)
    selection = effective_skill.get("selection") or {}
    clothing_display_only = bool(selection.get("enforce_clothing_display_only"))
    visual_only = bool(selection.get("product_demo_only")) and not clothing_display_only
    if visual_only:
        if video is not None and not vision_result.get("events"):
            scan_windows = _visual_scan_windows(asr_v2.get("sentences", []), video)
            vision_result = analyze_candidate_windows(video, scan_windows)
        visual_candidates = generate_visual_candidates(
            asr_v2.get("sentences", []), effective_skill,
            vision_result.get("events", []), edit_spec,
        )
        # Product-only Skills are driven by the garment display itself. ASR
        # remains aligned evidence, but generic or missing speech must not
        # discard a visually complete product take.
        candidates = visual_candidates
    if vision_result.get("events"):
        for candidate in candidates:
            candidate["visual_events"] = overlapping_events(
                vision_result.get("events", []), candidate["start_ms"], candidate["end_ms"]
            )
    excluded_ranges = [
        (int(item[0]), int(item[1]))
        for item in (excluded_audio_ranges_ms or [])
        if isinstance(item, (list, tuple)) and len(item) == 2 and int(item[1]) > int(item[0])
    ]
    if excluded_ranges:
        def overlaps_excluded(candidate: dict[str, Any]) -> bool:
            start = int(candidate.get("start_ms", 0))
            end = int(candidate.get("end_ms", start))
            duration = max(1, end - start)
            return any(
                max(start, excluded_start) < min(end, excluded_end)
                and (min(end, excluded_end) - max(start, excluded_start)) >= duration * 0.5
                for excluded_start, excluded_end in excluded_ranges
            )
        before_excluded = len(candidates)
        candidates = [candidate for candidate in candidates if not overlaps_excluded(candidate)]
        print(
            f"[补选] 排除已确认音频范围 {len(excluded_ranges)} 个，候选 {before_excluded} -> {len(candidates)}",
            flush=True,
        )
        if not candidates and supplement_only:
            # Do not mistake the existing strict candidate list for the whole
            # source.  In preserve-and-supplement mode those strict candidates
            # are often exactly the ranges the reviewer has just locked.  A
            # second pass must therefore look at model-discarded sentences and
            # the remaining normalized ASR units, but only surface them as
            # opt-in human-review supplements -- never as automatic exports.
            remaining_sentences = [
                item for item in (asr_v2.get("sentences") or [])
                if isinstance(item, dict)
                and not overlaps_excluded({
                    "start_ms": int(item.get("cut_start_ms", item.get("start_ms", item.get("start", 0))) or 0),
                    "end_ms": int(item.get("cut_end_ms", item.get("end_ms", item.get("end", 0))) or 0),
                })
            ]
            hard_discarded = sum(
                1 for item in remaining_sentences if item.get("selection_forced_discard")
            )
            candidates = _supplement_candidates_from_remaining_asr(
                remaining_sentences,
                shadow_candidates,
                excluded_ranges,
                effective_skill,
                vision_result.get("events") or [],
            )
            print(
                f"[补选] 严格候选已全部被锁定范围覆盖；"
                f"剩余语义句 {len(remaining_sentences)} 条（步骤3硬删 {hard_discarded} 条），"
                f"从完整 ASR/影子池恢复 {len(candidates)} 条待人工确认的补选候选",
                flush=True,
            )
    if not candidates:
        if clothing_display_only:
            raise ContractError(
                "ASR 没有识别出可用的商品讲解；禁止用整段视觉候选替换讲解音频"
            )
        if visual_only:
            raise ContractError("未找到连续的服装展示画面；ASR 仅用于保留原音频时间线")
        raise ContractError("未生成满足最短时长与语义连续性的候选片段")
    ranked = rank_candidates(candidates, effective_skill, edit_spec)
    ranked = review_candidates(ranked, effective_skill, edit_spec)
    defer_visual_to_step6 = bool(
        (effective_skill.get('content_policy') or {}).get(
            'defer_visual_feasibility_to_step6'
        )
    )
    if video is not None and not defer_visual_to_step6:
        ranked = review_candidates_multimodal(
            ranked,
            video,
            target,
            effective_skill.get("feedback_calibration", {}),
        )
    segments, selection_plan = plan_segments_with_report(
        ranked, effective_skill, edit_spec, supplement_only=supplement_only
    )
    if listen_full_audio and segments:
        segments = apply_full_audio_pool_best_of_category(
            segments, ranked, effective_skill
        )
        segments = apply_full_audio_pool_best_product_claims(segments, ranked)
        selection_plan = selection_plan_report(segments, effective_skill)
        selection_plan['pool_selection_policy'] = (
            'clean_boundary_then_concrete_price_then_information_density'
        )
    # Minimal automatic repair: if the planner omitted the Skill-required
    # product_demo while Step 3 has already approved product speech, replace
    # the incomplete plan with those approved ranges. This keeps the existing
    # ranking architecture intact and prevents a false Step-4 hard failure.
    required_ids = {
        str(item.get("id"))
        for item in (effective_skill.get("categories") or [])
        if item.get("required")
    }
    covered_ids = {
        category
        for segment in segments
        for category in (set(segment.get("structure", [])) | set(segment.get("roles", [])))
    }
    if not listen_full_audio and "product_demo" in (required_ids - covered_ids):
        approved = []
        raw_analysis_by_range = {
            (int(item.get("start", 0)), int(item.get("end", 0))): item
            for item in (raw_asr.get("analysis") or [])
            if item.get("start") is not None and item.get("end") is not None
        }
        source_sentences = (
            raw_asr.get("selection_sentences")
            or raw_asr.get("sentences")
            or asr_v2.get("sentences", [])
        )
        for sentence in source_sentences:
            start_key = int(sentence.get("start_ms", sentence.get("start", 0)) or 0)
            end_key = int(sentence.get("end_ms", sentence.get("end", start_key)) or start_key)
            analysis_item = raw_analysis_by_range.get((start_key, end_key), {})
            content_type = str(
                sentence.get("content_type") or analysis_item.get("content_type") or ""
            )
            if sentence.get("selection_forced_discard") or sentence.get("skip"):
                continue
            if content_type not in {"商品讲解", "商品细节"}:
                continue
            start = start_key
            end = end_key
            if end <= start:
                continue
            approved.append({
                "candidate_id": f"step3_required_product_demo_{start}_{end}",
                "category": "展示衣服",
                "category_id": "product_demo",
                "structure": ["product_demo"],
                "text": str(sentence.get("text") or ""),
                "start_ms": start,
                "end_ms": end,
                "duration_ms": end - start,
                "content_score": 0.5,
                "selection_reason": "步骤3已确认商品讲解，替换步骤4漏选的必需结构",
                "audio_content_kind": "product_detail",
                "sentences": [sentence],
            })
        if approved:
            restored_demo_segments = [candidate_to_segment(item) for item in approved]
            # Keep the planner's already-selected price/CTA segment and append
            # the missing required product-demo ranges; this is a replacement
            # of the missing structure, not a replacement of the whole plan.
            segments = [*segments, *restored_demo_segments]
            segments.sort(key=lambda item: (int(item.get("src_start_ms", 0)), int(item.get("src_end_ms", 0))))
            selection_plan = selection_plan_report(segments, effective_skill)
            selection_plan["selection_fallback"] = {
                "mode": "automatic",
                "type": "step3_required_product_demo_replacement",
                "candidate_ids": [item["candidate_id"] for item in approved],
                "automatic_continue_forbidden": False,
            }
            print(
                f"[选片] 步骤4漏选 product_demo，直接替换为 {len(approved)} 段步骤3有效商品口播",
                flush=True,
            )
    selection_fallback: dict[str, Any] | None = None
    if not segments:
        # Calibration must not turn model uncertainty into a terminal failure.
        # Keep non-critical candidates in a review snapshot even when the
        # automatic planner cannot prove every required category.
        policy = (
            effective_skill.get("review_policy", {})
            if isinstance(effective_skill.get("review_policy"), dict)
            else {}
        )
        if (
            str(policy.get("mode") or "calibration") == "calibration"
            and _can_relax_to_calibration_review(edit_spec)
        ):
            review_pool = _human_review_candidate_pool(ranked, effective_skill)
            if review_pool:
                review_skill = copy.deepcopy(effective_skill)
                review_skill.setdefault("selection", {})[
                    "allow_blocked_audio_for_human_review"
                ] = True
                review_skill.setdefault("output", {})["min_content_score"] = 0.0
                review_skill["categories"] = [
                    {**item, "required": False}
                    for item in (review_skill.get("categories") or [])
                ]
                review_spec = copy.deepcopy(edit_spec) if edit_spec else None
                if review_spec is not None:
                    review_spec.setdefault("intent", {})["must_preserve"] = []
                segments, selection_plan = plan_segments_with_report(
                    review_pool,
                    review_skill,
                    review_spec,
                    supplement_only=supplement_only,
                )
                if segments:
                    required_ids = {
                        str(item.get("id"))
                        for item in (effective_skill.get("categories") or [])
                        if item.get("required")
                    }
                    covered_ids = {
                        category
                        for segment in segments
                        for category in (
                            set(segment.get("structure", []))
                            | set(segment.get("roles", []))
                        )
                    }
                    selection_fallback = {
                        "mode": "calibration",
                        "type": "uncertain_candidates_to_human_review",
                        "candidate_ids": [
                            str(item.get("candidate_id") or "")
                            for item in review_pool
                        ],
                        "missing_required_categories": sorted(required_ids - covered_ids),
                        "automatic_continue_forbidden": True,
                    }
                    selection_plan["selection_fallback"] = selection_fallback

        blocked_audio = [
            (str(candidate.get("candidate_id") or "candidate"), reason)
            for candidate in ranked
            if (reason := audio_selection_block_reason(
                candidate,
                effective_skill.get("feedback_calibration"),
                allow_non_opening_supplement=supplement_only,
            ))
        ]
        reviewable_blocked_audio = [
            item for item in blocked_audio
            if audio_selection_reviewable(
                next(
                    candidate for candidate in ranked
                    if str(candidate.get("candidate_id") or "candidate") == item[0]
                ),
                item[1],
            )
        ]
        policy = (
            effective_skill.get("review_policy", {})
            if isinstance(effective_skill.get("review_policy"), dict)
            else {}
        )
        # Calibration keeps blocked candidates available for the existing
        # whole-plan human review. Selective and automatic modes retain the
        # hard audio gate.
        if reviewable_blocked_audio and str(policy.get("mode") or "calibration") == "calibration":
            review_skill = copy.deepcopy(effective_skill)
            review_skill.setdefault("selection", {})[
                "allow_blocked_audio_for_human_review"
            ] = True
            reviewable_ids = {candidate_id for candidate_id, _ in reviewable_blocked_audio}
            review_ranked = [
                candidate
                for candidate in ranked
                if not audio_selection_block_reason(
                    candidate,
                    effective_skill.get("feedback_calibration"),
                    allow_non_opening_supplement=supplement_only,
                )
                or str(candidate.get("candidate_id") or "candidate") in reviewable_ids
            ]
            segments, selection_plan = plan_segments_with_report(
                review_ranked,
                review_skill,
                edit_spec,
                supplement_only=supplement_only,
            )
            if segments:
                selection_fallback = {
                    "mode": "calibration",
                    "type": "blocked_audio_to_human_review",
                    "candidate_ids": [candidate_id for candidate_id, _ in reviewable_blocked_audio],
                    "reasons": sorted({reason for _, reason in reviewable_blocked_audio}),
                    "automatic_continue_forbidden": True,
                }
                selection_plan["selection_fallback"] = selection_fallback
        if blocked_audio and not segments and not supplement_only:
            if str(policy.get("mode") or "calibration") == "automatic":
                segments, selection_plan, selection_fallback = _automatic_blocked_audio_fallback(
                    ranked,
                    blocked_audio,
                    effective_skill,
                    edit_spec,
                    supplement_only=supplement_only,
                )
            else:
                reasons = "、".join(
                    f"{candidate_id}:{reason}"
                    for candidate_id, reason in blocked_audio[:5]
                )
                raise ContractError(
                    "音频有效性门禁未通过：候选存在字幕/ASR 不可信、语义不完整或废话，"
                    f"禁止作为成片开头（{reasons}）"
                )
        selection = effective_skill.get("selection", {}) if isinstance(effective_skill.get("selection"), dict) else {}
        if selection.get("require_end_anchor") and not supplement_only and not any(
            candidate.get("has_end_anchor") for candidate in candidates
        ):
            raise ContractError(
                "候选片段未找到购买行动词（上链接、上车、拍下或下单），"
                "禁止在中途提前结束视频"
            )
        if supplement_only:
            # The locked segment is still a valid plan.  Returning an empty
            # supplement lets step 4 rebuild the locked audio and present a
            # reviewable "no safe continuation found" result instead of
            # failing the entire task.
            selection_plan["selection_fallback"] = {
                "mode": "preserve_and_supplement",
                "type": "no_safe_continuation_found",
                "candidate_ids": [
                    str(item.get("candidate_id") or "") for item in ranked
                ],
                "automatic_continue_forbidden": True,
            }
    required = {item["id"] for item in effective_skill["categories"] if item.get("required")}
    if listen_full_audio:
        covered_before_pool_recovery = {
            category
            for segment in segments
            for category in (
                set(segment.get("structure", []))
                | set(segment.get("roles", []))
                | {str(segment.get("category_id") or "")}
            )
            if category
        }
        recovered_from_pools = []
        selected_ranges = {
            (int(item.get("src_start_ms", 0)), int(item.get("src_end_ms", 0)))
            for item in segments
        }
        for category_id in sorted(required - covered_before_pool_recovery):
            pool = [
                candidate for candidate in ranked
                if candidate.get('full_audio_pool_reviewed')
                and not candidate.get('hard_reject')
                and not candidate.get('selection_forced_discard')
                and category_id in set(candidate.get('full_audio_pool_category_ids') or [])
                and (
                    int(candidate.get('start_ms', 0)),
                    int(candidate.get('end_ms', 0)),
                ) not in selected_ranges
            ]
            if not pool:
                continue
            best = max(
                pool,
                key=lambda candidate: (
                    float(candidate.get('audio_pool_information_density', 0) or 0),
                    float(candidate.get('content_score', 0) or 0),
                    int(candidate.get('duration_ms', 0) or 0),
                ),
            )
            recovered = candidate_to_segment(best)
            recovered['selection_reason'] = (
                '步骤4全量试听分类池补回通用规划器漏选的必需类别'
            )
            recovered['full_audio_pool_required_recovery'] = True
            segments.append(recovered)
            selected_ranges.add((
                int(recovered.get('src_start_ms', 0)),
                int(recovered.get('src_end_ms', 0)),
            ))
            recovered_from_pools.append(category_id)
        if recovered_from_pools:
            segments.sort(key=lambda item: (
                int(item.get('src_start_ms', 0)), int(item.get('src_end_ms', 0))
            ))
            selection_plan = selection_plan_report(segments, effective_skill)
            selection_plan['full_audio_pool_required_recovery'] = sorted(
                recovered_from_pools
            )
            print(
                '[选片] 全量试听分类池补回必需类别：'
                + '、'.join(sorted(recovered_from_pools)),
                flush=True,
            )
    covered = {
        category
        for segment in segments
        for category in (set(segment.get("structure", [])) | set(segment.get("roles", [])))
    }
    selection_policy = effective_skill.get("selection", {})
    required_audio_gate = required_audio_gate_decision(
        segments, selection_policy, boundary_review_complete=False
    )
    if required_audio_gate["incomplete_categories"]:
        # Boundary review/repair runs in Step 4 after classification and plan
        # selection.  At this point a missing ``audio_boundary_review`` means
        # "not reviewed yet", not "source lacks a complete category".  Keep
        # the preliminary finding for audit and enforce it only after the
        # final exported source ranges have reached listening consensus.
        selection_plan["required_audio_gate"] = {
            **required_audio_gate,
            "pre_boundary_incomplete_categories": required_audio_gate[
                "incomplete_categories"
            ],
        }
    missing = required - covered
    if missing and selection_fallback is None:
        available = {
            str(value)
            for candidate in ranked
            for value in (
                list(candidate.get("structure", []))
                + list(candidate.get("roles", []))
                + list(candidate.get("merged_category_ids", []))
                + [candidate.get("category_id")]
            )
            if value
        }
        omitted = missing & available
        source_absent = missing - available
        allow_source_absence = bool(
            effective_skill.get("selection", {}).get(
                "allow_missing_required_when_source_absent"
            )
            or effective_skill.get("allow_missing_required_when_source_absent")
        )
        if omitted or not allow_source_absence:
            raise ContractError(
                f"候选片段缺少 Skill 必需结构：{', '.join(sorted(missing))}"
            )
        selection_fallback = {
            "mode": "automatic",
            "type": "required_category_absent_in_source",
            "missing_required_categories": sorted(source_absent),
            "automatic_continue_forbidden": False,
        }
        selection_plan["selection_fallback"] = selection_fallback
        selection_plan["missing_required_categories"] = sorted(source_absent)
        print(
            "[选片] 原素材缺少必选类别："
            + "、".join(sorted(source_absent))
            + "；保留其余有效类别继续导出",
            flush=True,
        )
    if missing and selection_fallback is not None:
        selection_plan["missing_required_categories"] = sorted(missing)
    artifacts = {
        "asr": _write(target / "asr_result_v2.json", asr_v2),
        "vision": _write(target / "vision_events.json", vision_result),
        "candidates": _write(target / "candidates.json", {"schema_version": 1, "candidates": candidates}),
        "ranked": _write(target / "ranked_candidates.json", {"schema_version": 1, "candidates": ranked}),
        "plan": _write(target / "selection_plan.json", selection_plan),
    }
    if shadow_artifact is not None:
        artifacts["model_discard_shadow_pool"] = shadow_artifact
    if selection_fallback is not None:
        artifacts["selection_fallback"] = _write(
            target / "selection_fallback.json", selection_fallback
        )
    review_route = route_selection_plan(
        selection_plan,
        ranked,
        effective_skill,
        feedback_calibration=effective_skill.get("feedback_calibration", {}),
        task_id=session_id or target.name,
    )
    artifacts["review_route"] = _write(target / "review_route.json", review_route)
    if feedback_store is not None:
        artifacts["feedback_calibration"] = _write(
            target / "feedback_calibration.json",
            effective_skill.get("feedback_calibration", {}),
        )
        artifacts["experience_policy"] = _write(
            target / "experience_policy.json",
            effective_skill.get("experience_policy", {}),
        )
    if edit_spec is not None:
        _write(target / "edit_spec.json", edit_spec)
    _write(target / "candidate_reviews.json", {
        "schema_version": 1,
        "candidates": [
            {
                "candidate_id": item.get("candidate_id"),
                "auto_review": item.get("auto_review", {}),
                "multimodal_review": item.get("multimodal_review", {}),
            }
            for item in ranked
        ],
    })
    if feedback_store is not None:
        feedback_store.save_analysis(
            session_id or target.name,
            str(video or ""),
            asr_v2,
            vision_result,
            ranked,
            skill_id=skill_id,
        )
    return segments, artifacts


def _promote_temporal_candidates(
    values: list[dict[str, Any]],
    sentences: list[dict[str, Any]],
    skill: dict[str, Any],
) -> list[dict[str, Any]]:
    """Promote high-recall overlapping windows into the normal ranker.

    The temporal model is intentionally a proposer.  Hard transcript rejects
    stay excluded and Step 4 still enforces overlap, duration and structure.
    """
    labels = {
        str(item.get("id") or ""): str(item.get("label") or item.get("id") or "")
        for item in (skill.get("categories") or [])
    }
    promoted: list[dict[str, Any]] = []
    ranked_values = sorted(
        (item for item in values if isinstance(item, dict) and item.get("automatic_eligible")),
        key=lambda item: (
            -max(
                float(item.get("reference_ranker_score") or 0.0),
                float(item.get("lighthouse_shadow_score") or 0.0),
                float(item.get("commercial_signal_score") or 0.0),
            ),
            int(item.get("start_ms", 0)),
        ),
    )[:36]
    for item in ranked_values:
        start = int(item.get("start_ms", 0))
        end = int(item.get("end_ms", start))
        if end <= start or "reference_hard_negative" in set(item.get("risk_flags") or []):
            continue
        group = [
            sentence for sentence in sentences
            if int(sentence.get("end_ms", 0)) > start
            and int(sentence.get("start_ms", 0)) < end
            and not sentence.get("selection_forced_discard")
        ]
        if not group:
            continue
        structure = [
            str(value) for value in (item.get("structure") or [])
            if str(value) in labels
        ] or ["product_demo"]
        risks = sorted(set(
            [str(value) for value in (item.get("risk_flags") or []) if value]
            + [str(flag) for sentence in group for flag in (sentence.get("risk_flags") or [])]
            + ["temporal_shadow_promoted"]
        ))
        promoted.append({
            "candidate_id": str(item.get("candidate_id") or f"temporal_{start}_{end}"),
            "start_ms": start,
            "end_ms": end,
            "duration_ms": end - start,
            "sentences": group,
            "visual_events": [],
            "structure": structure,
            "categories": [labels.get(value, value) for value in structure],
            "context_complete": bool(item.get("context_complete", True)),
            "text": str(item.get("text") or ""),
            "subtitle_confidence": _mean_known(sentence.get("confidence") for sentence in group),
            "risk_flags": risks,
            "roles": list(item.get("roles") or []),
            "has_end_anchor": "price_cta" in structure,
            "temporal_shadow_candidate": True,
            "reference_ranker_score": float(item.get("reference_ranker_score") or 0.5),
            "lighthouse_shadow_score": float(item.get("lighthouse_shadow_score") or 0.0),
            "commercial_signal_score": float(item.get("commercial_signal_score") or 0.0),
            "case_similarity": float(item.get("reference_ranker_score") or 0.5),
            "semantic_sales_signals": dict(item.get("semantic_sales_signals") or {}),
            "boundary_evidence": {
                "source": "overlapping_temporal_window",
                "sentence_ids": [str(sentence.get("sentence_id") or "") for sentence in group],
            },
        })
    return promoted


def _mean_known(values) -> float | None:
    known: list[float] = []
    for value in values:
        try:
            if value is not None:
                known.append(float(value))
        except (TypeError, ValueError):
            continue
    return sum(known) / len(known) if known else None


def _supplement_candidates_from_remaining_asr(
    sentences: list[dict[str, Any]],
    shadow_candidates: list[dict[str, Any]],
    excluded_ranges: list[tuple[int, int]],
    skill: dict[str, Any],
    vision_events: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return safe, opt-in supplements outside human-locked audio ranges.

    The normal candidate generator is intentionally conservative.  That is
    correct for automatic first-pass selection, but becomes a dead end after
    a reviewer locks every strict candidate: filtering those same candidates
    can only ever return an empty list.  This helper makes the *remaining*
    ASR units visible to the existing whole-plan review, without treating a
    model-discarded phrase as approved production audio.
    """
    categories = {
        str(item.get("id") or ""): str(item.get("label") or item.get("id") or "")
        for item in (skill.get("categories") or [])
        if isinstance(item, dict) and item.get("id")
    }
    selection = skill.get("selection") if isinstance(skill.get("selection"), dict) else {}
    minimum_ms = max(600, int(selection.get("min_segment_ms", 1000) or 1000))

    def overlaps_locked(start: int, end: int) -> bool:
        duration = max(1, end - start)
        return any(
            max(start, locked_start) < min(end, locked_end)
            and min(end, locked_end) - max(start, locked_start) >= duration * 0.5
            for locked_start, locked_end in excluded_ranges
        )

    def category_for(text: str) -> str | None:
        compact = re.sub(r"[\s，。！？、,.!?]", "", text)
        if any(token in compact for token in (
            "面料", "版型", "材质", "细节", "做工", "走线", "剪裁", "刺绣",
            "衣服", "上身", "搭配", "漂亮", "好看", "显瘦", "工艺",
        )):
            return "product_demo" if "product_demo" in categories else None
        if any(token in compact for token in (
            "上车", "上链接", "下单", "到手", "块钱", "价格", "不要开", "仅此",
        )) or re.search(r"\d+\s*(?:元|块|百|千)", compact):
            return "price_cta" if "price_cta" in categories else None
        if any(token in compact for token in (
            "品质", "原版", "独家", "稀缺", "供应链", "正品", "太美", "太漂亮",
        )):
            return "hook" if "hook" in categories else None
        if any(token in compact for token in (
            "值得", "选择", "自信", "优雅", "经典", "喜欢",
        )):
            return "quote" if "quote" in categories else None
        return None

    # Shadow items retain the model's explicit "discard" decision.  Convert
    # them back to sentence-like evidence only when they still carry a useful
    # product/price signal.  Normalized ASR is then added as a fallback, so a
    # classifier that omitted a shadow artifact cannot starve the review UI.
    source_units: list[dict[str, Any]] = []
    seen_ranges: set[tuple[int, int]] = set()
    for item in [*shadow_candidates, *sentences]:
        if not isinstance(item, dict) or item.get("selection_forced_discard"):
            continue
        start = int(item.get("cut_start_ms", item.get("start_ms", item.get("start", 0))) or 0)
        end = int(item.get("cut_end_ms", item.get("end_ms", item.get("end", start))) or start)
        text = str(item.get("text") or "").strip()
        if end - start < minimum_ms or overlaps_locked(start, end) or not text:
            continue
        key = (start, end)
        if key in seen_ranges:
            continue
        category_id = category_for(text)
        if not category_id:
            continue
        # Very low-confidence speech has no reliable basis even for manual
        # supplementation.  Existing strict candidates and the audio review
        # still remain available; this only controls the rescue pool.
        try:
            confidence = float(item.get("confidence", item.get("subtitle_confidence", 0)) or 0)
        except (TypeError, ValueError):
            confidence = 0.0
        if confidence and confidence < 0.45:
            continue
        seen_ranges.add(key)
        sentence = dict(item)
        sentence.update({
            "start_ms": start,
            "end_ms": end,
            "cut_start_ms": start,
            "cut_end_ms": end,
            "text": text,
            "category": categories[category_id],
            "category_id": category_id,
            "model_label": str(item.get("model_label") or "discard"),
        })
        source_units.append(sentence)

    result: list[dict[str, Any]] = []
    for index, sentence in enumerate(source_units, start=1):
        start = int(sentence["start_ms"])
        end = int(sentence["end_ms"])
        category_id = str(sentence["category_id"])
        result.append({
            "candidate_id": f"supplement_asr_{index:05d}",
            "start_ms": start,
            "end_ms": end,
            "duration_ms": end - start,
            "sentences": [sentence],
            "visual_events": overlapping_events(vision_events, start, end),
            "structure": [category_id],
            "categories": [str(sentence["category"])],
            # A supplement follows a human-locked unit, so it is never used
            # as a standalone opening.  The normal supplement gate permits
            # this only in the review path.
            "context_complete": False,
            "text": str(sentence["text"]),
            "subtitle_confidence": sentence.get("confidence"),
            "risk_flags": sorted(set([
                *(sentence.get("risk_flags") or []),
                "supplement_from_remaining_asr",
                "requires_human_review",
            ])),
            "roles": [],
            "has_end_anchor": category_id == "price_cta",
            "review_supplement": True,
            "review_only_candidate": True,
            "selection_fallback_source": "remaining_asr_or_shadow_pool",
            "boundary_evidence": {
                "sentence_ids": [str(sentence.get("sentence_id") or "")],
                "supplement_source": "remaining_asr_or_shadow_pool",
                "excluded_audio_ranges_ms": [[start, end] for start, end in excluded_ranges],
            },
        })
    return result


def _visual_scan_windows(
    sentences: list[dict[str, Any]], video: str | Path,
) -> list[dict[str, int]]:
    """Choose bounded visual-analysis windows, including short silent gaps."""
    ranges = []
    for sentence in sentences:
        start = int(sentence.get("start_ms", sentence.get("start", 0)))
        end = int(sentence.get("end_ms", sentence.get("end", start)))
        if end > start:
            ranges.append((max(0, start - 1000), end + 1000))
    duration = _probe_duration_ms(video)
    if duration and duration <= 120_000:
        return [{"start_ms": 0, "end_ms": duration}]
    if ranges:
        return _merge_windows(ranges)
    return [{"start_ms": 0, "end_ms": min(duration or 120_000, 120_000)}]


def _merge_windows(ranges: list[tuple[int, int]]) -> list[dict[str, int]]:
    merged: list[list[int]] = []
    for start, end in sorted(ranges):
        if merged and start <= merged[-1][1] + 1000:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [{"start_ms": start, "end_ms": end} for start, end in merged]


def _probe_duration_ms(video: str | Path) -> int | None:
    import subprocess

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


def _human_review_candidate_pool(
    ranked: list[dict[str, Any]],
    skill: dict[str, Any],
) -> list[dict[str, Any]]:
    """Select non-critical candidates for a calibration review snapshot."""
    maximum_ms = int(float((skill.get("duration") or {}).get("max_seconds", 60)) * 1000)
    pool: list[dict[str, Any]] = []
    for candidate in sorted(
        ranked,
        key=lambda item: (
            int(item.get("rank", 10_000)),
            -float(item.get("content_score") or 0.0),
            int(item.get("start_ms", 0)),
        ),
    ):
        if candidate.get("hard_reject") or candidate.get("selection_forced_discard"):
            continue
        risks = {str(item) for item in (candidate.get("risk_flags") or [])}
        if candidate.get("post_cta_included") or risks & {
            "post_cta_included", "must_avoid_category", "multiple_products"
        }:
            continue
        auto_reasons = {
            str(item)
            for item in ((candidate.get("auto_review") or {}).get("reasons") or [])
        }
        if auto_reasons & {"post_cta_filler", "product_visual_mismatch", "multiple_products"}:
            continue
        multimodal = candidate.get("multimodal_review") or {}
        # A reject with verified audio evidence is a real gate. The current
        # multimodal review has no audio channel, so subtitle/ASR/hook rejects
        # remain human-reviewable instead of being treated as facts.
        if (
            str(multimodal.get("decision") or "") in {"reject", "block", "conflict"}
            and multimodal.get("audio_evidence_available") is True
        ):
            continue
        start = int(candidate.get("start_ms", 0))
        end = int(candidate.get("end_ms", start))
        if end <= start or end - start > maximum_ms:
            continue
        if any(
            start < int(item.get("end_ms", 0)) and end > int(item.get("start_ms", 0))
            for item in pool
        ):
            continue
        pool.append(candidate)
    return pool


def _automatic_blocked_audio_fallback(
    ranked: list[dict[str, Any]],
    blocked_audio: list[tuple[str, str]],
    skill: dict[str, Any],
    edit_spec: dict[str, Any] | None,
    *,
    supplement_only: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Keep automatic mode moving when only audio/subtitle uncertainty blocks it."""
    fallback_skill = copy.deepcopy(skill)
    fallback_skill.setdefault("selection", {})[
        "allow_blocked_audio_for_human_review"
    ] = True
    fallback_skill.setdefault("output", {})["min_content_score"] = 0.0
    fallback_skill["categories"] = [
        {**item, "required": False}
        for item in (fallback_skill.get("categories") or [])
    ]
    fallback_spec = copy.deepcopy(edit_spec) if edit_spec else None
    if fallback_spec is not None:
        fallback_spec.setdefault("intent", {})["must_preserve"] = []

    segments, selection_plan = plan_segments_with_report(
        ranked,
        fallback_skill,
        fallback_spec,
        supplement_only=supplement_only,
    )
    best_effort = False
    if not segments and ranked:
        blocked_ids = {candidate_id for candidate_id, _ in blocked_audio}
        fallback_candidates = [
            candidate
            for candidate in ranked
            if str(candidate.get("candidate_id") or "candidate") in blocked_ids
            and not candidate.get("hard_reject")
            and not candidate.get("selection_forced_discard")
        ]
        if not fallback_candidates:
            fallback_candidates = [
                candidate for candidate in ranked
                if not candidate.get("hard_reject")
                and not candidate.get("selection_forced_discard")
            ]
        if not fallback_candidates:
            fallback_candidates = ranked[:1]
        fallback_candidates.sort(
            key=lambda item: (
                -float(item.get("content_score", 0.0) or 0.0),
                int(item.get("start_ms", 0) or 0),
            )
        )
        segments = [candidate_to_segment(fallback_candidates[0])]
        selection_plan = selection_plan_report(segments, fallback_skill)
        best_effort = True

    required_ids = {
        str(item.get("id"))
        for item in (skill.get("categories") or [])
        if item.get("required")
    }
    covered_ids = {
        category
        for segment in segments
        for category in (
            set(segment.get("structure", [])) | set(segment.get("roles", []))
        )
    }
    fallback = {
        "mode": "automatic",
        "type": "blocked_audio_to_automatic_continue",
        "candidate_ids": [candidate_id for candidate_id, _ in blocked_audio],
        "reasons": sorted({reason for _, reason in blocked_audio}),
        "missing_required_categories": sorted(required_ids - covered_ids),
        "automatic_continue_forbidden": False,
        "best_effort": best_effort,
    }
    selection_plan["selection_fallback"] = fallback
    if fallback["missing_required_categories"]:
        selection_plan["missing_required_categories"] = fallback["missing_required_categories"]
    return segments, selection_plan, fallback


def _can_relax_to_calibration_review(edit_spec: dict[str, Any] | None) -> bool:
    """Only relax implicit Skill defaults, never explicit user constraints."""
    if edit_spec is None:
        return True
    evidence = edit_spec.get("evidence") if isinstance(edit_spec.get("evidence"), dict) else {}
    matched = evidence.get("matched_include_terms")
    if isinstance(matched, dict) and matched:
        return False
    source_constraints = edit_spec.get("source_constraints")
    if isinstance(source_constraints, dict) and source_constraints.get("explicit_ranges_ms"):
        return False
    return True


def _load_edit_spec(
    target: Path,
    supplied: dict[str, Any] | None,
    skill: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    def for_selection(value: dict[str, Any]) -> dict[str, Any] | None:
        validated = validate_edit_spec(value)
        output = validated.get("output") or {}
        # Operational delivery controls (for example draft-only) must not
        # silently change candidate generation.  The client can explicitly
        # opt an EditSpec out of selection while the outer Agent still reads
        # its output controls.
        if output.get("apply_to_selection") is False:
            return None
        return _normalize_legacy_implicit_must_preserve(validated, skill)

    if supplied is not None:
        return for_selection(supplied)
    for path in (target / "edit_spec.json", target.parent / "config" / "edit_spec.json"):
        if not path.is_file():
            continue
        try:
            return for_selection(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError, ValueError):
            continue
    return None


def _normalize_legacy_implicit_must_preserve(
    edit_spec: dict[str, Any],
    skill: dict[str, Any] | None,
) -> dict[str, Any]:
    """Remove optional constraints auto-added by older deterministic specs.

    Earlier snapshots promoted the default product/price preference to
    ``must_preserve`` even when the user supplied no matching content term.
    Keep genuine Skill-required categories and all explicitly matched user
    constraints; only the legacy implicit optional entries are downgraded.
    """
    if str(edit_spec.get("compiler") or "") != "deterministic-edit-spec-v1":
        return edit_spec
    evidence = edit_spec.get("evidence") or {}
    matched_terms = evidence.get("matched_include_terms")
    if not isinstance(matched_terms, dict) or matched_terms:
        return edit_spec
    normalized = copy.deepcopy(edit_spec)
    required = {
        str(item.get("id"))
        for item in (skill or {}).get("categories", [])
        if isinstance(item, dict) and item.get("required")
    }
    intent = normalized.get("intent") or {}
    intent["must_preserve"] = [
        str(item) for item in (intent.get("must_preserve") or [])
        if str(item) in required
    ]
    normalized["intent"] = intent
    normalized.setdefault("evidence", {}).setdefault("assumptions", []).append(
        "旧版 EditSpec 的隐式可选必保项已降级，仍以 Skill.required 为硬约束"
    )
    return normalized


def _is_recoverable_classification_error(error: Exception) -> bool:
    """Allow local fallback for transient or incomplete model classification."""
    name = type(error).__name__.lower()
    message = str(error).lower()
    transient_markers = (
        "timeout", "timed out", "connection", "readtimeout", "429", "500", "502", "503", "504",
        "分类 api 失败", "分类api失败",
    )
    # A valid-but-partial model response is recoverable: local Skill rules can
    # classify every sentence and the result remains auditable/reviewable.
    coverage_markers = (
        "模型分类覆盖率不足", "分类覆盖率不足", "classification coverage",
        "妯″瀷鍒嗙被瑕嗙洊", "鍒嗙被瑕嗙洊鐜囦笉瓒",
    )
    return any(marker in name or marker in message for marker in transient_markers + coverage_markers)


def _write(path: Path, payload: Any) -> Path:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
