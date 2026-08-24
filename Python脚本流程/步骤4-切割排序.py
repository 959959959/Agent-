"""步骤4：按 Skill 分类、选择并重排内容片段。"""

import json, sys, os, uuid, subprocess, shutil, re, copy, time, math, array, base64
from pathlib import Path

from live_clip_agent.contracts import ContractError, load_skill
from live_clip_agent.dashscope_runtime import dashscope_request_options
from live_clip_agent.credentials import get_secret
from live_clip_agent.model_runtime import role_model
from live_clip_agent.selector import classify_with_qwen, select_segments
from live_clip_agent.analysis_pipeline import (
    analyze_for_selection,
    required_audio_gate_decision,
)
from live_clip_agent.audio_boundary_review import (
    audit_fixed_audio_range,
    review_and_refine_audio_boundaries,
    semantic_completeness_issues,
)
from live_clip_agent.selection_boundaries import close_selected_boundaries

def uid(): return str(uuid.uuid4()).upper()


def recovery_required_audio_segments(
    segs: list[dict], ranked: list[dict], skill: dict, mode: str,
) -> list[dict]:
    """Add a genuinely different required-audio candidate during recovery.

    The normal planner is intentionally strict.  Recovery is allowed to use a
    lower-ranked, still evidenced candidate, but never an ASR-only invented
    sentence or a hard-rejected range.  The candidate is sent through the
    normal Step-4 boundary and waveform checks afterwards.
    """
    if mode not in {"alternate_required_audio", "relaxed_required_audio"}:
        return segs
    required = {
        str(item.get("id"))
        for item in (skill.get("categories") or [])
        if item.get("required")
    }
    covered = {
        category
        for segment in segs
        for category in (
            set(segment.get("structure") or [])
            | set(segment.get("roles") or [])
            | {str(segment.get("category_id") or "")}
        )
        if category
    }
    selected_ranges = [
        (int(item.get("src_start_ms", 0) or 0), int(item.get("src_end_ms", 0) or 0))
        for item in segs
    ]
    for category_id in sorted(required - covered):
        pool = []
        for candidate in ranked or []:
            candidate_categories = (
                set(candidate.get("structure") or [])
                | set(candidate.get("roles") or [])
                | {str(candidate.get("category_id") or "")}
            )
            if category_id not in candidate_categories:
                continue
            if candidate.get("hard_reject") or candidate.get("selection_forced_discard"):
                continue
            start = int(candidate.get("start_ms", 0) or 0)
            end = int(candidate.get("end_ms", start) or start)
            if end <= start or any(max(start, left) < min(end, right) for left, right in selected_ranges):
                continue
            pool.append(candidate)
        pool.sort(key=lambda item: (
            -float(item.get("content_score", 0) or 0),
            -int(item.get("duration_ms", 0) or 0),
            int(item.get("start_ms", 0) or 0),
            str(item.get("candidate_id") or ""),
        ))
        if mode == "alternate_required_audio" and len(pool) > 1:
            candidate = pool[1]
        elif pool:
            candidate = pool[0]
        else:
            continue
        start = int(candidate.get("start_ms", 0) or 0)
        end = int(candidate.get("end_ms", start) or start)
        segment = {
            **candidate,
            "category": candidate.get("category") or category_id,
            "category_id": candidate.get("category_id") or category_id,
            "structure": list(candidate.get("structure") or [category_id]),
            "roles": list(candidate.get("roles") or []),
            "text": str(candidate.get("text") or ""),
            "src_start_ms": start,
            "src_end_ms": end,
            "src_dur_ms": end - start,
            "source": "asr_recovery_candidate",
            "file": None,
            "recovery_required_audio": True,
            "recovery_mode": mode,
            "selection_reason": (
                "恢复阶段改用次优必需音频候选"
                if mode == "alternate_required_audio"
                else "恢复阶段使用最高证据必需音频候选并交给边界复核"
            ),
        }
        segs.append(segment)
        selected_ranges.append((start, end))
        covered.update(
            set(segment.get("structure") or [])
            | set(segment.get("roles") or [])
            | {str(segment.get("category_id") or "")}
        )
        print(
            f"  Step4 恢复候选：{category_id} <- {candidate.get('candidate_id', 'candidate')} ({mode})",
            flush=True,
        )
    # Boundary failures can happen even when every required category is
    # already covered.  In that case a recovery retry must still change the
    # cut plan: replace the highest-risk/longest selected segment with a
    # different evidenced candidate from the same category when available.
    if mode == "alternate_required_audio" and not any(
        bool(item.get("recovery_required_audio")) for item in segs
    ) and segs:
        target_index = max(
            range(len(segs)),
            key=lambda index: int(segs[index].get("src_dur_ms", 0) or 0),
        )
        target = segs[target_index]
        target_category = str(
            target.get("category_id")
            or target.get("audio_content_kind")
            or target.get("category")
            or ""
        )
        other_ranges = [
            (int(item.get("src_start_ms", 0) or 0), int(item.get("src_end_ms", 0) or 0))
            for index, item in enumerate(segs)
            if index != target_index
        ]
        alternatives = []
        for candidate in ranked or []:
            if candidate.get("hard_reject") or candidate.get("selection_forced_discard"):
                continue
            candidate_category = str(
                candidate.get("category_id")
                or candidate.get("audio_content_kind")
                or candidate.get("category")
                or ""
            )
            if target_category and candidate_category != target_category:
                continue
            start = int(candidate.get("start_ms", 0) or 0)
            end = int(candidate.get("end_ms", start) or start)
            if end <= start or (start == int(target.get("src_start_ms", 0) or 0)
                                and end == int(target.get("src_end_ms", 0) or 0)):
                continue
            if any(max(start, left) < min(end, right) for left, right in other_ranges):
                continue
            alternatives.append(candidate)
        alternatives.sort(key=lambda item: (
            -float(item.get("content_score", 0) or 0),
            -int(item.get("duration_ms", 0) or 0),
            int(item.get("start_ms", 0) or 0),
        ))
        if alternatives:
            candidate = alternatives[0]
            start = int(candidate.get("start_ms", 0) or 0)
            end = int(candidate.get("end_ms", start) or start)
            segs[target_index] = {
                **target,
                **candidate,
                "category": target.get("category") or candidate.get("category"),
                "category_id": target.get("category_id") or candidate.get("category_id"),
                "src_start_ms": start,
                "src_end_ms": end,
                "src_dur_ms": end - start,
                "source": "asr_recovery_candidate",
                "recovery_required_audio": True,
                "recovery_mode": mode,
                "selection_reason": "恢复阶段替换最长高风险切口为备用候选",
            }
            print(
                f"  Step4 恢复候选：替换切口 {target.get('candidate_id', 'segment')} -> "
                f"{candidate.get('candidate_id', 'candidate')} ({mode})",
                flush=True,
            )
    return segs


FINAL_WAVEFORM_REVIEW_VERSION = 2


def fixed_cut_is_clean(review):
    """A final audible cut must pass semantic and acoustic checks together."""
    return bool(
        isinstance(review, dict)
        and review.get('valid_transcript')
        and review.get('semantic_complete')
        and review.get('final_word_acoustically_complete')
        and not review.get('starts_mid_sentence')
        and not review.get('ends_mid_sentence')
        and not review.get('next_utterance_started')
        and not str(review.get('leading_residue') or '').strip()
        and not str(review.get('trailing_residue') or '').strip()
    )


def waveform_review_matches_segment(segment):
    """Return true only when the approved audition covers the current cut."""
    review = segment.get('waveform_boundary_review') or {}
    reviewed_range = review.get('reviewed_range_ms') or review.get('repaired_range_ms') or []
    if len(reviewed_range) != 2:
        return False
    return bool(
        int(review.get('reviewer_version', 0) or 0) >= FINAL_WAVEFORM_REVIEW_VERSION
        and review.get('clean')
        and int(review.get('clean_votes', 0) or 0)
        >= int(review.get('required_votes', 2) or 2)
        and [int(reviewed_range[0]), int(reviewed_range[1])] == [
            int(segment.get('src_start_ms', 0) or 0),
            int(segment.get('src_end_ms', 0) or 0),
        ]
    )


def endpoint_listener_review_matches_segment(segment):
    """Return true when the exact current cut already passed endpoint listening."""
    review = segment.get('audio_boundary_review') or {}
    if not isinstance(review, dict):
        return False
    try:
        reviewed_range = [
            int(review.get('clean_src_start_ms')),
            int(review.get('clean_src_end_ms')),
        ]
    except (TypeError, ValueError):
        return False
    return bool(
        review.get('clean')
        and review.get('semantic_complete')
        and review.get('final_word_acoustically_complete')
        and not review.get('starts_mid_sentence')
        and not review.get('ends_mid_sentence')
        and not review.get('next_utterance_started')
        and not str(review.get('leading_residue') or '').strip()
        and not str(review.get('trailing_residue') or '').strip()
        and reviewed_range == [
            int(segment.get('src_start_ms', 0) or 0),
            int(segment.get('src_end_ms', 0) or 0),
        ]
    )


def endpoint_listener_vote(segment):
    """Adapt an exact endpoint-listener result to the final-cut vote schema."""
    review = segment.get('audio_boundary_review') or {}
    return {
        'valid_transcript': True,
        'semantic_complete': True,
        'final_word_acoustically_complete': True,
        'starts_mid_sentence': False,
        'ends_mid_sentence': False,
        'next_utterance_started': False,
        'leading_residue': '',
        'trailing_residue': '',
        'source': 'endpoint_listener',
        'model': review.get('model'),
    }


def endpoint_listener_consensus(segment, *, final_export_gate=False):
    """Promote an exact clean endpoint audition to final-cut consensus."""
    review = {
        'reviewer_version': FINAL_WAVEFORM_REVIEW_VERSION,
        'clean_votes': 2,
        'required_votes': 2,
        'reviews': [endpoint_listener_vote(segment)],
        'reviewed_range_ms': [
            int(segment.get('src_start_ms', 0) or 0),
            int(segment.get('src_end_ms', 0) or 0),
        ],
        'clean': True,
        'needs_review': False,
        'source': 'exact_endpoint_listener_consensus',
    }
    if final_export_gate:
        review['final_export_gate'] = True
    return review


def load_waveform_consensus_cache(path, audio_path):
    """Load exact-range listening consensus for retries of the same source."""
    try:
        audio_stat = Path(audio_path).stat()
        payload = json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError, TypeError):
        return {}
    expected = {
        'size': int(audio_stat.st_size),
        'mtime_ns': int(audio_stat.st_mtime_ns),
    }
    if payload.get('audio_fingerprint') != expected:
        return {}
    return payload.get('ranges') if isinstance(payload.get('ranges'), dict) else {}


def save_waveform_consensus_cache(path, audio_path, ranges):
    """Persist each successful range immediately so a later failure can retry safely."""
    target = Path(path)
    audio_stat = Path(audio_path).stat()
    payload = {
        'schema_version': 1,
        'audio_fingerprint': {
            'size': int(audio_stat.st_size),
            'mtime_ns': int(audio_stat.st_mtime_ns),
        },
        'ranges': ranges,
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + '.tmp')
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(temporary, target)


def waveform_cache_key(segment):
    return (
        f"{int(segment.get('src_start_ms', 0) or 0)}-"
        f"{int(segment.get('src_end_ms', 0) or 0)}"
    )


def final_audio_cut_contract_issues(segments):
    """List speech cuts whose exported range lacks listening consensus."""
    return [
        {
            'index': index,
            'range_ms': [
                int(segment.get('src_start_ms', 0) or 0),
                int(segment.get('src_end_ms', 0) or 0),
            ],
            'text': str(segment.get('text') or '')[:40],
        }
        for index, segment in enumerate(segments or [])
        if segment.get('source', 'asr') == 'asr'
        and not waveform_review_matches_segment(segment)
    ]


def post_waveform_candidate_ranges(
    segment, words, audio_duration_ms, max_candidates=12, *, reviews=None,
    sentences=None,
):
    """Generate conservative word-edge alternatives around one dirty cut.

    Earlier starts preserve the opening phoneme. End candidates include a
    short release after nearby ASR word ends, then earlier complete word ends.
    Listening consensus, not waveform height alone, decides the winner.
    """
    start = int(segment.get('src_start_ms', 0) or 0)
    end = int(segment.get('src_end_ms', start) or start)
    normalized = sorted(({
        'start': int(word.get('start_ms', word.get('start', 0)) or 0),
        'end': int(word.get('end_ms', word.get('end', 0)) or 0),
        'text': str(word.get('text') or ''),
    } for word in (words or [])), key=lambda item: (item['start'], item['end']))
    review_list = [item for item in (reviews or []) if isinstance(item, dict)]
    starts_dirty = any(
        item.get('starts_mid_sentence') or str(item.get('leading_residue') or '').strip()
        for item in review_list
    )
    end_incomplete = any(
        item.get('ends_mid_sentence')
        or not item.get('final_word_acoustically_complete', True)
        for item in review_list
    )
    next_started = any(
        item.get('next_utterance_started')
        or str(item.get('trailing_residue') or '').strip()
        for item in review_list
    )
    start_options = {start}
    discourse_starts = {
        '这', '这个', '这件', '今天', '现在', '因为', '如果', '本来', '来',
        '你看', '我们', '它', '百分百', '而且', '但是', '所以',
    }
    for word in normalized:
        lookback = 2200 if starts_dirty else 600
        if start - lookback <= word['start'] <= start + 240:
            for lead_ms in (0, 20, 40):
                start_options.add(max(0, word['start'] - lead_ms))
    sentence_starts = {
        int(sentence.get('start_ms', sentence.get('start', -1)) or -1)
        for sentence in (sentences or []) if isinstance(sentence, dict)
    }
    preferred_starts = []
    if starts_dirty:
        preferred_starts.extend(sorted(
            (
                word['start'] for word in normalized
                if start - 2200 <= word['start'] < start
                and str(word.get('text') or '') in discourse_starts
            ),
            reverse=True,
        ))
        preferred_starts.extend(sorted(
            (value for value in sentence_starts if start - 2200 <= value < start),
            reverse=True,
        ))
    # Exact ASR word ends are essential when continuous speech leaves no
    # silence before the next utterance.  A fixed 80ms release would expose
    # the next word in that case.  Add exact/short-release candidates and cap
    # release inside the real inter-word gap.
    end_options = {end}
    scoped_words = [
        (index, word) for index, word in enumerate(normalized)
        if end - 1600 <= word['end'] <= end + 6000
    ]
    exact_earlier = sorted(
        {word['end'] for _index, word in scoped_words if word['end'] < end},
        reverse=True,
    )
    exact_later = sorted(
        {word['end'] for _index, word in scoped_words if word['end'] > end},
    )
    for candidate in [*exact_earlier, *exact_later]:
        if candidate > start + 800:
            end_options.add(candidate)
    padded_ends = []
    for index, word in scoped_words:
        next_start = next(
            (
                int(next_word['start']) for next_word in normalized[index + 1:]
                if int(next_word['start']) >= int(word['end'])
            ),
            int(audio_duration_ms),
        )
        safe_gap_ms = max(0, next_start - int(word['end']) - 20)
        for release_ms in (20, 40, 80, 120, 180, 240):
            applied_release = min(release_ms, safe_gap_ms)
            candidate = min(int(audio_duration_ms), word['end'] + applied_release)
            if candidate > start + 800 and candidate != word['end']:
                padded_ends.append(candidate)
                end_options.add(candidate)
    # A word timestamp can share its endpoint with the following word even
    # though the audible release sits a few milliseconds before that onset.
    # Offer tiny pre-onset points; the listening audit decides whether they
    # preserve the previous final phoneme without exposing the next one.
    pre_onset_ends = []
    for word in normalized:
        if end - 1600 <= word['start'] <= end + 6000:
            for lead_ms in (20, 40, 60):
                candidate = max(start + 801, int(word['start']) - lead_ms)
                if candidate != end:
                    pre_onset_ends.append(candidate)
                    end_options.add(candidate)
    starts = list(dict.fromkeys([
        *preferred_starts,
        *sorted(start_options, key=lambda value: (value > start, abs(value - start))),
    ]))
    sentence_ends = sorted({
        int(sentence.get('end_ms', sentence.get('end', -1)) or -1)
        for sentence in (sentences or []) if isinstance(sentence, dict)
        and end < int(sentence.get('end_ms', sentence.get('end', -1)) or -1)
        <= min(int(audio_duration_ms), end + 6000)
    })
    for candidate in sentence_ends:
        end_options.add(candidate)
    # Failure direction matters. If the reviewer heard the next utterance,
    # close earlier first. If the final word itself is unfinished, try the
    # next complete sentence boundary instead of repeatedly trimming it.
    if next_started:
        preferred_ends = [
            *exact_earlier,
            *sorted(set(pre_onset_ends), key=lambda value: abs(value - end)),
            *sentence_ends,
            *exact_later,
        ]
    elif end_incomplete:
        preferred_ends = [
            *sentence_ends,
            *exact_later,
            *exact_earlier,
            *sorted(set(pre_onset_ends), key=lambda value: abs(value - end)),
        ]
    else:
        preferred_ends = [
            *exact_earlier,
            *sentence_ends,
            *exact_later,
            *sorted(set(pre_onset_ends), key=lambda value: abs(value - end)),
        ]
    preferred_ends.extend(sorted(set(padded_ends), key=lambda value: abs(value - end)))
    ends = list(dict.fromkeys(
        value for value in preferred_ends if value in end_options and value != end
    ))
    pairs = []
    # When the opening was judged mid-sentence, audition a corrected opening
    # together with the strongest ending candidates immediately. Previously
    # all trial budget was consumed by end-only variants before a start repair
    # could ever run (the 102 failure pattern).
    if starts_dirty:
        corrected_starts = [value for value in starts if value < start]
        for candidate_start in corrected_starts[:3]:
            for candidate_end in ends[:3] or [end]:
                if candidate_end > candidate_start + 800:
                    pairs.append((candidate_start, candidate_end))
    for candidate_end in ends:
        if candidate_end > start + 800 and candidate_end != end:
            pairs.append((start, candidate_end))
    for candidate_start in starts:
        if candidate_start != start and end > candidate_start + 800:
            pairs.append((candidate_start, end))
    for candidate_start in starts:
        for candidate_end in ends:
            if candidate_start == start and candidate_end == end:
                continue
            if candidate_end > candidate_start + 800:
                pairs.append((candidate_start, candidate_end))
    return list(dict.fromkeys(pairs))[:max(0, int(max_candidates))]


def segment_covers_category(segment, category):
    category_id = str(category.get('id') or '')
    category_label = str(category.get('label') or '')
    covered_ids = {
        str(value) for value in (
            list(segment.get('structure') or [])
            + list(segment.get('merged_category_ids') or [])
            + [segment.get('category_id')]
        ) if value
    }
    covered_labels = {
        str(value) for value in (
            list(segment.get('merged_categories') or [])
            + [segment.get('category')]
        ) if value
    }
    return category_id in covered_ids or category_label in covered_labels


def allows_missing_required_category_fallback(skill):
    """Allow an auditable export when the source lacks a required category."""
    if not isinstance(skill, dict):
        return False
    selection = skill.get('selection', {}) if isinstance(skill.get('selection'), dict) else {}
    if (
        selection.get('allow_missing_required_after_pruning')
        or selection.get('allow_missing_required_when_source_absent')
        or skill.get('allow_missing_required_when_source_absent')
    ):
        return True
    policy = skill.get('review_policy', {}) if isinstance(skill.get('review_policy'), dict) else {}
    mode = str(policy.get('mode') or policy.get('fallback_mode') or '').strip().lower()
    return mode in {'calibration', 'automatic'}


def mark_missing_required_category_fallback(segments, missing_required, reason):
    missing = [str(item) for item in missing_required if str(item)]
    if not missing:
        return
    message = f"{reason}：{ '、'.join(missing) }"
    print(f'  自动化降级：{message}；保留可用片段进入后置质检/复核。', flush=True)
    risk = 'missing_required_category:' + ','.join(missing)
    for segment in segments:
        flags = list(segment.get('risk_flags') or [])
        if risk not in flags:
            flags.append(risk)
        segment['risk_flags'] = flags
        segment['missing_required_categories_after_pruning'] = missing
        segment['required_category_fallback_reason'] = reason
        current_reason = str(segment.get('selection_reason') or '').strip()
        if current_reason:
            if reason not in current_reason:
                segment['selection_reason'] = current_reason + '；' + message
        else:
            segment['selection_reason'] = message


def locked_segment_key(segment):
    return str(
        segment.get('human_review_item_id')
        or segment.get('candidate_id')
        or segment.get('item_id')
        or ''
    )


def capture_human_locked_ranges(segments):
    locked = {}
    for segment in segments or []:
        if not (
            segment.get('human_preserved')
            or segment.get('human_review_approved')
            or segment.get('subtitle_reviewed')
        ):
            continue
        key = locked_segment_key(segment)
        if not key:
            continue
        start = int(segment.get('src_start_ms', 0) or 0)
        end = int(segment.get('src_end_ms', start) or start)
        if end <= start:
            continue
        locked[key] = {
            'src_start_ms': start,
            'src_end_ms': end,
            'src_dur_ms': end - start,
            'text': segment.get('text'),
            'subtitle_text': segment.get('subtitle_text'),
            'confirmed_text': segment.get('confirmed_text'),
        }
    return locked


def restore_human_locked_ranges(segments, locked):
    if not locked:
        return segments
    restored = []
    for raw in segments or []:
        segment = copy.deepcopy(raw)
        key = locked_segment_key(segment)
        lock = locked.get(key)
        if lock:
            segment['src_start_ms'] = int(lock['src_start_ms'])
            segment['src_end_ms'] = int(lock['src_end_ms'])
            segment['src_dur_ms'] = int(lock['src_dur_ms'])
            segment['human_preserved'] = True
            segment['human_review_locked'] = True
            segment.pop('lead_pad_ms', None)
            segment.pop('release_pad_ms', None)
            if lock.get('text') is not None:
                segment['text'] = str(lock.get('text') or segment.get('text') or '')
            if lock.get('subtitle_text') is not None:
                segment['subtitle_text'] = str(lock.get('subtitle_text') or segment.get('subtitle_text') or '')
            if lock.get('confirmed_text') is not None:
                segment['confirmed_text'] = str(lock.get('confirmed_text') or segment.get('confirmed_text') or '')
            segment.setdefault('boundary_adjustments', []).append('human_locked_exact_range')
        restored.append(segment)
    return restored


def _multimodal_review_reasons(review):
    if not isinstance(review, dict):
        return []
    values = review.get('reasons') or review.get('reason_codes') or []
    if isinstance(values, str):
        values = [values]
    reason = str(review.get('reason') or '').strip()
    if reason:
        values = list(values) + [reason]
    return [str(value).strip().lower() for value in values if str(value).strip()]


def _reviewed_visual_conflicts(work_dir):
    """Load reviewed A/V conflicts, including candidates not finally selected.

    Candidate generation creates several overlapping windows for one sentence.
    A short final window must not evade a conflict already proven on its longer
    sibling merely because the per-task review budget was exhausted first.
    """
    path = Path(work_dir or '') / 'ranked_candidates.json'
    if not path.is_file():
        return []
    try:
        payload = json.loads(path.read_text(encoding='utf-8-sig'))
    except (OSError, ValueError, TypeError):
        return []
    candidates = payload.get('candidates', []) if isinstance(payload, dict) else payload
    conflicts = []
    for candidate in candidates if isinstance(candidates, list) else []:
        if not isinstance(candidate, dict):
            continue
        review = candidate.get('multimodal_review')
        if not isinstance(review, dict) or str(review.get('status') or '').lower() != 'reviewed':
            continue
        if 'visual_mismatch' not in _multimodal_review_reasons(review):
            continue
        try:
            confidence = float(review.get('confidence', 0) or 0)
        except (TypeError, ValueError):
            confidence = 0
        if confidence < 0.65:
            continue
        start = int(candidate.get('start_ms', 0) or 0)
        end = int(candidate.get('end_ms', start) or start)
        if end > start:
            conflicts.append({
                'candidate_id': str(candidate.get('candidate_id') or ''),
                'start_ms': start,
                'end_ms': end,
                'confidence': confidence,
                'text': str(candidate.get('text') or ''),
                'evidence': list(review.get('evidence') or []),
            })
    return conflicts


def _range_overlap_ratio(start, end, other_start, other_end):
    overlap = max(0, min(end, other_end) - max(start, other_start))
    shorter = min(max(1, end - start), max(1, other_end - other_start))
    return overlap / shorter


def final_visual_feasibility_gate(segments, work_dir=None, minimum_total_ms=0, report_dir=None):
    """Remove whole narration units whose picture/category conflict is proven.

    This gate deliberately never trims inside a sentence.  If removing a unit
    would violate the minimum output duration, it remains auditable and Step 6
    can preserve that unit's source-aligned picture instead of inventing an
    unrelated product shot.
    """
    conflicts = _reviewed_visual_conflicts(work_dir)
    kept = []
    removed = []
    unresolved = []
    total_ms = sum(max(0, int(item.get('src_dur_ms', 0) or 0)) for item in segments or [])
    for raw in segments or []:
        segment = copy.deepcopy(raw)
        start = int(segment.get('src_start_ms', 0) or 0)
        end = int(segment.get('src_end_ms', start) or start)
        matches = [
            item for item in conflicts
            if _range_overlap_ratio(start, end, item['start_ms'], item['end_ms']) >= 0.60
        ]
        if not matches:
            kept.append(segment)
            continue
        duration = max(0, int(segment.get('src_dur_ms', end - start) or 0))
        protected = bool(
            segment.get('human_preserved')
            or segment.get('human_review_approved')
            or segment.get('subtitle_reviewed')
        )
        can_remove = not protected and len(segments or []) - len(removed) > 1
        can_remove = can_remove and total_ms - duration >= max(0, int(minimum_total_ms or 0))
        evidence = {
            'candidate_id': str(segment.get('candidate_id') or ''),
            'src_start_ms': start,
            'src_end_ms': end,
            'text': str(segment.get('text') or ''),
            'overlapping_reviewed_conflicts': matches,
        }
        if can_remove:
            evidence['decision'] = 'remove_whole_semantic_unit'
            removed.append(evidence)
            total_ms -= duration
            continue
        flags = list(segment.get('risk_flags') or [])
        if 'visual_conflict_unresolved' not in flags:
            flags.append('visual_conflict_unresolved')
        segment['risk_flags'] = flags
        segment['visual_conflict_unresolved'] = True
        evidence['decision'] = 'retain_for_source_aligned_visual_fallback'
        evidence['retained_reason'] = 'human_protected' if protected else 'minimum_duration_guard'
        unresolved.append(evidence)
        kept.append(segment)
    report = {
        'schema_version': 1,
        'policy': 'reviewed_overlap_visual_conflict_whole_unit_only',
        'removed': removed,
        'retained_unresolved': unresolved,
        'remaining_duration_ms': total_ms,
    }
    if report_dir:
        try:
            (Path(report_dir) / 'step4_visual_feasibility.json').write_text(
                json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8'
            )
        except OSError as exc:
            print(f'  视觉可行性审计报告写入失败：{exc}', flush=True)
    if removed:
        print(
            f'  最终音画门禁：整句移除 {len(removed)} 个已确认品类冲突单元；未做句中硬切',
            flush=True,
        )
    if unresolved:
        print(
            f'  最终音画门禁：{len(unresolved)} 个冲突单元受最小时长/人工锁定保护，交由步骤6原位画面兜底',
            flush=True,
        )
    return kept, report


def build_all_useful_audio_segments(sentences, hard_excluded_ranges=None):
    """Turn every Step-3-approved speech unit into an auditable audio clip.

    This is intentionally an explicit human-selected mode. It does not treat
    model category ranking as a reason to discard useful speech; only Step-3
    hard discards, explicit filler barriers, overlaps and sub-second fragments
    are removed.
    """
    hard_ranges = [
        (int(item[0]), int(item[1])) for item in (hard_excluded_ranges or [])
        if isinstance(item, (list, tuple)) and len(item) == 2 and int(item[1]) > int(item[0])
    ]
    result = []
    for index, sentence in enumerate(sentences or []):
        if sentence.get('selection_forced_discard') or sentence.get('skip'):
            continue
        start = int(sentence.get('start_ms', sentence.get('start', 0)) or 0)
        end = int(sentence.get('end_ms', sentence.get('end', start)) or start)
        if end - start < 1000:
            continue
        if any(max(start, hs) < min(end, he) for hs, he in hard_ranges):
            continue
        result.append({
            'candidate_id': str(sentence.get('sentence_id') or f'useful-{index}'),
            'category': str(sentence.get('category') or sentence.get('category_id') or '有效音频'),
            'category_id': str(sentence.get('category_id') or 'useful_audio'),
            'text': str(sentence.get('text') or sentence.get('confirmed_text') or ''),
            'confirmed_text': str(sentence.get('confirmed_text') or sentence.get('text') or ''),
            'src_start_ms': start,
            'src_end_ms': end,
            'src_dur_ms': end - start,
            'source': 'step3_useful_audio',
            'file': None,
            'review_supplement': True,
            'selection_reason': '人工选择拼接全部通过步骤3有效性过滤的音频',
        })
    return result


def verified_acoustic_tail_extension(segment):
    """Return a model-audited post-ASR word tail, or ``None``.

    Step-3 exclusion ranges are semantic barriers, but their millisecond edge
    comes from ASR.  A final vowel can physically continue a few frames past
    that edge.  Only a v16-style acoustic verdict may protect this tiny overlap,
    and it must explicitly say the next utterance has not started.
    """
    review = segment.get('audio_boundary_review') or {}
    if not isinstance(review, dict):
        return None
    try:
        match_end = int(review.get('match_src_end_ms'))
        clean_end = int(review.get('clean_src_end_ms'))
    except (TypeError, ValueError):
        return None
    if not (
        review.get('clean')
        and review.get('acoustic_end_extended')
        and review.get('final_word_acoustically_complete')
        and not review.get('next_utterance_started')
        and 0 < clean_end - match_end <= 320
    ):
        return None
    return match_end, clean_end


def split_segments_at_excluded_ranges(segments, excluded_ranges):
    """Subtract step-3 rejected speech from selected source ranges."""
    blocked = sorted(
        (int(start), int(end))
        for start, end in excluded_ranges
        if int(end) > int(start)
    )
    result = []
    for segment in segments:
        if segment.get('source', 'asr') != 'asr':
            result.append(segment)
            continue
        fragments = [(int(segment['src_start_ms']), int(segment['src_end_ms']))]
        protected_tail = verified_acoustic_tail_extension(segment)
        for block_start, block_end in blocked:
            if protected_tail:
                protected_start, protected_end = protected_tail
                if (
                    block_start <= protected_start < protected_end <= block_end
                    and int(segment['src_end_ms']) <= protected_end
                ):
                    block_start = protected_end
            next_fragments = []
            for start, end in fragments:
                if block_end <= start or block_start >= end:
                    next_fragments.append((start, end))
                    continue
                if start < block_start:
                    next_fragments.append((start, min(end, block_start)))
                if block_end < end:
                    next_fragments.append((max(start, block_end), end))
            fragments = next_fragments
            if not fragments:
                break
        for fragment_index, (start, end) in enumerate(fragments):
            if end <= start:
                continue
            item = copy.deepcopy(segment)
            item['src_start_ms'] = start
            item['src_end_ms'] = end
            item['src_dur_ms'] = end - start
            if len(fragments) > 1:
                item['selection_fragment_index'] = fragment_index
                item.setdefault('boundary_adjustments', []).append('按第三步强制丢弃区间拆分')
            result.append(item)
    return result


def exact_audio_cut_command(
    source, output, start_ms, end_ms, release_pad_ms=0,
    final_word_tail_repair=None, lead_pad_ms=0,
):
    """Build a sample-accurate cut with optional silent fade buffers."""
    start_s = max(0, int(start_ms)) / 1000.0
    end_s = max(int(start_ms) + 1, int(end_ms)) / 1000.0
    release_pad_ms = max(0, int(release_pad_ms or 0))
    lead_pad_ms = max(0, int(lead_pad_ms or 0))
    repair = final_word_tail_repair if isinstance(final_word_tail_repair, dict) else None
    if repair:
        stretch_start_s = int(repair['stretch_start_ms']) / 1000.0
        repair_end_s = int(repair['repair_end_ms']) / 1000.0
        tempo = float(repair.get('tempo', 0.70) or 0.70)
        crossfade_s = max(0.001, int(repair.get('crossfade_ms', 8) or 8) / 1000.0)
        tail_filter = (
            f'[0:a]atrim=start={start_s:.6f}:end={stretch_start_s:.6f},'
            f'asetpts=PTS-STARTPTS[pre];'
            f'[0:a]atrim=start={stretch_start_s:.6f}:end={repair_end_s:.6f},'
            f'asetpts=PTS-STARTPTS,atempo={tempo:.6f}[tail];'
            f'[pre][tail]acrossfade=d={crossfade_s:.6f}:c1=tri:c2=tri'
        )
        if lead_pad_ms:
            tail_filter += f',adelay={lead_pad_ms}:all=1'
        if release_pad_ms:
            tail_filter += f',apad=pad_dur={release_pad_ms / 1000.0:.3f}'
        tail_filter += '[out]'
        return [
            'ffmpeg', '-y', '-v', 'error', '-i', str(source),
            '-filter_complex', tail_filter, '-map', '[out]', '-vn',
            '-c:a', 'libmp3lame', '-q:a', '2', str(output),
        ]

    audio_filter = f'atrim=start={start_s:.6f}:end={end_s:.6f},asetpts=PTS-STARTPTS'
    if lead_pad_ms:
        audio_filter += f',adelay={lead_pad_ms}:all=1'
    if release_pad_ms:
        total_s = (
            max(1, int(end_ms) - int(start_ms)) + lead_pad_ms + release_pad_ms
        ) / 1000.0
        audio_filter += (
            f',apad=pad_dur={release_pad_ms / 1000.0:.3f},'
            f'atrim=duration={total_s:.6f}'
        )
    return [
        'ffmpeg', '-y', '-v', 'error', '-i', str(source),
        '-map', '0:a:0', '-vn',
        '-af', audio_filter,
        '-c:a', 'libmp3lame', '-q:a', '2', str(output),
    ]


_TAIL_FILLER_RE = re.compile(r'^(?:哎|唉|啊|呀|诶|嗯|呃|拜拜|掰掰|好了|行了)')


def protect_final_word_from_adjacent_filler(
    segments, words, audio_duration_ms=None, *, adjacency_ms=80,
    postroll_ms=60, tempo=0.70,
):
    """Repair a final word whose release is fused with rejected filler.

    Text timestamps can call the word complete even though its audible release
    continues into the next interjection.  When the next ASR word begins almost
    immediately and is disposable filler, keep a very small acoustic post-roll
    and stretch only the final word/tail at constant pitch.  This preserves the
    chosen semantic ending without admitting the following filler as content.
    """
    result = [copy.deepcopy(item) for item in segments]
    final_index = next((
        index for index in range(len(result) - 1, -1, -1)
        if result[index].get('source', 'asr') == 'asr'
    ), None)
    if final_index is None:
        return result
    item = result[final_index]
    semantic_end = int(item.get('src_end_ms', 0) or 0)
    selected_words = [
        word for word in words
        if int(word.get('end', word.get('end_ms', 0)) or 0) <= semantic_end
        and int(word.get('start', word.get('start_ms', 0)) or 0) < semantic_end
    ]
    if not selected_words:
        return result
    final_word = max(
        selected_words,
        key=lambda word: int(word.get('end', word.get('end_ms', 0)) or 0),
    )
    final_word_end = int(final_word.get('end', final_word.get('end_ms', 0)) or 0)
    if abs(final_word_end - semantic_end) > 80:
        return result
    next_words = sorted(
        (
            word for word in words
            if int(word.get('start', word.get('start_ms', 0)) or 0) >= semantic_end
        ),
        key=lambda word: int(word.get('start', word.get('start_ms', 0)) or 0),
    )
    if not next_words:
        return result
    following = next_words[0]
    following_start = int(following.get('start', following.get('start_ms', 0)) or 0)
    if following_start - semantic_end > adjacency_ms:
        return result
    following_text = re.sub(r'\s+', '', str(following.get('text') or ''))
    if not _TAIL_FILLER_RE.search(following_text):
        return result
    maximum_end = int(audio_duration_ms or 0) if audio_duration_ms else semantic_end + postroll_ms
    repair_end = min(maximum_end, semantic_end + max(20, int(postroll_ms)))
    stretch_start = int(final_word.get('start', final_word.get('start_ms', 0)) or 0)
    if repair_end <= semantic_end or stretch_start >= semantic_end:
        return result
    item['final_word_tail_repair'] = {
        'final_word': str(final_word.get('text') or ''),
        'semantic_end_ms': semantic_end,
        'stretch_start_ms': stretch_start,
        'repair_end_ms': repair_end,
        'source_postroll_ms': repair_end - semantic_end,
        'tempo': max(0.55, min(0.90, float(tempo))),
        'crossfade_ms': 8,
        'following_filler': following_text,
        'constant_pitch': True,
    }
    item.setdefault('boundary_adjustments', []).append(
        f'末词连读尾音修复:{final_word.get("text", "")}，保留'
        f'{repair_end - semantic_end}ms声学尾巴并定音高延长'
    )
    return result


def add_final_speech_release_padding(segments, release_pad_ms=None, lead_pad_ms=None):
    """Give every exported speech clip silent room for 200ms native fades.

    Extending source ranges would leak adjacent speech.  Instead, prepend and
    append pure silence after the semantic/acoustic boundary is finalized.
    Both buffers exceed Step 5's 200ms fade, so no spoken phoneme is attenuated.
    """
    result = [copy.deepcopy(item) for item in segments]
    configured = (
        int(os.environ.get('STEP4_FINAL_SPEECH_RELEASE_PAD_MS', '240'))
        if release_pad_ms is None else int(release_pad_ms)
    )
    configured_lead = (
        int(os.environ.get('STEP4_SPEECH_LEAD_PAD_MS', '240'))
        if lead_pad_ms is None else int(lead_pad_ms)
    )
    padding = max(80, min(400, configured)) if configured > 0 else 0
    lead_padding = max(80, min(400, configured_lead)) if configured_lead > 0 else 0
    if not padding and not lead_padding:
        return result
    for item in result:
        if item.get('source', 'asr') != 'asr':
            continue
        item['lead_pad_ms'] = lead_padding
        item['release_pad_ms'] = padding
        item.setdefault('boundary_adjustments', []).append(
            f'语音前后增加{lead_padding}/{padding}ms纯静音（承接200ms淡入淡出）'
        )
    return result


def speech_only_timeline_enabled():
    """Return whether every future task should compact narration to speech.

    This is intentionally enabled by default.  The environment escape hatch is
    kept only for diagnostics or backwards comparison; ordinary client tasks
    do not need a Skill-specific flag.
    """
    return os.environ.get('LIVE_CLIP_SPEECH_ONLY_TIMELINE', '1').strip().lower() not in {
        '0', 'false', 'no', 'off',
    }


def compact_segments_to_spoken_ranges(
    segments, words, *, sentences=None, max_internal_silence_ms=800,
    maximum_sentence_internal_pause_ms=1800, minimum_fragment_ms=120,
    minimum_semantic_fragment_ms=800,
):
    """Remove non-speaking spans while preserving natural short pauses.

    ASR word timestamps are used as the auditable speech mask. Gaps of at most
    800 ms remain untouched as normal phrasing/breathing. A pause of any length
    is preserved when both sides belong to the same Step-3 sentence. Sentence
    completeness is a hard constraint: a duration target or silence-removal
    target must never create a cut inside one sentence. Only a real sentence
    boundary may split the source range into independently concatenated speech
    islands.
    No synthetic silence is added. The original semantic/category evidence is
    copied to each island so Step 6 can still match visuals against the exact
    source range.

    A second semantic guard merges an island back with its neighbour when it is
    shorter than 800 ms or ends/starts like a dependent clause. This prevents
    silence removal from exporting fragments such as "贵 | 17万的衣服" or a
    conjunction with no continuation.
    """
    maximum_gap = max(120, int(max_internal_silence_ms or 800))
    minimum_fragment = max(40, int(minimum_fragment_ms or 120))
    minimum_semantic_fragment = max(
        minimum_fragment, int(minimum_semantic_fragment_ms or 800)
    )
    normalized_words = sorted(
        (
            {
                'text': str(word.get('text') or '').strip(),
                'start': int(word.get('start_ms', word.get('start', 0)) or 0),
                'end': int(word.get('end_ms', word.get('end', 0)) or 0),
            }
            for word in (words or [])
            if str(word.get('text') or '').strip()
            and int(word.get('end_ms', word.get('end', 0)) or 0)
            > int(word.get('start_ms', word.get('start', 0)) or 0)
        ),
        key=lambda word: (word['start'], word['end']),
    )
    sentence_ranges = sorted(
        (
            (
                int(sentence.get('start_ms', sentence.get('start', 0)) or 0),
                int(sentence.get('end_ms', sentence.get('end', 0)) or 0),
            )
            for sentence in (sentences or [])
            if int(sentence.get('end_ms', sentence.get('end', 0)) or 0)
            > int(sentence.get('start_ms', sentence.get('start', 0)) or 0)
        ),
        key=lambda value: value,
    )
    result = []
    for raw in segments or []:
        item = copy.deepcopy(raw)
        if item.get('source', 'asr') not in {'asr', 'step3_useful_audio'}:
            result.append(item)
            continue
        source_start = int(item.get('src_start_ms', 0) or 0)
        source_end = int(item.get('src_end_ms', source_start) or source_start)
        scoped = [
            word for word in normalized_words
            if word['end'] > source_start and word['start'] < source_end
        ]
        boundary_noise = item.get('asr_leading_boundary_noise') or {}
        if scoped and boundary_noise:
            first = scoped[0]
            if (
                str(first['text']) == str(boundary_noise.get('text') or '')
                and first['start'] == int(boundary_noise.get('start_ms', -1))
                and first['end'] == int(boundary_noise.get('end_ms', -1))
            ):
                scoped = scoped[1:]
        if not scoped:
            # Do not invent cuts when Step 3 did not produce word evidence.
            item['speech_only_timeline'] = True
            item['speech_only_compaction_skipped'] = 'no_word_timestamps'
            item.pop('lead_pad_ms', None)
            item.pop('release_pad_ms', None)
            result.append(item)
            continue

        runs = []
        current = [scoped[0]]
        for word in scoped[1:]:
            gap = int(word['start']) - int(current[-1]['end'])
            # `maximum_sentence_internal_pause_ms` is retained in the public
            # signature for compatibility with existing callers, but it must
            # not override the no-mid-sentence-cut rule. If Step 3 says both
            # sides are one sentence, keep the original pause and continue to
            # the next genuine sentence boundary, regardless of its duration.
            same_sentence_pause = bool(
                gap > maximum_gap
                and any(
                    sentence_start <= int(current[-1]['end'])
                    and sentence_end >= int(word['start'])
                    for sentence_start, sentence_end in sentence_ranges
                )
            )
            if gap > maximum_gap and not same_sentence_pause:
                runs.append(current)
                current = [word]
            else:
                current.append(word)
        runs.append(current)

        # Removing silence is subordinate to sentence completeness. Merge a
        # micro-island or dependent clause with the nearest neighbour and keep
        # that local source pause rather than creating an abrupt half-sentence.
        while len(runs) > 1:
            merge_index = None
            for index, run in enumerate(runs):
                run_text = ''.join(word['text'] for word in run)
                run_duration = int(run[-1]['end']) - int(run[0]['start'])
                if (
                    run_duration < minimum_semantic_fragment
                    or semantic_completeness_issues(run_text)
                ):
                    merge_index = index
                    break
            if merge_index is None:
                break
            if merge_index == 0:
                neighbour = 1
            elif merge_index == len(runs) - 1:
                neighbour = merge_index - 1
            else:
                previous_gap = (
                    int(runs[merge_index][0]['start'])
                    - int(runs[merge_index - 1][-1]['end'])
                )
                next_gap = (
                    int(runs[merge_index + 1][0]['start'])
                    - int(runs[merge_index][-1]['end'])
                )
                neighbour = merge_index - 1 if previous_gap <= next_gap else merge_index + 1
            left = min(merge_index, neighbour)
            right = max(merge_index, neighbour)
            runs[left] = runs[left] + runs[right]
            runs.pop(right)

        fragments = []
        for run in runs:
            start = max(source_start, int(run[0]['start']))
            end = min(source_end, int(run[-1]['end']))
            # Preserve a reviewer-audited tiny acoustic edge when it hugs the
            # first/last ASR word; it is phoneme release, not filler silence.
            if run is runs[0] and 0 <= int(run[0]['start']) - source_start <= 80:
                start = source_start
            if run is runs[-1] and 0 <= source_end - int(run[-1]['end']) <= 80:
                end = source_end
            if end - start < minimum_fragment:
                continue
            fragment = copy.deepcopy(item)
            fragment['src_start_ms'] = start
            fragment['src_end_ms'] = end
            fragment['src_dur_ms'] = end - start
            fragment['text'] = ''.join(word['text'] for word in run)
            fragment['confirmed_text'] = fragment['text']
            fragment['speech_only_timeline'] = True
            fragment['speech_only_source_range_ms'] = [source_start, source_end]
            fragment.pop('lead_pad_ms', None)
            fragment.pop('release_pad_ms', None)
            fragments.append(fragment)
        if not fragments:
            continue
        kept_ms = sum(int(fragment['src_dur_ms']) for fragment in fragments)
        removed_ms = max(0, source_end - source_start - kept_ms)
        group_id = (
            str(item.get('candidate_id') or item.get('item_id') or 'speech')
            + f'@{source_start}-{source_end}'
        )
        for index, fragment in enumerate(fragments):
            fragment['speech_only_group_id'] = group_id
            fragment['speech_only_fragment_index'] = index
            fragment['speech_only_fragment_count'] = len(fragments)
            fragment['speech_only_removed_silence_ms'] = removed_ms
            fragment.setdefault('boundary_adjustments', []).append(
                f'纯口播时间轴:{source_start}-{source_end}ms拆为'
                f'{len(fragments)}段，删除无声{removed_ms}ms'
            )
        result.extend(fragments)
    return result


_DANGLING_CTA_PREVIOUS_RE = re.compile(
    r'(?:要|想要|喜欢|需要)(?:要)?的[，,。.!！？?…]*$'
)
_DISCARDED_CTA_START_RE = re.compile(
    r'^(?:扣(?:1|一)(?:可以)?|可以|上车|上链接|挂车上链接|链接)'
)


def trim_dangling_tail_before_discarded_cta(
    segments, words, *, adjacency_ms=80, maximum_tail_ms=800,
):
    """End at the last complete clause before rejected interaction filler.

    Step 3 correctly rejects live-room interaction such as ``扣1可以``. When
    the selected prefix ends in a dependent fragment such as ``要要的``, do
    not attach the filler just to complete its grammar. Remove that dependent
    fragment and stop at the nearest preceding question/terminal clause.
    """
    normalized_words = sorted(
        (
            {
                'text': str(word.get('text') or '').strip(),
                'start': int(word.get('start_ms', word.get('start', 0)) or 0),
                'end': int(word.get('end_ms', word.get('end', 0)) or 0),
            }
            for word in (words or [])
            if str(word.get('text') or '').strip()
            and int(word.get('end_ms', word.get('end', 0)) or 0)
            > int(word.get('start_ms', word.get('start', 0)) or 0)
        ),
        key=lambda word: (word['start'], word['end']),
    )
    result = [copy.deepcopy(item) for item in segments]
    for item in result:
        if item.get('source', 'asr') not in {'asr', 'step3_useful_audio'}:
            continue
        source_start = int(item.get('src_start_ms', 0) or 0)
        source_end = int(item.get('src_end_ms', source_start) or source_start)
        scoped_text = ''.join(
            word['text'] for word in normalized_words
            if word['start'] >= source_start and word['end'] <= source_end
        ) or str(item.get('confirmed_text') or item.get('text') or '')
        if not _DANGLING_CTA_PREVIOUS_RE.search(scoped_text):
            continue
        following = [
            word for word in normalized_words
            if word['start'] >= source_end
            and word['end'] <= source_end + max(200, int(maximum_tail_ms))
        ]
        if not following or following[0]['start'] - source_end > max(0, int(adjacency_ms)):
            continue
        following_text = ''.join(word['text'] for word in following[:4])
        if not _DISCARDED_CTA_START_RE.search(following_text):
            continue
        scoped_words = [
            word for word in normalized_words
            if word['start'] >= source_start and word['end'] <= source_end
        ]
        terminal_index = next(
            (
                index for index in range(len(scoped_words) - 1, -1, -1)
                if scoped_words[index]['text'].strip('，。！？、,.!? ') in {'吗', '吧', '呢', '了', '可以'}
                and scoped_words[index]['end'] - source_start >= 1000
            ),
            None,
        )
        if terminal_index is None:
            continue
        clean_end = int(scoped_words[terminal_index]['end'])
        removed_text = ''.join(word['text'] for word in scoped_words[terminal_index + 1:])
        if not removed_text or clean_end >= source_end:
            continue
        clean_text = ''.join(word['text'] for word in scoped_words[:terminal_index + 1])
        item['src_end_ms'] = clean_end
        item['src_dur_ms'] = clean_end - source_start
        item['text'] = clean_text
        item['confirmed_text'] = item['text']
        item['discarded_dangling_tail'] = {
            'text': removed_text,
            'start_ms': clean_end,
            'end_ms': source_end,
            'following_discarded_text': following_text,
            'automatic': True,
        }
        item.setdefault('boundary_adjustments', []).append(
            f'删除互动废话前未说完尾巴:{removed_text}({clean_end}-{source_end}ms)'
        )
    return result


def add_spoken_fragment_acoustic_handles(
    segments, words, audio_duration_ms, *, lead_ms=40, release_ms=120,
):
    """Preserve short real acoustic edges without restoring long silence.

    ASR timestamps often end at the labelled word rather than the end of its
    audible release.  Add a bounded source handle, capped at adjacent ASR
    speech and neighbouring selected ranges, so a fade never touches the last
    phoneme and concatenated speech retains a natural micro-pause.
    """
    word_list = sorted(
        (
            {
                'start': int(word.get('start_ms', word.get('start', 0)) or 0),
                'end': int(word.get('end_ms', word.get('end', 0)) or 0),
            }
            for word in (words or [])
            if int(word.get('end_ms', word.get('end', 0)) or 0)
            > int(word.get('start_ms', word.get('start', 0)) or 0)
        ),
        key=lambda word: (word['start'], word['end']),
    )
    result = [copy.deepcopy(item) for item in segments]
    source_order = sorted(
        result,
        key=lambda item: (int(item.get('src_start_ms', 0)), int(item.get('src_end_ms', 0))),
    )
    maximum_audio_end = max(0, int(audio_duration_ms or 0))
    for index, item in enumerate(source_order):
        if not item.get('speech_only_timeline'):
            continue
        original_start = int(item.get('src_start_ms', 0) or 0)
        original_end = int(item.get('src_end_ms', original_start) or original_start)
        if endpoint_listener_review_matches_segment(item):
            # This exact audible range already includes the listener-approved
            # onset and release.  Generic ASR padding would invalidate that
            # evidence and can borrow the opening of the next utterance.
            item['speech_only_acoustic_handle_ms'] = {'lead': 0, 'release': 0}
            item.setdefault('boundary_adjustments', []).append(
                '精确复听切口已通过，跳过通用声学扩边'
            )
            continue
        previous_word_end = max(
            (word['end'] for word in word_list if word['end'] <= original_start),
            default=0,
        )
        following_word_start = min(
            (word['start'] for word in word_list if word['start'] >= original_end),
            default=maximum_audio_end or original_end + release_ms,
        )
        expanded_start = max(0, original_start - max(0, int(lead_ms)))
        if previous_word_end:
            expanded_start = max(expanded_start, previous_word_end)
        expanded_end = min(
            maximum_audio_end or original_end + max(0, int(release_ms)),
            original_end + max(0, int(release_ms)),
            following_word_start,
        )
        if index:
            previous_selected_end = int(source_order[index - 1].get('src_end_ms', 0) or 0)
            expanded_start = max(expanded_start, previous_selected_end)
        if index + 1 < len(source_order):
            next_selected_start = int(source_order[index + 1].get('src_start_ms', expanded_end) or expanded_end)
            expanded_end = min(expanded_end, next_selected_start)
        if expanded_end <= expanded_start:
            continue
        item['src_start_ms'] = expanded_start
        item['src_end_ms'] = expanded_end
        item['src_dur_ms'] = expanded_end - expanded_start
        item['speech_only_acoustic_handle_ms'] = {
            'lead': original_start - expanded_start,
            'release': expanded_end - original_end,
        }
        item.setdefault('boundary_adjustments', []).append(
            f'纯口播声学前后沿:{original_start - expanded_start}/'
            f'{expanded_end - original_end}ms'
        )
    return result


def snap_final_speech_to_low_energy_cut(
    audio_path, segments, words=None, *, max_lookback_ms=2500,
    minimum_trim_ms=5, frame_ms=10, hop_ms=5,
):
    """Place starts on speech onsets and ends inside low-energy waveform valleys."""
    result = [copy.deepcopy(item) for item in segments]
    try:
        decoded = subprocess.run(
            [
                'ffmpeg', '-v', 'error', '-i', str(audio_path), '-vn',
                '-ac', '1', '-ar', '16000', '-f', 's16le', 'pipe:1',
            ],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return result
    samples = array.array('h')
    samples.frombytes(decoded)
    if sys.byteorder != 'little':
        samples.byteswap()
    sample_rate = 16000
    audio_end_ms = int(len(samples) * 1000 / sample_rate)

    def rms_at(ms):
        begin = max(0, int(ms * sample_rate / 1000))
        finish = min(len(samples), begin + int(frame_ms * sample_rate / 1000))
        if finish <= begin:
            return 0.0
        return math.sqrt(sum(int(value) * int(value) for value in samples[begin:finish]) / (finish - begin))

    def frames(begin_ms, end_ms):
        return [
            (point, rms_at(point))
            for point in range(max(0, int(begin_ms)), min(audio_end_ms, int(end_ms)) + 1, hop_ms)
        ]

    word_list = sorted(
        ({
            'start': int(word.get('start_ms', word.get('start', 0)) or 0),
            'end': int(word.get('end_ms', word.get('end', 0)) or 0),
            'text': str(word.get('text') or ''),
        } for word in (words or [])),
        key=lambda value: (value['start'], value['end']),
    )
    source_order = sorted(result, key=lambda item: int(item.get('src_start_ms', 0)))
    for index, item in enumerate(source_order):
        if item.get('source', 'asr') != 'asr':
            continue
        nominal_start = int(item.get('src_start_ms', 0) or 0)
        nominal_end = int(item.get('src_end_ms', nominal_start) or nominal_start)
        listened_clean_boundary = endpoint_listener_review_matches_segment(item)
        next_selected_start = (
            int(source_order[index + 1].get('src_start_ms', audio_end_ms) or audio_end_ms)
            if index + 1 < len(source_order) else audio_end_ms
        )

        onset_frames = frames(nominal_start - 120, nominal_start + 180)
        onset_peak = max((energy for _point, energy in onset_frames), default=0.0)
        onset_threshold = max(100.0, onset_peak * 0.28)
        onset = next((
            point for frame_index, (point, energy) in enumerate(onset_frames)
            if energy >= onset_threshold
            and (frame_index == 0 or onset_frames[frame_index - 1][1] < onset_threshold)
        ), nominal_start)
        previous_word_end = max(
            (word['end'] for word in word_list if word['end'] <= nominal_start),
            default=0,
        )
        if previous_word_end:
            onset = max(onset, previous_word_end)
        if listened_clean_boundary:
            # The listener approved this exact sentence opening.  Do not let a
            # local energy threshold move it into the first spoken phoneme.
            item['src_start_ms'] = nominal_start
            item['waveform_start_high_energy'] = True
            item['waveform_start_rms'] = round(rms_at(nominal_start), 2)
        elif abs(onset - nominal_start) <= 140:
            item['src_start_ms'] = onset
            item['waveform_start_high_energy'] = True
            item['waveform_start_rms'] = round(rms_at(onset), 2)

        end_context = frames(nominal_end - 300, nominal_end)
        speech_peak = max((energy for _point, energy in end_context), default=0.0)
        low_threshold = max(80.0, speech_peak * 0.15)
        forward = frames(nominal_end, min(nominal_end + 320, next_selected_start))
        clean_end = nominal_end if listened_clean_boundary else None
        low_run_start = None
        if not listened_clean_boundary:
            for point, energy in forward:
                if energy <= low_threshold and low_run_start is None:
                    low_run_start = point
                elif energy > low_threshold and low_run_start is not None:
                    if point - low_run_start >= 60:
                        clean_end = low_run_start + min(30, (point - low_run_start) // 3)
                        break
                    low_run_start = None
            if clean_end is None and low_run_start is not None and forward:
                if forward[-1][0] + hop_ms - low_run_start >= 60:
                    clean_end = low_run_start + 20

        used_backward_valley = False
        if clean_end is None and listened_clean_boundary:
            # Some speakers connect the release directly to the next sentence,
            # so there is no 60 ms silent valley.  The strict listening pass has
            # already confirmed the exact end before the next utterance; keep
            # that boundary instead of walking backwards into the final word.
            clean_end = nominal_end
            item['waveform_boundary_basis'] = 'listened_next_utterance_boundary'
        elif clean_end is None and _is_price_or_cta_segment(item):
            backward = frames(max(int(item['src_start_ms']) + 1000, nominal_end - max_lookback_ms), nominal_end)
            runs = []
            run_start = None
            for point, energy in backward:
                if energy <= low_threshold and run_start is None:
                    run_start = point
                elif energy > low_threshold and run_start is not None:
                    if point - run_start >= 80:
                        runs.append((run_start, point))
                    run_start = None
            if run_start is not None and nominal_end - run_start >= 80:
                runs.append((run_start, nominal_end))
            if runs:
                clean_end = runs[-1][0] + min(30, max(5, (runs[-1][1] - runs[-1][0]) // 3))
                used_backward_valley = True

        item['waveform_end_low_energy'] = clean_end is not None
        item['waveform_end_threshold_rms'] = round(low_threshold, 2)
        if clean_end is None or clean_end <= int(item['src_start_ms']):
            item['protected_final_cut'] = {
                'backward_trim_forbidden': True,
                'reason': 'no_verified_low_energy_cut_after_complete_last_word',
                'nominal_end_ms': nominal_end,
            }
            continue
        item['src_end_ms'] = clean_end
        item['src_dur_ms'] = clean_end - int(item['src_start_ms'])
        item['waveform_end_rms'] = round(rms_at(clean_end), 2)
        item['waveform_cut_adjustment_ms'] = clean_end - nominal_end
        item.setdefault('boundary_adjustments', []).append(
            f'波形切点:句首高能起音{nominal_start}->{int(item["src_start_ms"])}ms;'
            f'句尾低能谷{nominal_end}->{clean_end}ms'
        )
        if used_backward_valley and word_list:
            item['text'] = ''.join(
                word['text'] for word in word_list
                if word['start'] >= int(item['src_start_ms']) and word['end'] <= clean_end
            ) or item.get('text', '')
            item['confirmed_text'] = item['text']
        review = item.get('audio_boundary_review')
        if isinstance(review, dict):
            review['clean_src_start_ms'] = int(item['src_start_ms'])
            review['clean_src_end_ms'] = clean_end
            review['waveform_low_energy_cut_applied'] = True
    return result


def merge_short_selected_sentences(sentences, minimum_ms=1000, adjacency_ms=80):
    """Attach a short Step-3-approved continuation to an adjacent kept unit.

    Step 3 has already applied the semantic/filler policy.  Dropping a selected
    600–999 ms phrase here can punch a hole through an otherwise continuous
    product demonstration (for example “这样子一整套”).  Keep the production
    no-micro-clip rule by merging such a phrase into a directly adjacent kept
    sentence instead of creating a standalone cut.  Truly isolated short rows
    remain rejected.
    """
    minimum_ms = max(0, int(minimum_ms or 0))
    adjacency_ms = max(0, int(adjacency_ms or 0))
    items = [copy.deepcopy(item) for item in sentences]
    merged_count = 0
    dropped = []
    index = 0
    while index < len(items):
        item = items[index]
        start = int(item.get('start', 0) or 0)
        end = int(item.get('end', start) or start)
        if not minimum_ms or end - start >= minimum_ms:
            index += 1
            continue
        previous = items[index - 1] if index > 0 else None
        following = items[index + 1] if index + 1 < len(items) else None
        previous_gap = (
            start - int(previous.get('end', start) or start)
            if previous is not None else adjacency_ms + 1
        )
        following_gap = (
            int(following.get('start', end) or end) - end
            if following is not None else adjacency_ms + 1
        )
        if previous is not None and 0 <= previous_gap <= adjacency_ms:
            source_ranges = list(previous.get('selection_source_ranges') or [
                [int(previous.get('start', 0) or 0), int(previous.get('end', 0) or 0)]
            ])
            source_ranges.append([start, end])
            previous['selection_source_ranges'] = source_ranges
            previous['end'] = end
            previous['text'] = ''.join((
                str(previous.get('text') or ''), str(item.get('text') or '')
            ))
            previous['words'] = list(previous.get('words') or []) + list(item.get('words') or [])
            previous['merged_short_selection_sentence_count'] = int(
                previous.get('merged_short_selection_sentence_count', 0) or 0
            ) + 1
            items.pop(index)
            merged_count += 1
            continue
        if following is not None and 0 <= following_gap <= adjacency_ms:
            source_ranges = [[start, end]] + list(
                following.get('selection_source_ranges') or [[
                    int(following.get('start', 0) or 0), int(following.get('end', 0) or 0)
                ]]
            )
            following['selection_source_ranges'] = source_ranges
            following['start'] = start
            following['text'] = ''.join((
                str(item.get('text') or ''), str(following.get('text') or '')
            ))
            following['words'] = list(item.get('words') or []) + list(following.get('words') or [])
            following['merged_short_selection_sentence_count'] = int(
                following.get('merged_short_selection_sentence_count', 0) or 0
            ) + 1
            items.pop(index)
            merged_count += 1
            continue
        dropped.append(items.pop(index))
    return items, merged_count, dropped


_HARD_STEP3_REASON_MARKERS = (
    "下次直播时间预告",
    "无有效卖点的缺码缺货信息",
    "直播互动或口头填充",
)


def _analysis_is_hard_discard(item):
    if not isinstance(item, dict):
        return False
    if item.get('hard_discard'):
        return True
    reasons = [str(value) for value in item.get('skip_reasons', [])]
    return any(
        marker in reason
        for marker in _HARD_STEP3_REASON_MARKERS
        for reason in reasons
    )


def prepare_selection_barriers(asr, selected_sentences):
    """Separate true filler barriers from short semantic completion tails."""
    allowed = set()
    for item in selected_sentences:
        allowed.add((int(item['start']), int(item['end'])))
        for source_range in item.get('selection_source_ranges') or []:
            if isinstance(source_range, (list, tuple)) and len(source_range) >= 2:
                allowed.add((int(source_range[0]), int(source_range[1])))
    analysis_by_range = {
        (int(item['start']), int(item['end'])): item
        for item in asr.get('analysis', [])
        if item.get('start') is not None and item.get('end') is not None
    }
    # Step 3 may deterministically split one transcript sentence into a kept
    # praise clause and a rejected stock/filler clause.  Its analysis rows are
    # then finer than the audit transcript rows, so they must become the
    # barrier lattice; otherwise the unsplit parent range would wrongly block
    # the kept prefix as well.
    all_words = [
        {
            **word,
            'start': int(word.get('start_ms', word.get('start', 0)) or 0),
            'end': int(word.get('end_ms', word.get('end', 0)) or 0),
        }
        for word in (asr.get('words') or [])
        if int(word.get('end_ms', word.get('end', 0)) or 0)
        > int(word.get('start_ms', word.get('start', 0)) or 0)
    ]
    analysis_sources = [
        {
            'text': str(item.get('text') or ''),
            'start': int(item['start']),
            'end': int(item['end']),
            'experience_rescued': bool(item.get('experience_rescued')),
            'experience_evidence': dict(item.get('experience_evidence') or {})
                if isinstance(item.get('experience_evidence'), dict) else {},
            'selection_state': str(item.get('selection_state') or ''),
            'context_score': int(item.get('context_score', 0) or 0),
            'context_anchor_ids': list(item.get('context_anchor_ids') or []),
            'automatic_decision': str(item.get('automatic_decision') or ''),
            # Step 3 has already classified the whole audio. Keep that verdict
            # attached so Step 4 ranks it instead of re-labelling the same
            # sentence into a conflicting commercial role.
            'content_type': _effective_step3_content_type(item),
            'words': [
                word for word in all_words
                if int(word['end']) > int(item['start'])
                and int(word['start']) < int(item['end'])
            ],
        }
        for item in asr.get('analysis', [])
        if item.get('start') is not None and item.get('end') is not None
        and int(item['end']) > int(item['start'])
    ]
    sources = analysis_sources or list(asr.get('sentences', []))
    annotated = []
    hard_ranges = []
    for source in sources:
        key = (int(source['start']), int(source['end']))
        excluded = key not in allowed
        analysis_item = analysis_by_range.get(key, {})
        reasons = [
            str(value).strip(" '\"")
            for value in analysis_item.get('skip_reasons', [])
        ]
        # A duration-only rejection can complete the grammar of the preceding
        # retained sentence (for example “反正今天” + “最后一场了”).  All
        # policy/filler rejections remain hard barriers.
        soft_completion = bool(
            excluded
            and reasons
            and all('时长<' in reason for reason in reasons)
        )
        context_candidate = analysis_item.get('selection_state') == 'context_keep'
        # Step 3's business classifier is advisory. Only explicit policy
        # barriers remain hard exclusions; ordinary unclassified live-sales
        # speech stays available for Step 4 ranking and duration recovery.
        hard_discard = bool(
            _analysis_is_hard_discard(analysis_item)
            and not soft_completion
            and not context_candidate
        )
        annotated.append({
            **source,
            'selection_forced_discard': hard_discard,
            'selection_soft_completion': soft_completion,
            'step3_recommended': not bool(analysis_item.get('skip')),
            'step3_soft_recoverable': bool(
                analysis_item.get('skip') and not hard_discard
            ),
        })
        if hard_discard:
            hard_ranges.append(key)
    return annotated, hard_ranges


def _infer_soft_sales_kind(text):
    """Recover colloquial commerce speech missed by Step 3's whitelist."""
    compact = re.sub(r'[\s，。！？；：,.!?;:]', '', str(text or ''))
    if not compact:
        return None, None, None
    if STRONG_PRICE_TEXT_RE.search(compact):
        return 'cta', '价格', 'price_cta'
    if re.search(
        r'(?:喜欢吗|要吗|想要|扣[一二三四五六七八九十\d]|上车|链接|拍下|抢|带走|'
        r'到手|价格|块钱|(?:\d+|[一二三四五六七八九十百千万几]+)(?:万|千|百|元|块))',
        compact,
    ):
        return 'cta', '价格', 'price_cta'
    if re.search(
        r'(?:高级|稀缺|限量|只有|正品|订单|有福气|看清楚|看到|一套|衣服|裤子|裙子|'
        r'面料|做工|细节|版型|工艺|漂亮|好看)',
        compact,
    ):
        return 'product_detail', '展示衣服', 'product_demo'
    return None, None, None


STRONG_PRICE_TEXT_RE = re.compile(
    r'(?:清货价?|清仓价?|甩货价?|改价|到手价?|价格|块钱|\d+\s*元|'
    r'[一二三四五六七八九十百千万]+\s*元|上车|上链接|拍下|下单)'
)


def _effective_step3_content_type(item):
    """Let explicit transaction language override a broad product label."""
    text = str((item or {}).get('text') or '')
    if STRONG_PRICE_TEXT_RE.search(text):
        return '价格'
    return str((item or {}).get('content_type') or '')


FULL_AUDIO_POOL_REVIEWER_VERSION = 3
FULL_AUDIO_CATEGORY_TO_CONTENT_TYPE = {
    'hook': '爆点',
    'pain': '爆点',
    'quote': '金句',
    'product_demo': '商品细节',
    'price_cta': '价格',
}


def _classification_review_category(text, proposed_category, previous_category=None):
    """Independently verify a heard category with deterministic sales rules."""
    compact = re.sub(r'[\s，。！？；：,.!?;:]', '', str(text or ''))
    proposed = str(proposed_category or 'discard')
    signals = []
    explicit_price = bool(
        re.search(r'(?:均价|到手价|上车价|价格|改价|下链接|上链接|上车|下单)', compact)
        or re.search(
            r'(?:(?<!不)要|卖|开|值|原价|现价)[^，。！？]{0,6}'
            r'[一二三四五六七八九十百千万\d]+(?:百|千|万)?',
            compact,
        )
        or (
            proposed != 'quote'
            and re.search(r'[一二三四五六七八九十百千万\d]+(?:块钱|块|元)', compact)
        )
    )
    product_detail = bool(re.search(
        r'(?:苎麻|住吗|注码|入吗|竹麻|亚麻|真丝|纯棉|面料|材质|版型|做工|工艺|质感|剪裁|走线|'
        r'尺码|衣长|胸围|腰围|能穿到|上身|显瘦|遮肉|颜色|领口|袖口)',
        compact,
    ))
    quote = bool(re.search(
        r'(?:不要拿我们跟|路边摊|做奢品的品质|品牌态度|发往米兰|米兰订单|订单|'
        r'我们的品质|不是几十块)',
        compact,
    ))
    hook = bool(re.search(
        r'(?:不敢相信|开这么狠|够狠|离谱|稀缺|限量|抢完|最后|只有)',
        compact,
    ))
    pure_interaction = bool(re.fullmatch(
        r'(?:啊|嗯|姐妹|姐们|宝子们|你们)?(?:信不信|喜欢吗|可以吗|是不是|'
        r'对不对|打个一|扣一|听懂了吗|看到了吗|没抢到|抢这个吧)+',
        compact,
    ))
    dangling_connector = bool(re.fullmatch(r'.{0,4}(?:但|但是|然后|所以)', compact))
    for name, matched in (
        ('explicit_price', explicit_price), ('product_detail', product_detail),
        ('brand_quote', quote), ('strong_hook', hook),
        ('pure_interaction', pure_interaction),
    ):
        if matched:
            signals.append(name)
    if pure_interaction or dangling_connector:
        verified = 'discard'
    elif explicit_price:
        verified = 'price_cta'
    elif product_detail:
        verified = 'product_demo'
    elif quote:
        verified = 'quote'
    elif hook:
        verified = 'hook'
    else:
        verified = proposed
    if (
        verified == 'quote' and previous_category == 'product_demo'
        and re.search(r'(?:品质|做工|工艺|质感|面料|版型|剪裁|材质)', compact)
    ):
        verified = 'product_demo'
        signals.append('product_conclusion_continuation')
    return verified, {
        'proposed_category_id': proposed,
        'verified_category_id': verified,
        'signals': signals,
        'corrected': verified != proposed,
        'reviewer': 'deterministic_category_review_v1',
    }


def _review_parts_for_sentence(raw, review):
    """Materialize model word-index parts into exact Step-3 timestamp units."""
    words = list(raw.get('words') or [])
    model_parts = review.get('parts') if isinstance(review, dict) else None
    if not words or not isinstance(model_parts, list) or not model_parts:
        return _split_review_parts_at_category_markers([
            {**review, 'start_ms': int(raw.get('start', 0)),
             'end_ms': int(raw.get('end', 0)), 'words': words}
        ])
    normalized = []
    previous_end_index = -1
    for part_index, part in enumerate(model_parts):
        if not isinstance(part, dict):
            return _split_review_parts_at_category_markers([
                {**review, 'start_ms': int(raw.get('start', 0)),
                 'end_ms': int(raw.get('end', 0)), 'words': words}
            ])
        try:
            start_index = int(part['start_word_index'])
            end_index = int(part['end_word_index'])
        except (KeyError, TypeError, ValueError):
            return _split_review_parts_at_category_markers([
                {**review, 'start_ms': int(raw.get('start', 0)),
                 'end_ms': int(raw.get('end', 0)), 'words': words}
            ])
        if (
            start_index != previous_end_index + 1
            or end_index < start_index
            or end_index >= len(words)
        ):
            return _split_review_parts_at_category_markers([
                {**review, 'start_ms': int(raw.get('start', 0)),
                 'end_ms': int(raw.get('end', 0)), 'words': words}
            ])
        part_words = words[start_index:end_index + 1]
        normalized.append({
            **review,
            **part,
            'parent_unit_id': str(review.get('unit_id') or ''),
            'part_index': part_index,
            'start_ms': int(part_words[0].get('start', part_words[0].get('start_ms', 0))),
            'end_ms': int(part_words[-1].get('end', part_words[-1].get('end_ms', 0))),
            'words': part_words,
        })
        previous_end_index = end_index
    if previous_end_index != len(words) - 1:
        return _split_review_parts_at_category_markers([
            {**review, 'start_ms': int(raw.get('start', 0)),
             'end_ms': int(raw.get('end', 0)), 'words': words}
        ])
    return _split_review_parts_at_category_markers(normalized)


def _split_review_parts_at_category_markers(parts):
    """Deterministically split category transitions the model left merged."""
    markers = (
        ('不要拿我们跟', 'quote'),
        ('姐们你们信不信', 'discard'),
        ('姐妹你们信不信', 'discard'),
        ('你们信不信', 'discard'),
        ('那个是我记得', 'quote'),
        ('你们看见', 'hook'),
    )
    result = []
    for part in parts:
        words = list(part.get('words') or [])
        if len(words) < 2:
            result.append(part)
            continue
        joined = ''
        char_to_word = []
        for word_index, word in enumerate(words):
            token = re.sub(r'\s+', '', str(word.get('text') or ''))
            joined += token
            char_to_word.extend([word_index] * len(token))
        boundaries = {}
        for marker, category_id in markers:
            search_from = 0
            while True:
                position = joined.find(marker, search_from)
                if position < 0:
                    break
                word_index = char_to_word[position] if position < len(char_to_word) else 0
                if 0 < word_index < len(words):
                    boundaries[word_index] = category_id
                search_from = position + len(marker)
        if not boundaries:
            result.append(part)
            continue
        starts = [0, *sorted(boundaries)]
        for split_index, local_start in enumerate(starts):
            local_end = (
                starts[split_index + 1] - 1
                if split_index + 1 < len(starts) else len(words) - 1
            )
            sub_words = words[local_start:local_end + 1]
            if not sub_words:
                continue
            sub = {
                **part,
                'part_index': len(result),
                'transcript': ''.join(str(word.get('text') or '') for word in sub_words),
                'start_ms': int(sub_words[0].get('start', sub_words[0].get('start_ms', 0))),
                'end_ms': int(sub_words[-1].get('end', sub_words[-1].get('end_ms', 0))),
                'words': sub_words,
                'deterministic_cross_category_split': True,
            }
            if local_start in boundaries:
                sub['category_id'] = boundaries[local_start]
                sub['start_complete'] = True
            if local_end < len(words) - 1:
                sub['end_complete'] = True
                sub['final_word_complete'] = True
            result.append(sub)
    return result


def apply_full_audio_pool_reviews(sentences, reviews):
    """Split cross-category speech, verify labels, then build the heard pool."""
    by_id = {
        str(item.get('unit_id')): item
        for item in (reviews or [])
        if isinstance(item, dict) and item.get('unit_id') is not None
    }
    result = []
    previous_approved_category = None
    previous_end = None
    for raw in sentences or []:
        unit_id = f'{int(raw.get("start", 0))}_{int(raw.get("end", 0))}'
        parent_review = by_id.get(unit_id)
        if not parent_review:
            result.append(copy.deepcopy(raw))
            continue
        parts = _review_parts_for_sentence(raw, parent_review)
        for part_index, review in enumerate(parts):
            item = copy.deepcopy(raw)
            start = int(review.get('start_ms', raw.get('start', 0)))
            end = int(review.get('end_ms', raw.get('end', 0)))
            item['start'] = start
            item['end'] = end
            item['words'] = list(review.get('words') or [])
            heard_text = str(review.get('transcript') or '').strip()
            if not heard_text and item['words']:
                heard_text = ''.join(str(word.get('text') or '') for word in item['words'])
            proposed = str(review.get('category_id') or parent_review.get('category_id') or 'discard')
            category_id, category_review = _classification_review_category(
                heard_text, proposed,
                previous_approved_category if previous_end is not None and start - previous_end <= 120 else None,
            )
            try:
                density = max(0.0, min(10.0, float(
                    review.get('information_density', parent_review.get('information_density', 0)) or 0
                )))
            except (TypeError, ValueError):
                density = 0.0
            approved = bool(
                review.get('valid_speech', parent_review.get('valid_speech'))
                and category_id in FULL_AUDIO_CATEGORY_TO_CONTENT_TYPE
                and density >= 3.0
            )
            normalized_review = {
                **review,
                'unit_id': f'{start}_{end}',
                'parent_unit_id': unit_id,
                'part_index': int(review.get('part_index', part_index)),
                'category_id': category_id,
                'information_density': density,
                'classification_review': category_review,
                'approved_for_selection_pool': approved,
            }
            if category_review.get('corrected'):
                normalized_review['model_category_id'] = proposed
                normalized_review['category_normalized_by_story_policy'] = True
            item['full_audio_pool_review'] = normalized_review
            item['cross_category_split'] = len(parts) > 1
            item['cross_category_parent_unit_id'] = unit_id
            item['audio_pool_information_density'] = density
            item['audio_pool_boundary_needs_repair'] = bool(
                not review.get('start_complete', True)
                or not review.get('end_complete', True)
                or not review.get('final_word_complete', True)
            )
            if heard_text:
                item['text'] = heard_text
                item['confirmed_text'] = heard_text
            if approved:
                item['content_type'] = FULL_AUDIO_CATEGORY_TO_CONTENT_TYPE[category_id]
                item['step3_recommended'] = True
                item['step3_soft_recoverable'] = True
                item['selection_forced_discard'] = False
                item['step4_full_audio_pool_approved'] = True
                previous_approved_category = category_id
                previous_end = end
            else:
                item['selection_forced_discard'] = True
                item['step4_full_audio_pool_rejected'] = True
                if category_id == 'discard':
                    previous_approved_category = None
                    previous_end = None
            result.append(item)
    return result


PRODUCT_CLAIM_PATTERNS = {
    # Common ASR confusions for 苎麻 are intentionally normalized here.  The
    # audio classifier may hear the material correctly while the word stream
    # contains 住吗/注码/入吗.
    'material_zhuma': re.compile(r'(?:百分百|100%|全)[^，。！？]{0,4}(?:苎麻|住吗|注码|入吗|竹麻)'),
    'quality_and_texture': re.compile(r'(?:品质|质感)'),
}


def _product_claim_keys(item):
    if str(item.get('category_id') or '') != 'product_demo' and 'product_demo' not in set(
        item.get('structure') or []
    ):
        return set()
    text = re.sub(r'\s+', '', str(item.get('text') or ''))
    return {
        key for key, pattern in PRODUCT_CLAIM_PATTERNS.items()
        if pattern.search(text)
    }


def _product_claim_preference(item):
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
        int(item.get('src_dur_ms', item.get('duration_ms', 0)) or 0),
    )


def deduplicate_repeated_product_claims(segments):
    """Keep only the richest clean explanation for each distinctive claim."""
    result = [copy.deepcopy(item) for item in segments or []]
    by_claim = {}
    for index, item in enumerate(result):
        if item.get('human_preserved'):
            continue
        for claim in _product_claim_keys(item):
            by_claim.setdefault(claim, []).append(index)
    removed = set()
    for claim, indices in by_claim.items():
        active = [index for index in indices if index not in removed]
        if len(active) < 2:
            continue
        winner = max(active, key=lambda index: _product_claim_preference(result[index]))
        losers = [index for index in active if index != winner]
        removed.update(losers)
        result[winner].setdefault('duplicate_product_claims_removed', []).append({
            'claim': claim,
            'candidate_ids': [str(result[index].get('candidate_id') or '') for index in losers],
            'reason': '同一卖点仅保留信息更丰富且边界更完整的一段',
        })
    return [item for index, item in enumerate(result) if index not in removed], [
        result[index] for index in sorted(removed)
    ]


def restore_listened_clean_unit_boundaries(segments, audio_duration_ms):
    """Keep a listened-complete unit from expanding into the next category."""
    result = [copy.deepcopy(item) for item in segments or []]
    for item in result:
        reviews = item.get('full_audio_pool_reviews') or []
        original = item.get('full_audio_pool_original_range_ms') or []
        if (
            not item.get('full_audio_pool_reviewed')
            or len(original) != 2
            or not reviews
            or not all(
                review.get('start_complete', True)
                and review.get('end_complete', True)
                and review.get('final_word_complete', True)
                for review in reviews
            )
        ):
            continue
        start, end = int(original[0]), int(original[1])
        if start < 0 or end <= start or end > int(audio_duration_ms):
            continue
        boundary_review = item.get('audio_boundary_review') or {}
        # The endpoint listener owns acoustic edges. Older code restored the
        # full-pool classification window after this review, silently undoing
        # clean extensions such as 12290-19470 -> 12290-21950. The later
        # waveform gate then audited the wrong cut and could never recover.
        if (
            isinstance(boundary_review, dict)
            and boundary_review.get('clean')
            and boundary_review.get('semantic_complete')
            and boundary_review.get('final_word_acoustically_complete')
            and not boundary_review.get('starts_mid_sentence')
            and not boundary_review.get('ends_mid_sentence')
            and not boundary_review.get('next_utterance_started')
            and not str(boundary_review.get('leading_residue') or '').strip()
            and not str(boundary_review.get('trailing_residue') or '').strip()
        ):
            clean_start = int(boundary_review.get('clean_src_start_ms', item.get('src_start_ms', start)))
            clean_end = int(boundary_review.get('clean_src_end_ms', item.get('src_end_ms', end)))
            if 0 <= clean_start < clean_end <= int(audio_duration_ms):
                item['src_start_ms'] = clean_start
                item['src_end_ms'] = clean_end
                item['src_dur_ms'] = clean_end - clean_start
                item.setdefault('boundary_adjustments', []).append(
                    f'保留端点复听确认边界:{clean_start}-{clean_end}ms'
                )
                continue
        reviewed_end = int(boundary_review.get('clean_src_end_ms', end) or end)
        # The endpoint listener can legitimately remove a repeated or
        # half-spoken tail from an otherwise approved content unit.  Keep that
        # verified inward trim instead of restoring acoustic residue.
        if (
            boundary_review.get('clean')
            and start < reviewed_end < end
            and boundary_review.get('final_word_acoustically_complete', True)
        ):
            continue
        changed = (
            int(item.get('src_start_ms', start)) != start
            or int(item.get('src_end_ms', end)) != end
        )
        item['src_start_ms'] = start
        item['src_end_ms'] = end
        item['src_dur_ms'] = end - start
        boundary_review = item.get('audio_boundary_review')
        if isinstance(boundary_review, dict):
            # Full-pool review establishes content completeness, not the exact
            # acoustic endpoint. Keep it pending for the waveform listener.
            boundary_review.update({
                'clean': False,
                'semantic_complete': True,
                'clean_src_start_ms': start,
                'clean_src_end_ms': end,
                'full_audio_unit_boundary_restored': changed,
                'boundary_needs_review': True,
            })
        if changed:
            item.setdefault('boundary_adjustments', []).append(
                f'恢复全量试听确认的独立语义单元边界:{start}-{end}ms'
            )
    return result


def enforce_final_listened_unit_edges(segments, words):
    """Prevent waveform padding from exposing the next utterance or repeat."""
    timed_words = []
    for raw in words or []:
        start = int(raw.get('start_ms', raw.get('start', 0)) or 0)
        end = int(raw.get('end_ms', raw.get('end', start)) or start)
        if end > start:
            timed_words.append({**raw, 'start': start, 'end': end})
    result = [copy.deepcopy(item) for item in segments or []]
    for item in result:
        if item.get('human_preserved') or not item.get('full_audio_pool_reviewed'):
            continue
        original = item.get('full_audio_pool_original_range_ms') or []
        if len(original) != 2:
            continue
        unit_start, unit_end = int(original[0]), int(original[1])
        cap_end = unit_end
        review = item.get('audio_boundary_review') or {}
        reviewed_end = int(review.get('clean_src_end_ms', unit_end) or unit_end)
        reviewed_edge_is_clean = bool(
            review.get('clean')
            and review.get('semantic_complete')
            and review.get('final_word_acoustically_complete')
            and not review.get('ends_mid_sentence')
            and not review.get('next_utterance_started')
            and not str(review.get('trailing_residue') or '').strip()
        )
        if reviewed_edge_is_clean and reviewed_end > unit_start:
            # The full-pool window is a classification unit, not an acoustic
            # ceiling. Preserve a later endpoint confirmed by the listener;
            # capping it back to unit_end made 105's 5.5s product explanation
            # only 2.16s and then falsely failed the required-product gate.
            cap_end = reviewed_end
        # For a hook with a verified shorter best sentence, align to the first
        # exact occurrence.  This removes a repeated, half-spoken second hook.
        if str(item.get('category_id') or '') == 'hook':
            target = re.sub(
                r'[^\u4e00-\u9fffA-Za-z0-9]', '',
                str(review.get('best_ending_text') or ''),
            )
            scoped = [
                word for word in timed_words
                if word['end'] > unit_start and word['start'] < unit_end
            ]
            joined = ''
            char_ends = []
            for word in scoped:
                token = re.sub(
                    r'[^\u4e00-\u9fffA-Za-z0-9]', '',
                    str(word.get('text') or ''),
                )
                joined += token
                char_ends.extend([word['end']] * len(token))
            position = joined.find(target) if len(target) >= 4 else -1
            if position >= 0 and position + len(target) < len(joined):
                cap_end = min(cap_end, char_ends[position + len(target) - 1])
        current_start = int(item.get('src_start_ms', unit_start) or unit_start)
        new_start = current_start
        if str(item.get('category_id') or '') == 'price_cta':
            scoped = [
                word for word in timed_words
                if word['end'] > unit_start and word['start'] < unit_end
            ]
            joined = ''.join(str(word.get('text') or '') for word in scoped)
            if re.match(r'(?:啊)?(?:姐们|姐妹|宝子们|大姐们)', joined) and '改价' in joined:
                for word in scoped:
                    if str(word.get('text') or '') == '这个' and word['start'] - unit_start <= 800:
                        new_start = word['start']
                        break
        elif str(item.get('category_id') or '') == 'quote':
            scoped = [
                word for word in timed_words
                if word['end'] > unit_start and word['start'] < unit_end
            ]
            if (
                len(scoped) >= 2
                and str(scoped[0].get('text') or '') == '是'
                and str(scoped[1].get('text') or '') in {'当', '当时'}
            ):
                new_start = scoped[1]['start']
        current_end = int(item.get('src_end_ms', cap_end) or cap_end)
        new_end = min(current_end, cap_end)
        if new_start == current_start and new_end == current_end:
            continue
        item['src_start_ms'] = new_start
        item['src_end_ms'] = new_end
        item['src_dur_ms'] = new_end - new_start
        if str(item.get('category_id') or '') == 'hook' and review.get('best_ending_text'):
            item['text'] = str(review['best_ending_text']).strip()
            item['confirmed_text'] = item['text']
        else:
            clipped_text = ''.join(
                str(word.get('text') or '') for word in timed_words
                if word['end'] > new_start and word['start'] < new_end
            ).strip()
            if clipped_text:
                item['text'] = clipped_text
                item['confirmed_text'] = clipped_text
        item.setdefault('boundary_adjustments', []).append(
            f'最终分类单元封口:{current_start}-{current_end}->{new_start}-{new_end}ms'
        )
        item['next_utterance_guard_applied'] = True
    return result


def review_full_audio_sentence_pool(audio_path, sentences, work_dir, *, batch_size=6):
    """Listen to every non-policy sentence, classify it, then build the pool."""
    source = Path(audio_path)
    target = Path(work_dir)
    artifact = target / 'step4_full_audio_pool_review.json'
    units = [
        item for item in (sentences or [])
        # Step 3's soft/heuristic discard is not authoritative here.  Listen to
        # it again unless it matches a true policy barrier; this is what lets a
        # false “地址/物流” hit such as “路边摊” return to the quote pool.
        if not _analysis_is_hard_discard(item)
        and int(item.get('end', 0) or 0) > int(item.get('start', 0) or 0)
    ]
    expected_ids = [f'{int(item["start"])}_{int(item["end"])}' for item in units]
    if artifact.is_file():
        try:
            cached = json.loads(artifact.read_text(encoding='utf-8'))
            if (
                int(cached.get('reviewer_version', 0) or 0) == FULL_AUDIO_POOL_REVIEWER_VERSION
                and [str(item.get('unit_id')) for item in cached.get('items', [])] == expected_ids
            ):
                return apply_full_audio_pool_reviews(sentences, cached.get('items', [])), cached
        except (OSError, UnicodeError, json.JSONDecodeError):
            pass
    if not units:
        return [copy.deepcopy(item) for item in sentences or []], {
            'reviewer_version': FULL_AUDIO_POOL_REVIEWER_VERSION, 'items': []
        }
    secret = get_secret('dashscope', 'DASHSCOPE_API_KEY')
    if not secret:
        raise ContractError('步骤4全量试听需要 DashScope 凭据')
    import dashscope
    from dashscope import MultiModalConversation
    dashscope.api_key = secret
    clip_dir = target / '_step4_full_audio_pool'
    clip_dir.mkdir(parents=True, exist_ok=True)
    rendered = []
    for item in units:
        start = int(item['start'])
        end = int(item['end'])
        unit_id = f'{start}_{end}'
        path = clip_dir / f'{unit_id}.mp3'
        command = [
            'ffmpeg', '-y', '-v', 'error', '-i', str(source), '-map', '0:a:0', '-vn',
            '-af', f'atrim=start={start / 1000:.6f}:end={end / 1000:.6f},asetpts=PTS-STARTPTS',
            '-c:a', 'libmp3lame', '-q:a', '2', str(path),
        ]
        completed = subprocess.run(command, capture_output=True, text=True)
        if completed.returncode or not path.is_file():
            raise ContractError(completed.stderr.strip() or f'全量试听切片失败:{unit_id}')
        rendered.append((item, unit_id, path))
    reviewed = []
    prompt = (
        '你是中文服装直播音频选片员。必须真实试听每个编号音频，再分类，不能只看文件名。'
        'category_id只能是hook、quote、product_demo、price_cta、discard之一。'
        'hook包含强利益点、强对比、品质反差；quote包含可独立成立的观点或品牌态度；'
        'product_demo包含面料、版型、做工、工艺、质感、穿着效果；'
        'price_cta包含价格、改价、上车、链接、下单；纯互动、残句、无信息口头禅归discard。'
        'information_density按0到10评分。切点不干净但内容有效时仍分类，不要discard，后续会修边界。'
        '每个音频同时提供带编号的ASR词。若同一音频中类别发生变化，必须在parts中按词编号拆开；'
        '例如“展示质感吗/均价三千”必须拆成product_demo和price_cta，'
        '“商品卖点/你们信不信”必须拆成product_demo和discard。parts必须从0开始连续覆盖全部词，'
        'start_word_index和end_word_index均为包含端点；没有跨类别也必须返回一个覆盖全部词的part。'
        '只输出严格JSON对象：{"items":[{"unit_id":"...","transcript":"...",'
        '"category_id":"...","valid_speech":true,"information_density":0,'
        '"start_complete":true,"end_complete":true,"final_word_complete":true,"reason":"...",'
        '"parts":[{"start_word_index":0,"end_word_index":3,"transcript":"...",'
        '"category_id":"product_demo","valid_speech":true,"information_density":8,'
        '"start_complete":true,"end_complete":true,"final_word_complete":true,"reason":"..."}]}]}。'
    )
    for offset in range(0, len(rendered), max(1, int(batch_size))):
        batch = rendered[offset:offset + max(1, int(batch_size))]
        content = []
        for batch_item, unit_id, path in batch:
            indexed_words = ' '.join(
                f'{word_index}:{str(word.get("text") or "")}'
                for word_index, word in enumerate(batch_item.get('words') or [])
            )
            content.extend([
                {'text': f'unit_id={unit_id}\nASR词索引={indexed_words}'},
                {'audio': 'data:audio/mp3;base64,' + base64.b64encode(path.read_bytes()).decode('ascii')},
            ])
        content.append({'text': prompt})
        last_error = None
        parsed = None
        for attempt in range(3):
            response = MultiModalConversation.call(
                model=role_model('subtitle_refine', 'qwen3.5-omni-flash'),
                messages=[{'role': 'user', 'content': content}],
                result_format='message',
                **dashscope_request_options(),
            )
            if response.status_code != 200:
                last_error = RuntimeError(getattr(response, 'message', response.status_code))
                continue
            raw_content = response.output.choices[0].message.content
            raw_text = raw_content[0].get('text', '') if isinstance(raw_content, list) else str(raw_content)
            fenced = re.search(r'```(?:json)?\s*(.*?)```', raw_text, re.I | re.S)
            raw_text = fenced.group(1) if fenced else raw_text
            try:
                parsed = json.loads(raw_text.strip())
                if isinstance(parsed, dict) and isinstance(parsed.get('items'), list):
                    break
            except json.JSONDecodeError as exc:
                last_error = exc
        if not isinstance(parsed, dict):
            raise ContractError(f'步骤4全量试听返回格式无效:{last_error}')
        returned = {str(item.get('unit_id')): item for item in parsed.get('items', []) if isinstance(item, dict)}
        missing = [unit_id for _item, unit_id, _path in batch if unit_id not in returned]
        if missing:
            # Multimodal batches occasionally omit their last item even when
            # the JSON is valid. Retry only each omitted clip instead of
            # aborting the complete full-audio classification pass.
            batch_by_id = {
                unit_id: (batch_item, path)
                for batch_item, unit_id, path in batch
            }
            for unit_id in list(missing):
                batch_item, path = batch_by_id[unit_id]
                indexed_words = ' '.join(
                    f'{word_index}:{str(word.get("text") or "")}'
                    for word_index, word in enumerate(batch_item.get('words') or [])
                )
                single_content = [
                    {'text': f'unit_id={unit_id}\nASR璇嶇储寮?{indexed_words}'},
                    {'audio': 'data:audio/mp3;base64,' + base64.b64encode(path.read_bytes()).decode('ascii')},
                    {'text': prompt},
                ]
                individual = None
                individual_error = None
                for _individual_attempt in range(3):
                    try:
                        response = MultiModalConversation.call(
                            model=role_model('subtitle_refine', 'qwen3.5-omni-flash'),
                            messages=[{'role': 'user', 'content': single_content}],
                            result_format='message',
                            **dashscope_request_options(),
                        )
                        if response.status_code != 200:
                            individual_error = RuntimeError(
                                getattr(response, 'message', response.status_code)
                            )
                            continue
                        raw_content = response.output.choices[0].message.content
                        raw_text = (
                            raw_content[0].get('text', '')
                            if isinstance(raw_content, list) else str(raw_content)
                        )
                        fenced = re.search(r'```(?:json)?\s*(.*?)```', raw_text, re.I | re.S)
                        raw_text = fenced.group(1) if fenced else raw_text
                        single_parsed = json.loads(raw_text.strip())
                        single_items = (
                            single_parsed.get('items', [])
                            if isinstance(single_parsed, dict) else []
                        )
                        if len(single_items) == 1 and isinstance(single_items[0], dict):
                            individual = dict(single_items[0])
                            # Only one source clip was supplied, so its source
                            # identity is unambiguous even if the model mistypes
                            # or omits the unit_id field.
                            individual['unit_id'] = unit_id
                            break
                        individual_error = ValueError('single clip review returned no item')
                    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                        individual_error = exc
                if individual is None:
                    raise ContractError(
                        f'full audio single-clip retry failed:{unit_id}:{individual_error}'
                    )
                returned[unit_id] = individual
                print(f'  全量试听缺项已单片补审: {unit_id}', flush=True)
            missing = [unit_id for unit_id in missing if unit_id not in returned]
        if missing:
            raise ContractError('步骤4全量试听漏回片段:' + '、'.join(missing))
        reviewed.extend(returned[unit_id] for _item, unit_id, _path in batch)
    payload = {
        'schema_version': 1,
        'reviewer_version': FULL_AUDIO_POOL_REVIEWER_VERSION,
        'strategy': 'listen_all_then_classify_then_select',
        'items': reviewed,
    }
    artifact.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    return apply_full_audio_pool_reviews(sentences, reviewed), payload


def _recoverable_step3_kind(sentence, analysis_item):
    if _analysis_is_hard_discard(analysis_item) or sentence.get('selection_forced_discard'):
        return (None, None, None), False
    inferred = _infer_soft_sales_kind(sentence.get('text'))
    if inferred[2] == 'price_cta':
        return inferred, bool(analysis_item.get('skip'))
    mapped = _step3_topup_kind(_effective_step3_content_type(analysis_item))
    if not analysis_item.get('skip') and mapped[0] is not None:
        return mapped, False
    if inferred[0] is not None:
        return inferred, bool(analysis_item.get('skip'))
    return (None, None, None), False


def duration_top_up_goal_ms(skill):
    duration = skill.get('duration', {}) if isinstance(skill, dict) else {}
    minimum_ms = int(float(duration.get('min_seconds', 0) or 0) * 1000)
    maximum_ms = int(float(duration.get('max_seconds', 0) or 0) * 1000)
    goal = minimum_ms
    return min(goal, maximum_ms) if maximum_ms else goal


def top_up_with_step3_valid_sentences(
    segments, selected_sentences, analysis, minimum_ms, minimum_segment_ms=0,
    content_policy=None, maximum_ms=0,
):
    """Meet duration only with complete Step-3 content, never short padding."""
    result = [copy.deepcopy(item) for item in segments]
    minimum_ms = max(0, int(minimum_ms or 0))
    minimum_segment_ms = max(0, int(minimum_segment_ms or 0))
    maximum_ms = max(0, int(maximum_ms or 0))
    content_policy = content_policy if isinstance(content_policy, dict) else {}
    audio_first = content_policy.get('strategy') == 'audio_first_live_refinement'
    priority = [str(item) for item in content_policy.get('priority', [])]
    current_ms = sum(int(item.get('src_dur_ms', 0)) for item in result)
    if not minimum_ms or current_ms >= minimum_ms:
        return result
    analysis_by_range = {
        (int(item['start']), int(item['end'])): item
        for item in analysis
        if item.get('start') is not None and item.get('end') is not None
    }
    candidates = []
    for sentence in selected_sentences:
        start = int(sentence['start'])
        end = int(sentence['end'])
        if end <= start:
            continue
        if minimum_segment_ms and end - start < minimum_segment_ms:
            # A one-second praise or isolated attribute may be valid content,
            # but using it only to hit the total-duration floor creates the
            # exact abrupt micro-clips the editor is trying to avoid.
            continue
        if any(
            existing.get('source', 'asr') == 'asr'
            and int(existing.get('src_start_ms', 0)) < end
            and int(existing.get('src_end_ms', 0)) > start
            for existing in result
        ):
            continue
        analysis_item = analysis_by_range.get((start, end), {})
        (kind, category, category_id), soft_recovered = _recoverable_step3_kind(
            sentence, analysis_item
        )
        if audio_first and (kind is None or (priority and kind not in priority)):
            continue
        if kind is None:
            if analysis_item.get('skip') or sentence.get('selection_forced_discard'):
                continue
            kind, category, category_id = 'product_detail', '展示衣服', 'product_demo'
        candidates.append({
            'candidate_id': f'step3_topup_{start}_{end}',
            'category': category,
            'category_id': category_id,
            'text': str(sentence.get('text') or ''),
            'src_start_ms': start,
            'src_end_ms': end,
            'src_dur_ms': end - start,
            'source': 'asr',
            'file': None,
            'structure': [category_id],
            'selection_reason': 'Skill时长不足，仅用步骤3已通过内容补齐',
            'step3_duration_topup': True,
            'audio_content_kind': kind,
            'content_priority': priority.index(kind) if kind in priority else len(priority),
            'step3_soft_sales_recovery': soft_recovered,
        })
    # Preserve the approved business priority before considering the best fit.
    # This prevents a low-value CTA from displacing an available product detail.
    candidates.sort(key=lambda item: (
        int(item.get('content_priority', 99)),
        abs((minimum_ms - current_ms) - int(item['src_dur_ms'])),
        int(item['src_start_ms']),
    ))
    for candidate in candidates:
        if maximum_ms and current_ms + int(candidate['src_dur_ms']) > maximum_ms:
            continue
        result.append(candidate)
        current_ms += int(candidate['src_dur_ms'])
        if current_ms >= minimum_ms:
            break
    if all(item.get('source', 'asr') == 'asr' for item in result):
        result.sort(key=lambda item: (int(item['src_start_ms']), int(item['src_end_ms'])))
    return result


def add_step3_product_review_reserves(segments, analysis, skill):
    """Audit every Step-3-approved product unit before declaring it unavailable.

    The first ranking pass can already satisfy the total-duration target with
    weak units.  Those units may later fail the listening gate, so unselected
    product speech must be present as review reserves rather than being restored
    raw after review.
    """
    result = [copy.deepcopy(item) for item in segments]
    policy = skill.get('content_policy', {}) if isinstance(skill, dict) else {}
    if not policy.get('review_all_step3_product_candidates', False):
        return result, []
    maximum_ms = int(float(skill.get('duration', {}).get('max_seconds', 0) or 0) * 1000)
    total_ms = sum(int(item.get('src_dur_ms', 0) or 0) for item in result)
    added = []
    for row in sorted(analysis or [], key=lambda value: int(value.get('start', 0) or 0)):
        if row.get('skip') or _analysis_is_hard_discard(row):
            continue
        kind, category, category_id = _step3_topup_kind(
            _effective_step3_content_type(row)
        )
        if category_id != 'product_demo':
            continue
        start = int(row.get('start', row.get('start_ms', 0)) or 0)
        end = int(row.get('end', row.get('end_ms', start)) or start)
        duration = end - start
        if duration <= 0:
            continue
        if any(
            max(start, int(item.get('src_start_ms', 0) or 0))
            < min(end, int(item.get('src_end_ms', 0) or 0))
            for item in result
        ):
            continue
        if maximum_ms and total_ms + duration > maximum_ms:
            continue
        reserve = {
            'candidate_id': f'step3_product_review_reserve_{start}_{end}',
            'category': category,
            'category_id': category_id,
            'structure': [category_id],
            'categories': [category],
            'audio_content_kind': kind,
            'text': str(row.get('text') or ''),
            'confirmed_text': str(row.get('text') or ''),
            'src_start_ms': start,
            'src_end_ms': end,
            'src_dur_ms': duration,
            'source': 'asr',
            'file': None,
            'step3_product_review_reserve': True,
            'selection_reason': '步骤3保留的商品讲解后备，必须通过步骤4逐段试听边界审核',
        }
        result.append(reserve)
        added.append(reserve)
        total_ms += duration
    result.sort(key=lambda item: (int(item.get('src_start_ms', 0)), int(item.get('src_end_ms', 0))))
    return result, added


def restore_step3_approved_ranges_when_short(
    segments, selected_sentences, analysis, minimum_ms, maximum_ms=0,
    hard_excluded_ranges=None,
):
    """Restore Step-3-approved complete sentences after model boundary review.

    The boundary reviewer may merge several approved sentences into one
    candidate and then choose an earlier semantic ending.  That is safe for a
    normal ranked cut, but it must not silently erase approved product speech
    when the resulting timeline is below the Skill minimum.  Re-add missing
    complete Step-3 ranges in source order; visual evidence can lower ranking,
    never delete this audio fallback.
    """
    result = [copy.deepcopy(item) for item in segments]
    minimum_ms = max(0, int(minimum_ms or 0))
    maximum_ms = max(0, int(maximum_ms or 0))
    hard_ranges = [
        (int(item[0]), int(item[1]))
        for item in (hard_excluded_ranges or [])
        if isinstance(item, (list, tuple)) and len(item) == 2 and int(item[1]) > int(item[0])
    ]
    current_ms = sum(
        max(0, int(item.get('src_end_ms', 0)) - int(item.get('src_start_ms', 0)))
        for item in result
    )
    if not minimum_ms or current_ms >= minimum_ms:
        return result
    analysis_by_range = {
        (int(item.get('start', 0)), int(item.get('end', 0))): item
        for item in (analysis or [])
        if item.get('start') is not None and item.get('end') is not None
    }
    for sentence in sorted(
        selected_sentences or [],
        key=lambda item: (int(item.get('start', 0)), int(item.get('end', 0))),
    ):
        start = int(sentence.get('start', sentence.get('start_ms', 0)) or 0)
        end = int(sentence.get('end', sentence.get('end_ms', start)) or start)
        if end <= start:
            continue
        if any(max(start, hs) < min(end, he) for hs, he in hard_ranges):
            continue
        if any(
            int(item.get('src_start_ms', 0)) < end
            and int(item.get('src_end_ms', 0)) > start
            for item in result
        ):
            continue
        if maximum_ms and current_ms + (end - start) > maximum_ms:
            continue
        analysis_item = analysis_by_range.get((start, end), {})
        (kind, category, category_id), soft_recovered = _recoverable_step3_kind(
            sentence, analysis_item
        )
        if kind is None:
            if analysis_item.get('skip') or sentence.get('selection_forced_discard'):
                continue
            kind, category, category_id = 'product_detail', '展示衣服', 'product_demo'
        result.append({
            'candidate_id': f'step3_restore_{start}_{end}',
            'category': category,
            'category_id': category_id,
            'text': str(sentence.get('text') or ''),
            'src_start_ms': start,
            'src_end_ms': end,
            'src_dur_ms': end - start,
            'source': 'asr',
            'file': None,
            'structure': [category_id],
            'selection_reason': '步骤3已确认；步骤4边界审核后低于最低时长，恢复完整句',
            'step3_duration_restore': True,
            'audio_content_kind': kind,
            'content_priority': 0,
            'step3_soft_sales_recovery': soft_recovered,
        })
        current_ms += end - start
        # Do not stop at the first moment the floor is reached.  When Step 3
        # has already approved several contiguous product sentences, keep the
        # complete approved run; stopping here was the cause of 71.mp4 being
        # reduced from 10.86s to 5.24s after Step 4 review.
    result.sort(key=lambda item: (int(item.get('src_start_ms', 0)), int(item.get('src_end_ms', 0))))
    return result


def _step3_topup_kind(content_type):
    return {
        '商品讲解': ('product_detail', '展示衣服', 'product_demo'),
        '商品细节': ('product_detail', '展示衣服', 'product_demo'),
        '金句': ('quote', '金句', 'quote'),
        '价格': ('price', '价格', 'price_cta'),
        '购买引导': ('cta', '价格', 'price_cta'),
        'CTA': ('cta', '价格', 'price_cta'),
    }.get(str(content_type or ''), (None, None, None))


def _is_price_or_cta_segment(item):
    category_id = str(item.get('category_id') or '')
    category = str(item.get('category') or '')
    content_kind = str(item.get('audio_content_kind') or '')
    text = str(item.get('text') or '')
    merged_ids = {str(value) for value in item.get('merged_category_ids', []) if value}
    merged_categories = {str(value) for value in item.get('merged_categories', []) if value}
    structure = {str(value) for value in item.get('structure', []) if value}
    return bool(
        category_id == 'price_cta'
        or 'price_cta' in merged_ids
        or 'price_cta' in structure
        or category == '价格'
        or '价格' in merged_categories
        or content_kind in {'price', 'cta'}
        or re.search(
            r'(?:改价|到手价|上车价|上架|上车|上链接|\d+号链接|[一二三四五六七八九十]号链接|'
            r'拍下|下单|立即购买|点击购买|点链接|看链接|加购|抢购)',
            text,
        )
    )


def _is_pure_price_cta_segment(item):
    """Return true for a dedicated sales handoff, not mixed product narration."""
    if not _is_price_or_cta_segment(item):
        return False
    structure = {str(value) for value in item.get('structure', []) if value}
    merged_ids = {str(value) for value in item.get('merged_category_ids', []) if value}
    product_evidence = bool(
        str(item.get('category_id') or '') == 'product_demo'
        or 'product_demo' in structure
        or 'product_demo' in merged_ids
        or str(item.get('audio_content_kind') or '') == 'product_detail'
    )
    return not product_evidence


def move_price_cta_to_video_end(segments):
    """Keep every price/link/purchase unit together at the absolute video end."""
    normal = []
    mixed_closing = []
    pure_closing = []
    for item in segments:
        if _is_pure_price_cta_segment(item):
            pure_closing.append(item)
        elif _is_price_or_cta_segment(item):
            mixed_closing.append(item)
        else:
            normal.append(item)
    closing = mixed_closing + pure_closing
    result = normal + closing
    for index, item in enumerate(result):
        item['plan_order'] = index
        if item in closing:
            item['price_cta_moved_to_end'] = bool(normal)
            item['closing_role'] = 'price_link_cta'
    return result


def assert_price_cta_closes_timeline(segments):
    """Reject a final ordering that places ordinary content after a sales close."""
    closing_started = False
    for index, item in enumerate(segments):
        is_closing = _is_price_or_cta_segment(item)
        if is_closing:
            closing_started = True
            continue
        if closing_started:
            raise ContractError(
                f'步骤4收口排序门禁失败：第 {index + 1} 段普通内容位于改价/上架/链接之后'
            )
    return True


def trim_complete_units_to_maximum(segments, skill):
    """Remove complete low-priority units until the plan fits the hard maximum."""
    result = [copy.deepcopy(item) for item in segments]
    maximum_ms = int(float(skill.get('duration', {}).get('max_seconds', 0)) * 1000)
    if not maximum_ms:
        return result, []
    priority = [
        str(item) for item in (skill.get('content_policy', {}).get('priority') or [])
    ]
    required = [item for item in skill.get('categories', []) if item.get('required')]
    removed = []
    while sum(int(item.get('src_dur_ms', 0)) for item in result) > maximum_ms:
        removable = []
        for index, item in enumerate(result):
            if item.get('human_preserved'):
                continue
            remainder = result[:index] + result[index + 1:]
            if any(
                not any(segment_covers_category(candidate, category) for candidate in remainder)
                for category in required
            ):
                continue
            kind = str(item.get('audio_content_kind') or '')
            if not kind:
                kind, _category, _category_id = _step3_topup_kind(
                    '金句' if str(item.get('category_id')) == 'quote'
                    else '价格' if str(item.get('category_id')) == 'price_cta'
                    else '商品讲解'
                )
            rank = priority.index(kind) if kind in priority else len(priority)
            removable.append((
                rank,
                -float(item.get('content_score') or 0),
                int(item.get('src_dur_ms', 0)),
                index,
            ))
        if not removable:
            break
        _rank, _score, _duration, index = max(removable)
        removed.append(result.pop(index))
    return result, removed


def _timeline_category_rank(item, skill):
    """Return the configured commercial-story rank for one complete speech unit."""
    policy = skill.get('content_policy', {}) if isinstance(skill, dict) else {}
    configured = [
        str(value) for value in (policy.get('timeline_category_order') or []) if value
    ]
    if not configured:
        configured = [
            str(category.get('id'))
            for category in sorted(
                skill.get('categories', []) if isinstance(skill, dict) else [],
                key=lambda category: (int(category.get('order', 999)), str(category.get('id', ''))),
            )
            if category.get('id')
        ]
    if not configured:
        configured = ['hook', 'quote', 'product_demo', 'price_cta']

    coverage = {
        str(value) for value in (
            list(item.get('roles') or [])
            + list(item.get('structure') or [])
            + list(item.get('merged_category_ids') or [])
            + [item.get('category_id')]
        ) if value
    }
    # A unit containing a real price/link/purchase handoff remains the close,
    # even when it also contains a product phrase and cannot be safely split.
    if _is_price_or_cta_segment(item):
        coverage.add('price_cta')
        coverage.discard('hook')
        coverage.discard('pain')
        coverage.discard('product_demo')
        coverage.discard('quote')
    rank_by_id = {category_id: index for index, category_id in enumerate(configured)}
    # Pain speech is an opening-hook subtype in the fixed four-stage timeline.
    # Keep a true hook first, then pain, before the quote stage.
    if (
        'pain' in coverage and 'hook' not in coverage
        and 'pain' not in rank_by_id and 'hook' in rank_by_id
    ):
        return rank_by_id['hook'] + 0.5
    return min((rank_by_id[value] for value in coverage if value in rank_by_id), default=len(configured))


def apply_audio_first_timeline_order(segments, skill):
    """Order all approved speech units by story category, then by source time."""
    copied = [copy.deepcopy(item) for item in segments]
    source_start = lambda item: int(item.get('src_start_ms', item.get('start_ms', 0)))
    source_end = lambda item: int(item.get('src_end_ms', item.get('end_ms', 0)))
    timeline_order = str(
        (skill.get('selection', {}) if isinstance(skill, dict) else {}).get('timeline_order')
        or 'category_order'
    )
    if timeline_order == 'source_time':
        result = sorted(
            copied,
            key=lambda item: (source_start(item), source_end(item)),
        )
    else:
        result = sorted(
            copied,
            key=lambda item: (
                _timeline_category_rank(item, skill),
                source_start(item),
                source_end(item),
            ),
        )
    for item in result:
        if _timeline_category_rank(item, skill) == 0:
            item['hook_moved_to_front'] = source_start(item) > min(
                (source_start(candidate) for candidate in segments),
                default=source_start(item),
            )
    for index, item in enumerate(result):
        item['plan_order'] = index
    return result


def audio_plan_evidence(segments, skill, actual_duration_ms=None):
    duration_policy = skill.get('duration', {}) if isinstance(skill, dict) else {}
    actual_ms = int(actual_duration_ms) if actual_duration_ms is not None else sum(
        int(item.get('src_dur_ms', 0)) for item in segments
    )
    minimum_ms = int(float(duration_policy.get('min_seconds', 0)) * 1000)
    maximum_ms = int(float(duration_policy.get('max_seconds', 0)) * 1000)
    target = duration_policy.get('target_range_seconds') or {}
    target_min_ms = int(float(target.get('min', duration_policy.get('target_seconds', 0))) * 1000)
    target_max_ms = int(float(target.get('max', duration_policy.get('target_seconds', 0))) * 1000)
    if actual_ms < minimum_ms:
        decision = 'review'
        reason = '有效音频不足最低时长，禁止用废话补齐'
    elif maximum_ms and actual_ms > maximum_ms:
        decision = 'block'
        reason = '完整语义单元仍超过最大时长，禁止硬切'
    else:
        decision = 'pass'
        reason = '有效音频位于可接受时长范围'
    product_ids = sorted({
        str(item.get('product_id') or '').strip()
        for item in segments
        if str(item.get('product_id') or '').strip()
    })
    return {
        'schema_version': 1,
        'strategy': str((skill.get('content_policy') or {}).get('strategy') or 'legacy'),
        'duration_decision': decision,
        'reason': reason,
        'actual_duration_ms': actual_ms,
        'accepted_range_ms': {'min': minimum_ms, 'max': maximum_ms},
        'target_range_ms': {'min': target_min_ms, 'max': target_max_ms},
        'within_target_range': target_min_ms <= actual_ms <= target_max_ms,
        'output_mode': 'outfit_bundle' if len(product_ids) > 1 else 'single_product',
        'product_ids': product_ids,
        'product_identity_status': 'known' if product_ids else 'review',
        'content_units': [
            {
                'candidate_id': item.get('candidate_id'),
                'plan_order': (
                    index if item.get('plan_order') is None
                    else int(item['plan_order'])
                ),
                'audio_content_kind': item.get('audio_content_kind'),
                'text': item.get('text', ''),
                'src_start_ms': int(item.get('src_start_ms', 0)),
                'src_end_ms': int(item.get('src_end_ms', 0)),
            }
            for index, item in enumerate(segments)
        ],
    }


def extend_selected_semantic_continuations(segments, selected_sentences, analysis):
    """Keep adjacent Step-3-approved clauses that complete a selected thought.

    The classifier can label the first half of a quote correctly and miss its
    immediately following conclusion.  Step 3 has already removed filler and
    address speech, so extending only across contiguous sentences with the
    same explicit content type is deterministic and cannot cross a hard
    discard gap.
    """
    result = [copy.deepcopy(item) for item in segments]
    analysis_by_range = {
        (int(item['start']), int(item['end'])): item
        for item in analysis
        if item.get('start') is not None and item.get('end') is not None
    }
    sentence_by_start = {
        int(sentence['start']): sentence
        for sentence in selected_sentences
        if sentence.get('start') is not None and sentence.get('end') is not None
    }
    expected_types = {
        'quote': {'金句'},
        '金句': {'金句'},
        'product_demo': {'商品讲解', '商品细节'},
        '展示衣服': {'商品讲解', '商品细节'},
    }
    for item in result:
        category = str(item.get('category_id') or item.get('category') or '')
        allowed_types = expected_types.get(category, set())
        if not allowed_types or item.get('source', 'asr') != 'asr':
            continue
        # A classifier candidate can cover only the 920 ms child that Step 4
        # has already merged into a longer Step-3-approved sentence.  Restore
        # the full approved sentence before applying the final audio floor;
        # otherwise the useful surrounding demonstration is discarded merely
        # because the classifier anchored on its shortest phrase.
        item_start = int(item.get('src_start_ms', 0))
        item_end = int(item.get('src_end_ms', item_start))
        containing = [
            sentence for sentence in selected_sentences
            if int(sentence.get('start', 0)) <= item_start
            and int(sentence.get('end', 0)) >= item_end
            and int(sentence.get('end', 0)) > int(sentence.get('start', 0))
        ]
        if containing:
            sentence = min(
                containing,
                key=lambda value: int(value['end']) - int(value['start']),
            )
            restored_start = int(sentence['start'])
            restored_end = int(sentence['end'])
            if restored_start < item_start or restored_end > item_end:
                item['src_start_ms'] = restored_start
                item['src_end_ms'] = restored_end
                item['src_dur_ms'] = restored_end - restored_start
                item['text'] = str(sentence.get('text') or item.get('text') or '')
                item.setdefault('boundary_adjustments', []).append(
                    f'恢复步骤3已确认的完整连续句:{restored_start}-{restored_end}ms'
                )
        end = int(item.get('src_end_ms', 0))
        appended = []
        while end in sentence_by_start:
            sentence = sentence_by_start[end]
            sentence_end = int(sentence['end'])
            analysis_ranges = [
                (int(value[0]), int(value[1]))
                for value in sentence.get('selection_source_ranges') or []
                if isinstance(value, (list, tuple)) and len(value) >= 2
            ] or [(end, sentence_end)]
            content_types = {
                _effective_step3_content_type(analysis_by_range.get(key, {}))
                for key in analysis_ranges
            }
            content_types.discard('')
            content_type = next(iter(content_types)) if len(content_types) == 1 else ''
            if content_type not in allowed_types:
                break
            appended.append(sentence)
            end = sentence_end
        if not appended:
            continue
        item['src_end_ms'] = end
        item['src_dur_ms'] = end - int(item['src_start_ms'])
        item['text'] = ''.join(
            [str(item.get('text') or '')]
            + [str(sentence.get('text') or '') for sentence in appended]
        )
        item.setdefault('boundary_adjustments', []).append(
            f'补全步骤3同类连续语义:{len(appended)}句->{end}ms'
        )
    return result


def reclassify_expanded_segments_from_step3(segments, analysis):
    """Refresh a segment's role after boundary review expands its source range.

    The listening reviewer may extend a short candidate across later complete
    sentences. The original candidate label is then stale; use Step 3's
    whole-audio verdict with the greatest covered duration as the final role.
    """
    typed_ranges = []
    for row in analysis or []:
        kind, category, category_id = _step3_topup_kind(
            _effective_step3_content_type(row)
        )
        if not kind:
            continue
        start = int(row.get('start', row.get('start_ms', 0)) or 0)
        end = int(row.get('end', row.get('end_ms', start)) or start)
        if end > start:
            typed_ranges.append((start, end, kind, category, category_id))
    result = []
    for raw in segments or []:
        item = copy.deepcopy(raw)
        if item.get('source', 'asr') != 'asr' or item.get('human_preserved'):
            result.append(item)
            continue
        # The full-audio pass has already listened to, split and independently
        # verified this unit. Step 3's coarse sentence label must not overwrite
        # that finer verdict merely because a boundary was reviewed afterwards.
        if item.get('full_audio_pool_reviewed'):
            result.append(item)
            continue
        start = int(item.get('src_start_ms', 0) or 0)
        end = int(item.get('src_end_ms', start) or start)
        coverage = {}
        metadata = {}
        for range_start, range_end, kind, category, category_id in typed_ranges:
            overlap = max(0, min(end, range_end) - max(start, range_start))
            if overlap:
                coverage[category_id] = coverage.get(category_id, 0) + overlap
                metadata[category_id] = (kind, category)
        if not coverage:
            result.append(item)
            continue
        winning_id, winning_ms = max(coverage.items(), key=lambda value: value[1])
        existing_ids = set(item.get('structure') or []) | {
            str(item.get('category_id') or '')
        }
        existing_ms = max((coverage.get(value, 0) for value in existing_ids), default=0)
        if winning_ms > existing_ms:
            kind, category = metadata[winning_id]
            previous = list(item.get('structure') or [])
            item['category'] = category
            item['category_id'] = winning_id
            item['structure'] = [winning_id]
            item['categories'] = [category]
            item['audio_content_kind'] = kind
            item['step3_category_reclassified_after_boundary'] = {
                'from': previous,
                'to': winning_id,
                'covered_ms': winning_ms,
            }
            item.setdefault('boundary_adjustments', []).append(
                f'边界扩展后按步骤3覆盖重分类:{winning_id}:{winning_ms}ms'
            )
        result.append(item)
    return result


PRICE_CTA_CLEAN_START_RE = re.compile(
    r'(?:改价|到手|价格|块钱|\d+\s*元|[一二三四五六七八九十百千万]+\s*元|'
    r'上车|上链接|\d+号链接|[一二三四五六七八九十]号链接|拍下|下单|立即购买)'
)


# Override the legacy mojibake-prone pattern with Unicode-escaped source. This
# stays stable regardless of the Windows editor/code-page used for packaging.
PRICE_CTA_CLEAN_START_RE = re.compile(
    r'(?:\u6539\u4ef7|\u5230\u624b|\u4ef7\u683c|\u5757\u94b1|'
    r'\d+\s*\u5143|'
    r'[\u96f6\u3007\u4e00\u4e8c\u4e24\u4e09\u56db\u4e94\u516d\u4e03\u516b\u4e5d\u5341\u767e\u5343\u4e07\u51e0]+\s*(?:\u5757\u94b1?|\u5143)|'
    r'\u4e0a\u8f66|\u4e0a\u94fe\u63a5|'
    r'\d+\s*\u53f7\u94fe\u63a5|'
    r'[\u4e00\u4e8c\u4e09\u56db\u4e94\u516d\u4e03\u516b\u4e5d\u5341]+\s*\u53f7\u94fe\u63a5|'
    r'\u62cd\u4e0b|\u4e0b\u5355|\u7acb\u5373\u8d2d\u4e70|\u4e70\u4e0d\u4e70)'
)
PRICE_ONLY_CLEAN_START_RE = re.compile(
    r'^\s*(?:\d{2,}|'
    r'[\u96f6\u3007\u4e00\u4e8c\u4e24\u4e09\u56db\u4e94\u516d\u4e03\u516b\u4e5d\u5341\u767e\u5343\u4e07]{2,})'
    r'\s*(?:\u5757\u94b1?|\u5143)?\s*[\u554a\u5440\u5427\u5462]?\s*[\uff0c\u3002\uff01\uff1f,.!?]*\s*$'
)


def has_explicit_price_cta_anchor(text):
    """Recognize Chinese price/CTA wording without source-codepage damage."""
    value = str(text or '')
    return bool(
        PRICE_CTA_CLEAN_START_RE.search(value)
        or PRICE_ONLY_CLEAN_START_RE.fullmatch(value)
    )


def clean_price_cta_starts_from_step3(segments, analysis):
    """Trim price units to a Step-3 sentence with an explicit sales anchor."""
    price_rows = []
    for row in analysis or []:
        kind, _category, category_id = _step3_topup_kind(
            _effective_step3_content_type(row)
        )
        text = str(row.get('text') or '')
        if category_id != 'price_cta' or not has_explicit_price_cta_anchor(text):
            continue
        start = int(row.get('start', row.get('start_ms', 0)) or 0)
        end = int(row.get('end', row.get('end_ms', start)) or start)
        if end > start:
            price_rows.append((start, end, text, kind))
    kept = []
    dropped = []
    for raw in segments or []:
        item = copy.deepcopy(raw)
        if not _is_price_or_cta_segment(item) or item.get('human_preserved'):
            kept.append(item)
            continue
        start = int(item.get('src_start_ms', 0) or 0)
        end = int(item.get('src_end_ms', start) or start)
        anchors = [row for row in price_rows if row[0] < end and row[1] > start]
        if not anchors:
            if item.get('full_audio_pool_reviewed') and has_explicit_price_cta_anchor(
                item.get('confirmed_text') or item.get('text')
            ):
                item.setdefault('boundary_adjustments', []).append(
                    '全量试听价格段自身包含明确成交锚点'
                )
                kept.append(item)
                continue
            item['price_cta_drop_reason'] = 'missing_explicit_step3_sales_anchor'
            dropped.append(item)
            continue
        anchor_start = min(row[0] for row in anchors)
        if anchor_start > start:
            item['src_start_ms'] = anchor_start
            item['src_dur_ms'] = end - anchor_start
            item['text'] = ''.join(
                str(row.get('text') or '') for row in analysis or []
                if int(row.get('start', 0) or 0) >= anchor_start
                and int(row.get('start', 0) or 0) < end
            ) or item.get('text', '')
            item.setdefault('boundary_adjustments', []).append(
                f'价格从明确成交锚点起切:{start}->{anchor_start}ms'
            )
        kept.append(item)
    return kept, dropped


def audit_clean_product_detail_target(segments, skill):
    """Report a soft product-detail target without restoring unaudited audio."""
    result = [copy.deepcopy(item) for item in segments]
    policy = skill.get('content_policy', {}) if isinstance(skill, dict) else {}
    target_ms = max(0, int(policy.get('target_product_detail_ms', 0) or 0))
    clean_ms = 0
    for item in result:
        if _is_price_or_cta_segment(item):
            continue
        if not segment_covers_category(
            item, {'id': 'product_demo', 'label': '展示衣服'}
        ):
            continue
        review = item.get('audio_boundary_review')
        if not isinstance(review, dict):
            continue
        if not all(bool(review.get(field)) for field in (
            'clean',
            'semantic_complete',
            'final_word_acoustically_complete',
        )):
            continue
        if bool(review.get('starts_mid_sentence')) or bool(review.get('ends_mid_sentence')):
            continue
        clean_ms += int(item.get('src_dur_ms', 0) or 0)
    shortfall_ms = max(0, target_ms - clean_ms)
    if shortfall_ms:
        for item in result:
            item['clean_product_detail_ms'] = clean_ms
            item['product_detail_target_shortfall_ms'] = shortfall_ms
    return result, shortfall_ms


def enforce_minimum_effective_audio_duration(segments, minimum_segment_ms):
    """Drop standalone micro-clips after every boundary repair has finished.

    Contiguous same-topic narration has already been merged by
    ``polish_semantic_audio_ranges``.  Anything still shorter than the floor
    cannot be lengthened without swallowing filler or a different topic, so it
    must be removed rather than padded or stitched to unrelated speech.
    """
    minimum_segment_ms = max(0, int(minimum_segment_ms or 0))
    if not minimum_segment_ms:
        return [copy.deepcopy(item) for item in segments], []
    kept = []
    dropped = []
    for raw in segments:
        item = copy.deepcopy(raw)
        start = int(item.get('src_start_ms', 0) or 0)
        end = int(item.get('src_end_ms', start) or start)
        item['src_dur_ms'] = max(0, end - start)
        if (
            item['src_dur_ms'] < minimum_segment_ms
            and not item.get('human_preserved')
            and not item.get('review_supplement')
            and not item.get('experience_rescued')
            and not (
                item.get('speech_only_timeline')
                and item['src_dur_ms'] >= 120
            )
            # A concise, complete price/link handoff is allowed to be shorter
            # than the ordinary narration floor.  It remains its own closing
            # unit so it can be placed at the absolute end instead of being
            # swallowed by a following product/quote block.
            and not (
                _is_pure_price_cta_segment(item)
                and item['src_dur_ms'] >= 1000
            )
        ):
            dropped.append(item)
            continue
        item['minimum_effective_audio_ms'] = minimum_segment_ms
        kept.append(item)
    return kept, dropped


def probe_duration_ms(path):
    result = subprocess.run(
        ['ffprobe', '-v', 'quiet', '-show_entries', 'format=duration',
         '-of', 'default=noprint_wrappers=1:nokey=1', str(path)],
        capture_output=True,
        text=True,
    )
    try:
        return max(0, int(round(float(result.stdout.strip()) * 1000)))
    except (TypeError, ValueError):
        return 0


def trim_weak_tail_after_semantic_closure(segments, words):
    """End the final speech clip at a strong closing phrase when its suffix is weak.

    Semantic ASR may place a complete show-and-tell closing (for example
    ``看到吗``) and a generic live-room afterthought in the same sentence.  The
    selector cannot split that sentence, so use the real word timestamps here.
    A suffix that continues concrete product information is deliberately kept.
    """
    result = [copy.deepcopy(item) for item in segments]
    if not result:
        return result
    item = result[-1]
    if item.get('source', 'asr') != 'asr':
        return result

    start = int(item['src_start_ms'])
    end = int(item['src_end_ms'])
    scoped = [
        {
            'text': str(word.get('text') or '').strip(),
            'start': int(word.get('start_ms', word.get('start', 0))),
            'end': int(word.get('end_ms', word.get('end', 0))),
        }
        for word in words
        if str(word.get('text') or '').strip()
        and int(word.get('end_ms', word.get('end', 0))) > start
        and int(word.get('start_ms', word.get('start', 0))) < end
    ]
    if not scoped:
        return result

    # Map every character in the normalized transcript back to the word whose
    # timestamp owns it. This also handles tokens such as "看到" as one word.
    joined = ''
    char_word_indexes = []
    for word_index, word in enumerate(scoped):
        token = ''.join(char for char in word['text'] if not char.isspace())
        joined += token
        char_word_indexes.extend([word_index] * len(token))

    closing_match = None
    for phrase in ('看到了吗', '看懂了吗', '看到吗', '看到没'):
        position = joined.rfind(phrase)
        if position >= 0:
            phrase_end = position + len(phrase)
            word_index = char_word_indexes[phrase_end - 1]
            candidate = (position, scoped[word_index]['end'], phrase, word_index)
            if closing_match is None or candidate[0] > closing_match[0]:
                closing_match = candidate
    if closing_match is None:
        return result

    _position, closing_end, phrase, closing_word_index = closing_match
    review = item.get('audio_boundary_review') or {}
    if (
        review.get('clean')
        and review.get('acoustic_end_extended')
        and 0 < end - closing_end <= 600
    ):
        item.setdefault('boundary_adjustments', []).append(
            f'保留千问确认的声学尾音:{closing_end}-{end}ms'
        )
        return result
    suffix_words = scoped[closing_word_index + 1:]
    suffix_text = ''.join(word['text'] for word in suffix_words)
    suffix_duration = end - closing_end
    if not suffix_text or suffix_duration < 240 or suffix_duration > 3500:
        return result

    concrete_product_signals = (
        '面料', '材质', '版型', '做工', '细节', '内里', '里衬', '弹力', '透气',
        '显瘦', '遮肉', '尺码', '长度', '腰围', '颜色', '裙子', '上衣', '裤子',
        '套装', '天丝', '莱赛尔', '亚麻', '真丝', '桑蚕丝', '纯棉', '搭配',
        '穿法', '价格', '到手', '折扣', '优惠', '成分', '克重', '厚度', '薄款',
    )
    if any(signal in suffix_text for signal in concrete_product_signals):
        return result

    weak_live_tail_signals = (
        '我所有的衣服我都说了', '我所有衣服我都说了', '我都说了', '我也说了',
        '你知道吗', '知道吧', '知道吗', '明白吗', '对不对', '是不是', '好吧',
        '好了', '就这样', '就这样子', '可以吧', '行吧',
    )
    # A very short, non-specific phrase after a clear rhetorical close is also
    # a weak tail even when ASR wording differs slightly from known fillers.
    compact_suffix = ''.join(char for char in suffix_text if char not in '，。！？、,.!? ')
    is_weak = any(signal in compact_suffix for signal in weak_live_tail_signals)
    is_short_generic = suffix_duration <= 1800 and len(compact_suffix) <= 14
    if not (is_weak or is_short_generic):
        return result

    item['src_end_ms'] = closing_end
    item['src_dur_ms'] = closing_end - start
    kept_words = [word['text'] for word in scoped if word['end'] <= closing_end]
    if kept_words:
        item['text'] = ''.join(kept_words)
        item['confirmed_text'] = item['text']
    adjustments = [
        value for value in item.get('boundary_adjustments', [])
        if value != '末段延伸到真实音频结束'
    ]
    adjustments.append(f'删除语义闭合“{phrase}”后的弱尾句')
    item['boundary_adjustments'] = adjustments
    item['semantic_tail_trimmed'] = True
    return result


def polish_semantic_audio_ranges(segments, words, hard_ranges, audio_duration_ms):
    """Remove unsafe clause tails and merge source-contiguous speech clips."""
    ordered = [copy.deepcopy(item) for item in segments]
    merged = []
    for item in ordered:
        if merged:
            previous = merged[-1]
            gap = int(item['src_start_ms']) - int(previous['src_end_ms'])
            previous_product = str(previous.get('product_id') or '')
            current_product = str(item.get('product_id') or '')
            previous_categories = {
                str(value) for value in (
                    list(previous.get('merged_category_ids') or [])
                    + list(previous.get('structure') or [])
                    + [previous.get('category_id')]
                ) if value
            }
            current_categories = {
                str(value) for value in (
                    list(item.get('merged_category_ids') or [])
                    + list(item.get('structure') or [])
                    + [item.get('category_id')]
                ) if value
            }
            same_category_story = bool(
                not previous_categories
                or not current_categories
                or previous_categories == current_categories
            )
            same_audio_story = bool(
                previous.get('source', 'asr') == 'asr'
                and item.get('source', 'asr') == 'asr'
                and (not previous_product or not current_product or previous_product == current_product)
                and 0 <= gap <= 80
                and same_category_story
                # Price, listing and link handoffs are independent closing
                # units.  Merging one with adjacent product narration makes
                # the later absolute-end sort unable to move the real CTA.
                and not _is_pure_price_cta_segment(previous)
                and not _is_pure_price_cta_segment(item)
            )
            if same_audio_story:
                previous['src_end_ms'] = max(int(previous['src_end_ms']), int(item['src_end_ms']))
                previous['src_dur_ms'] = previous['src_end_ms'] - int(previous['src_start_ms'])
                previous['structure'] = list(dict.fromkeys(
                    list(previous.get('structure', [])) + list(item.get('structure', []))
                ))
                previous['visual_events'] = list(previous.get('visual_events', [])) + [
                    event for event in item.get('visual_events', [])
                    if event not in previous.get('visual_events', [])
                ]
                previous['merged_candidate_ids'] = list(dict.fromkeys(
                    list(previous.get('merged_candidate_ids', [previous.get('candidate_id')]))
                    + list(item.get('merged_candidate_ids', [item.get('candidate_id')]))
                ))
                previous['merged_categories'] = list(dict.fromkeys(
                    list(previous.get('merged_categories', [previous.get('category')]))
                    + list(item.get('merged_categories', [item.get('category')]))
                ))
                previous['merged_category_ids'] = list(dict.fromkeys(
                    list(previous.get('merged_category_ids', [previous.get('category_id')]))
                    + list(item.get('merged_category_ids', [item.get('category_id')]))
                ))
                previous.setdefault('boundary_adjustments', []).append('合并源时间连续的有效音频，保留内部语义边界')
                continue
        merged.append(item)

    normalized_words = [
        {
            'text': str(word.get('text') or ''),
            'start': int(word.get('start_ms', word.get('start', 0))),
            'end': int(word.get('end_ms', word.get('end', 0))),
        }
        for word in words
        if word.get('text') and int(word.get('end_ms', word.get('end', 0))) > int(word.get('start_ms', word.get('start', 0)))
    ]
    hard_starts = {int(start) for start, _end in hard_ranges}
    unstable_markers = {'反正', '然后', '但是', '所以', '因为', '其实'}
    for item in merged:
        if item.get('source', 'asr') != 'asr':
            continue
        start = int(item['src_start_ms'])
        end = int(item['src_end_ms'])
        # When a new filler block begins immediately after a short trailing
        # clause, timestamp drift can clip its final syllable.  Fall back to
        # the preceding complete clause rather than exporting half a sentence.
        if any(abs(block_start - end) <= 80 for block_start in hard_starts):
            in_range = [word for word in normalized_words if word['start'] >= start and word['start'] < end]
            marker = None
            for index in range(len(in_range) - 1, -1, -1):
                word = in_range[index]
                combined = word['text'] + (
                    in_range[index + 1]['text'] if index + 1 < len(in_range) else ''
                )
                marker_text = next(
                    (
                        value for value in unstable_markers
                        if word['text'] == value or combined == value
                    ),
                    None,
                )
                if (
                    marker_text
                    and 300 <= end - word['start'] <= 2200
                    and word['start'] - start >= 1000
                ):
                    marker = {**word, 'marker_text': marker_text}
                    break
            if marker is not None:
                item.setdefault('boundary_adjustments', []).append(
                    f"删除硬废话前不稳定尾句:{marker['marker_text']}"
                )
                end = marker['start']
        # Whisper can omit the final syllable timing.  Only the last selected
        # range may consume the small untranscribed tail of the source.
        if item is merged[-1] and 0 < audio_duration_ms - end <= 500:
            item.setdefault('boundary_adjustments', []).append('末段延伸到真实音频结束')
            end = audio_duration_ms
        item['src_end_ms'] = end
        item['src_dur_ms'] = end - start
        scoped_words = [
            word for word in normalized_words
            if word['end'] > start and word['start'] < end
        ]
        boundary_noise = item.get('asr_leading_boundary_noise') or {}
        if scoped_words and boundary_noise:
            first = scoped_words[0]
            if (
                str(first['text']) == str(boundary_noise.get('text') or '')
                and int(first['start']) == int(boundary_noise.get('start_ms', -1))
                and int(first['end']) == int(boundary_noise.get('end_ms', -1))
            ):
                scoped_words = scoped_words[1:]
        if scoped_words:
            item['text'] = ''.join(word['text'] for word in scoped_words)
            item['confirmed_text'] = item['text']
    return trim_weak_tail_after_semantic_closure(merged, words)


def apply_audio_boundary_overrides(segments, review_path, audio_duration_ms):
    """Apply model-audited, task-specific clean speech boundaries."""
    if not review_path.is_file():
        return segments
    review = json.loads(review_path.read_text(encoding='utf-8-sig'))
    rules = review.get('segments', []) if isinstance(review, dict) else []
    result = [copy.deepcopy(item) for item in segments]
    for rule in rules:
        # Automatically generated rules are fingerprinted and validated by
        # review_and_refine_audio_boundaries.  This loader is only for manual
        # or human-approved seed rules; never apply stale automatic ranges
        # before the current reviewer validates its version and fingerprint.
        if rule.get('automatic'):
            continue
        try:
            match_start = int(rule['match_src_start_ms'])
            clean_start = int(rule['clean_src_start_ms'])
            clean_end = int(rule['clean_src_end_ms'])
        except (KeyError, TypeError, ValueError):
            continue
        if clean_start < 0 or clean_end <= clean_start or clean_end > audio_duration_ms:
            continue
        item = next(
            (
                candidate for candidate in result
                if candidate.get('source', 'asr') == 'asr'
                and abs(int(candidate.get('src_start_ms', -1000000)) - match_start) <= 80
            ),
            None,
        )
        if item is None:
            continue
        item['src_start_ms'] = clean_start
        item['src_end_ms'] = clean_end
        item['src_dur_ms'] = clean_end - clean_start
        if rule.get('confirmed_text'):
            item['text'] = str(rule['confirmed_text'])
            item['confirmed_text'] = item['text']
        item['audio_boundary_review'] = {
            'match_src_start_ms': match_start,
            'model': str(rule.get('model') or review.get('model') or ''),
            'starts_mid_sentence': bool(rule.get('starts_mid_sentence', False)),
            'ends_mid_sentence': bool(rule.get('ends_mid_sentence', False)),
            'leading_residue': str(rule.get('leading_residue') or ''),
            'trailing_residue': str(rule.get('trailing_residue') or ''),
            'clean_src_start_ms': clean_start,
            'clean_src_end_ms': clean_end,
        }
        item.setdefault('boundary_adjustments', []).append(
            f'应用千问音频边界审核:{clean_start}-{clean_end}ms'
        )
    return result


_INCOMPLETE_OPENING_WORDS = {
    '的', '了', '吗', '吧', '呢', '给', '把', '和', '跟', '又', '再', '就',
}
_INCOMPLETE_TRAILING_WORDS = {
    '这', '这个', '那', '那个', '我', '你', '他', '她', '它', '我们', '你们',
    '的', '把', '给', '在', '是', '然后', '因为', '所以', '但是', '如果',
    '只要', '就', '还', '又', '再', '和', '跟', '衣', '裙', '裤',
}


def enforce_complete_asr_boundaries(
    segments, words, sentences, excluded_ranges, audio_duration_ms, max_repair_ms=6000,
):
    """Make reviewed cuts agree with real ASR word and sentence boundaries.

    The listening model may claim a cut is complete while hallucinating words
    beyond the waveform.  This final deterministic gate rebuilds text only
    from words physically inside the cut and repairs dependent starts/ends
    against Step-3 sentence boundaries.  Unrepairable half-sentences are
    dropped instead of being exported.
    """
    word_list = sorted(
        [
            {
                'text': str(word.get('text') or '').strip(),
                'start': int(word.get('start_ms', word.get('start', 0))),
                'end': int(word.get('end_ms', word.get('end', 0))),
            }
            for word in words
            if str(word.get('text') or '').strip()
            and int(word.get('end_ms', word.get('end', 0)))
            > int(word.get('start_ms', word.get('start', 0)))
        ],
        key=lambda item: (item['start'], item['end']),
    )
    sentence_list = []
    for sentence in sentences:
        try:
            sentence_start = int(sentence.get('start_ms', sentence.get('start')))
            sentence_end = int(sentence.get('end_ms', sentence.get('end')))
        except (TypeError, ValueError):
            continue
        if sentence_end > sentence_start:
            sentence_list.append({
                'start': sentence_start,
                'end': sentence_end,
                'text': str(sentence.get('text') or sentence.get('confirmed_text') or ''),
                'discard': bool(sentence.get('selection_forced_discard', False)),
            })
    blocked = [
        (int(start), int(end)) for start, end in excluded_ranges if int(end) > int(start)
    ]

    def crosses_block(start, end):
        return any(block_start < end and block_end > start for block_start, block_end in blocked)

    result = []
    for raw in segments:
        item = copy.deepcopy(raw)
        leading_boundary_noise = None
        if item.get('source', 'asr') != 'asr':
            result.append(item)
            continue
        start = max(0, int(item['src_start_ms']))
        end = min(int(audio_duration_ms), int(item['src_end_ms']))
        protected_tail = verified_acoustic_tail_extension(item)
        boundary_review = item.get('audio_boundary_review') or {}
        try:
            reviewed_clean_start_ms = int(boundary_review.get('clean_src_start_ms'))
        except (TypeError, ValueError):
            reviewed_clean_start_ms = -1
        reviewed_clean_start = bool(
            isinstance(boundary_review, dict)
            and boundary_review.get('clean')
            and boundary_review.get('semantic_complete')
            and not boundary_review.get('starts_mid_sentence')
            and not str(boundary_review.get('leading_residue') or '').strip()
            and reviewed_clean_start_ms == start
        )
        if end <= start:
            continue

        # Never leave a cut through the middle of one ASR word.
        for word in word_list:
            if word['start'] < start < word['end']:
                candidate = word['start']
                start = candidate if not crosses_block(candidate, start) else word['end']
                break
        for word in word_list:
            if word['start'] < end < word['end'] and not (
                protected_tail and protected_tail[0] < end <= protected_tail[1]
            ):
                candidate = word['end']
                end = candidate if not crosses_block(end, candidate) else word['start']
                break

        scoped = [word for word in word_list if word['start'] >= start and word['end'] <= end]
        if not scoped:
            continue

        # A boundary inside any retained Step-3 sentence is incomplete even if
        # the edge word happens to look like a valid noun or verb.  This catches
        # cuts such as "这个位置能看清楚" that omit the sentence-final "吗".
        containing_start = next(
            (
                sentence for sentence in sentence_list
                if not sentence['discard']
                and sentence['start'] < start < sentence['end']
            ),
            None,
        )
        if containing_start:
            candidate = containing_start['start']
            if start - candidate <= max_repair_ms and not crosses_block(candidate, start):
                start = candidate
                reviewed_clean_start = False
                item.setdefault('boundary_adjustments', []).append(
                    f'补齐步骤3完整句首:{start}ms'
                )
            elif reviewed_clean_start:
                # Only override an abnormally wide Step-3 sentence. If its
                # real sentence start is nearby, prefer the deterministic ASR
                # boundary so a reviewer cannot start on the second character
                # of a word such as "眨|眼".
                item.setdefault('boundary_adjustments', []).append(
                    f'保留音频审核确认的干净句首:{start}ms'
                )
            else:
                item.setdefault('boundary_adjustments', []).append('删除无法补齐句首的半句话')
                continue
        elif scoped[0]['text'].strip('，。！？、,.!? ') in _INCOMPLETE_OPENING_WORDS:
            # Whisper occasionally assigns the last 100–300 ms function word
            # of the previous utterance to the exact start timestamp of the
            # next Step-3 sentence.  The 87.mp4 CTA was a concrete example:
            # its sentence starts with "大家都知道…", while the word lattice
            # starts with a 100 ms orphan "的".  Treating that timestamp leak as
            # a genuine dependent opening deleted the whole verified sales
            # close (product facts + link CTA).
            exact_sentence = next((
                sentence for sentence in sentence_list
                if not sentence['discard'] and sentence['start'] == start
            ), None)
            expected_text = re.sub(
                r'[\s，。！？、,.!?;:；：]+', '',
                str((exact_sentence or {}).get('text') or ''),
            )
            first_text = re.sub(r'\W+', '', scoped[0]['text'])
            following_text = ''.join(
                re.sub(r'\W+', '', word['text']) for word in scoped[1:4]
            )
            orphan_duration = int(scoped[0]['end']) - int(scoped[0]['start'])
            if (
                exact_sentence
                and expected_text
                and first_text
                and not expected_text.startswith(first_text)
                and following_text
                and expected_text.startswith(following_text[:min(len(following_text), len(expected_text))])
                and orphan_duration <= 320
            ):
                # Keep the audited audio boundary so the first real phoneme is
                # never clipped. Only omit the mismatched orphan from the
                # confirmed subtitle text and semantic-completeness check.
                leading_boundary_noise = scoped[0]
                item['asr_leading_boundary_noise'] = {
                    'text': str(scoped[0]['text']),
                    'start_ms': int(scoped[0]['start']),
                    'end_ms': int(scoped[0]['end']),
                }
                item.setdefault('boundary_adjustments', []).append(
                    f'忽略ASR句界泄漏词:{scoped[0]["text"]}'
                )
            else:
                item.setdefault('boundary_adjustments', []).append('删除无步骤3句首证据的半句话')
                continue

        scoped = [word for word in word_list if word['start'] >= start and word['end'] <= end]
        trailing = scoped[-1]['text'].strip('，。！？、,.!? ') if scoped else ''
        ends_at_retained_sentence = any(
            not sentence['discard'] and sentence['end'] == end
            for sentence in sentence_list
        )
        containing_end = next(
            (
                sentence for sentence in sentence_list
                if not sentence['discard']
                and sentence['start'] < end < sentence['end']
            ),
            None,
        )
        boundary_review = item.get('audio_boundary_review') or {}
        reviewed_clean_end = bool(
            isinstance(boundary_review, dict)
            and boundary_review.get('clean')
            and boundary_review.get('semantic_complete')
            and boundary_review.get('final_word_acoustically_complete')
            and not boundary_review.get('ends_mid_sentence')
            and int(boundary_review.get('clean_src_end_ms', -1) or -1) == end
        )
        if reviewed_clean_end and _is_price_or_cta_segment(item):
            containing_end = None
            ends_at_retained_sentence = True
        if containing_end or (
            trailing in _INCOMPLETE_TRAILING_WORDS
            and not ends_at_retained_sentence
        ):
            containing = containing_end or next(
                (
                    sentence for sentence in sentence_list
                    if not sentence['discard']
                    and sentence['start'] <= scoped[-1]['start'] < sentence['end']
                    and end < sentence['end']
                ),
                None,
            )
            if containing:
                candidate = containing['end']
                if candidate - end <= max_repair_ms and not crosses_block(end, candidate):
                    end = candidate
                    item.setdefault('boundary_adjustments', []).append(
                        f'补齐步骤3完整句尾:{end}ms'
                    )
                else:
                    item.setdefault('boundary_adjustments', []).append('删除无法补齐句尾的半句话')
                    continue
            else:
                previous_sentence_ends = [
                    sentence['end'] for sentence in sentence_list
                    if not sentence['discard']
                    and start + 1000 <= sentence['end'] < end
                    and not crosses_block(sentence['end'], end)
                ]
                if previous_sentence_ends:
                    end = max(previous_sentence_ends)
                    item.setdefault('boundary_adjustments', []).append(
                        f'回退到前一完整句尾:{end}ms'
                    )
                else:
                    item.setdefault('boundary_adjustments', []).append('删除无法补齐的半句话')
                    continue

        scoped = [word for word in word_list if word['start'] >= start and word['end'] <= end]
        if not scoped or end - start < 1000:
            continue
        starts_inside_sentence = any(
            not sentence['discard'] and sentence['start'] < start < sentence['end']
            for sentence in sentence_list
        )
        ends_inside_sentence = any(
            not sentence['discard'] and sentence['start'] < end < sentence['end']
            for sentence in sentence_list
        )
        if (starts_inside_sentence and not reviewed_clean_start) or ends_inside_sentence:
            item.setdefault('boundary_adjustments', []).append('删除仍落在步骤3句内的边界')
            continue
        text_words = scoped
        if leading_boundary_noise and scoped and scoped[0] == leading_boundary_noise:
            text_words = scoped[1:]
        actual_text = ''.join(word['text'] for word in text_words)
        semantic_issues = semantic_completeness_issues(actual_text)
        if semantic_issues:
            item.setdefault('boundary_adjustments', []).append(
                '删除语义不完整片段:' + ','.join(semantic_issues)
            )
            continue
        old_text = str(item.get('confirmed_text') or item.get('text') or '')
        item['src_start_ms'] = start
        item['src_end_ms'] = end
        item['src_dur_ms'] = end - start
        item['text'] = actual_text
        item['confirmed_text'] = actual_text
        if re.sub(r'\W+', '', old_text) != re.sub(r'\W+', '', actual_text):
            item.setdefault('boundary_adjustments', []).append('确认文本回归ASR真实词时序')
        review = item.get('audio_boundary_review')
        if isinstance(review, dict):
            review['clean_src_start_ms'] = start
            review['clean_src_end_ms'] = end
            review['starts_mid_sentence'] = False
            review['ends_mid_sentence'] = False
            review['asr_boundary_guard'] = True
            review['semantic_complete'] = True
            review['semantic_issues'] = []
        item['asr_boundary_guard'] = True
        result.append(item)
    return result


def preserve_source_video_track(video_track, source_duration_ms):
    """Restore one untouched source-video track for Step 6 to edit.

    Step 4 owns narration selection and audio boundaries.  Cutting the picture
    here couples the video timeline to audio candidates and removes the finer
    semantic boundaries that Step 6 needs for visual matching.
    """
    if not video_track or not video_track.get('segments'):
        return None
    template = copy.deepcopy(video_track['segments'][0])
    rebuilt = copy.deepcopy(video_track)
    duration_us = max(1, int(source_duration_ms) * 1000)
    template['id'] = uid()
    template['source_timerange'] = {'start': 0, 'duration': duration_us}
    template['target_timerange'] = {'start': 0, 'duration': duration_us}
    template['speed'] = 1.0
    template['visible'] = True
    rebuilt['segments'] = [template]
    return rebuilt


def attach_visual_semantic_children(final_segments, selected_segments):
    """Keep pre-merge semantic slots while allowing gapless narration audio."""
    evidence_fields = (
        'candidate_id', 'category', 'text', 'product_id', 'structure',
        'visual_events', 'content_score', 'hook_score', 'visual_score',
        'selection_reason', 'score_breakdown', 'risk_flags',
        'audio_content_kind', 'content_priority', 'plan_order',
        'move_to_front', 'context_complete', 'roles', 'outfit_group_id',
        'outfit_product_ids',
    )
    originals = [copy.deepcopy(item) for item in selected_segments]
    result = [copy.deepcopy(item) for item in final_segments]
    for parent in result:
        if parent.get('source', 'asr') != 'asr':
            continue
        parent_start = int(parent['src_start_ms'])
        parent_end = int(parent['src_end_ms'])
        allowed_candidate_ids = {
            str(value) for value in (
                parent.get('merged_candidate_ids')
                or ([parent.get('candidate_id')] if parent.get('candidate_id') else [])
            )
            if value
        }
        children = []
        for selected in originals:
            if selected.get('source', 'asr') != 'asr':
                continue
            selected_candidate_id = str(selected.get('candidate_id') or '')
            if allowed_candidate_ids and selected_candidate_id not in allowed_candidate_ids:
                continue
            start = max(parent_start, int(selected['src_start_ms']))
            end = min(parent_end, int(selected['src_end_ms']))
            if end <= start:
                continue
            child = {field: copy.deepcopy(selected[field]) for field in evidence_fields if field in selected}
            child.update({
                'src_start_ms': start,
                'src_end_ms': end,
                'src_dur_ms': end - start,
            })
            children.append(child)
        if not children:
            child = {field: copy.deepcopy(parent[field]) for field in evidence_fields if field in parent}
            child.update({
                'src_start_ms': parent_start,
                'src_end_ms': parent_end,
                'src_dur_ms': parent_end - parent_start,
            })
            children = [child]
        children.sort(key=lambda item: (int(item['src_start_ms']), int(item['src_end_ms'])))
        # The final audio reviewer may extend the first/last acoustic edge. Give
        # that extra sound to the nearest semantic slot so visual coverage stays
        # continuous without changing the audio cut.
        children[0]['src_start_ms'] = parent_start
        children[-1]['src_end_ms'] = parent_end
        for index in range(len(children) - 1):
            left, right = children[index], children[index + 1]
            boundary = (int(left['src_end_ms']) + int(right['src_start_ms'])) // 2
            left['src_end_ms'] = boundary
            right['src_start_ms'] = boundary
        for child in children:
            child['src_dur_ms'] = int(child['src_end_ms']) - int(child['src_start_ms'])
        parent['semantic_children'] = children
    return result


def remove_adjacent_source_overlaps(segments, words=None):
    """Trim a reviewed acoustic extension at the next selected clip's start.

    Qwen may extend a clean tail into the following selected range. Keeping both
    source intervals would replay the same speech twice and fail the unified
    timeline gate. The following clip's already-reviewed start is authoritative.
    """
    result = [copy.deepcopy(item) for item in segments]
    for timeline_index, item in enumerate(result):
        item['_source_overlap_timeline_index'] = timeline_index
    source_order = sorted(
        result,
        key=lambda item: (int(item['src_start_ms']), int(item['src_end_ms'])),
    )
    word_list = list(words or [])
    for index in range(len(source_order) - 1):
        left, right = source_order[index], source_order[index + 1]
        if left.get('source', 'asr') != 'asr' or right.get('source', 'asr') != 'asr':
            continue
        left_start = int(left['src_start_ms'])
        left_end = int(left['src_end_ms'])
        right_start = int(right['src_start_ms'])
        if left_end <= right_start:
            continue
        if right_start - left_start < 1000:
            raise RuntimeError(
                f'相邻音频重叠无法安全消除：前段 {left_start}-{left_end}ms，'
                f'后段从 {right_start}ms 开始'
            )
        left['src_end_ms'] = right_start
        left['src_dur_ms'] = right_start - left_start
        left.setdefault('boundary_adjustments', []).append(
            f'消除相邻音频重复:{right_start}-{left_end}ms'
        )
        scoped_text = ''.join(
            str(word.get('text') or '')
            for word in word_list
            if int(word.get('start_ms', word.get('start', 0))) >= left_start
            and int(word.get('end_ms', word.get('end', 0))) <= right_start
        ).strip()
        if scoped_text:
            left['overlap_trimmed_text'] = scoped_text
        review = left.get('audio_boundary_review')
        if isinstance(review, dict):
            review['clean_src_end_ms'] = right_start
            review['acoustic_end_extended'] = False
            review['overlap_trimmed'] = True
    result = sorted(
        source_order,
        key=lambda item: int(item.pop('_source_overlap_timeline_index', 0)),
    )
    return result


def classify_sentences(sentences, dashscope_key, max_retries=2):
    import dashscope
    from dashscope import Generation
    dashscope.api_key = dashscope_key
    numbered = [f"{i} | {s['text']}" for i, s in enumerate(sentences)]
    prompt = f"""请将以下每句话分类到 5 个范畴之一：

【范畴定义 — 按视频顺序排列】
- 爆点（第1段，最多2条）：品质背书、稀缺感、原版供应链、复刻工艺、品牌历史、做了多少年
- 痛点（第2段，最多1条）：价格落差、稀缺焦虑、品质对比、限量版太贵、买不起
- 展示衣服（第3段，最多4条）：面料、制衣工艺、版型、细节、材质描述、刺绣、做工
- 金句（第4段，最多1条）：名人名言、价值观输出、认同感、品质金句、人生道理（必选目标；原素材没有时允许缺失）
- 价格（第5段，最多1条）：当前推荐商品的真实上车价、具体价格数字，最好以"上链接"或"上车"结尾
- 废话：不属于以上任何范畴，丢弃

【重要说明】
- "原版工艺/复刻工艺/做了X年"属于"爆点"；普通"面料工艺/做工工艺"属于"展示衣服"
- "版型/做工/面料/刺绣/冰丝/材质/细节"统一归"展示衣服"
- 只有明确提到具体价格金额（如xxx元/xxx块钱/开个xxx）才是"价格"
- 价格类优先选带"上链接""上车""开个"的句子

【句子列表】
{chr(10).join(numbered)}

请严格按以下格式输出，每行一条，不要添加任何解释：
句子ID|范畴"""

    for attempt in range(max_retries + 1):
        try:
            from live_clip_agent.model_runtime import role_model
            resp = Generation.call(
                model=role_model('segment_classification', 'qwen-plus'),
                messages=[{'role': 'user', 'content': prompt}],
                result_format='message',
                **dashscope_request_options(),
            )
            if resp.status_code != 200:
                print(f' 分类API失败 (尝试 {attempt+1}): {resp.status_code}')
                if attempt < max_retries: continue
                return None
            text = resp.output.choices[0].message.content.strip()
            classifications = []
            for line in text.split('\n'):
                line = line.strip()
                if not line: continue
                m = re.match(r'^(\d+)\s*[|:\u3000]\s*(.+?)\s*[\u2713\u2714]*\s*$', line)
                if m:
                    idx, cat_raw = int(m.group(1)), m.group(2).strip()
                    for vc in ['爆点', '痛点', '展示衣服', '金句', '价格', '废话']:
                        if vc in cat_raw: classifications.append((idx, vc)); break
                    else:
                        if '爆' in cat_raw and '点' in cat_raw: classifications.append((idx, '爆点'))
                        elif '痛' in cat_raw: classifications.append((idx, '痛点'))
                        elif '展示' in cat_raw or '衣服' in cat_raw or '服装' in cat_raw: classifications.append((idx, '展示衣服'))
                        elif '金句' in cat_raw or '金' in cat_raw: classifications.append((idx, '金句'))
                        elif '价格' in cat_raw or '价' in cat_raw: classifications.append((idx, '价格'))
                        else: classifications.append((idx, '废话'))
            if len(classifications) >= len(sentences) * 0.7:
                # 修正：爆点中带衣服细节改判展示衣服
                corrected = []
                for idx, cat in classifications:
                    if cat == '爆点':
                        t = sentences[idx]['text']
                        dkw = ['面料','冰丝','刺绣','版型','材质','细节','工艺','做工','走线',
                               '剪裁','设计','手感','质感','柔软','透气','西服','套装','大版',
                               'boyfriend','男朋友','衣服','上衣','裙子','裤子','T恤','马甲','衬衫']
                        if any(k in t for k in dkw):
                            corrected.append((idx, '展示衣服'))
                            continue
                    if cat == '废话':
                        t = sentences[idx]['text']
                        if '太美' in t or '太漂亮' in t:
                            corrected.append((idx, '爆点'))
                            continue
                    if cat == '爆点':
                        t = sentences[idx]['text']
                        if any(k in t for k in ['南沙港','中检仓','仓库','货源','终点站','工厂']):
                            corrected.append((idx, '废话'))
                            continue
                    corrected.append((idx, cat))
                classifications = corrected
                print(f' AI分类成功: {len(classifications)}/{len(sentences)} 条')
                return classifications
            else:
                print(f' 分类不完整 ({len(classifications)}/{len(sentences)}), 重试...')
                if attempt < max_retries: continue
        except Exception as e:
            print(f' 分类异常 (尝试 {attempt+1}): {e}')
            if attempt < max_retries: continue
    return None

def fallback_classify(sentences):
    cls = []
    for i, s in enumerate(sentences):
        t = s['text']; cat = '废话'
        if any(k in t for k in ['面料','冰丝','刺绣','版型','材质','细节','工艺','做工','走线','剪裁','设计','手感','质感','柔软','透气']): cat = '展示衣服'
        elif any(k in t for k in ['复购','真本事','品质不错','相当不错','才是','才是真']): cat = '金句'
        elif any(k in t for k in ['开个','块钱','就行','上车','上链接','只要','只需','元','块']): cat = '价格'
        elif any(k in t for k in ['限量','三万多','买不起','太贵','几千','几万','差距','不值']): cat = '痛点'
        elif any(k in t for k in ['原版','供应链','复刻','定制','独有','大师']): cat = '爆点'
        # 太美改为爆点
        if '太美' in t or '太漂亮' in t:
            if cat == '废话' or cat == '价格':
                cat = '爆点'
        # 南沙港/中检仓/仓库/货源类 -> 废话
        if any(k in t for k in ['南沙港','中检仓','仓库','货源','终点站','工厂']):
            cat = '废话'
        cls.append((i, cat))
    return cls

def get_audio_duration_ms(fp):
    try:
        r = subprocess.run(['ffprobe', '-v', 'quiet', '-show_entries', 'format=duration', '-of', 'csv=p=0', str(fp)], capture_output=True, text=True, timeout=10)
        return int(float(r.stdout.strip()) * 1000) if r.stdout.strip() else 0
    except: return 0

def categorize_price_sentences(grouped, sentences):
    price_idxs = grouped.get('价格', [])
    if not price_idxs: return
    best = [idx for idx in price_idxs if idx < len(sentences) and sentences[idx]['text'].rstrip('。！？.!?， ').endswith(('上链接','上车'))]
    other = [idx for idx in price_idxs if idx < len(sentences) and idx not in best]
    chosen = best[:1] if best else other[:1]
    grouped['价格'] = chosen
    if best: print(f' 价格: 优先选 "{sentences[chosen[0]]["text"][:30]}"')
    if best and other: print(f' 价格: 丢弃 {len(other)} 条非"上链接/上车"')



FALLBACK_BAODIAN_KW = ['做了','多年','品质','保证','正品','原创','独家','源头','实力','专业','口碑','信任','老牌','历史','背书','十几年','几十年','一直','坚持','专注']
FALLBACK_JINJU_KW = ['人生','道理','认同','生活','选择','值得','相信','坚持','努力','喜欢','态度','价值观','感悟','体会','品味','格调','优雅','自信','气质','高级','好看','时尚','品质','需要','实用','耐穿','经典','百搭','舒服','自在','大方','魅力','动人','好搭']

def smart_fallback_from_discarded(discarded, sentences, category):
    """从被丢弃的废话句子中按内容匹配最佳候选"""
    keywords = FALLBACK_BAODIAN_KW if category == '爆点' else FALLBACK_JINJU_KW
    scored = []
    for idx in discarded:
        if idx >= len(sentences): continue
        t = sentences[idx]['text']
        score = sum(1 for k in keywords if k in t)
        if score > 0:
            scored.append((score, idx))
    scored.sort(key=lambda x: -x[0])
    if scored:
        best_idx = scored[0][1]
        print(f' {category}: 从原视频内容匹配到 "{sentences[best_idx]["text"][:40]}" (匹配{scored[0][0]}个关键词)')
        return best_idx
    return None

def enforce_limits_and_fallback(grouped, sentences, asr_source_audio, pre_duration_ms=0, discarded=None):
    """旧命令兼容路径只做确定性限制，不再使用外部或随机兜底。"""
    categorize_price_sentences(grouped, sentences)
    for cat in ['爆点','痛点','展示衣服','金句']:
        mx = {'爆点': 1, '痛点': 1, '展示衣服': 20, '金句': 1}.get(cat, 99)
        cur = grouped[cat]
        if len(cur) > mx:
            grouped[cat] = cur[:mx]
            print(f' {cat}: 超出上限 {mx}，丢弃 {len(cur)-mx} 条 -> 保留 {len(grouped[cat])} 条')
        if cat == '爆点' and len(grouped[cat]) == 0:
            if discarded is not None:
                best_idx = smart_fallback_from_discarded(discarded, sentences, '爆点')
                if best_idx is not None:
                    grouped[cat] = [best_idx]
                    try: discarded.remove(best_idx)
                    except: pass
                    continue
    # 金句判定：移到排序后用实际总时长，这里不处理
    return grouped

def build_ordered_segments(grouped, sentences):
    order = ['爆点','痛点','展示衣服','金句','价格']
    ordered = []
    for cat in order:
        for idx in grouped.get(cat, []):
            if idx >= len(sentences): continue
            s = sentences[idx]
            ordered.append({'category': cat, 'text': s['text'], 'src_start_ms': s['start'], 'src_end_ms': s['end'], 'src_dur_ms': s['end'] - s['start'], 'source': 'asr', 'file': None})
        for fp in grouped.get(f'_{cat}_fallback', []):
            dur_ms = get_audio_duration_ms(fp)
            ordered.append({'category': cat, 'text': f'[素材库] {fp.stem}', 'src_start_ms': 0, 'src_end_ms': dur_ms, 'src_dur_ms': dur_ms, 'source': 'file', 'file': str(fp)})
    return ordered

def main(dp_str):
    dp = Path(dp_str)
    dc_path = dp / 'draft_content.json'
    asr_path = dp / 'asr_result.json'
    audio_src = dp / 'audio.mp3'
    if not dc_path.exists() or not asr_path.exists() or not audio_src.exists():
        print('缺少必要文件'); return False

    with open(dc_path, encoding='utf-8') as f: draft = json.load(f)
    with open(asr_path, encoding='utf-8') as f: asr = json.load(f)
    # 步骤3会把“经验救回/连续语义”的短句软保留到候选池里；步骤4在这里再合并短句，
    # 只把真正需要删除的垃圾碎片挡在后面。
    # Step 3's whitelist is advisory: retain the complete corrected transcript
    # here and let Step 4 rank commercially useful speech. Explicit policy
    # barriers are still removed below.
    sentences = asr.get('sentences') or asr.get('selection_sentences', [])
    if not sentences: print('ASR 空'); return False

    # 铁律15：不制造独立 <1s 微片段；步骤3已确认的连续产品语义并入相邻句。
    before = len(sentences)
    sentences, merged_short_count, dropped_short = merge_short_selected_sentences(
        sentences, 1000
    )
    after = len(sentences)
    if merged_short_count or dropped_short:
        print(
            f'处理 <1s 段: {before} -> {after}（并入相邻有效语义 '
            f'{merged_short_count} 条，孤立丢弃 {len(dropped_short)} 条）'
        )
    if not sentences: print('ASR 过滤后为空'); return False

    analysis_sentences, hard_excluded_ranges = (
        prepare_selection_barriers(asr, sentences)
        if asr.get('analysis')
        else (sentences, [])
    )
    skill_path = os.environ.get('LIVE_CLIP_SKILL', '')
    reuse_reviewed = os.environ.get('LIVE_CLIP_REUSE_STEP4_SEGMENTS', '').strip().lower() in {
        '1', 'true', 'yes', 'on'
    }
    if skill_path and not reuse_reviewed:
        try:
            pool_skill = load_skill(skill_path)
            if (pool_skill.get('content_policy') or {}).get(
                'listen_full_audio_before_selection', True
            ):
                analysis_sentences, pool_review = review_full_audio_sentence_pool(
                    audio_src, analysis_sentences, dp
                )
                approved_count = sum(
                    bool((item.get('full_audio_pool_review') or {}).get('approved_for_selection_pool'))
                    for item in analysis_sentences
                )
                print(
                    f'  全量试听分类池：试听 {len(pool_review.get("items", []))} 段，'
                    f'有效候选 {approved_count} 段；完成后才进入分类选择',
                    flush=True,
                )
                hard_excluded_ranges = [
                    (int(item.get('start', 0)), int(item.get('end', 0)))
                    for item in analysis_sentences
                    if item.get('selection_forced_discard')
                    and int(item.get('end', 0)) > int(item.get('start', 0))
                ]
        except ContractError:
            raise
        except Exception as exc:
            raise ContractError(f'步骤4全量试听分类失败:{exc}') from exc
    planning_sentences = [
        sentence for sentence in analysis_sentences
        if not sentence.get('selection_forced_discard')
    ]

    active_skill = None
    reselection_context = {}
    reselection_context_path = os.environ.get('LIVE_CLIP_RESELECTION_CONTEXT', '').strip()
    if reselection_context_path and Path(reselection_context_path).is_file():
        try:
            reselection_context = json.loads(Path(reselection_context_path).read_text(encoding='utf-8'))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            print(f'补选上下文读取失败，忽略保留片段：{exc}', flush=True)
            reselection_context = {}
    # Surface the supervisor's bounded recovery stage in the child-step log.
    # The plan is informational here: Skill quality gates remain authoritative.
    recovery_plan = {}
    recovery_plan_path = os.environ.get('LIVE_CLIP_RECOVERY_PLAN', '').strip()
    if recovery_plan_path and Path(recovery_plan_path).is_file():
        try:
            recovery_plan = json.loads(Path(recovery_plan_path).read_text(encoding='utf-8'))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            print(f'自主恢复计划读取失败，继续标准校验：{exc}', flush=True)
            recovery_plan = {}
    if isinstance(recovery_plan, dict) and recovery_plan:
        print(
            '自主恢复闭环：'
            f'判断={recovery_plan.get("failure_code", "unknown")}；'
            f'恢复={recovery_plan.get("strategy", "standard_rerun")}；'
            f'验证={recovery_plan.get("verify", "quality_gate")}；'
            f'阶段={recovery_plan.get("stage_index", 0)}',
            flush=True,
        )
    recovery_mode = os.environ.get('LIVE_CLIP_STEP4_RECOVERY_MODE', '').strip().lower()
    if recovery_mode:
        print('Step4 recovery mode:', recovery_mode, flush=True)
        """
        print(f'姝ラ4鍥炴敹妯″紡锛歿recovery_mode}锛屽皢鎹㈢敤鍊欓€夊苟澶囨敤杈圭晫', flush=True)
        """
    preserved_items = [
        item for item in (reselection_context.get('preserved_items') or [])
        if isinstance(item, dict) and item.get('src_start_ms') is not None and item.get('src_end_ms') is not None
    ]
    excluded_audio_ranges = reselection_context.get('excluded_audio_ranges_ms') or []
    include_all_useful_audio = bool(reselection_context.get('include_all_useful_audio'))
    reviewed_path = dp / 'step4_segments.json'
    if reuse_reviewed and reviewed_path.is_file():
        reviewed = json.loads(reviewed_path.read_text(encoding='utf-8'))
        segs = [
            {
                **item,
                'src_start_ms': int(item['src_start_ms']),
                'src_end_ms': int(item['src_end_ms']),
                'src_dur_ms': int(item['src_end_ms']) - int(item['src_start_ms']),
                'source': item.get('source', 'asr'),
                'file': item.get('file'),
            }
            for item in reviewed
            if item.get('src_start_ms') is not None and item.get('src_end_ms') is not None
        ]
        print(f'复用人工已审核步骤4选段：{len(segs)} 段（仅重新闭合边界）')
        # Reuse skips expensive candidate analysis, not the Skill contract.
        # Keep duration/category/order policies active during the cached rerun.
        if skill_path:
            try:
                active_skill = load_skill(skill_path)
            except ContractError as exc:
                print(f'Skill 读取失败：{exc}')
                return False
    elif skill_path:
        try:
            skill = load_skill(skill_path)
            active_skill = skill
            if recovery_mode == 'relaxed_required_audio':
                active_skill = copy.deepcopy(active_skill)
                boundary_policy = active_skill.setdefault('selection', {}).setdefault(
                    'audio_boundary_review', {}
                )
                boundary_policy['max_start_shift_ms'] = max(
                    int(boundary_policy.get('max_start_shift_ms', 6000) or 6000), 10000
                )
                boundary_policy['max_end_backtrack_ms'] = max(
                    int(boundary_policy.get('max_end_backtrack_ms', 6000) or 6000), 10000
                )
                boundary_policy['max_end_extension_ms'] = max(
                    int(boundary_policy.get('max_end_extension_ms', 6000) or 6000), 10000
                )
            if (
                skill.get('selection', {}).get('product_demo_only')
                and not skill.get('selection', {}).get('enforce_clothing_display_only')
            ):
                os.environ['LIVE_CLIP_PRODUCT_DEMO_ONLY'] = '1'
            vision_path = dp / 'vision_events.json'
            hotwords_path = dp / 'hotwords.json'
            vision = json.loads(vision_path.read_text(encoding='utf-8')) if vision_path.is_file() else None
            hotwords = json.loads(hotwords_path.read_text(encoding='utf-8')) if hotwords_path.is_file() else None
            source_video = next((path for path in dp.iterdir() if path.is_file() and path.suffix.lower() in ('.mp4', '.mkv', '.mov', '.avi', '.flv') and path.name.lower() != 'video_only.mp4'), None)
            if source_video is None:
                fallback_video = dp / 'video_only.mp4'
                source_video = fallback_video if fallback_video.is_file() else None
            filtered_asr = dict(asr)
            filtered_asr['sentences'] = planning_sentences
            # Persist analysis beside the desktop task so the web review API
            # can load the same candidates that drove this edit. The Jianying
            # draft remains reserved for timeline/media mutations.
            task_work = Path(os.environ.get('LIVE_CLIP_TASK_WORK_DIR', str(dp))).expanduser().resolve()
            feedback_db = Path(
                os.environ.get('LIVE_CLIP_FEEDBACK_DB', str(task_work.parent / 'knowledge.db'))
            ).expanduser().resolve()
            session_id = os.environ.get('LIVE_CLIP_SESSION_ID', task_work.parent.name)
            preserved_coverage = set()
            for preserved in preserved_items:
                preserved_segment = preserved.get('segment') or {}
                for value in (
                    list(preserved_segment.get('structure') or [])
                    + list(preserved_segment.get('merged_category_ids') or [])
                    + list(preserved_segment.get('merged_categories') or [])
                    + [preserved_segment.get('category_id'), preserved_segment.get('category')]
                    + [preserved.get('category')]
                ):
                    if value:
                        preserved_coverage.add(str(value))
            selected, artifacts = analyze_for_selection(
                filtered_asr, skill, task_work, vision=vision, hotwords=hotwords,
                classifier=classify_with_qwen, video=source_video,
                feedback_db=feedback_db, session_id=session_id,
                skill_id=skill.get('skill_id'),
                excluded_audio_ranges_ms=excluded_audio_ranges,
                recovery_mode=recovery_mode or None,
                supplement_only=bool(preserved_items and not include_all_useful_audio),
                satisfied_categories=(
                    preserved_coverage
                    | {
                        str(category.get('id') or '')
                        for category in (skill.get('categories') or [])
                        if category.get('id')
                    }
                    if include_all_useful_audio
                    else (preserved_coverage or None)
                ),
            )
            if include_all_useful_audio:
                selected = build_all_useful_audio_segments(planning_sentences, hard_excluded_ranges)
                if not selected:
                    print('全量有效音频模式未找到通过步骤3有效性过滤的音频', flush=True)
                    return False
        except ContractError as exc:
            print(f'Skill 选片失败：{exc}')
            return False
        segs = [
            {
                **item,
                'src_dur_ms': item['src_end_ms'] - item['src_start_ms'],
                'source': 'asr',
                'file': None,
            }
            for item in selected
        ]
        if preserved_items:
            preserved_ranges = [
                (int(item['src_start_ms']), int(item['src_end_ms']))
                for item in preserved_items
            ]
            new_segs = [
                item for item in segs
                if not any(
                    max(int(item['src_start_ms']), start) < min(int(item['src_end_ms']), end)
                    for start, end in preserved_ranges
                )
            ]
            for item in new_segs:
                # These were freshly selected after excluding the ranges that
                # the reviewer kept. Keep them visible in the next review even
                # when a complete supplemental unit is shorter than the normal
                # standalone floor; the human reviewer makes the final call.
                item['review_supplement'] = True
            preserved_segs = []
            for item in preserved_items:
                segment = dict(item.get('segment') or {})
                segment.update({
                    'category': item.get('category') or segment.get('category') or '人工保留',
                    'text': item.get('text') or item.get('subtitle_text') or segment.get('text') or '',
                    'src_start_ms': int(item['src_start_ms']),
                    'src_end_ms': int(item['src_end_ms']),
                    'src_dur_ms': int(item['src_end_ms']) - int(item['src_start_ms']),
                    'source': 'asr',
                    'file': None,
                    'human_review_item_id': str(item.get('item_id') or ''),
                    'human_preserved': True,
                    'human_visual_sequence': copy.deepcopy(item.get('visual_sequence') or []),
                    'subtitle_text': item.get('subtitle_text') or item.get('text') or '',
                })
                preserved_segs.append(segment)
            segs = preserved_segs + new_segs
            print(
                f'人工保留 {len(preserved_segs)} 段，补选新增 {len(new_segs)} 段；'
                '已排除与保留音频重叠的候选',
                flush=True,
            )
        print(f'\nSkill {skill["skill_id"]}@{skill["version"]} 选出 {len(segs)} 段')
        if recovery_mode and active_skill:
            ranked_candidates = []
            ranked_path = task_work / 'ranked_candidates.json'
            try:
                ranked_payload = json.loads(ranked_path.read_text(encoding='utf-8'))
                ranked_candidates = list(ranked_payload.get('candidates') or [])
            except (OSError, UnicodeError, json.JSONDecodeError):
                ranked_candidates = []
            before_recovery = len(segs)
            segs = recovery_required_audio_segments(
                segs, ranked_candidates, active_skill, recovery_mode
            )
            if len(segs) != before_recovery:
                segs.sort(key=lambda item: (
                    int(item.get('src_start_ms', 0) or 0),
                    int(item.get('src_end_ms', 0) or 0),
                ))
    else:
        key = os.environ.get('DASHSCOPE_API_KEY', '')
        cls = classify_sentences(sentences, key) if key else fallback_classify(sentences)
        if not cls:
            cls = fallback_classify(sentences)

        cat_order = ['爆点','痛点','展示衣服','金句','价格']
        grouped = {c: [] for c in cat_order}
        discarded = []
        for idx, cat in cls:
            if idx >= len(sentences): continue
            (grouped[cat] if cat in grouped else discarded).append(idx)

        print('\n分类结果:')
        for cat in cat_order:
            print(f' 【{cat}】: {len(grouped[cat])}')
            for idx in grouped[cat]:
                s = sentences[idx]
                print(f'   {idx}: {s["text"][:40]} ({s["end"]-s["start"]:.0f}ms)')

        grouped = enforce_limits_and_fallback(grouped, sentences, str(audio_src), discarded=discarded)
        segs = build_ordered_segments(grouped, sentences)

        # 旧命令只允许从原直播内容确定性补齐，无法补齐时后续直接失败。
        if segs:
            actual_dur_ms = sum(s['src_dur_ms'] for s in segs)
            has_jinju = any(s['category'] == '金句' for s in segs)
            if actual_dur_ms / 1000 < 15 and not has_jinju:
                best_idx = smart_fallback_from_discarded(discarded, sentences, '金句')
                if best_idx is not None:
                    s = sentences[best_idx]
                    segs.append({'category': '金句', 'text': s['text'], 'src_start_ms': s['start'], 'src_end_ms': s['end'], 'src_dur_ms': s['end'] - s['start'], 'source': 'asr', 'file': None})

    if not segs: print('无可用段落'); return False
    human_locked_ranges = capture_human_locked_ranges(segs)
    if include_all_useful_audio:
        segs.sort(key=lambda item: (int(item['src_start_ms']), int(item['src_end_ms'])))
        for plan_order, item in enumerate(segs):
            item['plan_order'] = plan_order
    if reuse_reviewed:
        # A cached plan already contains the approved semantic continuations.
        # Re-extending those ranges can recreate a parent sentence once for
        # every speech-only child and make the cached clips overlap. Keep the
        # chosen ranges stable and run only the boundary-closing transforms.
        print('  已锁定缓存选段，不重新扩展语义或重新排序', flush=True)
    else:
        segs = extend_selected_semantic_continuations(
            segs,
            planning_sentences,
            asr.get('analysis', []),
        )
    if not reuse_reviewed and active_skill:
        top_up_goal_ms = duration_top_up_goal_ms(active_skill)
        minimum_segment_ms = int(
            active_skill.get('selection', {}).get('min_segment_ms', 0) or 0
        )
        before_topup = len(segs)
        supplement_sentences = [
            sentence for sentence in planning_sentences
            if not any(
                max(int(sentence.get('start', 0)), int(start))
                < min(int(sentence.get('end', 0)), int(end))
                for start, end in preserved_ranges
            )
        ] if preserved_items else planning_sentences
        segs = top_up_with_step3_valid_sentences(
            segs,
            supplement_sentences,
            asr.get('analysis', []),
            top_up_goal_ms,
            minimum_segment_ms,
            content_policy=active_skill.get('content_policy', {}),
            maximum_ms=int(
                float(active_skill.get('duration', {}).get('max_seconds', 0)) * 1000
            ),
        )
        if len(segs) > before_topup:
            print(
                f'  时长补齐：新增 {len(segs) - before_topup} 个步骤3已通过的完整句，'
                '未重新引入废话',
                flush=True,
            )
        full_audio_classification_active = bool(
            active_skill.get('content_policy', {}).get(
                'listen_full_audio_before_selection', False
            )
        )
        segs, product_review_reserves = (
            (segs, []) if full_audio_classification_active
            else add_step3_product_review_reserves(
                segs, asr.get('analysis', []), active_skill
            )
        )
        if product_review_reserves:
            print(
                f'  商品讲解试听后备：新增 {len(product_review_reserves)} 段，'
                '全部先过音频边界审核再决定是否保留',
                flush=True,
            )
    if active_skill and active_skill.get('content_policy', {}).get(
        'listen_full_audio_before_selection', False
    ):
        segs, duplicate_product_claims = deduplicate_repeated_product_claims(segs)
        if duplicate_product_claims:
            print(
                f'  同卖点择优：删除 {len(duplicate_product_claims)} 段重复商品讲解，'
                '保留信息更丰富且切口更完整的版本',
                flush=True,
            )
    reuse_seed_waveform_cuts = bool(
        reuse_reviewed and segs and all(
            int((seg.get('waveform_boundary_review') or {}).get('clean_votes', 0) or 0)
            >= int((seg.get('waveform_boundary_review') or {}).get('required_votes', 2) or 2)
            for seg in segs
        )
    )
    if not reuse_seed_waveform_cuts:
        segs = split_segments_at_excluded_ranges(segs, hard_excluded_ranges)
    hotwords_path = dp / 'hotwords.json'
    boundary_hotwords = (
        json.loads(hotwords_path.read_text(encoding='utf-8'))
        if hotwords_path.is_file()
        else None
    )
    audio_duration_ms = probe_duration_ms(audio_src)
    if not reuse_seed_waveform_cuts:
        segs = close_selected_boundaries(
            segs,
            asr.get('words', []),
            hotwords=boundary_hotwords,
        )
        segs = polish_semantic_audio_ranges(
            segs,
            asr.get('words', []),
            hard_excluded_ranges,
            audio_duration_ms,
        )
    speech_only_mode = speech_only_timeline_enabled()
    if not reuse_seed_waveform_cuts:
        segs = apply_audio_boundary_overrides(
            segs,
            dp / 'step4_audio_boundary_overrides.json',
            audio_duration_ms,
        )
    # Selection/ranking can temporarily leave overlapping category candidates.
    # Resolve those first, then merge source-contiguous valid speech back into
    # one audio range.  The listener must audit the *actual exported edits*,
    # not a larger pre-deduplication candidate that will later be cut again.
    if not reuse_seed_waveform_cuts:
        segs = remove_adjacent_source_overlaps(segs, asr.get('words', []))
        segs = polish_semantic_audio_ranges(
            segs,
            asr.get('words', []),
            hard_excluded_ranges,
            audio_duration_ms,
        )
    visual_semantic_sources = copy.deepcopy(segs)
    review_policy = (
        active_skill.get('selection', {}).get('audio_boundary_review', {})
        if active_skill
        else {}
    )
    if review_policy.get('enabled') and not reuse_reviewed:
        print('  千问音频边界审核：逐段检查每个实际跳剪出口的完整收口...', flush=True)
        pre_review_count = len(segs)
        segs = review_and_refine_audio_boundaries(
            audio_src,
            segs,
            asr.get('words', []),
            analysis_sentences,
            hard_excluded_ranges,
            dp / 'step4_audio_boundary_overrides.json',
            audio_duration_ms=audio_duration_ms,
            # Six seconds is the minimum recovery window even for older task
            # snapshots, so failed jobs can resume directly from step 4.
            # Twelve trials cover the selected word tail plus two earlier
            # sentence endings and their short acoustic release windows.
            # Beyond that, fall back to a Step-3-approved complete sentence
            # instead of repeatedly asking the listening model about nearly
            # identical cuts.
            max_trials_per_segment=min(
                12, max(6, int(review_policy.get('max_trials_per_segment', 12)))
            ),
            max_start_shift_ms=max(
                6000, int(review_policy.get('max_start_shift_ms', 6000))
            ),
            max_end_backtrack_ms=max(
                6000, int(review_policy.get('max_end_backtrack_ms', 6000))
            ),
            max_end_extension_ms=max(
                6000, int(review_policy.get('max_end_extension_ms', 6000))
            ),
            # 边界搜索只修复语义切点，不拥有删除已选内容的权限。
            drop_unrecoverable_segments=False,
            strict=bool(review_policy.get('strict', True)),
        )
        segs = restore_listened_clean_unit_boundaries(segs, audio_duration_ms)
        if len(segs) < pre_review_count:
            print(
                f'  已删除 {pre_review_count - len(segs)} 个在 6 秒窗口和 12 次试听后仍无干净切口的候选',
                flush=True,
            )
        if active_skill:
            missing_required = [
                str(category.get('label') or category.get('id'))
                for category in active_skill.get('categories', [])
                if category.get('required') and not any(
                    segment_covers_category(seg, category) for seg in segs
                )
            ]
            if missing_required:
                if allows_missing_required_category_fallback(active_skill):
                    mark_missing_required_category_fallback(
                        segs,
                        missing_required,
                        '删除无干净切口候选后缺少 Skill 必需类别',
                    )
                else:
                    raise ContractError(
                        '删除无干净切口候选后缺少 Skill 必需类别：'
                        + '、'.join(missing_required)
                    )
            minimum_ms = int(float(active_skill.get('duration', {}).get('min_seconds', 0)) * 1000)
            reviewed_duration_ms = sum(int(seg.get('src_dur_ms', 0)) for seg in segs)
            if minimum_ms and reviewed_duration_ms < minimum_ms:
                shortfall_ms = minimum_ms - reviewed_duration_ms
                print(
                    f'  严格内容已耗尽：成片比 Skill 最低时长短 {shortfall_ms}ms；'
                    '保留短片，禁止用废话凑时长',
                    flush=True,
                )
                for seg in segs:
                    seg['duration_shortfall_ms'] = shortfall_ms
        # Boundary review is allowed to refine cuts, but not to erase Step-3
        # approved speech when the resulting plan is short.  Visual evidence
        # is ranking evidence only in this recovery path.
        allow_clean_short = bool(
            active_skill
            and active_skill.get('content_policy', {}).get(
                'allow_short_when_clean_product_insufficient', False
            )
        )
        if active_skill and not allow_clean_short:
            minimum_ms = duration_top_up_goal_ms(active_skill)
            maximum_ms = int(float(active_skill.get('duration', {}).get('max_seconds', 0)) * 1000)
            before_restore = len(segs)
            segs = restore_step3_approved_ranges_when_short(
                segs,
                planning_sentences,
                asr.get('analysis', []),
                minimum_ms,
                maximum_ms,
                hard_excluded_ranges,
            )
            if len(segs) > before_restore:
                print(
                    f'  步骤3有效句恢复：新增 {len(segs) - before_restore} 段；'
                    '步骤4视觉/边界审核不得删除已确认商品口播',
                    flush=True,
                )
        # The model checks whether a cut sounds complete, but can still prefer
        # a generic live-room afterthought over the stronger semantic close.
        # Reapply the deterministic word-level closing rule after its decision.
        segs = trim_weak_tail_after_semantic_closure(segs, asr.get('words', []))
    # The reviewer may expand a range across Step-3 filler or claim a cut is
    # complete while its transcript contains speech outside the actual range.
    # Reapply the policy barriers, then require real ASR sentence closure.
    reuse_fixed_waveform_cuts = bool(
        reuse_reviewed and segs and all(
            int((seg.get('waveform_boundary_review') or {}).get('clean_votes', 0) or 0)
            >= int((seg.get('waveform_boundary_review') or {}).get('required_votes', 2) or 2)
            for seg in segs
        )
    )
    if not reuse_fixed_waveform_cuts:
        segs = split_segments_at_excluded_ranges(segs, hard_excluded_ranges)
        segs = enforce_complete_asr_boundaries(
            segs,
            asr.get('words', []),
            analysis_sentences,
            hard_excluded_ranges,
            audio_duration_ms,
        )
    # The boundary reviewer now follows the real end of the final phoneme
    # across a narrowly bounded ASR timestamp error.  Do not time-stretch the
    # last word: a clean source cut sounds more natural and remains auditable.
    for seg in segs:
        seg.pop('final_word_tail_repair', None)
    if not reuse_fixed_waveform_cuts:
        segs = remove_adjacent_source_overlaps(segs, asr.get('words', []))
    # An acoustic extension may meet the next selected range exactly. Restore
    # that source-contiguous narration to one clip so no internal word boundary
    # is re-encoded, faded, or exposed as an edit point.
    if not reuse_fixed_waveform_cuts:
        segs = polish_semantic_audio_ranges(
            segs,
            asr.get('words', []),
            hard_excluded_ranges,
            audio_duration_ms,
        )
    segs = reclassify_expanded_segments_from_step3(
        segs,
        asr.get('analysis', []),
    )
    segs, dropped_dirty_price = clean_price_cta_starts_from_step3(
        segs,
        asr.get('analysis', []),
    )
    if dropped_dirty_price:
        print(
            f'  价格干净起点：删除 {len(dropped_dirty_price)} 个没有明确成交锚点的价格残句',
            flush=True,
        )
    if active_skill:
        segs, product_shortfall_ms = audit_clean_product_detail_target(
            segs, active_skill
        )
        if product_shortfall_ms:
            print(
                f'  干净商品讲解不足目标 {product_shortfall_ms}ms：保留较短成片，'
                '不补回未经边界复核的步骤3片段',
                flush=True,
            )
    segs = trim_dangling_tail_before_discarded_cta(
        segs,
        asr.get('words', []),
    )
    if speech_only_mode:
        # This is deliberately the final source-boundary transform. Running it
        # before the listening reviewer lets the reviewer expand individual
        # speech islands back to the same parent sentence and creates overlaps.
        before_speech_only_ms = sum(int(seg.get('src_dur_ms', 0)) for seg in segs)
        reuse_waveform_cuts = bool(
            reuse_reviewed and segs
            and all(seg.get('waveform_end_low_energy') for seg in segs)
        )
        if not reuse_waveform_cuts:
            max_internal_silence_ms = int(
                os.environ.get('LIVE_CLIP_MAX_INTERNAL_SILENCE_MS', '800') or 800
            )
            segs = compact_segments_to_spoken_ranges(
                segs,
                asr.get('words', []),
                sentences=analysis_sentences,
                max_internal_silence_ms=max_internal_silence_ms,
            )
            segs = add_spoken_fragment_acoustic_handles(
                segs,
                asr.get('words', []),
                audio_duration_ms,
                lead_ms=int(os.environ.get('LIVE_CLIP_SPEECH_ACOUSTIC_LEAD_MS', '40') or 40),
                release_ms=int(os.environ.get('LIVE_CLIP_SPEECH_ACOUSTIC_RELEASE_MS', '120') or 120),
            )
            segs = snap_final_speech_to_low_energy_cut(
                audio_src, segs, asr.get('words', [])
            )
        else:
            print('  已复用波形切点，跳过二次纯口播压缩和扩边', flush=True)
        waveform_reviewed = []
        waveform_needs_review = []
        waveform_review_dir = dp / '_step4_waveform_boundary_review'
        waveform_cache_path = dp / 'step4_waveform_consensus.json'
        waveform_cache = load_waveform_consensus_cache(waveform_cache_path, audio_src)
        for seg in segs:
            if seg.get('source', 'asr') != 'asr':
                waveform_reviewed.append(seg)
                continue
            cached_waveform_review = seg.get('waveform_boundary_review') or {}
            if (
                reuse_reviewed
                and int(cached_waveform_review.get('reviewer_version', 0) or 0)
                >= FINAL_WAVEFORM_REVIEW_VERSION
                and int(cached_waveform_review.get('clean_votes', 0) or 0)
                >= int(cached_waveform_review.get('required_votes', 2) or 2)
                and waveform_review_matches_segment(seg)
            ):
                waveform_reviewed.append(seg)
                continue
            cached_persisted_review = waveform_cache.get(waveform_cache_key(seg)) or {}
            if (
                isinstance(cached_persisted_review, dict)
                and cached_persisted_review.get('clean')
                and int(cached_persisted_review.get('reviewer_version', 0) or 0)
                >= FINAL_WAVEFORM_REVIEW_VERSION
                and (cached_persisted_review.get('reviewed_range_ms') or []) == [
                    int(seg.get('src_start_ms', 0) or 0),
                    int(seg.get('src_end_ms', 0) or 0),
                ]
            ):
                seg['waveform_boundary_review'] = copy.deepcopy(cached_persisted_review)
                waveform_reviewed.append(seg)
                print(
                    f'    复用已通过切口 {int(seg.get("src_start_ms", 0))}-'
                    f'{int(seg.get("src_end_ms", 0))}ms',
                    flush=True,
                )
                continue
            if endpoint_listener_review_matches_segment(seg):
                seg['waveform_boundary_review'] = endpoint_listener_consensus(seg)
                waveform_cache[waveform_cache_key(seg)] = copy.deepcopy(
                    seg['waveform_boundary_review']
                )
                save_waveform_consensus_cache(
                    waveform_cache_path, audio_src, waveform_cache
                )
                waveform_reviewed.append(seg)
                print(
                    f'    采用精确端点复听共识 {int(seg.get("src_start_ms", 0))}-'
                    f'{int(seg.get("src_end_ms", 0))}ms',
                    flush=True,
                )
                continue
            reviews = (
                [endpoint_listener_vote(seg)]
                if endpoint_listener_review_matches_segment(seg) else []
            ) + [
                audit_fixed_audio_range(
                    audio_src,
                    int(seg.get('src_start_ms', 0)),
                    int(seg.get('src_end_ms', 0)),
                    waveform_review_dir,
                )
                for _attempt in range(2 if endpoint_listener_review_matches_segment(seg) else 3)
            ]
            clean_votes = sum(fixed_cut_is_clean(review) for review in reviews)
            seg['waveform_boundary_review'] = {
                'reviewer_version': FINAL_WAVEFORM_REVIEW_VERSION,
                'clean_votes': clean_votes,
                'required_votes': 2,
                'reviews': reviews,
                'reviewed_range_ms': [
                    int(seg.get('src_start_ms', 0) or 0),
                    int(seg.get('src_end_ms', 0) or 0),
                ],
            }
            print(
                f'    波形复听 {int(seg.get("src_start_ms", 0))}-'
                f'{int(seg.get("src_end_ms", 0))}ms: {clean_votes}/3 通过',
                flush=True,
            )
            clean = clean_votes >= 2
            if not clean:
                max_repair_trials = max(
                    0, int(review_policy.get('post_waveform_repair_max_trials', 12) or 0)
                )
                audit_count = 0
                for candidate_start, candidate_end in post_waveform_candidate_ranges(
                    seg, asr.get('words', []), audio_duration_ms,
                    max_candidates=max_repair_trials // 2,
                    reviews=reviews,
                    sentences=asr.get('sentences', []),
                ):
                    if audit_count + 2 > max_repair_trials:
                        break
                    candidate_reviews = [
                        audit_fixed_audio_range(
                            audio_src, candidate_start, candidate_end,
                            waveform_review_dir,
                        )
                        for _attempt in range(2)
                    ]
                    audit_count += 2
                    if all(fixed_cut_is_clean(review) for review in candidate_reviews):
                        old_start = int(seg.get('src_start_ms', 0) or 0)
                        old_end = int(seg.get('src_end_ms', old_start) or old_start)
                        seg['src_start_ms'] = candidate_start
                        seg['src_end_ms'] = candidate_end
                        seg['src_dur_ms'] = candidate_end - candidate_start
                        seg['waveform_boundary_basis'] = 'post_waveform_listening_consensus'
                        seg['waveform_cut_adjustment_ms'] = candidate_end - old_end
                        seg.setdefault('boundary_adjustments', []).append(
                            f'最终切口二次搜索:{old_start}-{old_end}ms->'
                            f'{candidate_start}-{candidate_end}ms'
                        )
                        reviews = candidate_reviews
                        clean_votes = 2
                        clean = True
                        seg['waveform_boundary_review'].update({
                            'clean_votes': 2,
                            'required_votes': 2,
                            'reviews': candidate_reviews,
                            'repair_trials': audit_count,
                            'repaired_range_ms': [candidate_start, candidate_end],
                            'reviewed_range_ms': [candidate_start, candidate_end],
                        })
                        boundary_review = seg.get('audio_boundary_review')
                        if isinstance(boundary_review, dict):
                            boundary_review.update({
                                'clean': True,
                                'starts_mid_sentence': False,
                                'ends_mid_sentence': False,
                                'leading_residue': '',
                                'trailing_residue': '',
                                'final_word_acoustically_complete': True,
                                'next_utterance_started': False,
                                'boundary_needs_review': False,
                                'clean_src_start_ms': candidate_start,
                                'clean_src_end_ms': candidate_end,
                                'post_waveform_consensus': True,
                            })
                        break
            seg['waveform_boundary_review']['clean'] = clean
            seg['waveform_boundary_review']['needs_review'] = not clean
            if clean:
                boundary_review = seg.get('audio_boundary_review')
                if not isinstance(boundary_review, dict):
                    boundary_review = {}
                    seg['audio_boundary_review'] = boundary_review
                boundary_review.update({
                    'clean': True,
                    'semantic_complete': True,
                    'starts_mid_sentence': False,
                    'ends_mid_sentence': False,
                    'leading_residue': '',
                    'trailing_residue': '',
                    'final_word_acoustically_complete': True,
                    'next_utterance_started': False,
                    'boundary_needs_review': False,
                    'clean_src_start_ms': int(seg.get('src_start_ms', 0) or 0),
                    'clean_src_end_ms': int(seg.get('src_end_ms', 0) or 0),
                    'waveform_consensus': True,
                })
                waveform_cache[waveform_cache_key(seg)] = copy.deepcopy(
                    seg['waveform_boundary_review']
                )
                save_waveform_consensus_cache(
                    waveform_cache_path, audio_src, waveform_cache
                )
            waveform_reviewed.append(seg)
            if not clean:
                waveform_needs_review.append(seg)
        segs = waveform_reviewed
        if waveform_needs_review:
            print(
                f'  波形切点复听：{len(waveform_needs_review)} 个切口标记待复核，'
                '保留已选音频内容',
                flush=True,
            )
        waveform_dirty_price = [
            seg for seg in segs
            if _is_price_or_cta_segment(seg)
            and not seg.get('waveform_end_low_energy')
        ]
        if waveform_dirty_price:
            for seg in waveform_dirty_price:
                seg['waveform_boundary_needs_review'] = True
                seg.setdefault('boundary_adjustments', []).append(
                    '价格句尾未找到稳定低能量谷，保留内容并标记切口待复核'
                )
            print(
                f'  波形句尾检查：{len(waveform_dirty_price)} 个价格切口未找到稳定低能量谷，'
                '不删除内容',
                flush=True,
            )
        unresolved_final_cuts = [
            seg for seg in segs
            if seg.get('source', 'asr') == 'asr'
            and not bool((seg.get('waveform_boundary_review') or {}).get('clean'))
        ]
        if unresolved_final_cuts and isinstance(active_skill, dict):
            clean_exportable = [
                seg for seg in segs
                if seg.get('source', 'asr') != 'asr'
                or bool((seg.get('waveform_boundary_review') or {}).get('clean'))
            ]
            clean_gate = required_audio_gate_decision(
                clean_exportable,
                active_skill.get('selection', {}),
                boundary_review_complete=True,
            )
            if clean_gate['status'] == 'pass':
                print(
                    f'  最终切口兜底：移除 {len(unresolved_final_cuts)} 个无法形成干净切口、'
                    '且不影响完整商品讲解与价格讲解的可选音频单元',
                    flush=True,
                )
                segs = clean_exportable
                unresolved_final_cuts = []
        if (
            unresolved_final_cuts
            and bool(review_policy.get('require_final_waveform_consensus', True))
        ):
            ranges = '、'.join(
                f"{int(seg.get('src_start_ms', 0))}-{int(seg.get('src_end_ms', 0))}ms"
                for seg in unresolved_final_cuts
            )
            raise ContractError(
                '最终音频切口复听未达成一致，已阻止导出；'
                f'未通过区间：{ranges}'
            )
        after_speech_only_ms = sum(int(seg.get('src_dur_ms', 0)) for seg in segs)
        print(
            f'  纯口播时间轴：删除片段首尾/内部无声 '
            f'{max(0, before_speech_only_ms - after_speech_only_ms)}ms，'
            f'保留 {len(segs)} 个说话区间',
            flush=True,
        )
    minimum_effective_ms = int(
        active_skill.get('selection', {}).get('min_segment_ms', 0) or 0
    ) if active_skill else 0
    segs, short_segments = enforce_minimum_effective_audio_duration(
        segs, minimum_effective_ms
    )
    if short_segments:
        print(
            f'  已删除 {len(short_segments)} 个不足 {minimum_effective_ms / 1000:g} 秒、'
            '且无法在同一话题内自然延长的短音频段',
            flush=True,
        )
    if preserved_items:
        preserved_by_id = {
            str(item.get('item_id') or ''): item for item in preserved_items
        }
        for segment in segs:
            item_id = str(segment.get('human_review_item_id') or '')
            original = preserved_by_id.get(item_id)
            if not original:
                continue
            segment['src_start_ms'] = int(original['src_start_ms'])
            segment['src_end_ms'] = int(original['src_end_ms'])
            segment['src_dur_ms'] = int(original['src_end_ms']) - int(original['src_start_ms'])
            segment['text'] = str(original.get('subtitle_text') or original.get('text') or segment.get('text') or '')
            segment['subtitle_text'] = segment['text']
            segment['human_preserved'] = True
            segment['human_visual_sequence'] = copy.deepcopy(original.get('visual_sequence') or [])
    if not segs:
        raise ContractError(
            f'没有满足至少 {minimum_effective_ms / 1000:g} 秒且语义完整的有效音频段'
        )
    if active_skill:
        missing_required = [
            str(category.get('label') or category.get('id'))
            for category in active_skill.get('categories', [])
            if category.get('required') and not any(
                segment_covers_category(seg, category) for seg in segs
            )
        ]
        if missing_required and not include_all_useful_audio:
            if allows_missing_required_category_fallback(active_skill):
                mark_missing_required_category_fallback(
                    segs,
                    missing_required,
                    '删除过短音频后缺少 Skill 必需类别',
                )
            else:
                raise ContractError(
                    '删除过短音频后缺少 Skill 必需类别：' + '、'.join(missing_required)
                )
        for seg in segs:
            seg.pop('duration_shortfall_ms', None)
        minimum_total_ms = int(
            float(active_skill.get('duration', {}).get('min_seconds', 0)) * 1000
        )
        final_duration_ms = sum(int(seg.get('src_dur_ms', 0)) for seg in segs)
        if minimum_total_ms and final_duration_ms < minimum_total_ms:
            shortfall_ms = minimum_total_ms - final_duration_ms
            print(
                f'  严格内容已耗尽：成片比 Skill 最低时长短 {shortfall_ms}ms；'
                '保留短片，禁止用短句或无关内容凑时长',
                flush=True,
            )
            for seg in segs:
                seg['duration_shortfall_ms'] = shortfall_ms
        if include_all_useful_audio:
            removed_duration_units = []
        else:
            segs, removed_duration_units = trim_complete_units_to_maximum(
                segs, active_skill
            )
        if removed_duration_units:
            print(
                f'  完整单元裁减：移除 {len(removed_duration_units)} 个低优先级内容单元，'
                '未硬切句子',
                flush=True,
            )
        missing_required = [
            str(category.get('label') or category.get('id'))
            for category in active_skill.get('categories', [])
            if category.get('required') and not any(
                segment_covers_category(seg, category) for seg in segs
            )
        ]
        if missing_required and not include_all_useful_audio:
            if allows_missing_required_category_fallback(active_skill):
                mark_missing_required_category_fallback(
                    segs,
                    missing_required,
                    '完整单元裁减后缺少 Skill 必需类别',
                )
            else:
                raise ContractError(
                    '完整单元裁减后缺少 Skill 必需类别：' + '、'.join(missing_required)
                )
        nominal_plan = audio_plan_evidence(segs, active_skill)
        if nominal_plan['duration_decision'] == 'block':
            raise ContractError(nominal_plan['reason'])
        # Step 4 owns the narration structure. At this point the complete
        # effective-speech set and its audio boundaries are final, so establish
        # the commercial story order before Step 6 consumes these slots and
        # replaces only their pictures.
        segs = apply_audio_first_timeline_order(segs, active_skill)
    if speech_only_mode:
        # Future tasks default to a compact narration track. Step 5 detects the
        # metadata and uses a tiny de-click fade instead of consuming speech.
        for seg in segs:
            seg.pop('lead_pad_ms', None)
            seg.pop('release_pad_ms', None)
    elif active_skill:
        maximum_total_ms = int(
            float(active_skill.get('duration', {}).get('max_seconds', 0)) * 1000
        )
        nominal_total_ms = sum(int(seg.get('src_dur_ms', 0)) for seg in segs)
        speech_count = sum(seg.get('source', 'asr') == 'asr' for seg in segs)
        padding_per_side_ms = 0
        if maximum_total_ms and speech_count:
            padding_per_side_ms = max(
                0, (maximum_total_ms - nominal_total_ms) // (speech_count * 2)
            )
            padding_per_side_ms = min(240, padding_per_side_ms)
            # The helper intentionally rounds tiny pads up to 80ms. Disable
            # them when the hard 18-second budget cannot afford that minimum.
            if padding_per_side_ms < 80:
                padding_per_side_ms = 0
        segs = add_final_speech_release_padding(
            segs,
            release_pad_ms=padding_per_side_ms,
            lead_pad_ms=padding_per_side_ms,
        )
    else:
        segs = add_final_speech_release_padding(segs)
    segs = restore_human_locked_ranges(segs, human_locked_ranges)
    segs = enforce_final_listened_unit_edges(segs, asr.get('words', []))
    minimum_total_ms = 0
    if isinstance(active_skill, dict):
        try:
            minimum_total_ms = int(float(active_skill.get('duration', {}).get('min_seconds', 0) or 0) * 1000)
        except (TypeError, ValueError):
            minimum_total_ms = 0
    defer_visual_gate = bool(
        isinstance(active_skill, dict)
        and (active_skill.get('content_policy') or {}).get(
            'defer_visual_feasibility_to_step6', False
        )
    )
    if defer_visual_gate:
        visual_gate_report = {
            'schema_version': 1,
            'policy': 'deferred_to_step6_audio_timeline_authoritative',
            'removed': [],
            'retained_unresolved': [],
        }
    else:
        segs, visual_gate_report = final_visual_feasibility_gate(
            segs,
            work_dir=os.environ.get('LIVE_CLIP_TASK_WORK_DIR', ''),
            minimum_total_ms=minimum_total_ms,
            report_dir=dp,
        )
    if visual_gate_report.get('removed') and isinstance(active_skill, dict):
        missing_after_visual_gate = [
            str(category.get('label') or category.get('id'))
            for category in active_skill.get('categories', [])
            if category.get('required') and not any(
                segment_covers_category(segment, category) for segment in segs
            )
        ]
        if missing_after_visual_gate:
            mark_missing_required_category_fallback(
                segs,
                missing_after_visual_gate,
                '音画品类冲突整句剔除后原素材缺少必需类别',
            )
    # Downstream range restoration can run after the first waveform audition.
    # Re-audition any changed range here so the exact range about to be cut is
    # the one that reached listening consensus.
    final_cut_audit_dir = dp / '_step4_final_export_cut_review'
    waveform_cache_path = dp / 'step4_waveform_consensus.json'
    waveform_cache = load_waveform_consensus_cache(waveform_cache_path, audio_src)
    for seg in segs:
        if seg.get('source', 'asr') != 'asr' or waveform_review_matches_segment(seg):
            continue
        current_start = int(seg.get('src_start_ms', 0) or 0)
        current_end = int(seg.get('src_end_ms', current_start) or current_start)
        cached_persisted_review = waveform_cache.get(waveform_cache_key(seg)) or {}
        if (
            isinstance(cached_persisted_review, dict)
            and cached_persisted_review.get('clean')
            and (cached_persisted_review.get('reviewed_range_ms') or [])
            == [current_start, current_end]
        ):
            seg['waveform_boundary_review'] = copy.deepcopy(cached_persisted_review)
            continue
        if endpoint_listener_review_matches_segment(seg):
            seg['waveform_boundary_review'] = endpoint_listener_consensus(
                seg, final_export_gate=True
            )
            waveform_cache[waveform_cache_key(seg)] = copy.deepcopy(
                seg['waveform_boundary_review']
            )
            save_waveform_consensus_cache(
                waveform_cache_path, audio_src, waveform_cache
            )
            continue
        reviews = (
            [endpoint_listener_vote(seg)]
            if endpoint_listener_review_matches_segment(seg) else []
        ) + [
            audit_fixed_audio_range(
                audio_src, current_start, current_end, final_cut_audit_dir,
            )
            for _attempt in range(1 if endpoint_listener_review_matches_segment(seg) else 2)
        ]
        clean = all(fixed_cut_is_clean(review) for review in reviews)
        if not clean:
            max_trials = max(
                0, int(review_policy.get('post_waveform_repair_max_trials', 12) or 0)
            )
            trials = 2
            for candidate_start, candidate_end in post_waveform_candidate_ranges(
                seg, asr.get('words', []), audio_duration_ms,
                max_candidates=max(0, (max_trials - trials) // 2),
                reviews=reviews,
                sentences=asr.get('sentences', []),
            ):
                candidate_reviews = [
                    audit_fixed_audio_range(
                        audio_src, candidate_start, candidate_end,
                        final_cut_audit_dir,
                    )
                    for _attempt in range(2)
                ]
                trials += 2
                if all(fixed_cut_is_clean(review) for review in candidate_reviews):
                    seg.setdefault('boundary_adjustments', []).append(
                        f'导出前切口复核:{current_start}-{current_end}ms->'
                        f'{candidate_start}-{candidate_end}ms'
                    )
                    seg['src_start_ms'] = candidate_start
                    seg['src_end_ms'] = candidate_end
                    seg['src_dur_ms'] = candidate_end - candidate_start
                    current_start, current_end = candidate_start, candidate_end
                    reviews = candidate_reviews
                    clean = True
                    break
        seg['waveform_boundary_review'] = {
            'reviewer_version': FINAL_WAVEFORM_REVIEW_VERSION,
            'clean_votes': 2 if clean else sum(fixed_cut_is_clean(review) for review in reviews),
            'required_votes': 2,
            'reviews': reviews,
            'reviewed_range_ms': [current_start, current_end],
            'clean': clean,
            'needs_review': not clean,
            'final_export_gate': True,
        }
        if clean:
            boundary_review = seg.get('audio_boundary_review')
            if not isinstance(boundary_review, dict):
                boundary_review = {}
                seg['audio_boundary_review'] = boundary_review
            boundary_review.update({
                'clean': True,
                'semantic_complete': True,
                'starts_mid_sentence': False,
                'ends_mid_sentence': False,
                'leading_residue': '',
                'trailing_residue': '',
                'final_word_acoustically_complete': True,
                'next_utterance_started': False,
                'boundary_needs_review': False,
                'clean_src_start_ms': current_start,
                'clean_src_end_ms': current_end,
                'final_export_consensus': True,
            })
            waveform_cache[waveform_cache_key(seg)] = copy.deepcopy(
                seg['waveform_boundary_review']
            )
            save_waveform_consensus_cache(
                waveform_cache_path, audio_src, waveform_cache
            )
    final_cut_issues = final_audio_cut_contract_issues(segs)
    if final_cut_issues and bool(
        review_policy.get('require_final_waveform_consensus', True)
    ):
        ranges = '、'.join(
            f"{item['range_ms'][0]}-{item['range_ms'][1]}ms"
            for item in final_cut_issues
        )
        raise ContractError(
            '导出前音频切口复听未通过，已阻止生成带有半句、残音或下一句起音的草稿；'
            f'未通过区间：{ranges}'
        )
    if isinstance(active_skill, dict):
        required_audio_gate = required_audio_gate_decision(
            segs, active_skill.get('selection', {}),
            boundary_review_complete=True,
        )
        if required_audio_gate['status'] == 'block':
            raise ContractError(
                '步骤4边界复听完成后仍缺少语义完整、句首句尾干净的必需音频：'
                + '、'.join(required_audio_gate['incomplete_categories'])
            )
    segs = attach_visual_semantic_children(segs, visual_semantic_sources)
    segs = move_price_cta_to_video_end(segs)
    assert_price_cta_closes_timeline(segs)
    for seg in segs:
        if seg.get('boundary_adjustments'):
            print(
                '  边界闭合: '
                + '；'.join(seg['boundary_adjustments'])
                + f' -> {seg["src_start_ms"]/1000:.3f}-{seg["src_end_ms"]/1000:.3f}s'
            )
    print(f'\n排序结果 ({len(segs)} 段, {sum(s["src_dur_ms"] for s in segs)/1000:.1f}s):')
    for i, seg in enumerate(segs):
        print(f'  {i}: [{seg["category"]}] {seg["text"][:35]} ({seg["src_dur_ms"]/1000:.1f}s)')

    # ffmpeg 切割
    for old in dp.iterdir():
        if old.suffix == '.mp3' and old.name.startswith('clip_'): old.unlink()

    draft_placeholder = ''
    for v in draft.get('materials', {}).get('videos', []):
        p = v.get('path', '')
        if '##_draftpath_placeholder' in p:
            draft_placeholder = p[:p.index('##/') + 3]
            break

    source_video_track = next((t for t in draft['tracks'] if t['type'] == 'video' and t.get('segments')), None)
    new_audio_mats = [
        a for a in draft.get('materials', {}).get('audios', [])
        if not str(a.get('name') or '').startswith('clip_')
        and str(a.get('name') or '') != 'audio.mp3'
    ]
    audio_track = {"type": "audio", "flag": 0, "is_main_track": False, "attribute": 0, "id": uid(), "segments": []}
    tl_us = 0

    actual_durations = []
    for si, seg in enumerate(segs):
        clip_name = f"clip_{si:02d}_{seg['category']}.mp3"
        clip_file = dp / clip_name

        if seg.get('source') == 'file' and seg.get('file'):
            shutil.copy2(seg['file'], clip_file)
            actual_dur_us = seg['src_dur_ms'] * 1000
        else:
            dur_s = seg['src_dur_ms'] / 1000.0
            result = subprocess.run(
                exact_audio_cut_command(
                    audio_src,
                    clip_file,
                    seg['src_start_ms'],
                    seg['src_end_ms'],
                    seg.get('release_pad_ms', 0),
                    lead_pad_ms=seg.get('lead_pad_ms', 0),
                ),
                capture_output=True,
                text=True,
            )
            if result.returncode != 0:
                raise RuntimeError(
                    f"音频精确切割失败: {seg['src_start_ms']}-{seg['src_end_ms']}ms: "
                    f"{result.stderr.strip()}"
                )
            r = subprocess.run(['ffprobe', '-v', 'quiet', '-show_entries', 'format=duration', '-of', 'csv=p=0', str(clip_file)], capture_output=True, text=True)
            actual_dur_s = float(r.stdout.strip()) if r.stdout.strip() else dur_s
            actual_dur_us = int(actual_dur_s * 1000000)

        actual_durations.append(actual_dur_us)
        mat_id = uid()
        new_audio_mats.append({
            "id": mat_id, "duration": actual_dur_us, "name": clip_name,
            "path": f"{draft_placeholder}{clip_name}" if draft_placeholder else str(clip_file),
            "type": "sound"
        })
        audio_track['segments'].append({
            "id": uid(), "material_id": mat_id,
            "target_timerange": {"duration": actual_dur_us, "start": tl_us},
            "source_timerange": {"duration": actual_dur_us, "start": 0},
            "speed": 1, "volume": 1, "visible": True,
            "extra_material_refs": []
        })
        print(f'  [{tl_us/1000000:.1f}s] [{seg["source"]}] {seg["category"]} ({actual_dur_us/1000000:.1f}s)')
        tl_us += actual_dur_us

    actual_plan_evidence = (
        audio_plan_evidence(segs, active_skill, actual_duration_ms=tl_us // 1000)
        if active_skill
        else None
    )
    if include_all_useful_audio and actual_plan_evidence:
        actual_plan_evidence['duration_mode'] = 'all_useful_audio'
        actual_plan_evidence['duration_decision'] = 'human_review'
        actual_plan_evidence['reason'] = '人工选择拼接整条素材中所有通过步骤3有效性过滤的音频'
    if actual_plan_evidence and actual_plan_evidence['duration_decision'] == 'block' and not include_all_useful_audio:
        raise ContractError(actual_plan_evidence['reason'])

    preserved_video_track = preserve_source_video_track(source_video_track, audio_duration_ms)
    if preserved_video_track is None:
        print('草稿缺少可保留的视频主轨')
        return False
    draft['tracks'] = [preserved_video_track, audio_track]
    draft['materials']['audios'] = new_audio_mats
    # Step 4 deliberately leaves the full source picture untouched. Step 6
    # replaces it with the final semantic visual timeline and closes duration.
    draft['duration'] = max(audio_duration_ms * 1000, tl_us)

    for fn in ['draft_content.json', 'draft_info.json', 'template-2.tmp']:
        with open(dp / fn, 'w', encoding='utf-8') as f: json.dump(draft, f, ensure_ascii=False, indent=4)
    for fn in dp.iterdir():
        if fn.suffix in ['.bak', '.backup'] or fn.name == '.backup':
            fn.unlink() if fn.is_file() else shutil.rmtree(fn, ignore_errors=True)

    evidence_fields = ('candidate_id', 'merged_candidate_ids', 'structure', 'content_score', 'hook_score', 'visual_score', 'subtitle_confidence', 'product_id', 'outfit_group_id', 'outfit_product_ids', 'risk_flags', 'selection_reason', 'score_breakdown', 'visual_events', 'confirmed_text', 'original_src_start_ms', 'original_src_end_ms', 'boundary_adjustments', 'selection_fragment_index', 'visual_product_demo_promoted', 'audio_boundary_review', 'full_audio_pool_reviewed', 'full_audio_pool_reviews', 'full_audio_pool_category_ids', 'audio_pool_information_density', 'audio_pool_boundary_needs_repair', 'full_audio_pool_original_range_ms', 'asr_leading_boundary_noise', 'discarded_dangling_tail', 'speech_only_timeline', 'speech_only_source_range_ms', 'speech_only_group_id', 'speech_only_fragment_index', 'speech_only_fragment_count', 'speech_only_removed_silence_ms', 'speech_only_acoustic_handle_ms', 'waveform_start_high_energy', 'waveform_start_rms', 'waveform_end_low_energy', 'waveform_end_rms', 'waveform_end_threshold_rms', 'waveform_cut_adjustment_ms', 'waveform_boundary_review', 'semantic_children', 'lead_pad_ms', 'release_pad_ms', 'final_word_tail_repair', 'protected_final_cut', 'step3_duration_topup', 'step3_product_review_reserve', 'step3_category_reclassified_after_boundary', 'duration_shortfall_ms', 'clean_product_detail_ms', 'product_detail_target_shortfall_ms', 'minimum_effective_audio_ms', 'audio_content_kind', 'content_priority', 'plan_order', 'move_to_front', 'hook_moved_to_front', 'context_complete', 'human_review_item_id', 'human_preserved', 'human_visual_sequence', 'review_supplement', 'missing_required_categories_after_pruning', 'required_category_fallback_reason')
    seg_meta = []
    for i, s in enumerate(segs):
        item = {'index': i, 'category': s['category'], 'category_id': (s.get('category_id') or next(iter(s.get('structure') or []), None)), 'src_start_ms': s['src_start_ms'], 'src_end_ms': s['src_end_ms'], 'src_dur_ms': int(actual_durations[i] / 1000) if i < len(actual_durations) else s['src_dur_ms'], 'source': s.get('source','asr'), 'text': s['text'][:80]}
        item.update({field: s[field] for field in evidence_fields if field in s})
        parent_target = audio_track['segments'][i]['target_timerange']
        parent_start_us = int(parent_target['start'])
        parent_duration_us = int(parent_target['duration'])
        source_span_ms = max(1, int(s['src_end_ms']) - int(s['src_start_ms']))
        children = item.get('semantic_children') or []
        for child_index, child in enumerate(children):
            relative_start = max(0, int(child['src_start_ms']) - int(s['src_start_ms']))
            relative_end = min(source_span_ms, int(child['src_end_ms']) - int(s['src_start_ms']))
            child_start_us = parent_start_us + round(parent_duration_us * relative_start / source_span_ms)
            child_end_us = parent_start_us + round(parent_duration_us * relative_end / source_span_ms)
            if child_index == 0:
                child_start_us = parent_start_us
            if child_index == len(children) - 1:
                child_end_us = parent_start_us + parent_duration_us
            child['parent_audio_index'] = i
            child['target_start_ms'] = int(child_start_us // 1000)
            child['target_end_ms'] = int(child_end_us // 1000)
            child['target_dur_ms'] = max(1, child['target_end_ms'] - child['target_start_ms'])
        seg_meta.append(item)
    with open(dp / 'step4_segments.json', 'w', encoding='utf-8') as f: json.dump(seg_meta, f, ensure_ascii=False, indent=2)
    if preserved_items:
        overrides = []
        for index, item in enumerate(seg_meta):
            visuals = item.get('human_visual_sequence') or []
            if item.get('human_preserved') and visuals:
                overrides.append({
                    'item_id': item.get('human_review_item_id') or item.get('candidate_id'),
                    'plan_order': index,
                    'selected_visuals': visuals,
                })
        if overrides:
            with open(dp / 'step6_human_visual_overrides.json', 'w', encoding='utf-8') as f:
                json.dump({'schema_version': 1, 'decision_source': 'human_preserved_supplement', 'items': overrides}, f, ensure_ascii=False, indent=2)
    if actual_plan_evidence:
        with open(dp / 'step4_audio_plan.json', 'w', encoding='utf-8') as f:
            json.dump(actual_plan_evidence, f, ensure_ascii=False, indent=2)

    print(f'\n切割排序完成！总长: {tl_us/1000000:.1f}s')

    if not os.environ.get('JIANJI_NO_OPEN_DRAFT'):
        open_py = os.path.join(os.path.dirname(__file__), 'open_draft.py')
        subprocess.run([sys.executable, open_py, str(dp)])
    return True

if __name__ == '__main__':
    if len(sys.argv) < 2: print(__doc__); sys.exit(1)
    success = main(sys.argv[1])
    sys.exit(0 if success else 1)
