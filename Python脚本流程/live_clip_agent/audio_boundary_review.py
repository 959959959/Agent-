"""Qwen audio audit and bounded boundary search for step 4 clips."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Iterable

from .credentials import get_secret
from .dashscope_runtime import dashscope_request_options
from .model_runtime import role_model


FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)
LEADING_RESIDUE_RE = re.compile(r"^(?:啊|嗯|呃|额|哇|哦|诶|唉|呀|哎呀|可以吗?)")
LEADING_INCOMPLETE_RE = re.compile(r"^(?:子|的|了|吗|吧|呢|给|把|和|跟)[，,。.!！？?…]*")
TRAILING_INCOMPLETE_RE = re.compile(r"(?:我|你|他|她|它|的|把|给|在|是|这个|然后|因为|所以|但是|如果|只要|就|还|又|再|和|跟|你们|我们)[，,。.!！？?…]*$")
COMPLETE_END_RE = re.compile(
    r"(?:了|吗|吧|呢|完|好|到|去|搭|衣服|上衣|裙子|裤子|套装|上档次|结束|可以|真的)[。.!！？?]*$"
)
SEMANTIC_LEADING_DEPENDENCY_RE = re.compile(
    r"^(?:然后|接着|接下来|再看|另外|还有|所以呢|但是呢)(?:这个|那个|这里|那里|这边|那边|位置|我们|你们)"
)
SEMANTIC_ORPHANED_PRODUCT_TAIL_RE = re.compile(
    r"^(?:亚麻|真丝|天丝|棉|纯棉|羊毛|羊绒|桑蚕丝|莱赛尔|苎麻|醋酸)"
    r"(?:然后|接着|接下来|再看|这个位置|这里|那边)"
)
SEMANTIC_DANGLING_END_RE = re.compile(
    r"(?:百分之百的|百分百的|我们的每一件衣服|到了?秋天的时候|有时候|"
    r"这个|那个|这边|那边|这个位置|那个位置|"
    r"因为|所以|但是|然后|如果|只要|以及|并且|而且|还有|包括|比如|例如|"
    r"就是|属于|来自|采用|用的是|材质是|成分是|面料是)[，,。.!！？?…]*$"
)
SEMANTIC_QUESTION_TOPIC_SHIFT_RE = re.compile(
    r"(?:看到|看清楚|看明白|懂|知道)[吗呢][，,。.!！？?…]*"
    r"可以(?:要|得|需要|处理|做|看|拿|放|讲)"
)
TERMINAL_TOKENS = {
    "了", "吗", "吧", "呢", "完", "好", "到", "去", "搭", "单", "服", "裙", "裤",
}
TERMINAL_PHRASES = {"衣服", "上衣", "裙子", "裤子", "套装", "看到吗", "拆完"}
REVIEWER_VERSION = 26
ACOUSTIC_TAIL_BRIDGE_MS = 320
HARD_BARRIER_TAIL_BRIDGE_MS = 80
TRANSACTION_RELEASE_GAP_MS = 120


class AudioBoundaryReviewError(RuntimeError):
    pass


def _is_price_or_cta_item(item: dict[str, Any]) -> bool:
    ids = {
        str(value) for value in (
            list(item.get("structure") or [])
            + list(item.get("categories") or [])
            + [item.get("category_id"), item.get("audio_content_kind")]
        ) if value
    }
    return bool(ids & {"price_cta", "price", "cta", "价格", "购买引导"})


def _conservative_endpoint_review(
    primary: dict[str, Any], confirmation: dict[str, Any]
) -> dict[str, Any]:
    """Require both listening passes to accept a transaction endpoint."""
    result = dict(primary)
    result["price_endpoint_confirmation"] = dict(confirmation)
    result["ends_mid_sentence"] = bool(
        primary.get("ends_mid_sentence") or confirmation.get("ends_mid_sentence")
    )
    result["end_clean"] = bool(
        primary.get("end_clean") and confirmation.get("end_clean")
    )
    result["semantic_complete"] = bool(
        primary.get("semantic_complete") and confirmation.get("semantic_complete")
    )
    result["final_word_acoustically_complete"] = bool(
        primary.get("final_word_acoustically_complete")
        and confirmation.get("final_word_acoustically_complete")
    )
    result["acoustic_verdict_explicit"] = bool(
        primary.get("acoustic_verdict_explicit")
        and confirmation.get("acoustic_verdict_explicit")
    )
    result["next_utterance_started"] = bool(
        primary.get("next_utterance_started")
        or confirmation.get("next_utterance_started")
    )
    if str(confirmation.get("trailing_residue") or "").strip():
        result["trailing_residue"] = confirmation["trailing_residue"]
    return result


def _enforce_transaction_release_gap(
    review: dict[str, Any], candidate_end_ms: int,
    words: Iterable[dict[str, Any]], audio_duration_ms: int,
) -> dict[str, Any]:
    """Reject a price cut when the next spoken word starts without release."""
    result = dict(review)
    end = int(candidate_end_ms)
    if end >= int(audio_duration_ms):
        result["post_speech_gap_ms"] = None
        return result
    gaps = []
    for word in words:
        start = int(word.get("start", word.get("start_ms", 0)) or 0)
        word_end = int(word.get("end", word.get("end_ms", start)) or start)
        if start < end < word_end:
            gaps.append(0)
        elif start >= end:
            gaps.append(start - end)
    gap = min(gaps) if gaps else max(0, int(audio_duration_ms) - end)
    result["post_speech_gap_ms"] = gap
    if gap < TRANSACTION_RELEASE_GAP_MS:
        result["ends_mid_sentence"] = True
        result["end_clean"] = False
        result["final_word_acoustically_complete"] = False
        result["acoustic_verdict_explicit"] = True
        result["trailing_residue"] = (
            str(result.get("trailing_residue") or "").strip()
            or "no_post_speech_release_gap"
        )
    return result


def semantic_completeness_issues(text: str) -> list[str]:
    """Return deterministic reasons why one clip is not self-contained.

    This intentionally targets high-confidence live-commerce boundary faults.
    It does not require punctuation and does not reject a valid colloquial
    sentence merely because it ends in ``的`` (for example
    ``有些东西它不是这么简单的``).
    """
    compact = re.sub(r"\s+", "", str(text or "")).strip()
    if not compact or not re.search(r"[\u4e00-\u9fffA-Za-z0-9]", compact):
        return ["empty_or_invalid"]

    issues: list[str] = []
    if SEMANTIC_LEADING_DEPENDENCY_RE.search(compact):
        issues.append("dependent_opening")
    if SEMANTIC_ORPHANED_PRODUCT_TAIL_RE.search(compact):
        issues.append("orphaned_product_tail")
    if SEMANTIC_DANGLING_END_RE.search(compact):
        issues.append("dangling_ending")
    if SEMANTIC_QUESTION_TOPIC_SHIFT_RE.search(compact):
        issues.append("mixed_question_topic")
    return issues


def _bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _json_object(text: str) -> dict[str, Any]:
    raw = str(text or "").strip()
    match = FENCE_RE.search(raw)
    if match:
        raw = match.group(1).strip()
    start = raw.find("{")
    if start >= 0:
        raw = raw[start:]
    # Qwen occasionally appends a second JSON object or a short explanation
    # after the first object. Decode the first balanced object instead of
    # failing the whole Step-4 run on JSONDecodeError: Extra data.
    if raw.startswith("{"):
        depth = 0
        in_string = False
        escaped = False
        end = None
        for index, char in enumerate(raw):
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    end = index + 1
                    break
        if end is not None:
            raw = raw[:end]
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        # Multimodal responses occasionally contain a literal newline/tab in
        # a quoted explanation. Python's permissive decoder safely accepts
        # those control characters while preserving the same object shape.
        try:
            value = json.loads(raw, strict=False)
        except json.JSONDecodeError:
            raise AudioBoundaryReviewError(f"千问音频边界审核未返回有效 JSON：{exc}") from exc
    if not isinstance(value, dict):
        raise AudioBoundaryReviewError("千问音频边界审核返回值不是对象")
    return value


def parse_audio_boundary_review(text: str) -> dict[str, Any]:
    value = _json_object(text)
    transcript = re.sub(r"\s+", "", str(value.get("transcript") or ""))
    best_ending_text = re.sub(r"\s+", "", str(value.get("best_ending_text") or ""))
    invalid = not transcript or not re.search(r"[\u4e00-\u9fffA-Za-z0-9]", transcript)
    leading = str(value.get("leading_residue") or "").strip()
    trailing = str(value.get("trailing_residue") or "").strip()
    model_start_mid = _bool(value.get("starts_mid_sentence"))
    lexical_start_bad = bool(
        LEADING_RESIDUE_RE.search(transcript) or LEADING_INCOMPLETE_RE.search(transcript)
    )
    # Do not discard meaningful opening words merely because Qwen's boolean
    # contradicts a normal verbatim start. Moving the cut requires acoustic
    # residue text or an incomplete leading token in the transcript itself.
    leading_bad = bool(leading) or lexical_start_bad or bool(
        model_start_mid and lexical_start_bad
    )
    model_end_mid = _bool(value.get("ends_mid_sentence"))
    acoustic_field_present = "final_word_acoustically_complete" in value
    final_word_acoustically_complete = (
        _bool(value.get("final_word_acoustically_complete"))
        if acoustic_field_present else not model_end_mid
    )
    next_utterance_started = _bool(value.get("next_utterance_started"))
    lexical_end_incomplete = bool(TRAILING_INCOMPLETE_RE.search(transcript))
    lexical_end_complete = bool(COMPLETE_END_RE.search(transcript))
    semantic_issues = semantic_completeness_issues(transcript)
    semantic_start_bad = any(
        issue in {"dependent_opening", "orphaned_product_tail", "empty_or_invalid"}
        for issue in semantic_issues
    )
    semantic_end_bad = any(
        issue in {
            "dangling_ending", "mixed_question_topic", "empty_or_invalid",
        }
        for issue in semantic_issues
    )
    # The transcript can look lexically complete while the actual final vowel
    # is acoustically truncated. Qwen listens to the waveform, so its explicit
    # mid-sentence flag must win over punctuation/terminal-word heuristics.
    leading_bad = leading_bad or semantic_start_bad
    trailing_bad = bool(
        trailing
        or lexical_end_incomplete
        or model_end_mid
        or semantic_end_bad
        or not final_word_acoustically_complete
        or next_utterance_started
    )
    if invalid:
        leading_bad = trailing_bad = True
    return {
        "transcript": transcript,
        "starts_mid_sentence": model_start_mid,
        "ends_mid_sentence": model_end_mid,
        "leading_residue": leading,
        "trailing_residue": trailing,
        "best_ending_text": best_ending_text,
        "best_ending_reason": str(value.get("best_ending_reason") or "").strip(),
        "start_clean": not leading_bad,
        "end_clean": not trailing_bad,
        "semantic_complete": not semantic_issues,
        "semantic_issues": semantic_issues,
        "lexical_end_complete": lexical_end_complete,
        "final_word_acoustically_complete": final_word_acoustically_complete,
        "acoustic_verdict_explicit": acoustic_field_present,
        "next_utterance_started": next_utterance_started,
        "valid_transcript": not invalid,
    }


def _audio_fingerprint(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"sha256": digest.hexdigest(), "size": path.stat().st_size}


def _render_trial(source: Path, output: Path, start_ms: int, end_ms: int) -> None:
    result = subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error", "-i", str(source), "-map", "0:a:0", "-vn",
            "-af", (
                f"atrim=start={start_ms / 1000:.6f}:end={end_ms / 1000:.6f},"
                "asetpts=PTS-STARTPTS"
            ),
            "-c:a", "libmp3lame", "-q:a", "2", str(output),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode or not output.is_file():
        raise AudioBoundaryReviewError(result.stderr.strip() or "边界试听音频生成失败")


def _qwen_review(path: Path) -> dict[str, Any]:
    secret = get_secret("dashscope", "DASHSCOPE_API_KEY")
    if not secret:
        raise AudioBoundaryReviewError("未配置 DashScope 凭据，无法执行千问音频边界审核")
    os.environ.setdefault("DASHSCOPE_API_KEY", secret)
    import dashscope
    from dashscope import MultiModalConversation

    dashscope.api_key = secret
    audio = base64.b64encode(path.read_bytes()).decode("ascii")
    prompt = (
        "严格听这段已切好的中文直播音频，只判断真实声音，不要依据预期文本补写。"
        "必须把‘语义是否成句’和‘末字声学上是否说完’分开判断；"
        "不得因为看懂语义就脑补被截断的末尾韵母。"
        "同时把这段当作成片的最后一段，从真实听写中选出最适合作为整条视频结尾的完整句；"
        "结尾句应完成当前卖点或展示动作，后续若只是重复、互动口头语、泛泛补充，就不要包含。"
        "best_ending_text必须逐字复制transcript中的连续原文，不得改写；若整段都应保留就填transcript全文。"
        "返回一行JSON，不要解释："
        '{"transcript":"逐字听写，啊嗯呃等语气音也必须写出",'
        '"starts_mid_sentence":true或false,"ends_mid_sentence":true或false,'
        '"final_word_acoustically_complete":true或false,'
        '"next_utterance_started":true或false,'
        '"leading_residue":"开头来自上一句的残音，无则空",'
        '"trailing_residue":"结尾来自下一句的残音或未说完内容，无则空",'
        '"best_ending_text":"最佳结束句的连续原文",'
        '"best_ending_reason":"为什么此处更适合结束"}。'
        "只要开头是啊、嗯、呃、哇、可以等上一句残留，就必须写入leading_residue；"
        "final_word_acoustically_complete只看最后一个字的声母、韵母滑动和收口是否真实完整；"
        "只要末字的韵母或收口被截断就必须设为false。"
        "next_utterance_started只要听到下一句或啊、哎、嗯等新语气词的起音就设为true。"
        "ends_mid_sentence只表示真实发声或当前句子被截断；"
        "口语中可以自然省略宾语的‘你自然就知道’等表达属于完整句，不得因省略宾语判为未完。"
        "只要当前句真的未完成或单词未说完，就必须把ends_mid_sentence设为true。"
    )
    last_parse_error = None
    last_transport_error = None
    for attempt in range(3):
        retry_prompt = prompt
        if attempt:
            retry_prompt += "上次返回的JSON格式无效；字符串内部不得出现未转义引号，必须严格输出单行JSON。"
        try:
            response = MultiModalConversation.call(
                model=role_model("subtitle_refine", "qwen3.5-omni-flash"),
                messages=[{
                    "role": "user",
                    "content": [
                        {"audio": f"data:audio/mp3;base64,{audio}"},
                        {"text": retry_prompt},
                    ],
                }],
                result_format="message",
                **dashscope_request_options(),
            )
        except Exception as exc:
            last_transport_error = exc
            if attempt < 2:
                time.sleep(1.0 + attempt)
                continue
            raise AudioBoundaryReviewError(
                f"千问音频边界审核连续3次网络失败：{type(exc).__name__}: {exc}"
            ) from exc
        if response.status_code != 200:
            if int(getattr(response, "status_code", 0) or 0) in {408, 429, 500, 502, 503, 504} and attempt < 2:
                time.sleep(1.0 + attempt)
                continue
            raise AudioBoundaryReviewError(
                f"千问音频边界审核失败：{getattr(response, 'message', response.status_code)}"
            )
        content = response.output.choices[0].message.content
        text = content[0].get("text", "") if isinstance(content, list) else str(content)
        try:
            return parse_audio_boundary_review(text)
        except AudioBoundaryReviewError as exc:
            last_parse_error = exc
    if last_transport_error is not None:
        raise AudioBoundaryReviewError(
            f"千问音频边界审核网络失败：{type(last_transport_error).__name__}: {last_transport_error}"
        ) from last_transport_error
    raise last_parse_error or AudioBoundaryReviewError("千问音频边界审核未返回有效 JSON")


def audit_fixed_audio_range(
    source_audio: str | Path, start_ms: int, end_ms: int, work_dir: str | Path,
) -> dict[str, Any]:
    """Listen once to a waveform-selected fixed cut without moving its edges."""
    source = Path(source_audio)
    target_dir = Path(work_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    trial = target_dir / f"waveform_{int(start_ms)}_{int(end_ms)}.mp3"
    _render_trial(source, trial, int(start_ms), int(end_ms))
    return _qwen_review(trial)


def _word_times(words: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for raw in words:
        try:
            start = int(raw.get("start_ms", raw.get("start")))
            end = int(raw.get("end_ms", raw.get("end")))
        except (TypeError, ValueError):
            continue
        text = str(raw.get("text") or "").strip()
        if text and end > start:
            result.append({"text": text, "start": start, "end": end})
    return sorted(result, key=lambda item: (item["start"], item["end"]))


def _normalized_text(value: str) -> str:
    return "".join(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", str(value or "")))


def _align_best_ending_to_words(
    best_ending_text: str,
    words: Iterable[dict[str, Any]],
    start: int,
    end: int,
) -> int | None:
    """Map Qwen's verbatim ending text to the real end timestamp of an ASR word."""
    target = _normalized_text(best_ending_text)
    if not target:
        return None
    scoped = [item for item in _word_times(words) if item["end"] > start and item["start"] < end]
    joined = ""
    char_word_indexes: list[int] = []
    for word_index, word in enumerate(scoped):
        token = _normalized_text(word["text"])
        joined += token
        char_word_indexes.extend([word_index] * len(token))
    if not joined:
        return None

    position = joined.rfind(target)
    matched_length = len(target)
    if position < 0:
        # ASR and Qwen may disagree on one earlier homophone (e.g. 搭/单).
        # A sufficiently specific verbatim suffix still identifies the same
        # acoustic endpoint without inventing a timestamp.
        position = -1
        for suffix_length in range(min(len(target), 16), 2, -1):
            suffix = target[-suffix_length:]
            candidate = joined.rfind(suffix)
            if candidate >= 0:
                position = candidate
                matched_length = suffix_length
                break
    if position < 0:
        return None
    word_index = char_word_indexes[position + matched_length - 1]
    return int(scoped[word_index]["end"])


def _has_concrete_product_detail(
    words: Iterable[dict[str, Any]],
    candidate_end: int,
    current_end: int,
) -> bool:
    suffix = "".join(
        item["text"]
        for item in _word_times(words)
        if item["start"] >= candidate_end and item["start"] < current_end
    )
    concrete_signals = (
        "面料", "材质", "版型", "做工", "细节", "内里", "里衬", "弹力", "透气",
        "显瘦", "遮肉", "尺码", "长度", "衣长", "裙长", "裤长", "腰围", "颜色", "裙子", "上衣", "裤子",
        "套装", "天丝", "莱赛尔", "亚麻", "真丝", "桑蚕丝", "纯棉", "搭配",
        "穿法", "价格", "到手", "折扣", "优惠", "成分", "克重", "厚度", "薄款",
    )
    return any(signal in suffix for signal in concrete_signals)


def _start_candidates(
    words: list[dict[str, Any]],
    start: int,
    end: int,
    max_shift_ms: int,
    *,
    sentences: Iterable[dict[str, Any]] = (),
    floor: int = 0,
) -> list[int]:
    """Return semantic/word starts on both sides of the current cut.

    Moving only forward can remove a leading filler, but it cannot repair a cut
    that already starts inside a sentence. Search backward as well, while the
    caller-provided floor prevents crossing a hard-discarded range.
    """
    lower = max(int(floor), start - max(0, int(max_shift_ms)))
    upper = min(end - 500, start + max(0, int(max_shift_ms)))
    if upper <= lower:
        return []

    semantic: set[int] = set()
    for sentence in sentences:
        try:
            value = int(sentence.get("start_ms", sentence.get("start")))
        except (TypeError, ValueError):
            continue
        if lower <= value <= upper and value != start:
            semantic.add(value)
    word_starts = {
        int(item["start"])
        for item in words
        if lower <= int(item["start"]) <= upper and int(item["start"]) != start
    }

    def proximity(value: int) -> tuple[int, int]:
        # Prefer the nearest cut; for equal distances, try backward first so a
        # mid-sentence opening can recover its complete leading clause.
        return (abs(value - start), 0 if value < start else 1)

    semantic_ordered = sorted(semantic, key=proximity)
    word_ordered = sorted(word_starts - semantic, key=proximity)
    return semantic_ordered + word_ordered


def _end_candidates(
    words: list[dict[str, Any]],
    sentences: Iterable[dict[str, Any]],
    start: int,
    end: int,
    ceiling: int,
    max_backtrack_ms: int,
    max_extension_ms: int,
) -> list[int]:
    extension_limit = min(ceiling, end + max(0, int(max_extension_ms)))
    extension_offsets = (120, 200, 300, 400, 600, 800, 1000, 1500, 2000, 3000, 4000, 5000, 6000)
    fallback_extensions = [
        end + offset
        for offset in extension_offsets
        if offset <= max_extension_ms and end + offset <= extension_limit
    ]
    forward_semantic: set[int] = set()
    backward_semantic: set[int] = set()
    forward_word_ends: set[int] = set()
    backward_word_ends: set[int] = set()
    scoped = [
        item for item in words
        if item["end"] > start and item["start"] < extension_limit
    ]
    for index, item in enumerate(scoped):
        word_end = int(item["end"])
        if end < word_end <= extension_limit:
            forward_word_ends.add(word_end)
        elif start + 1000 <= word_end < end and end - word_end <= max_backtrack_ms:
            backward_word_ends.add(word_end)
        joined = (scoped[index - 1]["text"] if index else "") + item["text"]
        if item["text"] in TERMINAL_TOKENS or joined in TERMINAL_PHRASES:
            if end < item["end"] <= extension_limit:
                forward_semantic.add(item["end"])
            elif start + 1000 <= item["end"] < end and end - item["end"] <= max_backtrack_ms:
                backward_semantic.add(item["end"])
    for sentence in sentences:
        try:
            value = int(sentence.get("end_ms", sentence.get("end")))
        except (TypeError, ValueError):
            continue
        if end < value <= extension_limit:
            forward_semantic.add(value)
        elif start + 1000 <= value < end and end - value <= max_backtrack_ms:
            backward_semantic.add(value)
    # Prefer real future sentence endings, then real word edges and bounded
    # acoustic padding.  Ordinary backward word edges are essential when the
    # source itself ends mid-sentence and no forward audio exists.
    return list(dict.fromkeys(
        sorted(forward_semantic)
        + sorted(forward_word_ends)
        + fallback_extensions
        + sorted(backward_semantic, reverse=True)
        + sorted(backward_word_ends, reverse=True)
    ))


def _joint_boundary_candidates(
    starts: Iterable[int],
    ends: Iterable[int],
    *,
    minimum_duration_ms: int = 500,
) -> list[tuple[int, int]]:
    """Interleave start/end choices instead of exhausting one side alone.

    Qwen judges the whole utterance.  A start that sounds clipped with the old
    tail can become valid after the tail is extended (and vice versa), so the
    final recovery pass must audition combinations of both boundaries.
    """
    start_values = list(dict.fromkeys(int(value) for value in starts))
    end_values = list(dict.fromkeys(int(value) for value in ends))
    ranked: list[tuple[int, int, int, int]] = []
    for start_rank, candidate_start in enumerate(start_values):
        for end_rank, candidate_end in enumerate(end_values):
            if candidate_end - candidate_start < minimum_duration_ms:
                continue
            ranked.append((
                max(start_rank, end_rank),
                start_rank + end_rank,
                candidate_start,
                candidate_end,
            ))
    ranked.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    return [(item[2], item[3]) for item in ranked]


def _next_hard_start(hard_ranges: Iterable[tuple[int, int]], end: int, audio_duration_ms: int) -> int:
    following = sorted(start for start, _stop in hard_ranges if start >= end)
    return min(audio_duration_ms, following[0] if following else audio_duration_ms)


def _previous_hard_end(hard_ranges: Iterable[tuple[int, int]], start: int) -> int:
    preceding = [stop for _block_start, stop in hard_ranges if stop <= start]
    return max(0, max(preceding) if preceding else 0)


def review_and_refine_audio_boundaries(
    audio_path: str | Path,
    segments: Iterable[dict[str, Any]],
    words: Iterable[dict[str, Any]],
    sentences: Iterable[dict[str, Any]],
    hard_ranges: Iterable[tuple[int, int]],
    review_path: str | Path,
    *,
    audio_duration_ms: int,
    max_trials_per_segment: int = 8,
    max_start_shift_ms: int = 6000,
    max_end_backtrack_ms: int = 6000,
    max_end_extension_ms: int = 6000,
    drop_unrecoverable_segments: bool = True,
    strict: bool = True,
) -> list[dict[str, Any]]:
    """Audit every speech endpoint that will become an audible edit.

    Step 3 provides semantic barriers, but ASR word timestamps can still land
    inside the release of a syllable.  Every selected ASR range therefore gets
    an endpoint-only listening pass.  Starts remain fixed and useful Step-3
    sentences retain the deterministic safe fallback below.
    """
    source = Path(audio_path)
    target = Path(review_path)
    segment_list = list(segments)
    asr_indexes = [
        index for index, item in enumerate(segment_list)
        if item.get("source", "asr") == "asr"
    ]
    last_asr_index = asr_indexes[-1] if asr_indexes else -1
    fingerprint = _audio_fingerprint(source)
    word_list = _word_times(words)
    sentence_list = list(sentences)
    hard_list = list(hard_ranges)
    reviewed_segments: list[dict[str, Any]] = []
    persisted_rules: list[dict[str, Any]] = []
    model = role_model("subtitle_refine", "qwen3.5-omni-flash")
    cached_rules: dict[tuple[int, int], dict[str, Any]] = {}
    if target.is_file():
        try:
            cached = json.loads(target.read_text(encoding="utf-8-sig"))
            if (
                cached.get("generated_by") == "step4_qwen_audio_boundary_review"
                and cached.get("reviewer_version") == REVIEWER_VERSION
                and cached.get("source_audio") == fingerprint
            ):
                cached_rules = {
                    (
                        int(rule["match_src_start_ms"]),
                        int(rule["match_src_end_ms"]),
                    ): rule
                    for rule in cached.get("segments", [])
                    if (
                        isinstance(rule, dict)
                        and rule.get("automatic")
                        and rule.get("match_src_end_ms") is not None
                    )
                }
        except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError):
            cached_rules = {}

    with tempfile.TemporaryDirectory(prefix="step4_audio_boundary_") as temp:
        temp_root = Path(temp)
        for index, raw in enumerate(segment_list):
            item = dict(raw)
            if item.get("source", "asr") != "asr":
                reviewed_segments.append(item)
                continue
            original_start = int(item["src_start_ms"])
            original_end = int(item["src_end_ms"])
            match_start = int(
                (item.get("audio_boundary_review") or {}).get("match_src_start_ms", original_start)
            )
            match_end = int(
                (item.get("audio_boundary_review") or {}).get("match_src_end_ms", original_end)
            )
            start, end = original_start, original_end
            attempts: list[dict[str, Any]] = []
            sentence_starts = {
                int(sentence.get("start", sentence.get("start_ms", -1)))
                for sentence in sentence_list
            }
            sentence_ends = {
                int(sentence.get("end", sentence.get("end_ms", -1)))
                for sentence in sentence_list
            }
            overlaps_hard_discard = any(
                original_start < int(block_end)
                and original_end > int(block_start)
                for block_start, block_end in hard_list
            )
            original_text = "".join(
                str(word.get("text") or "")
                for word in word_list
                if int(word.get("end", 0)) > original_start
                and int(word.get("start", 0)) < original_end
            )
            original_step3_boundary_is_safe = bool(
                original_end - original_start >= 4000
                and original_start in sentence_starts
                and original_end in sentence_ends
                and not overlaps_hard_discard
                and not semantic_completeness_issues(original_text)
            )
            cached_rule = cached_rules.get((match_start, match_end))
            if cached_rule is not None:
                if cached_rule.get("dropped_unrecoverable"):
                    persisted_rules.append(cached_rule)
                    continue
                cached_start = int(cached_rule.get("clean_src_start_ms", -1))
                cached_end = int(cached_rule.get("clean_src_end_ms", -1))
                if 0 <= cached_start < cached_end <= audio_duration_ms:
                    item["src_start_ms"] = cached_start
                    item["src_end_ms"] = cached_end
                    item["src_dur_ms"] = cached_end - cached_start
                    if cached_rule.get("confirmed_text"):
                        item["text"] = str(cached_rule["confirmed_text"])
                        item["confirmed_text"] = item["text"]
                    item["audio_boundary_review"] = {
                        "match_src_start_ms": match_start,
                        "match_src_end_ms": match_end,
                        "model": str(cached_rule.get("model") or model),
                        "clean": True,
                        "cached": True,
                        "starts_mid_sentence": False,
                        "ends_mid_sentence": False,
                        "leading_residue": "",
                        "trailing_residue": "",
                        "best_ending_text": str(cached_rule.get("best_ending_text") or ""),
                        "best_ending_reason": str(cached_rule.get("best_ending_reason") or ""),
                        "semantic_end_applied": bool(cached_rule.get("semantic_end_applied", False)),
                        "acoustic_end_extended": bool(cached_rule.get("acoustic_end_extended", False)),
                        "clean_src_start_ms": cached_start,
                        "clean_src_end_ms": cached_end,
                        "attempt_count": int(cached_rule.get("attempt_count") or 0),
                        "semantic_complete": True,
                        "semantic_issues": [],
                        "final_word_acoustically_complete": True,
                        "acoustic_verdict_explicit": True,
                        "next_utterance_started": False,
                    }
                    item.setdefault("boundary_adjustments", []).append(
                        f"复用千问音频边界审核缓存:{cached_start}-{cached_end}ms"
                    )
                    reviewed_segments.append(item)
                    persisted_rules.append(cached_rule)
                    continue

            def audit(
                candidate_start: int,
                candidate_end: int,
                *,
                focus_end: bool = False,
            ) -> dict[str, Any]:
                render_start = (
                    max(candidate_start, candidate_end - 2000)
                    if focus_end else candidate_start
                )
                trial = temp_root / f"segment_{index}_{render_start}_{candidate_end}.mp3"
                _render_trial(source, trial, render_start, candidate_end)
                result = _qwen_review(trial)
                if _is_price_or_cta_item(item):
                    result = _enforce_transaction_release_gap(
                        result, candidate_end, word_list, audio_duration_ms
                    )
                attempts.append({
                    "start_ms": render_start,
                    "end_ms": candidate_end,
                    "scope": "tail" if focus_end else "full",
                    **result,
                })
                return result

            review = audit(start, end, focus_end=True)
            # The first two seconds rendered above are only context for
            # judging the final word.  Never move or reject the beginning of
            # a segment in this final-endpoint-only pass.
            review = {
                **review,
                "starts_mid_sentence": False,
                "leading_residue": "",
                "start_clean": True,
            }
            if _is_price_or_cta_item(item) and review.get("end_clean"):
                confirmation = audit(start, end, focus_end=True)
                confirmation = {
                    **confirmation,
                    "starts_mid_sentence": False,
                    "leading_residue": "",
                    "start_clean": True,
                }
                review = _conservative_endpoint_review(review, confirmation)
            initial_acoustic_tail_incomplete = bool(
                review.get("acoustic_verdict_explicit")
                and not review.get("final_word_acoustically_complete", True)
            )
            start_options: list[int] = []
            needs_decoder_tail = bool(item.get("semantic_tail_trimmed"))
            semantic_ceiling = _next_hard_start(
                hard_list, original_end, audio_duration_ms
            )
            ceiling = semantic_ceiling
            hard_barrier_at_end = semantic_ceiling <= original_end
            acoustic_tail_recovery = bool(
                not review.get("final_word_acoustically_complete", True)
            )
            if acoustic_tail_recovery:
                # ASR word timestamps can place the next filler at the same
                # millisecond even though the selected word's vowel continues
                # beyond that boundary.  Permit only a tiny audition window
                # across the barrier; Qwen must confirm that the word has
                # landed and that the next utterance has not started.
                bridge_ms = (
                    HARD_BARRIER_TAIL_BRIDGE_MS
                    if hard_barrier_at_end
                    else ACOUSTIC_TAIL_BRIDGE_MS
                )
                ceiling = min(
                    audio_duration_ms,
                    max(ceiling, original_end + bridge_ms),
                )
            if _is_price_or_cta_item(item):
                # A transaction close must never borrow the opening phoneme of
                # the next utterance merely to manufacture acoustic release.
                # Search backward for an earlier complete price phrase instead.
                ceiling = min(ceiling, original_end)
            end_options = _end_candidates(
                word_list,
                sentence_list,
                original_start,
                original_end,
                ceiling,
                max_end_backtrack_ms,
                max_end_extension_ms,
            )
            if acoustic_tail_recovery:
                fine_tail_options = [
                    original_end + offset
                    for offset in (80, 160, 240)
                    if original_end + offset <= ceiling
                ]
                # If the word never lands before the next utterance, try real
                # earlier sentence/word endings before spending the whole
                # bounded trial budget on more forward variants.
                backward_options = [value for value in end_options if value < original_end]
                forward_options = [value for value in end_options if value > original_end]
                backtrack_with_release = []
                for value in backward_options[:2]:
                    backtrack_with_release.append(value)
                    for offset in (80, 160, 240):
                        if value + offset < original_end:
                            backtrack_with_release.append(value + offset)
                if hard_barrier_at_end:
                    # Only borrow the release of the selected final phoneme.
                    # Never audition far enough into a hard-discarded phrase
                    # to make its first word (for example “所以”) audible.
                    end_options = list(dict.fromkeys(
                        fine_tail_options
                        + backtrack_with_release
                        + backward_options[2:]
                    ))
                else:
                    # When the following sentence is also retained product
                    # speech, finishing that sentence is safer than deleting
                    # an already-approved product/price sentence from the end.
                    end_options = list(dict.fromkeys(
                        forward_options
                        + fine_tail_options
                        + backtrack_with_release
                        + backward_options[2:]
                    ))
            if not review["end_clean"] or not review["start_clean"] or needs_decoder_tail:
                for candidate_end in end_options:
                    if candidate_end <= start or len(attempts) >= max_trials_per_segment:
                        break
                    candidate = audit(start, candidate_end, focus_end=True)
                    if review["start_clean"] and candidate["end_clean"]:
                        review = {
                            **candidate,
                            "transcript": candidate.get("transcript") or review.get("transcript", ""),
                            "starts_mid_sentence": review.get("starts_mid_sentence", False),
                            "leading_residue": review.get("leading_residue", ""),
                            "start_clean": True,
                        }
                        end = candidate_end
                        break
            clean = bool(review["start_clean"] and review["end_clean"])
            if not clean and len(attempts) < max_trials_per_segment:
                # The independent passes above are fast, but they can miss a
                # clean utterance when both sides must move together.  Use the
                # remaining budget to audition full clips from an interleaved
                # 6-second start/end grid.
                joint_starts = [start, original_start, *start_options]
                joint_ends = [end, original_end, *end_options]
                audited_full = {
                    (int(attempt["start_ms"]), int(attempt["end_ms"]))
                    for attempt in attempts
                    if attempt.get("scope") == "full"
                }
                for candidate_start, candidate_end in _joint_boundary_candidates(
                    joint_starts, joint_ends
                ):
                    if len(attempts) >= max_trials_per_segment:
                        break
                    if (candidate_start, candidate_end) in audited_full:
                        continue
                    candidate = audit(candidate_start, candidate_end)
                    audited_full.add((candidate_start, candidate_end))
                    if candidate["start_clean"] and candidate["end_clean"]:
                        start, end, review = candidate_start, candidate_end, candidate
                        clean = True
                        break
            if strict and original_step3_boundary_is_safe and (
                not clean or start != original_start or end != original_end
            ) and not initial_acoustic_tail_incomplete and review.get(
                "final_word_acoustically_complete", True
            ):
                # Qwen's acoustic verdict is occasionally unstable for a clip
                # that Step 3 has already bounded on complete sentence edges.
                # A deterministic fallback is safe only when the *whole*
                # original candidate is at least four seconds, begins/ends on
                # known Step-3 sentence boundaries, does not touch any hard
                # discard range, and is semantically self-contained.  This
                # keeps valid product/price/quote blocks while still forbidding
                # address, filler, or half-sentence leakage.
                start, end = original_start, original_end
                clean = True
                review = {
                    **review,
                    "transcript": original_text,
                    "starts_mid_sentence": False,
                    "ends_mid_sentence": False,
                    "leading_residue": "",
                    "trailing_residue": "",
                    "start_clean": True,
                    "end_clean": True,
                    "semantic_complete": True,
                    "semantic_issues": [],
                    "final_word_acoustically_complete": True,
                    "next_utterance_started": False,
                }
                item.setdefault("boundary_adjustments", []).append(
                    f"千问试听不稳定，回退步骤3完整句边界:{start}-{end}ms"
                )
            protected_concrete_tail = bool(
                (
                    end < original_end
                    and _has_concrete_product_detail(word_list, end, original_end)
                )
                or (
                    not clean
                    and _has_concrete_product_detail(
                        word_list, original_start, original_end
                    )
                )
            )
            if not clean and strict and not protected_concrete_tail:
                if drop_unrecoverable_segments:
                    if len(asr_indexes) > 1:
                        persisted_rules.append({
                            "match_src_start_ms": match_start,
                            "match_src_end_ms": match_end,
                            "original_src_end_ms": original_end,
                            "dropped_unrecoverable": True,
                            "reason": "no_clean_boundary_after_exhaustive_review",
                            "start_candidate_count": len(start_options),
                            "end_candidate_count": len(end_options),
                            "model": model,
                            "automatic": True,
                            "attempt_count": len(attempts),
                        })
                        continue
                    raise AudioBoundaryReviewError(
                        f"片段 {index} 在 {len(attempts)} 次千问试听后仍有句中截断或残音"
                        f"（起点候选 {len(start_options)}，终点候选 {len(end_options)}）；禁止写入草稿"
                    )
                # Boundary review repairs an already-selected semantic unit;
                # it is not a second content selector.  If no perfect cut is
                # found, retain the best semantic range and expose the quality
                # state for later/manual review instead of deleting content.
                start, end = original_start, original_end
                review = {
                    **review,
                    "transcript": original_text or review.get("transcript", ""),
                    "boundary_search_exhausted": True,
                    "boundary_needs_review": True,
                }
                item.setdefault("boundary_adjustments", []).append(
                    f"语义边界搜索耗尽，保留原选中内容:{start}-{end}ms"
                )
            # Do not let an acoustic-review false positive throw away a
            # Step-3-approved product-detail tail. The original endpoint is
            # already bounded by the next hard-discard range, so restoring it
            # cannot leak address/filler speech. This is important for compact
            # tails such as “这里能看清楚吗；衣长是50的”.
            if protected_concrete_tail:
                original_text = "".join(
                    str(word.get("text") or "")
                    for word in word_list
                    if int(word.get("end", 0)) > original_start
                    and int(word.get("start", 0)) < original_end
                )
                if not semantic_completeness_issues(original_text):
                    protected_end = original_end
                    if initial_acoustic_tail_incomplete and semantic_ceiling > original_end:
                        following_sentence_ends = sorted(
                            int(sentence.get("end_ms", sentence.get("end")))
                            for sentence in sentence_list
                            if original_end
                            < int(sentence.get("end_ms", sentence.get("end")))
                            <= semantic_ceiling
                        )
                        if following_sentence_ends:
                            protected_end = following_sentence_ends[0]
                        else:
                            protected_end = min(
                                semantic_ceiling,
                                original_end + HARD_BARRIER_TAIL_BRIDGE_MS,
                            )
                    end = protected_end
                    protected_text = "".join(
                        str(word.get("text") or "")
                        for word in word_list
                        if int(word.get("end", 0)) > original_start
                        and int(word.get("start", 0)) < end
                        and not any(
                            int(word.get("start", 0)) >= block_start
                            and int(word.get("start", 0)) < block_end
                            for block_start, block_end in hard_list
                        )
                    )
                    review["transcript"] = protected_text or original_text
                    review["end_clean"] = True
                    review["ends_mid_sentence"] = False
                    review["trailing_residue"] = ""
                    review["final_word_acoustically_complete"] = True
                    clean = True
                    item.setdefault("boundary_adjustments", []).append(
                        f"保留步骤3已确认的商品细节句尾:{end}ms"
                    )
            if hard_barrier_at_end and end > original_end:
                # The borrowed source tail is acoustic release only.  Keep the
                # Step-3 transcript so a partially entered discard token can
                # never become selected narration text.
                review["transcript"] = original_text
            acoustic_end_extended = end > original_end
            semantic_end_applied = False
            best_ending_text = str(review.get("best_ending_text") or "")
            if index == last_asr_index and best_ending_text and not acoustic_end_extended:
                semantic_end = _align_best_ending_to_words(
                    best_ending_text, word_list, start, end
                )
                safe_semantic_end = bool(
                    semantic_end is not None
                    and start + 1000 <= semantic_end < end
                    and end - semantic_end <= max_end_backtrack_ms
                    and not _has_concrete_product_detail(word_list, semantic_end, end)
                )
                if safe_semantic_end:
                    end = int(semantic_end)
                    semantic_end_applied = True
                    item.setdefault("boundary_adjustments", []).append(
                        f"千问选择最佳结束句:{best_ending_text}->{end}ms"
                    )
            item["src_start_ms"] = start
            item["src_end_ms"] = end
            item["src_dur_ms"] = end - start
            if semantic_end_applied:
                item["text"] = best_ending_text
                item["confirmed_text"] = best_ending_text
            elif review.get("transcript"):
                item["text"] = review["transcript"]
                item["confirmed_text"] = review["transcript"]
            item["audio_boundary_review"] = {
                "match_src_start_ms": match_start,
                "match_src_end_ms": match_end,
                "model": model,
                "clean": clean,
                "starts_mid_sentence": review["starts_mid_sentence"],
                "ends_mid_sentence": review["ends_mid_sentence"],
                "leading_residue": review["leading_residue"],
                "trailing_residue": review["trailing_residue"],
                "best_ending_text": best_ending_text,
                "best_ending_reason": str(review.get("best_ending_reason") or ""),
                "semantic_end_applied": semantic_end_applied,
                "acoustic_end_extended": acoustic_end_extended,
                "clean_src_start_ms": start,
                "clean_src_end_ms": end,
                "attempt_count": len(attempts),
                "semantic_complete": bool(review.get("semantic_complete", True)),
                "semantic_issues": list(review.get("semantic_issues") or []),
                "final_word_acoustically_complete": bool(
                    review.get("final_word_acoustically_complete", True)
                ),
                "next_utterance_started": bool(review.get("next_utterance_started", False)),
                "boundary_search_exhausted": bool(
                    review.get("boundary_search_exhausted", False)
                ),
                "boundary_needs_review": bool(
                    review.get("boundary_needs_review", False)
                ),
            }
            item.setdefault("boundary_adjustments", []).append(
                f"千问自动音频边界审核通过:{start}-{end}ms"
            )
            reviewed_segments.append(item)
            persisted_rules.append({
                "match_src_start_ms": match_start,
                "match_src_end_ms": match_end,
                "clean_src_start_ms": start,
                "clean_src_end_ms": end,
                "confirmed_text": review.get("transcript", ""),
                "starts_mid_sentence": review["starts_mid_sentence"],
                "ends_mid_sentence": review["ends_mid_sentence"],
                "leading_residue": review["leading_residue"],
                "trailing_residue": review["trailing_residue"],
                "best_ending_text": best_ending_text,
                "best_ending_reason": str(review.get("best_ending_reason") or ""),
                "semantic_end_applied": semantic_end_applied,
                "acoustic_end_extended": acoustic_end_extended,
                "model": model,
                "automatic": True,
                "attempt_count": len(attempts),
                "semantic_complete": bool(review.get("semantic_complete", True)),
                "semantic_issues": list(review.get("semantic_issues") or []),
                "final_word_acoustically_complete": bool(
                    review.get("final_word_acoustically_complete", True)
                ),
                "next_utterance_started": bool(review.get("next_utterance_started", False)),
                "boundary_search_exhausted": bool(
                    review.get("boundary_search_exhausted", False)
                ),
                "boundary_needs_review": bool(
                    review.get("boundary_needs_review", False)
                ),
            })

    if asr_indexes and not any(
        item.get("source", "asr") == "asr" for item in reviewed_segments
    ):
        raise AudioBoundaryReviewError("音频边界处理未返回任何已选内容")
    target.write_text(json.dumps({
            "schema_version": REVIEWER_VERSION,
            "reviewer_version": REVIEWER_VERSION,
        "generated_by": "step4_qwen_audio_boundary_review",
        "model": model,
        "source_audio": fingerprint,
        "segments": persisted_rules,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return reviewed_segments
