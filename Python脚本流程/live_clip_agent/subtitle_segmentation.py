"""Semantic subtitle segmentation backed by ASR sentence and word timing."""

from __future__ import annotations

import re
import difflib
import unicodedata
from typing import Any, Iterable


_HARD_BREAK_RE = re.compile(r"[。！？!?；;]+")
_SOFT_BREAK_RE = re.compile(r"[，,、]+")
SUBTITLE_TARGET_CHARS = 10
SUBTITLE_MAX_CHARS = 12
_CONNECTOR_RE = re.compile(
    r"(因为|所以|但是|不过|而且|并且|然后|现在|大家|注意|这个价格|到手|送出|上链接)"
)
_FRAGMENT_END_RE = re.compile(r"(?:送出|上|链|链接|[一二三四五六七八九十百千万0-9])$")
_FRAGMENT_START_RE = re.compile(r"^(?:号(?:链接|连接)?|链接|下单|上车|元|块|件|个|来|给)")
_DANGLING_CAPTION_END_RE = re.compile(
    r"(?:我|你|他|她|它|我们|你们|这个|那个|这些|那些|今天|刚才|现在|"
    r"已经|正在|还在|准备|打算|想要|需要|可以|不能|没有|就是|因为|"
    r"所以|但是|如果|虽然|当|把|被|跟|和|与|很|非常|特别|比较|更加|一定要|是)$"
)
_DEPENDENT_CAPTION_START_RE = re.compile(
    r"^(?:了|的|吗|吧|呢|着|过|就|才|也|都|是|而且|并且|以及|跟|和|与|给|把|被)"
)

_NATURAL_BREAK_AFTER_RE = re.compile(
    r"(?:看见|看到|看清楚|看明白|听清楚|听明白|看懂|听懂)了?吗|"
    r"(?:看|玩|听|记)明白|"
    r"\d+(?:\.\d+)?(?:元|块钱?)?(?:上车|上链接|下单)"
)
_NATURAL_BREAK_BEFORE_RE = re.compile(
    r"这是|然后|这里|这衣长|衣长是|我觉得|每一分每一秒|瞬息变化|"
    r"当你|我直播间|我究竟|卖什么的"
)


def _natural_clause_pieces(text: str) -> list[str]:
    """Split punctuation-free speech at high-confidence semantic boundaries."""
    value = str(text or "")
    if not value:
        return []
    boundaries = {0, len(value)}
    for match in _NATURAL_BREAK_AFTER_RE.finditer(value):
        boundaries.add(match.end())
    for match in _NATURAL_BREAK_BEFORE_RE.finditer(value):
        boundaries.add(match.start())
    ordered = sorted(position for position in boundaries if 0 <= position <= len(value))
    return [
        value[start:end]
        for start, end in zip(ordered, ordered[1:])
        if end > start and value[start:end]
    ]


def strip_subtitle_punctuation(value: str) -> str:
    """Remove every Unicode punctuation character; never invent caption marks."""
    return "".join(
        char for char in str(value or "")
        if not unicodedata.category(char).startswith("P")
    ).strip()


def _int_time(item: dict[str, Any], *keys: str) -> int | None:
    for key in keys:
        value = item.get(key)
        if value is not None:
            try:
                return int(round(float(value)))
            except (TypeError, ValueError):
                return None
    return None


def _text(item: dict[str, Any]) -> str:
    return re.sub(r"\s+", "", str(item.get("text") or ""))


def _subtitle_text(value: Any) -> str:
    """Normalize reviewed text while retaining explicit human line breaks."""
    return re.sub(r"[ \t\r]+", "", str(value or "")).strip("\n")


def _forced_subtitle_chunks(text: str, max_chars: int) -> list[tuple[str, int, int]]:
    """Turn human-entered lines into explicit caption chunks and offsets."""
    lines = [line for line in _subtitle_text(text).split("\n") if line]
    if len(lines) <= 1:
        return _split_semantic_text("".join(lines), max_chars=max_chars)
    result: list[tuple[str, int, int]] = []
    cursor = 0
    for line in lines:
        pieces = _split_semantic_text(line, max_chars=max_chars)
        if not pieces:
            continue
        for piece, start, end in pieces:
            result.append((piece, cursor + start, cursor + end))
        cursor += len(line)
    return result


def _protected_spans(text: str) -> list[tuple[int, int]]:
    """Find tokens that must never be cut in the middle."""
    # Protect only tokens whose internal order matters. The old third branch
    # used an unrestricted Chinese-character ``+`` and consequently treated
    # an entire Chinese sentence as one indivisible word.
    pattern = re.compile(
        r"(?:自然而然|每一分每一秒|百分之百|潮起潮落|看清楚|做什么|卖什么|"
        r"工艺|细节|衣长|究竟|瞬息|自然|"
        r"\d+(?:\.\d+)?(?:\u6765)?(?:\u5143|\u5757)(?:\u94b1)?|"
        r"\d+(?:\.\d+)?|"
        # Link/product counters must use a genuine numeral prefix.  The old
        # unrestricted Chinese run could absorb preceding words (for example
        # ``上车一号链接``), incorrectly merging a future CTA subtitle into
        # the currently displayed price subtitle.
        r"[\u96f6\u4e00\u4e8c\u4e24\u4e09\u56db\u4e94\u516d\u4e03\u516b\u4e5d\u5341\u767e\u5343\u4e07]+(?:\u53f7\u94fe\u63a5|\u53f7|\u5143|\u5757(?:\u94b1)?|\u4ef6|\u5957)|"
        r"[A-Za-z]+[A-Za-z0-9']*)"
    )
    return [(match.start(), match.end()) for match in pattern.finditer(text)]


def _inside_span(position: int, spans: list[tuple[int, int]]) -> bool:
    return any(start < position < end for start, end in spans)


def _semantic_boundary_is_safe(left: str, right: str) -> bool:
    left = str(left or "").strip()
    right = str(right or "").strip()
    if not left or not right:
        return False
    # For a long predicate, ``……都是 / 瞬息变化……`` is the least disruptive
    # readable subtitle wrap.  Never shift only ``是`` onto the next caption.
    if left.endswith("都是") and not _DEPENDENT_CAPTION_START_RE.search(right):
        return not _inside_span(len(left), _protected_spans(left + right))
    if _DANGLING_CAPTION_END_RE.search(left):
        return False
    if _DEPENDENT_CAPTION_START_RE.search(right):
        return False
    return not _inside_span(len(left), _protected_spans(left + right))


def _repair_semantic_piece_boundaries(pieces: list[str], max_chars: int) -> list[str]:
    """Rebalance adjacent captions that cut through an incomplete phrase."""
    result = [str(piece) for piece in pieces if str(piece)]
    for _pass in range(3):
        changed = False
        index = 0
        while index + 1 < len(result):
            left, right = result[index], result[index + 1]
            if _semantic_boundary_is_safe(left, right):
                index += 1
                continue
            combined = left + right
            if len(combined) <= max_chars:
                result[index:index + 2] = [combined]
                changed = True
                continue
            lower = max(2, len(combined) - max_chars)
            upper = min(max_chars, len(combined) - 2)
            candidates = [
                position for position in range(lower, upper + 1)
                if _semantic_boundary_is_safe(combined[:position], combined[position:])
            ]
            if candidates:
                cut = min(
                    candidates,
                    key=lambda position: (
                        abs(position - len(left)),
                        abs(position - SUBTITLE_TARGET_CHARS),
                    ),
                )
                result[index:index + 2] = [combined[:cut], combined[cut:]]
                changed = True
            index += 1
        if not changed:
            break
    return result


def retime_repaired_subtitle_parts(
    original_parts: Iterable[tuple[str, int, int]],
    repaired_texts: Iterable[str],
) -> list[tuple[str, int, int]]:
    """Retain source timing when semantic repair redistributes characters.

    Semantic boundary repair is allowed to move characters only between
    adjacent captions.  Mapping every repaired character boundary back into
    the original caption intervals preserves word-timing evidence and any
    real pauses; globally redistributing the whole timeline by character count
    would make otherwise-correct captions drift away from speech.
    """
    original = [
        (str(text or ""), int(start), int(end))
        for text, start, end in original_parts
        if str(text or "") and int(end) > int(start)
    ]
    repaired = [str(text or "") for text in repaired_texts if str(text or "")]
    if not original or not repaired:
        return []
    original_text = "".join(item[0] for item in original)
    if "".join(repaired) != original_text:
        return []

    offsets = [0]
    for text, _start, _end in original:
        offsets.append(offsets[-1] + len(text))

    def boundary_time(position: int, *, is_start: bool) -> int:
        position = max(0, min(int(position), offsets[-1]))
        if position <= 0:
            return original[0][1]
        if position >= offsets[-1]:
            return original[-1][2]
        for index, (text, start, end) in enumerate(original):
            left, right = offsets[index], offsets[index + 1]
            if position == left:
                if is_start or index == 0:
                    return start
                return original[index - 1][2]
            if position == right:
                if is_start and index + 1 < len(original):
                    return original[index + 1][1]
                return end
            if left < position < right:
                ratio = (position - left) / max(1, len(text))
                return int(round(start + ratio * (end - start)))
        return original[-1][2]

    output: list[tuple[str, int, int]] = []
    cursor = 0
    for text in repaired:
        start = boundary_time(cursor, is_start=True)
        cursor += len(text)
        end = boundary_time(cursor, is_start=False)
        if end <= start:
            return []
        output.append((text, start, end))
    return output


def subtitle_semantic_boundary_issues(
    parts: Iterable[tuple[str, int, int] | str],
) -> list[dict[str, Any]]:
    """Report cuts that leave a grammatical prefix or split a fixed phrase."""
    texts = [
        str(item[0] if isinstance(item, tuple) else item or "").strip()
        for item in parts
    ]
    return [
        {"index": index, "left": left, "right": right}
        for index, (left, right) in enumerate(zip(texts, texts[1:]))
        if left and right and not _semantic_boundary_is_safe(left, right)
    ]


def _split_semantic_text(
    text: str,
    max_chars: int = SUBTITLE_MAX_CHARS,
    target_chars: int = SUBTITLE_TARGET_CHARS,
) -> list[tuple[str, int, int]]:
    """Split near ``target_chars`` without ever exceeding ``max_chars``.

    Semantic and protected-token boundaries win whenever possible.  The hard
    maximum remains authoritative, so an unusually long Latin/product token is
    split only as the final fallback instead of leaking an oversized caption.
    """
    text = re.sub(r"\s+", "", text or "")
    if not text:
        return []
    max_chars = max(1, int(max_chars or SUBTITLE_MAX_CHARS))
    target_chars = max(1, min(max_chars, int(target_chars or SUBTITLE_TARGET_CHARS)))

    pieces: list[str] = []
    for hard_piece in _HARD_BREAK_RE.split(text):
      for natural_piece in _natural_clause_pieces(hard_piece.strip()):
        remainder = natural_piece.strip()
        if not remainder:
            continue
        while len(remainder) > max_chars:
            spans = _protected_spans(remainder)
            candidates: list[tuple[int, int]] = []
            window_end = min(len(remainder) - 1, max_chars)
            for match in _SOFT_BREAK_RE.finditer(remainder):
                position = match.end()
                if 2 <= position <= window_end and not _inside_span(position, spans):
                    candidates.append((position, -1))
            for match in _CONNECTOR_RE.finditer(remainder):
                position = match.start()
                if 2 <= position <= window_end and not _inside_span(position, spans):
                    candidates.append((position, 0))
            for _start, end in spans:
                if 2 <= end <= window_end:
                    candidates.append((end, 0))
            # Punctuation and natural function-word boundaries are the next
            # best choices when ASR omitted punctuation.
            for position in range(2, window_end + 1):
                if _inside_span(position, spans):
                    continue
                previous = remainder[position - 1]
                following = remainder[position]
                if previous in "\u7684\u4e86\u662f\u5728\u6709\u5c31\u4e5f\u90fd\u53ef\u4ee5\u7ed9\u6765\u770b" or following in "\u56e0\u6240\u4f46\u7136\u73b0\u5927\u6ce8\u8fd9\u9001":
                    candidates.append((position, 1))
            if not candidates:
                candidates = [
                    (position, 2)
                    for position in range(2, window_end + 1)
                    if not _inside_span(position, spans)
                    and not (remainder[position - 1].isascii() and remainder[position].isascii())
                ]
            if not candidates:
                # Enforce the requested maximum even for one long protected or
                # Latin token. This is intentionally the least-preferred path.
                candidates = [(max_chars, 3)]
            cut, _priority = min(
                candidates,
                key=lambda item: (
                    item[1],
                    1 if len(remainder) - item[0] == 1 else 0,
                    abs(item[0] - target_chars),
                ),
            )
            pieces.append(remainder[:cut])
            remainder = remainder[cut:]
        if remainder:
            pieces.append(remainder)

    pieces = _repair_semantic_piece_boundaries(pieces, max_chars)
    result: list[tuple[str, int, int]] = []
    cursor = 0
    for piece in pieces:
        start = text.find(piece, cursor)
        if start < 0:
            start = cursor
        end = start + len(piece)
        result.append((piece, start, end))
        cursor = end
    return result


def _bounded_parts(
    parts: list[tuple[str, int, int]], max_chars: int,
) -> list[tuple[str, int, int]]:
    """Apply the hard caption limit after word/timing reconstruction."""
    bounded: list[tuple[str, int, int]] = []
    limit = max(1, int(max_chars or SUBTITLE_MAX_CHARS))
    for value, start, end in parts:
        text = str(value or "")
        if not text or end <= start:
            continue
        if len(text) <= limit:
            bounded.append((text, start, end))
            continue
        duration = max(1, end - start)
        text_length = max(1, len(text))
        for chunk, char_start, char_end in _split_semantic_text(text, max_chars=limit):
            chunk_start = start + round(duration * char_start / text_length)
            chunk_end = start + round(duration * char_end / text_length)
            chunk_end = max(chunk_start + 1, min(end, chunk_end))
            bounded.append((chunk, chunk_start, chunk_end))
    return bounded


def normalize_subtitle_timeline(
    parts: Iterable[tuple[str, int, int]],
) -> tuple[list[tuple[str, int, int]], int]:
    """Return a stable subtitle timeline with no simultaneous captions.

    When two captions start together, keep the one backed by the longer time
    span.  For ordinary partial overlaps, end the earlier caption at the next
    caption's start.  The repair count is exposed to Step 7's quality report.
    """
    valid: list[tuple[int, str, int, int]] = []
    repairs = 0
    for index, item in enumerate(parts):
        try:
            text, start, end = item
            start = max(0, int(start))
            end = max(0, int(end))
        except (TypeError, ValueError):
            repairs += 1
            continue
        text = str(text or "").strip()
        if not text or end <= start:
            repairs += 1
            continue
        valid.append((index, text, start, end))

    valid.sort(key=lambda item: (item[2], -(item[3] - item[2]), item[0]))
    unique_starts: list[tuple[str, int, int]] = []
    seen_starts: set[int] = set()
    for _index, text, start, end in valid:
        if start in seen_starts:
            repairs += 1
            continue
        seen_starts.add(start)
        unique_starts.append((text, start, end))

    output: list[tuple[str, int, int]] = []
    for text, start, end in unique_starts:
        if output and output[-1][2] > start:
            previous_text, previous_start, _previous_end = output[-1]
            repairs += 1
            if previous_start < start:
                output[-1] = (previous_text, previous_start, start)
            else:
                output.pop()
        output.append((text, start, end))
    return output, repairs


def _sentence_words(sentence: dict[str, Any], all_words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    embedded = sentence.get("words")
    if isinstance(embedded, list) and embedded:
        return [word for word in embedded if _text(word) and _int_time(word, "start_ms", "start") is not None]
    start = _int_time(sentence, "start_ms", "start")
    end = _int_time(sentence, "end_ms", "end")
    if start is None or end is None:
        return []
    return [
        word for word in all_words
        if _int_time(word, "end_ms", "end") is not None
        and _int_time(word, "start_ms", "start") is not None
        and _int_time(word, "end_ms", "end") > start
        and _int_time(word, "start_ms", "start") < end
    ]


def _map_corrected_position(position: int, opcodes: list[tuple[str, int, int, int, int]], raw_length: int, corrected_length: int) -> int:
    """Map a corrected-text character boundary to the raw ASR text."""
    if position <= 0:
        return 0
    if position >= corrected_length:
        return raw_length
    for _tag, raw_start, raw_end, corrected_start, corrected_end in opcodes:
        if corrected_start <= position <= corrected_end:
            if corrected_end == corrected_start:
                return raw_start
            ratio = (position - corrected_start) / (corrected_end - corrected_start)
            return max(raw_start, min(raw_end, round(raw_start + ratio * (raw_end - raw_start))))
    return raw_length


def _corrected_parts_with_timing(
    words: list[dict[str, Any]], sentence_text: str, source_start: int, source_end: int,
    max_chars: int = SUBTITLE_MAX_CHARS,
) -> list[tuple[str, int, int]]:
    """Keep corrected subtitle text while deriving timing from raw words."""
    selected: list[dict[str, Any]] = []
    for word in words:
        start = _int_time(word, "start_ms", "start")
        end = _int_time(word, "end_ms", "end")
        text = _text(word)
        if start is None or end is None or not text or end <= source_start or start >= source_end:
            continue
        item = dict(word)
        item["_start"] = max(start, source_start)
        item["_end"] = min(end, source_end)
        selected.append(item)
    if not selected:
        return []

    raw_text = "".join(_text(word) for word in selected)
    corrected_text = _subtitle_text(sentence_text)
    matching_text = corrected_text.replace("\n", "")
    if not raw_text or not matching_text:
        return []
    opcodes = difflib.SequenceMatcher(None, raw_text, matching_text, autojunk=False).get_opcodes()
    semantic = _forced_subtitle_chunks(corrected_text, max_chars=max_chars)
    raw_offsets = [0]
    for word in selected:
        raw_offsets.append(raw_offsets[-1] + len(_text(word)))

    def boundary_time(raw_position: int, *, is_start: bool) -> int:
        """Map a raw-character boundary into a word or inside-word time.

        Faster-Whisper occasionally returns one token containing several
        semantic clauses.  Restricting cuts to token edges then moves a
        caption boundary by multiple spoken words.  Interpolating only inside
        that token keeps the verified word envelope while allowing the
        semantic boundary to land where the corresponding characters begin.
        """
        position = max(0, min(int(raw_position), raw_offsets[-1]))
        if position <= 0:
            return int(selected[0]["_start"])
        if position >= raw_offsets[-1]:
            return int(selected[-1]["_end"])
        for index, word in enumerate(selected):
            char_start = raw_offsets[index]
            char_end = raw_offsets[index + 1]
            if position == char_start:
                if is_start or index == 0:
                    return int(word["_start"])
                return int(selected[index - 1]["_end"])
            if position == char_end:
                if is_start and index + 1 < len(selected):
                    return int(selected[index + 1]["_start"])
                return int(word["_end"])
            if char_start < position < char_end:
                ratio = (position - char_start) / max(1, char_end - char_start)
                return int(round(word["_start"] + ratio * (word["_end"] - word["_start"])))
        return int(selected[-1]["_end"])

    result: list[tuple[str, int, int]] = []
    for text, corrected_start, corrected_end in semantic:
        raw_start = _map_corrected_position(corrected_start, opcodes, len(raw_text), len(matching_text))
        raw_end = _map_corrected_position(corrected_end, opcodes, len(raw_text), len(matching_text))
        # A standalone corrected chunk that maps to zero raw characters has no
        # ASR timing evidence.  Assigning it to the nearest word makes it start
        # together with the next real caption (for example an inserted
        # "一号链接" before "我觉得……"), which creates overlapping subtitles.
        # Corrections that also contain real ASR text still have a non-zero raw
        # span and remain authoritative.
        if raw_end <= raw_start:
            continue
        start = max(0, boundary_time(raw_start, is_start=True) - source_start)
        end = max(start + 1, boundary_time(raw_end, is_start=False) - source_start)
        result.append((text, start, end))
    return _bounded_parts(result, max_chars)


def _parts_for_words(
    words: list[dict[str, Any]], sentence_text: str, source_start: int, source_end: int,
    max_chars: int = SUBTITLE_MAX_CHARS,
) -> list[tuple[str, int, int]]:
    selected: list[dict[str, Any]] = []
    for word in words:
        start = _int_time(word, "start_ms", "start")
        end = _int_time(word, "end_ms", "end")
        text = _text(word)
        if start is None or end is None or not text or end <= source_start or start >= source_end:
            continue
        item = dict(word)
        item["_start"] = max(start, source_start)
        item["_end"] = min(end, source_end)
        selected.append(item)
    if not selected:
        return []

    joined = "".join(_text(word) for word in selected)
    corrected_text = _subtitle_text(sentence_text)
    full_sentence_text = "".join(_text(word) for word in words)
    # A source-range trim may contain only part of a sentence. In that case
    # do not map the full corrected sentence onto the partial word range.
    if corrected_text and len(selected) == len(words):
        corrected_parts = _corrected_parts_with_timing(
            words, sentence_text, source_start, source_end, max_chars=max_chars
        )
        if corrected_parts:
            return corrected_parts
    semantic = _forced_subtitle_chunks(corrected_text or joined, max_chars=max_chars)
    if not semantic:
        return []

    result: list[tuple[str, int, int]] = []
    word_cursor = 0
    for text, _start_char, end_char in semantic:
        target_chars = max(1, end_char - _start_char)
        end_cursor = word_cursor
        accumulated_chars = 0
        while end_cursor < len(selected) and accumulated_chars < target_chars:
            accumulated_chars += len(_text(selected[end_cursor]))
            end_cursor += 1
        if end_cursor <= word_cursor:
            continue
        chunk_words = selected[word_cursor:end_cursor]
        chunk_text = "".join(_text(word) for word in chunk_words)
        result.append((chunk_text, chunk_words[0]["_start"] - source_start, chunk_words[-1]["_end"] - source_start))
        word_cursor = end_cursor
    if word_cursor < len(selected):
        tail = selected[word_cursor:]
        result.append(("".join(_text(word) for word in tail), tail[0]["_start"] - source_start, tail[-1]["_end"] - source_start))
    return _bounded_parts(result, max_chars)


def semantic_subtitle_parts(
    sentences: Iterable[dict[str, Any]],
    words: list[dict[str, Any]],
    source_start_ms: int,
    source_end_ms: int,
    target_duration_ms: int,
    max_chars: int = SUBTITLE_MAX_CHARS,
) -> list[tuple[str, int, int]]:
    """Return semantic subtitle chunks relative to the selected clip start."""
    sentence_list = list(sentences)
    if not sentence_list and words:
        # Legacy ASR files may contain only words. Reconstruct sentence-like
        # units from natural pauses, without the old arbitrary character cap.
        current: list[dict[str, Any]] = []
        for word in sorted(words, key=lambda item: _int_time(item, "start_ms", "start") or 0):
            start = _int_time(word, "start_ms", "start")
            end = _int_time(word, "end_ms", "end")
            if start is None or end is None:
                continue
            if current:
                previous_end = _int_time(current[-1], "end_ms", "end") or start
                if start - previous_end >= 500:
                    sentence_list.append({
                        "text": "".join(_text(item) for item in current),
                        "start_ms": _int_time(current[0], "start_ms", "start"),
                        "end_ms": previous_end,
                        "words": current,
                    })
                    current = []
            current.append(word)
        if current:
            sentence_list.append({
                "text": "".join(_text(item) for item in current),
                "start_ms": _int_time(current[0], "start_ms", "start"),
                "end_ms": _int_time(current[-1], "end_ms", "end"),
                "words": current,
            })

    output: list[tuple[str, int, int]] = []
    source_span_ms = max(1, source_end_ms - source_start_ms)
    timeline_scale = target_duration_ms / source_span_ms if target_duration_ms > 0 else 1.0
    for sentence in sentence_list:
        sentence_start = _int_time(sentence, "start_ms", "start")
        sentence_end = _int_time(sentence, "end_ms", "end")
        if sentence_start is None or sentence_end is None or sentence_end <= source_start_ms or sentence_start >= source_end_ms:
            continue
        start = max(source_start_ms, sentence_start)
        end = min(source_end_ms, sentence_end)
        sentence_words = _sentence_words(sentence, words)
        parts = _parts_for_words(
            sentence_words, _subtitle_text(sentence.get("text")), source_start_ms, source_end_ms,
            max_chars=max_chars,
        )
        if not parts:
            text = _text(sentence)
            if text and end > start:
                parts = [(text, start - source_start_ms, end - source_start_ms)]
        for text, rel_start, rel_end in parts:
            # A clip may be re-encoded or speed-adjusted after ASR. Keep the
            # subtitle attached to the audio by mapping source-relative time
            # onto the actual target duration before clamping.
            rel_start = max(0, min(int(round(rel_start * timeline_scale)), target_duration_ms))
            rel_end = max(0, min(int(round(rel_end * timeline_scale)), target_duration_ms))
            if text and rel_end > rel_start:
                output.append((text, rel_start, rel_end))
    # Step-3 sentence text can contain a corrected value slightly before its
    # word timestamp, while the next sentence begins with the same short value
    # at the real acoustic boundary (for example ``衣长是66`` + ``是66``).
    # Keep the timed occurrence and remove the premature suffix so captions do
    # not repeat a phrase that the audio says only once.
    deduped: list[tuple[str, int, int]] = []
    for item in output:
        if deduped and item[1] - deduped[-1][2] <= 220:
            previous = deduped[-1]
            maximum_overlap = min(len(previous[0]), len(item[0]))
            overlap = next(
                (
                    size for size in range(maximum_overlap, 1, -1)
                    if previous[0].endswith(item[0][:size])
                ),
                0,
            )
            if overlap == len(item[0]) and item[2] - item[1] <= 900:
                trimmed_previous = previous[0][:-overlap]
                if trimmed_previous:
                    deduped[-1] = (
                        trimmed_previous,
                        previous[1],
                        previous[2],
                    )
                else:
                    deduped.pop()
        deduped.append(item)

    merged: list[tuple[str, int, int]] = []
    for item in deduped:
        if merged:
            previous = merged[-1]
            gap = item[1] - previous[2]
            if gap <= 220 and _FRAGMENT_END_RE.search(previous[0]) and _FRAGMENT_START_RE.search(item[0]):
                match = _FRAGMENT_START_RE.match(item[0])
                prefix = match.group(0) if match else item[0]
                if prefix == item[0]:
                    merged[-1] = (previous[0] + item[0], previous[1], item[2])
                    continue
                prefix_duration = max(1, int((item[2] - item[1]) * len(prefix) / max(1, len(item[0]))))
                prefix_end = min(item[2], item[1] + prefix_duration)
                merged[-1] = (previous[0] + prefix, previous[1], prefix_end)
                merged.append((item[0][len(prefix):], prefix_end, item[2]))
                continue
        merged.append(item)
    bounded = _bounded_parts(merged, max_chars)
    normalized, _repairs = normalize_subtitle_timeline(bounded)
    return normalized


def confirmed_text_subtitle_parts(
    confirmed_text: str,
    words: list[dict[str, Any]],
    source_start_ms: int,
    source_end_ms: int,
    target_duration_ms: int,
    max_chars: int = SUBTITLE_MAX_CHARS,
) -> list[tuple[str, int, int]]:
    """Use reviewed Step-4 text while retaining the selected words' timing."""
    scoped_words = []
    for word in words:
        start = _int_time(word, "start_ms", "start")
        end = _int_time(word, "end_ms", "end")
        if start is None or end is None or end <= source_start_ms or start >= source_end_ms:
            continue
        scoped_words.append(word)
    if not confirmed_text or not scoped_words:
        return []
    sentence = {
        "text": confirmed_text,
        "start_ms": source_start_ms,
        "end_ms": source_end_ms,
        "words": scoped_words,
    }
    return semantic_subtitle_parts(
        [sentence],
        words,
        source_start_ms,
        source_end_ms,
        target_duration_ms,
        max_chars=max_chars,
    )
