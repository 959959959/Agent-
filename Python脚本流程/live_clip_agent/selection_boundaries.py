"""Close selected ASR ranges on complete spoken-token boundaries."""

from __future__ import annotations

import copy
from typing import Any, Iterable


COMMON_PROTECTED_TERMS = (
    "蕾丝",
    "桑蚕丝",
    "莱赛尔",
    "天丝",
    "吊牌",
    "块钱",
)
LEADING_PARTICLES = {"吗", "呢", "吧", "嘛", "呀", "啊", "哦", "嗯"}
TRAILING_PARTICLES = {"吗", "呢", "吧", "嘛", "呀", "啊"}


def _time(item: dict[str, Any], primary: str, fallback: str) -> int | None:
    value = item.get(primary, item.get(fallback))
    try:
        return int(round(float(value))) if value is not None else None
    except (TypeError, ValueError):
        return None


def _text(item: dict[str, Any]) -> str:
    return "".join(str(item.get("text") or "").split())


def _normalized_words(words: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for raw in words:
        start = _time(raw, "start_ms", "start")
        end = _time(raw, "end_ms", "end")
        text = _text(raw)
        if start is None or end is None or end < start or not text:
            continue
        result.append({**raw, "text": text, "start_ms": start, "end_ms": end})
    return sorted(result, key=lambda item: (item["start_ms"], item["end_ms"]))


def _hotword_terms(hotwords: dict[str, Any] | None) -> list[str]:
    values: list[str] = list(COMMON_PROTECTED_TERMS)
    if isinstance(hotwords, dict):
        for key in ("product_names", "terms", "materials", "aliases"):
            raw = hotwords.get(key, [])
            if isinstance(raw, str):
                raw = [raw]
            if isinstance(raw, (list, tuple, set)):
                values.extend(str(item).strip() for item in raw if str(item).strip())
    return sorted(set(values), key=len, reverse=True)


def _crossing_term(
    words: list[dict[str, Any]], boundary_index: int, terms: Iterable[str]
) -> tuple[int, int, str] | None:
    """Return the word range of the longest term crossing a word boundary."""
    if boundary_index <= 0 or boundary_index >= len(words):
        return None
    window_start = max(0, boundary_index - 5)
    window_end = min(len(words), boundary_index + 5)
    texts = [_text(word) for word in words[window_start:window_end]]
    offsets = [0]
    for value in texts:
        offsets.append(offsets[-1] + len(value))
    joined = "".join(texts)
    boundary_char = offsets[boundary_index - window_start]
    best: tuple[int, int, str] | None = None
    for term in terms:
        cursor = 0
        while (position := joined.find(term, cursor)) >= 0:
            term_end = position + len(term)
            if position < boundary_char < term_end:
                first = next(
                    index for index in range(len(texts)) if offsets[index + 1] > position
                )
                last = next(
                    index for index in range(first, len(texts)) if offsets[index + 1] >= term_end
                )
                candidate = (window_start + first, window_start + last + 1, term)
                if best is None or len(candidate[2]) > len(best[2]):
                    best = candidate
            cursor = position + 1
    return best


def _range_word_indices(
    words: list[dict[str, Any]], start_ms: int, end_ms: int
) -> tuple[int, int] | None:
    selected = [
        index
        for index, word in enumerate(words)
        if word["end_ms"] > start_ms and word["start_ms"] < end_ms
    ]
    if not selected:
        return None
    return selected[0], selected[-1] + 1


def close_selected_boundaries(
    segments: Iterable[dict[str, Any]],
    words: Iterable[dict[str, Any]],
    *,
    hotwords: dict[str, Any] | None = None,
    max_join_gap_ms: int = 250,
) -> list[dict[str, Any]]:
    """Trim dangling lead particles and extend cuts to complete lexical claims."""
    normalized = _normalized_words(words)
    if not normalized:
        return [copy.deepcopy(item) for item in segments]
    terms = _hotword_terms(hotwords)
    result: list[dict[str, Any]] = []
    for raw in segments:
        item = copy.deepcopy(raw)
        if item.get("source", "asr") != "asr":
            result.append(item)
            continue
        try:
            original_start = int(item["src_start_ms"])
            original_end = int(item["src_end_ms"])
        except (KeyError, TypeError, ValueError):
            result.append(item)
            continue
        word_range = _range_word_indices(normalized, original_start, original_end)
        if word_range is None:
            result.append(item)
            continue
        first, last = word_range
        adjustments: list[str] = []

        # A leading sentence-final particle belongs to the preceding phrase.
        # Dropping it is preferable to starting a new product shot with "吗/吧".
        while first < last - 1 and _text(normalized[first]) in LEADING_PARTICLES:
            adjustments.append(f"删除开头孤立语气词:{_text(normalized[first])}")
            first += 1

        # If the remaining start still splits a protected fashion term, include
        # its missing prefix (for example 蕾|丝).
        start_term = _crossing_term(normalized, first, terms)
        if start_term is not None:
            term_first, _term_last, term = start_term
            if normalized[first]["start_ms"] - normalized[term_first]["end_ms"] <= max_join_gap_ms:
                first = term_first
                adjustments.append(f"补齐开头词组:{term}")

        # Complete a protected term crossing the end (桑蚕|丝、块|钱).
        end_term = _crossing_term(normalized, last, terms)
        if end_term is not None:
            _term_first, term_last, term = end_term
            if normalized[term_last - 1]["start_ms"] - normalized[last - 1]["end_ms"] <= max_join_gap_ms:
                last = term_last
                adjustments.append(f"补齐结尾词组:{term}")

        # Complete question/statement particles that start exactly after the
        # selected sentence, without swallowing the following sentence.
        if last < len(normalized):
            next_word = normalized[last]
            gap = next_word["start_ms"] - normalized[last - 1]["end_ms"]
            if gap <= max_join_gap_ms and _text(next_word) in TRAILING_PARTICLES:
                last += 1
                adjustments.append(f"补齐结尾语气词:{_text(next_word)}")

        new_start = normalized[first]["start_ms"]
        new_end = normalized[last - 1]["end_ms"]
        selected_words = normalized[first:last]
        rebuilt_text = "".join(_text(word) for word in selected_words)
        if new_start != original_start or new_end != original_end:
            item["original_src_start_ms"] = original_start
            item["original_src_end_ms"] = original_end
        item["src_start_ms"] = new_start
        item["src_end_ms"] = new_end
        item["src_dur_ms"] = new_end - new_start
        item["text"] = rebuilt_text
        item.setdefault("confirmed_text", rebuilt_text)
        if adjustments:
            item["boundary_adjustments"] = adjustments
        result.append(item)
    return result
