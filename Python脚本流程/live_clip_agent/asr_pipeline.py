"""ASR v2 normalization, hotword correction and cut-point evidence."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable

from .simplified_chinese import to_simplified


RISK_TERM_PATTERN = re.compile(
    r"(?:\d+(?:\.\d+)?|[零一二两三四五六七八九十百千万]+)"
    r"(?:元|块钱|折|件|个|号|码|%|％)?|到手价|拍一发[一二三四五六七八九十\d]+"
)

# These are classification-only aliases.  The exported transcript keeps the
# ASR wording, while the selector gets stable product semantics for common
# spoken descriptions.
SEMANTIC_ALIASES = (
    ("穿一穿", "上身"),
    ("试穿", "上身"),
    ("穿着", "上身"),
    ("服装", "上身"),
    ("衣裳", "上身"),
    ("衣物", "上身"),
    ("衣着", "上身"),
    ("衣服", "上身"),
    ("款式", "版型"),
)

# ASR sentence splitting can leave a lexical item across the boundary (for
# example, a sentence ending in "衣" followed by one starting with "服").
# Only merge known, short product terms and only across a short temporal gap.
BOUNDARY_JOIN_TERMS = frozenset({
    "衣服", "服装", "衣裳", "衣物", "衣着", "面料", "版型", "做工",
    "细节", "走线", "刺绣", "搭配", "柔软", "透气", "上身", "商品",
})
BOUNDARY_JOIN_MAX_GAP_MS = 600
BOUNDARY_TRIM_CHARS = " \t\r\n，。！？；：、,.!?;:"
_CORRECTION_SEPARATOR = r"[\s，。！？；：、,.!?;:]*"


def _ms(value: Any) -> int:
    return int(round(float(value or 0)))


def _confidence(item: dict[str, Any]) -> float | None:
    for key in ("confidence", "probability", "score"):
        if item.get(key) is not None:
            return max(0.0, min(1.0, float(item[key])))
    return None


def apply_hotword_corrections(text: str, hotwords: dict[str, Any] | None) -> tuple[str, list[str]]:
    """Apply only explicit aliases; guessing product names is unsafe."""
    corrected = str(text)
    applied: list[str] = []
    corrections = (hotwords or {}).get("corrections", {})
    if isinstance(corrections, dict):
        for wrong, right in sorted(corrections.items(), key=lambda item: -len(str(item[0]))):
            wrong_text, right_text = str(wrong).strip(), str(right).strip()
            # Single-character replacements learned from a sentence diff are
            # unsafe globally (for example 是->丝 corrupts every sentence).
            # They remain visible in review history but are never applied as
            # automatic transcript rewrites.
            if len(wrong_text) < 2 or len(right_text) < 2:
                continue
            replaced, count = _replace_bounded_phrase(corrected, wrong_text, right_text)
            if count:
                corrected = replaced
                applied.append(f"{wrong_text}->{right_text}")
    return corrected, applied


def _replace_bounded_phrase(text: str, wrong: str, right: str) -> tuple[str, int]:
    """Replace a reviewed phrase while tolerating punctuation and one ASR typo."""
    compact = re.sub(_CORRECTION_SEPARATOR, "", wrong)
    if not compact:
        return text, 0

    def pattern(wildcard_index: int | None = None) -> re.Pattern[str]:
        pieces = [
            r"[^\s，。！？；：、,.!?;:]" if index == wildcard_index else re.escape(char)
            for index, char in enumerate(compact)
        ]
        return re.compile(_CORRECTION_SEPARATOR.join(pieces))

    replaced, count = pattern().subn(right, text)
    if count or len(compact) < 6:
        return replaced, count
    # A long, human-reviewed phrase remains unambiguous with one mismatched
    # character. This handles partial model corrections such as 雅 already
    # becoming 亚 before the learned phrase is applied.
    for index in range(len(compact)):
        replaced, count = pattern(index).subn(right, text, count=1)
        if count:
            return replaced, count
    return text, 0


def semantic_classification_text(text: str) -> str:
    """Return a conservative product-oriented view used only for labeling."""
    normalized = str(text or "")
    for source, target in SEMANTIC_ALIASES:
        normalized = normalized.replace(source, target)
    return normalized


def _boundary_join(left: str, right: str) -> str | None:
    left = str(left or "").rstrip(BOUNDARY_TRIM_CHARS)
    right = str(right or "").lstrip(BOUNDARY_TRIM_CHARS)
    for left_size in (1, 2):
        if len(left) < left_size:
            continue
        for right_size in (1, 2):
            if len(right) < right_size:
                continue
            token = left[-left_size:] + right[:right_size]
            if token in BOUNDARY_JOIN_TERMS:
                return token
    return None


def _merge_split_sentences(sentences: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    for sentence in sentences:
        current = dict(sentence)
        if merged:
            previous = merged[-1]
            gap = int(current.get("start_ms", 0)) - int(previous.get("end_ms", 0))
            token = _boundary_join(previous.get("text", ""), current.get("text", ""))
            same_step3_type = (
                not previous.get("content_type")
                or not current.get("content_type")
                or previous.get("content_type") == current.get("content_type")
            )
            has_full_audio_units = bool(
                previous.get('full_audio_pool_review')
                or current.get('full_audio_pool_review')
            )
            if (
                token and same_step3_type and not has_full_audio_units
                and 0 <= gap <= BOUNDARY_JOIN_MAX_GAP_MS
            ):
                source_ids = list(previous.get("source_sentence_ids") or [previous.get("sentence_id", "")])
                source_ids.extend(current.get("source_sentence_ids") or [current.get("sentence_id", "")])
                previous["text"] = f'{previous.get("text", "")}{current.get("text", "")}'
                previous["start_ms"] = min(int(previous.get("start_ms", 0)), int(current.get("start_ms", 0)))
                previous["end_ms"] = max(int(previous.get("end_ms", 0)), int(current.get("end_ms", 0)))
                previous["start"] = previous["start_ms"]
                previous["end"] = previous["end_ms"]
                previous["cut_start_ms"] = min(int(previous.get("cut_start_ms", previous["start_ms"])), int(current.get("cut_start_ms", current["start_ms"])))
                previous["cut_end_ms"] = max(int(previous.get("cut_end_ms", previous["end_ms"])), int(current.get("cut_end_ms", current["end_ms"])))
                previous["words"] = sorted(
                    list(previous.get("words") or []) + list(current.get("words") or []),
                    key=lambda item: (int(item.get("start_ms", 0)), int(item.get("end_ms", 0))),
                )
                confidences = [item.get("confidence") for item in previous["words"] if item.get("confidence") is not None]
                if confidences:
                    previous["confidence"] = round(sum(confidences) / len(confidences), 4)
                for field in ("risk_terms", "risk_flags", "corrections"):
                    previous[field] = sorted(set(previous.get(field) or []) | set(current.get(field) or []))
                previous["product_id"] = previous.get("product_id") or current.get("product_id")
                previous["source_sentence_ids"] = source_ids
                previous.setdefault("boundary_normalizations", []).append(f"{token}:sentence_boundary")
                previous["classification_text"] = semantic_classification_text(previous["text"])
                continue
        current["source_sentence_ids"] = [current.get("sentence_id", "")]
        current["classification_text"] = semantic_classification_text(current.get("text", ""))
        merged.append(current)
    for index, sentence in enumerate(merged):
        sentence["sentence_id"] = f"sentence_{index:05d}"
    return merged


def _overlapping_words(words: list[dict[str, Any]], start: int, end: int) -> list[dict[str, Any]]:
    return [word for word in words if int(word["end_ms"]) > start and int(word["start_ms"]) < end]


def normalize_asr_result(
    raw: dict[str, Any],
    hotwords: dict[str, Any] | None = None,
    *,
    cut_padding_ms: int = 150,
) -> dict[str, Any]:
    """Convert legacy ASR JSON to the evidence-rich v2 contract."""
    words: list[dict[str, Any]] = []
    for item in raw.get("words", []):
        start = _ms(item.get("start_ms", item.get("start", 0)))
        end = _ms(item.get("end_ms", item.get("end", start)))
        if end <= start:
            continue
        text, corrections = apply_hotword_corrections(str(item.get("text", "")), hotwords)
        text = to_simplified(text)
        words.append({
            "text": text,
            "start_ms": start,
            "end_ms": end,
            "confidence": _confidence(item),
            "corrections": corrections,
        })
    words.sort(key=lambda item: (item["start_ms"], item["end_ms"]))

    sentences: list[dict[str, Any]] = []
    raw_sentences = raw.get("sentences", [])
    for index, item in enumerate(raw_sentences):
        start = _ms(item.get("start_ms", item.get("start", 0)))
        end = _ms(item.get("end_ms", item.get("end", start)))
        if end <= start:
            continue
        sentence_words = _overlapping_words(words, start, end)
        if sentence_words:
            start = int(sentence_words[0]["start_ms"])
            end = int(sentence_words[-1]["end_ms"])
        text, corrections = apply_hotword_corrections(str(item.get("text", "")), hotwords)
        text = to_simplified(text)
        known_confidences = [word["confidence"] for word in sentence_words if word["confidence"] is not None]
        confidence = _confidence(item)
        if confidence is None and known_confidences:
            confidence = sum(known_confidences) / len(known_confidences)
        risk_terms = sorted(set(RISK_TERM_PATTERN.findall(text)))
        risk_flags = []
        if confidence is None:
            risk_flags.append("missing_asr_confidence")
        if risk_terms and not (item.get("verified_terms") or item.get("audio_verified")):
            risk_flags.append("unverified_number_or_price")
        previous_end = int(raw_sentences[index - 1].get("end_ms", raw_sentences[index - 1].get("end", 0))) if index else 0
        next_start = (
            int(raw_sentences[index + 1].get("start_ms", raw_sentences[index + 1].get("start", end)))
            if index + 1 < len(raw_sentences) else end + cut_padding_ms * 2
        )
        snapped_start = max(previous_end, start - min(cut_padding_ms, max(0, start - previous_end) // 2))
        snapped_end = min(next_start, end + min(cut_padding_ms, max(0, next_start - end) // 2))
        sentences.append({
            "sentence_id": f"sentence_{len(sentences):05d}",
            "text": text,
            "start_ms": start,
            "end_ms": end,
            "start": start,
            "end": end,
            "cut_start_ms": snapped_start,
            "cut_end_ms": snapped_end,
            "confidence": round(confidence, 4) if confidence is not None else None,
            "risk_terms": risk_terms,
            "risk_flags": risk_flags,
            "corrections": corrections,
            "words": sentence_words,
            "audio_verified": bool(item.get("audio_verified", False)),
            "audio_verification_original_text": item.get("audio_verification_original_text"),
            "secondary_asr_engine": item.get("secondary_asr_engine"),
            "secondary_asr_text": item.get("secondary_asr_text"),
            "secondary_asr_similarity": item.get("secondary_asr_similarity"),
            "secondary_asr_disagreement": bool(item.get("secondary_asr_disagreement", False)),
            "product_id": item.get("product_id"),
            # Step 4 carries step 3's rejected sentences into candidate
            # generation as hard temporal barriers.  Preserve the marker
            # through normalization so product-flow and visual overrides can
            # never bring filler speech back into an exported range.
            "selection_forced_discard": bool(item.get("selection_forced_discard", False)),
            "selection_soft_completion": bool(item.get("selection_soft_completion", False)),
            "step3_recommended": bool(item.get("step3_recommended", True)),
            "step3_soft_recoverable": bool(item.get("step3_soft_recoverable", False)),
            "selection_state": str(item.get("selection_state") or "keep"),
            "content_type": item.get("content_type"),
            "context_score": int(item.get("context_score", 0) or 0),
            "context_anchor_ids": list(item.get("context_anchor_ids") or []),
            "automatic_decision": str(item.get("automatic_decision") or ""),
            "experience_rescued": bool(item.get("experience_rescued", False)),
            "experience_evidence": (
                dict(item.get("experience_evidence") or {})
                if isinstance(item.get("experience_evidence"), dict) else {}
            ),
            # Step 4's listen-all classification is authoritative evidence for
            # candidate pooling.  It must survive ASR-v2 normalization; do not
            # silently fall back to Step-3/model labels afterwards.
            "full_audio_pool_review": (
                dict(item.get("full_audio_pool_review") or {})
                if isinstance(item.get("full_audio_pool_review"), dict) else {}
            ),
            "audio_pool_information_density": float(
                item.get("audio_pool_information_density", 0) or 0
            ),
            "audio_pool_boundary_needs_repair": bool(
                item.get("audio_pool_boundary_needs_repair", False)
            ),
            "step4_full_audio_pool_approved": bool(
                item.get("step4_full_audio_pool_approved", False)
            ),
            "step4_full_audio_pool_rejected": bool(
                item.get("step4_full_audio_pool_rejected", False)
            ),
        })
    sentences = _merge_split_sentences(sentences)
    return {
        "schema_version": 2,
        "language": raw.get("language", "zh"),
        "hotwords": hotwords or {},
        "words": words,
        "sentences": sentences,
    }


def speech_chunks(
    duration_ms: int,
    speech_regions: Iterable[tuple[int, int]] | None = None,
    *,
    target_ms: int = 60_000,
    min_ms: int = 30_000,
    max_ms: int = 90_000,
    overlap_ms: int = 1_500,
) -> list[dict[str, int]]:
    """Plan bounded ASR chunks around supplied VAD speech regions."""
    regions = sorted(speech_regions or [(0, duration_ms)])
    chunks: list[dict[str, int]] = []
    for region_start, region_end in regions:
        cursor = max(0, int(region_start))
        region_end = min(duration_ms, int(region_end))
        while cursor < region_end:
            end = min(region_end, cursor + min(max_ms, max(min_ms, target_ms)))
            chunks.append({"start_ms": cursor, "end_ms": end})
            if end >= region_end:
                break
            cursor = max(cursor + 1, end - overlap_ms)
    return chunks


def write_asr_v2(raw: dict[str, Any], destination: str | Path, hotwords: dict[str, Any] | None = None) -> Path:
    import json

    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(normalize_asr_result(raw, hotwords), ensure_ascii=False, indent=2), encoding="utf-8")
    return target
