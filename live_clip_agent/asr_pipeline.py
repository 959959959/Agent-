"""ASR v2 normalization, hotword correction and cut-point evidence."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable


RISK_TERM_PATTERN = re.compile(
    r"(?:\d+(?:\.\d+)?|[零一二两三四五六七八九十百千万]+)"
    r"(?:元|块钱|折|件|个|号|码|%|％)?|到手价|拍一发[一二三四五六七八九十\d]+"
)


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
        for wrong, right in corrections.items():
            if wrong and str(wrong) in corrected:
                corrected = corrected.replace(str(wrong), str(right))
                applied.append(f"{wrong}->{right}")
    return corrected, applied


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
        known_confidences = [word["confidence"] for word in sentence_words if word["confidence"] is not None]
        confidence = _confidence(item)
        if confidence is None and known_confidences:
            confidence = sum(known_confidences) / len(known_confidences)
        risk_terms = sorted(set(RISK_TERM_PATTERN.findall(text)))
        risk_flags = []
        if confidence is None:
            risk_flags.append("missing_asr_confidence")
        if risk_terms and not item.get("verified_terms"):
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
            "product_id": item.get("product_id"),
        })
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
