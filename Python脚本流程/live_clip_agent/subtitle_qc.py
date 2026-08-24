"""Auditable subtitle/ASR quality signals shared by Step 3 and the client.

The helpers in this module never silently replace speech.  They align an
optional second ASR transcript with the timestamped primary transcript and
produce automatic retry and quality-gate signals.  Only an audio-grounded
verifier may replace a disputed transcript.
"""

from __future__ import annotations

import difflib
import re
from typing import Any, Iterable


_PUNCTUATION_RE = re.compile(r"[\s，。！？；：、,.!?;:'\"“”‘’（）()【】\[\]]+")
_NUMBER_RE = re.compile(r"(?:\d+(?:\.\d+)?|[零〇一二两三四五六七八九十百千万亿]+)")
_TRADITIONAL_HINTS = set(
    "\u4f86\u9019\u500b\u70ba\u8207\u5f8c\u88e1\u9ebc\u9084\u958b\u8ca8\u93c8"
    "\u50f9\u767c\u73fe\u898b\u8aaa\u8b93\u9ede\u865f\u96d9\u689d\u5c0d\u5f9e\u6703"
)


def compact_text(value: Any) -> str:
    return _PUNCTUATION_RE.sub("", str(value or "")).lower()


def text_similarity(left: Any, right: Any) -> float:
    a, b = compact_text(left), compact_text(right)
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def _time(item: dict[str, Any], key: str) -> int:
    aliases = (key, f"{key}_ms", f"cut_{key}_ms")
    for alias in aliases:
        if item.get(alias) is not None:
            try:
                return int(item[alias])
            except (TypeError, ValueError):
                continue
    return 0


def _overlap_ms(left: dict[str, Any], right: dict[str, Any]) -> int:
    return max(0, min(_time(left, "end"), _time(right, "end")) - max(_time(left, "start"), _time(right, "start")))


def align_secondary_transcript(
    sentences: list[dict[str, Any]],
    secondary_segments: Iterable[dict[str, Any]],
    *,
    disagreement_threshold: float = 0.78,
    engine: str = "funasr",
) -> dict[str, Any]:
    """Attach overlapping second-ASR evidence without overwriting primary text."""
    segments = [dict(item) for item in secondary_segments if compact_text(item.get("text"))]
    compared = disagreements = 0
    for sentence in sentences:
        overlaps = [
            item for item in segments
            if _overlap_ms(sentence, item) > 0
        ]
        if not overlaps:
            continue
        overlaps.sort(key=lambda item: (_time(item, "start"), _time(item, "end")))
        secondary_text = "".join(str(item.get("text") or "") for item in overlaps)
        if not compact_text(secondary_text):
            continue
        score = text_similarity(sentence.get("text"), secondary_text)
        compared += 1
        disagrees = score < disagreement_threshold
        disagreements += int(disagrees)
        sentence.update({
            "secondary_asr_engine": engine,
            "secondary_asr_text": secondary_text,
            "secondary_asr_similarity": round(score, 4),
            "secondary_asr_disagreement": disagrees,
        })
        if disagrees:
            sentence["requires_audio_review"] = True
    return {
        "engine": engine,
        "segment_count": len(segments),
        "compared_sentence_count": compared,
        "disagreement_count": disagreements,
        "disagreement_threshold": disagreement_threshold,
    }


def _confidence(sentence: dict[str, Any]) -> float | None:
    values: list[float] = []
    for word in sentence.get("words") or []:
        value = word.get("confidence", word.get("probability"))
        try:
            if value is not None:
                values.append(float(value))
        except (TypeError, ValueError):
            continue
    if values:
        return sum(values) / len(values)
    try:
        value = sentence.get("confidence")
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def _repetition_issue(text: str) -> bool:
    compact = compact_text(text)
    return bool(re.search(r"(.{2,5})\1", compact))


def annotate_automatic_review_signals(
    sentences: list[dict[str, Any]],
) -> int:
    """Mark deterministic text anomalies for audio-grounded re-listening."""
    marked = 0
    for sentence in sentences:
        text = str(sentence.get("text") or "")
        signals: list[str] = []
        if _repetition_issue(text):
            signals.append("abnormal_repetition")
        if any(char in _TRADITIONAL_HINTS for char in text):
            signals.append("traditional_or_mixed_script")
        if signals:
            sentence["automatic_review_signals"] = signals
            if not sentence.get("requires_audio_review"):
                marked += 1
            sentence["requires_audio_review"] = True
    return marked


def build_subtitle_qc_report(
    sentences: list[dict[str, Any]],
    *,
    secondary_status: dict[str, Any] | None = None,
    verify_threshold: float = 0.88,
) -> dict[str, Any]:
    """Build a stable JSON report consumed by the whole-plan review UI."""
    issues: list[dict[str, Any]] = []
    for index, sentence in enumerate(sentences):
        text = str(sentence.get("text") or "").strip()
        if not text:
            continue
        confidence = _confidence(sentence)
        reasons: list[str] = []
        audio_verified = bool(sentence.get("audio_verified"))
        if not audio_verified and (confidence is None or confidence < verify_threshold):
            reasons.append("low_asr_confidence")
        if not audio_verified and sentence.get("secondary_asr_disagreement"):
            reasons.append("secondary_asr_disagreement")
        if _NUMBER_RE.search(text) and not audio_verified:
            reasons.append("number_not_audio_verified")
        if any(char in _TRADITIONAL_HINTS for char in text):
            reasons.append("traditional_or_mixed_script")
        if _repetition_issue(text):
            reasons.append("abnormal_repetition")
        if sentence.get("audio_verification_rejected"):
            reasons.append("audio_verification_inconclusive")
        if not reasons:
            continue
        high = {"secondary_asr_disagreement", "number_not_audio_verified", "audio_verification_inconclusive"}
        secondary_text = str(sentence.get("secondary_asr_text") or "").strip()
        issues.append({
            "issue_id": f"subtitle-qc-{index:05d}",
            "sentence_index": index,
            "start_ms": _time(sentence, "start"),
            "end_ms": _time(sentence, "end"),
            "text": text,
            "suggested_text": secondary_text if sentence.get("secondary_asr_disagreement") else "",
            "secondary_asr_text": secondary_text,
            "secondary_asr_similarity": sentence.get("secondary_asr_similarity"),
            "confidence": None if confidence is None else round(confidence, 4),
            "audio_verified": audio_verified,
            "severity": "high" if high.intersection(reasons) else "medium",
            "reasons": reasons,
            "requires_automatic_resolution": True,
        })
    high_count = sum(item["severity"] == "high" for item in issues)
    return {
        "schema_version": 1,
        "passed": high_count == 0,
        "requires_automatic_resolution": bool(issues),
        "sentence_count": len(sentences),
        "issue_count": len(issues),
        "high_risk_count": high_count,
        "verify_threshold": verify_threshold,
        "secondary_asr": dict(secondary_status or {}),
        "issues": issues,
    }


def discard_unresolved_high_risk_sentences(
    sentences: list[dict[str, Any]],
    report: dict[str, Any],
    *,
    minimum_safe_duration_ms: int = 8_000,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Remove only unresolved high-risk rows when enough safe speech remains.

    This is the fully automatic alternative to a human-review pause.  It
    favors subtitle precision over coverage: uncertain speech is omitted, and
    the task may continue only when the retained transcript is independently
    viable.
    """
    rejected_indexes = {
        int(item["sentence_index"])
        for item in report.get("issues", [])
        if item.get("severity") == "high" and item.get("sentence_index") is not None
    }
    if not rejected_indexes:
        return list(sentences), [], sum(
            max(0, int(item.get("end", 0)) - int(item.get("start", 0)))
            for item in sentences
        )
    retained = [
        item for index, item in enumerate(sentences)
        if index not in rejected_indexes
    ]
    safe_duration_ms = sum(
        max(0, int(item.get("end", 0)) - int(item.get("start", 0)))
        for item in retained
    )
    if not retained or safe_duration_ms < max(1_000, int(minimum_safe_duration_ms)):
        return list(sentences), [], safe_duration_ms
    discarded = [
        {
            **sentences[index],
            "automatic_discard_reason": "unresolved_high_risk_subtitle",
        }
        for index in sorted(rejected_indexes)
        if 0 <= index < len(sentences)
    ]
    return retained, discarded, safe_duration_ms
