"""Reference-only lightweight ranking for overlapping ASR time windows.

The production client intentionally keeps this model dependency-free.  It is
trained at runtime from positive/negative phrases extracted from the program's
``reference_samples`` table; completed task drafts are not training inputs.
"""

from __future__ import annotations

from collections import Counter
import math
import re
from typing import Any, Iterable


_CLEAN_RE = re.compile(r"[^\u4e00-\u9fffA-Za-z0-9]+")
_HOOK_RE = re.compile(r"不要眨眼|看清楚|注意看|姐妹们|有福气|错过|只有\d*件|没得多|最后")
_VALUE_RE = re.compile(r"正品|原版|专柜|面料|材质|工艺|做工|版型|细节|上身|裤长|衣长|品质|供应链|高定")
_PAIN_RE = re.compile(r"\d+(?:万|千)|太贵|买不起|专柜价|原价|价格落差")
_CTA_RE = re.compile(r"喜欢吗|要的扣一|扣一|上车|挂车|链接|要不要|抢|拿下|改价")
_HARD_NEGATIVE_RE = re.compile(r"算了|不需要讲|休息|吃饭|演唱会|人民日报|教育下去|笨死|不用讲解|结束")


def normalize_text(value: Any) -> str:
    return _CLEAN_RE.sub("", str(value or "")).lower()


def _ngrams(text: str, sizes: Iterable[int] = (2, 3, 4)) -> set[str]:
    value = normalize_text(text)
    grams: set[str] = set()
    for size in sizes:
        grams.update(value[index:index + size] for index in range(max(0, len(value) - size + 1)))
    return grams


def train_reference_model(policy: dict[str, Any] | None) -> dict[str, Any]:
    """Train a compact multinomial log-odds model from reference examples."""
    ranker = (policy or {}).get("temporal_ranker", {}) if isinstance(policy, dict) else {}
    positive = [normalize_text(item) for item in ranker.get("positive_phrases", [])]
    negative = [normalize_text(item) for item in ranker.get("negative_phrases", [])]
    positive = [item for item in positive if len(item) >= 4]
    negative = [item for item in negative if len(item) >= 4]
    positive_docs: Counter[str] = Counter()
    negative_docs: Counter[str] = Counter()
    for item in positive:
        positive_docs.update(_ngrams(item))
    for item in negative:
        negative_docs.update(_ngrams(item))
    vocabulary = set(positive_docs) | set(negative_docs)
    weights: dict[str, float] = {}
    positive_total = max(1, len(positive))
    negative_total = max(1, len(negative))
    for gram in vocabulary:
        # Smoothed document-frequency log odds. Rare one-sided n-grams are
        # bounded so a single noisy ASR phrase cannot dominate the ranking.
        pos = (positive_docs[gram] + 1.5) / (positive_total + 3.0)
        neg = (negative_docs[gram] + 1.5) / (negative_total + 3.0)
        weights[gram] = max(-2.2, min(2.2, math.log(pos / neg)))
    prior = math.log((len(positive) + 2.0) / (len(negative) + 2.0))
    return {
        "weights": weights,
        "prior": max(-1.2, min(1.2, prior)),
        "positive_count": len(positive),
        "negative_count": len(negative),
        "trained": bool(positive and negative and weights),
        "source": "program_reference_samples_only",
    }


def score_reference_text(text: str, model: dict[str, Any]) -> float:
    """Return a calibrated 0..1 probability-like reference score."""
    grams = _ngrams(text)
    if not grams or not model.get("trained"):
        return 0.5
    values = [float(model.get("weights", {}).get(gram, 0.0)) for gram in grams]
    informative = sorted(values, key=abs, reverse=True)[:48]
    evidence = sum(informative) / max(6.0, math.sqrt(len(informative)) * 3.5)
    logit = float(model.get("prior", 0.0)) * 0.25 + evidence
    return round(1.0 / (1.0 + math.exp(-max(-8.0, min(8.0, logit)))), 4)


def commercial_structure(text: str) -> tuple[list[str], dict[str, float]]:
    """Extract broad sales roles; these are constraints, not final scores."""
    value = normalize_text(text)
    details = {
        "hook": 1.0 if _HOOK_RE.search(value) else 0.0,
        "product": 1.0 if _VALUE_RE.search(value) else 0.0,
        "pain": 1.0 if _PAIN_RE.search(value) else 0.0,
        "cta": 1.0 if _CTA_RE.search(value) else 0.0,
        "hard_negative": 1.0 if _HARD_NEGATIVE_RE.search(value) else 0.0,
    }
    structure: list[str] = []
    if details["hook"]:
        structure.append("hook")
    if details["pain"]:
        structure.append("pain")
    if details["product"]:
        structure.append("product_demo")
    if details["cta"]:
        structure.append("price_cta")
    return structure, details


def build_overlapping_candidates(
    sentences: list[dict[str, Any]],
    policy: dict[str, Any] | None,
    *,
    minimum_ms: int = 1_200,
    maximum_ms: int = 8_000,
    maximum_gap_ms: int = 1_500,
    lighthouse_windows: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Create 1-3 sentence windows so segmentation errors do not erase value."""
    model = train_reference_model(policy)
    candidates: list[dict[str, Any]] = []
    for start_index, first in enumerate(sentences):
        if first.get("selection_forced_discard"):
            continue
        group: list[dict[str, Any]] = []
        for end_index in range(start_index, min(len(sentences), start_index + 3)):
            item = sentences[end_index]
            if item.get("selection_forced_discard"):
                break
            item_start = int(item.get("start_ms", item.get("start", 0)))
            item_end = int(item.get("end_ms", item.get("end", item_start)))
            if group:
                previous_end = int(group[-1].get("end_ms", group[-1].get("end", 0)))
                if item_start - previous_end > maximum_gap_ms:
                    break
            group.append(item)
            start_ms = int(first.get("start_ms", first.get("start", 0)))
            end_ms = item_end
            duration_ms = end_ms - start_ms
            if duration_ms > maximum_ms:
                break
            if duration_ms < minimum_ms:
                continue
            text = "".join(str(row.get("text") or "") for row in group)
            structure, semantic = commercial_structure(text)
            reference_score = score_reference_text(text, model)
            lighthouse_score = _lighthouse_overlap_score(start_ms, end_ms, lighthouse_windows or [])
            commercial_score = max(semantic["hook"], semantic["product"], semantic["pain"], semantic["cta"])
            # Keep a complete audit pool, but mark only commercially plausible
            # windows as eligible for automatic promotion in Step 4.
            eligible = bool(
                not semantic["hard_negative"]
                and (structure or reference_score >= 0.52 or lighthouse_score >= 0.58)
            )
            candidates.append({
                "candidate_id": f"temporal_{start_index:03d}_{end_index:03d}",
                "start_ms": start_ms,
                "end_ms": end_ms,
                "duration_ms": duration_ms,
                "text": text,
                "sentence_ids": [str(row.get("sentence_id") or "") for row in group],
                "structure": structure or ["product_demo"],
                "roles": ["hook"] if "hook" in structure else [],
                "context_complete": not bool(re.match(r"^(了|呢|啊|的|然后|所以)", normalize_text(text))),
                "reference_ranker_score": reference_score,
                "lighthouse_shadow_score": round(lighthouse_score, 4),
                "commercial_signal_score": round(commercial_score, 4),
                "semantic_sales_signals": semantic,
                "temporal_shadow_candidate": True,
                "automatic_eligible": eligible,
                "risk_flags": ["reference_hard_negative"] if semantic["hard_negative"] else [],
            })
    candidates.sort(key=lambda item: (item["start_ms"], item["end_ms"]))
    return candidates, {
        "schema_version": 1,
        "model": "reference_char_ngram_log_odds",
        "source": model["source"],
        "positive_count": model["positive_count"],
        "negative_count": model["negative_count"],
        "trained": model["trained"],
        "candidate_count": len(candidates),
        "eligible_count": sum(bool(item["automatic_eligible"]) for item in candidates),
    }


def _lighthouse_overlap_score(
    start_ms: int, end_ms: int, windows: list[dict[str, Any]]
) -> float:
    best = 0.0
    for item in windows:
        try:
            other_start = int(item.get("start_ms", float(item.get("start", 0)) * 1000))
            other_end = int(item.get("end_ms", float(item.get("end", 0)) * 1000))
            score = float(item.get("score", item.get("saliency", 0.0)))
        except (TypeError, ValueError):
            continue
        overlap = max(0, min(end_ms, other_end) - max(start_ms, other_start))
        union = max(end_ms, other_end) - min(start_ms, other_start)
        if overlap and union:
            best = max(best, max(0.0, min(1.0, score)) * overlap / union)
    return best
