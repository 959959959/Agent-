"""Compile natural-language editing requests into an auditable EditSpec."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


EDIT_SPEC_VERSION = 1

_INCLUDE_SIGNALS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("sales", ("带货", "卖货", "转化", "成交")),
    ("hook", ("钩子", "爆点", "开头", "吸引")),
    ("pain", ("痛点", "对比", "差距", "贵")),
    ("product_demo", ("展示", "商品", "衣服", "面料", "版型", "细节", "做工", "上身")),
    ("price_cta", ("价格", "售价", "到手", "优惠", "赠品", "福利", "便宜")),
    ("purchase_cta", ("上链接", "链接", "上车", "下单", "购买", "拍下")),
)

_EXCLUDE_SIGNALS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("filler", ("废话", "水话", "无效话", "不要闲聊", "删掉闲聊", "删除闲聊")),
    ("smalltalk", ("闲聊", "寒暄", "打招呼", "聊天", "跑题", "无关")),
    ("repetition", ("重复", "啰嗦", "反复")),
    ("opening", ("开盒", "拆包", "开箱")),
    ("handling", ("整理", "收拾", "剪标签", "剪吊牌")),
    ("post_cta", ("收口后", "链接后", "下单后", "后面的废话", "后续废话")),
    ("other_product", ("其他商品", "串品", "不同商品")),
)


def compile_edit_spec(request: str, skill: dict[str, Any] | str | Path) -> dict[str, Any]:
    """Compile a request without requiring an API call.

    The compiler deliberately records semantic intent rather than turning a
    user example into a source-time rule. Explicit time ranges are preserved
    only when the user actually states them in the current request.
    """
    text = str(request or "").strip()
    if isinstance(skill, (str, Path)):
        skill_data = json.loads(Path(skill).read_text(encoding="utf-8"))
    else:
        skill_data = skill
    if not isinstance(skill_data, dict):
        raise ValueError("Skill 必须是对象")

    matched_include = _match_signals(text, _INCLUDE_SIGNALS, respect_negation=True)
    matched_exclude = _match_signals(text, _EXCLUDE_SIGNALS)
    product_demo_only = any(
        marker in text
        for marker in (
            "\u53ea\u8981\u5c55\u793a\u8863\u670d", "\u53ea\u4fdd\u7559\u5c55\u793a\u8863\u670d",
            "\u4ec5\u5c55\u793a\u8863\u670d", "\u8863\u670d\u753b\u9762\u548c\u97f3\u9891",
        )
    )
    if product_demo_only:
        matched_include = {"product_demo"}
        matched_exclude.update({"hook", "pain", "quote", "price_cta"})
    explicit_include = set(matched_include)
    price_negated = any(
        _is_negated(text, term)
        for term in ("价格", "售价", "到手", "优惠", "赠品", "福利", "便宜")
        if term in text
    )
    if "sales" in matched_include or not matched_include:
        matched_include.add("product_demo")
        if not price_negated:
            matched_include.add("price_cta")
    if "filler" in matched_exclude or "smalltalk" in matched_exclude or not text:
        matched_exclude.update({"filler", "post_cta"})

    # ``must_preserve`` represents an explicit user constraint, not the
    # compiler's default content preference.  A generic "run this Skill"
    # request may prefer a price/CTA when one exists, but must not make that
    # optional category a hard requirement for every source material.
    explicit_preserve: set[str] = set()
    if "sales" in explicit_include:
        explicit_preserve.update({"product_demo", "price_cta"})
    if "product_demo" in explicit_include:
        explicit_preserve.add("product_demo")
    if explicit_include & {"price_cta", "purchase_cta"}:
        explicit_preserve.add("price_cta")
    if price_negated:
        explicit_preserve.discard("price_cta")

    categories = list(skill_data.get("categories") or [])
    category_ids = {str(item.get("id")): item for item in categories}
    required = [str(item["id"]) for item in categories if item.get("required")]
    ordered = [str(item["id"]) for item in sorted(categories, key=lambda item: int(item.get("order", 0)))]
    include_categories = [
        category_id for category_id in ordered
        if category_id in matched_include or category_id in required
    ]
    for category_id in ("product_demo", "price_cta"):
        if category_id == "price_cta" and price_negated:
            continue
        if category_id in category_ids and category_id not in include_categories:
            include_categories.append(category_id)

    boundary_rules = skill_data.get("boundary_rules", {})
    if not isinstance(boundary_rules, dict):
        boundary_rules = {}
    source_ranges = _parse_source_ranges(text)
    human_review_constraints = _parse_human_review_constraints(text)
    requested_count = _parse_count(text)
    multiple = requested_count is not None or any(token in text for token in ("多个", "多条", "每条", "批量"))
    target_duration = skill_data.get("duration", {}).get("target_seconds")
    output_max = skill_data.get("output", {}).get("max_clips_per_live", 1)

    assumptions = [
        "按商品卖点开始、购买收口结束的语义边界处理",
        "价格、赠品和购买指令在收口前属于有效带货内容",
        "收口后的口播和无关画面不进入成片",
    ]
    if not source_ranges:
        assumptions.append("当前请求未指定源时间范围，由 ASR 和视觉证据决定片段位置")
    if requested_count is None and multiple:
        assumptions.append(f"未指定具体数量，最多生成 {int(output_max or 1)} 条候选成片")

    return {
        "schema_version": EDIT_SPEC_VERSION,
        "compiler": "deterministic-edit-spec-v1",
        "source_request": text,
        "skill": {
            "id": str(skill_data.get("skill_id") or ""),
            "version": str(skill_data.get("version") or ""),
        },
        "intent": {
            "mode": "batch" if multiple else "single",
            "include": sorted(matched_include),
            "exclude": sorted(matched_exclude),
            "must_preserve": [
                item for item in ("product_demo", "price_cta")
                if item in explicit_preserve and item in include_categories
            ],
            "must_avoid": sorted(matched_exclude),
        },
        "structure": {
            "sequence": include_categories,
            "required_categories": required,
            "category_limits": {
                category_id: int(item.get("max_count", 0) or 0)
                for category_id, item in category_ids.items()
            },
        },
        "boundaries": {
            "start": "first_product_claim",
            "end": "product_explanation_end",
            "start_anchor_phrases": list(boundary_rules.get("start_anchor_phrases") or []),
            "end_anchor_phrases": list(boundary_rules.get("end_anchor_phrases") or []),
            "lead_in_ms": int(boundary_rules.get("lead_in_ms", 450)),
            "tail_after_end_ms": int(boundary_rules.get("tail_after_end_ms", 120)),
            "hard_boundary_on_discard": bool(skill_data.get("selection", {}).get("hard_boundary_on_discard", True)),
            "allow_non_contiguous": bool(skill_data.get("selection", {}).get("allow_non_contiguous_segments", True)),
        },
        "visual": {
            "require_product_match": True,
            "avoid_states": ["opening", "tagcut", "handling", "other_product", "filler", "post_cta"],
            "preserve_audio_video_alignment": True,
            "product_demo_only": product_demo_only,
            "allowed_category_ids": ["product_demo"] if product_demo_only else [],
        },
        "source_constraints": {"explicit_ranges_ms": source_ranges},
        "human_review_constraints": human_review_constraints,
        "output": {
            "requested_count": requested_count,
            "max_count": int(output_max or 1),
            "target_duration_seconds": target_duration,
            "min_duration_seconds": skill_data.get("duration", {}).get("min_seconds"),
            "max_duration_seconds": skill_data.get("duration", {}).get("max_seconds"),
        },
        "evidence": {
            "matched_include_terms": _matched_terms(text, _INCLUDE_SIGNALS, respect_negation=True),
            "matched_exclude_terms": _matched_terms(text, _EXCLUDE_SIGNALS),
            "assumptions": assumptions,
        },
    }


def validate_edit_spec(spec: dict[str, Any]) -> dict[str, Any]:
    """Validate the stable fields consumed by downstream editing stages."""
    if not isinstance(spec, dict) or spec.get("schema_version") != EDIT_SPEC_VERSION:
        raise ValueError("EditSpec schema_version 无效")
    for field in ("source_request", "intent", "structure", "boundaries", "visual", "output"):
        if field not in spec or not isinstance(spec[field], dict) and field != "source_request":
            raise ValueError(f"EditSpec 缺少对象字段：{field}")
    boundaries = spec["boundaries"]
    if boundaries.get("start") != "first_product_claim" or boundaries.get("end") != "product_explanation_end":
        raise ValueError("EditSpec 边界策略必须使用语义起止点")
    if int(boundaries.get("lead_in_ms", -1)) < 0 or int(boundaries.get("tail_after_end_ms", -1)) < 0:
        raise ValueError("EditSpec 边界缓冲不能为负数")
    count = spec["output"].get("requested_count")
    if count is not None and int(count) <= 0:
        raise ValueError("EditSpec requested_count 必须为正数")
    constraints = spec.get("human_review_constraints", {})
    if constraints and not isinstance(constraints, dict):
        raise ValueError("EditSpec human_review_constraints must be an object")
    for key in ("start_phrase", "end_phrase"):
        if constraints.get(key) is not None and not isinstance(constraints.get(key), str):
            raise ValueError(f"EditSpec {key} must be a string")
    return spec


def _match_signals(
    text: str,
    groups: tuple[tuple[str, tuple[str, ...]], ...],
    *,
    respect_negation: bool = False,
) -> set[str]:
    return {
        key for key, terms in groups
        if any(term in text and not (respect_negation and _is_negated(text, term)) for term in terms)
    }


def _matched_terms(
    text: str,
    groups: tuple[tuple[str, tuple[str, ...]], ...],
    *,
    respect_negation: bool = False,
) -> dict[str, list[str]]:
    return {
        key: [term for term in terms if term in text and not (respect_negation and _is_negated(text, term))]
        for key, terms in groups
        if any(term in text and not (respect_negation and _is_negated(text, term)) for term in terms)
    }


def _is_negated(text: str, term: str) -> bool:
    index = text.find(term)
    prefix = text[max(0, index - 6):index]
    return any(marker in prefix for marker in ("不要", "不保留", "删掉", "删除", "去掉", "排除", "避免"))


def _parse_count(text: str) -> int | None:
    match = re.search(r"(?:生成|输出|剪出|做出)?\s*(\d+)\s*(?:条|个|支|款)\s*(?:视频|成片|片子)?", text)
    return int(match.group(1)) if match else None


def _parse_source_ranges(text: str) -> list[dict[str, int]]:
    ranges = []
    pattern = re.compile(r"(\d+(?:\.\d+)?)\s*(?:秒|s)\s*[-~至到]\s*(\d+(?:\.\d+)?)\s*(?:秒|s)", re.I)
    for match in pattern.finditer(text):
        start_ms = int(float(match.group(1)) * 1000)
        end_ms = int(float(match.group(2)) * 1000)
        if end_ms > start_ms:
            ranges.append({"start_ms": start_ms, "end_ms": end_ms})
    return ranges


def _parse_human_review_constraints(text: str) -> dict[str, Any]:
    """Extract quoted start/end phrases from a human-review recut request."""
    quote = r"[\"'“”‘’「」『』]"
    start_patterns = (
        rf"(?:开始话术|开始边界|开头).*?(?:从|由|以)\s*{quote}(.*?){quote}",
        rf"(?:开始话术|开始边界|开头).*?(?:从|由|以)\s*(.{{1,40}}?)(?:开始|起)",
    )
    end_patterns = (
        rf"(?:结束话术|结束边界|结尾).*?(?:到|至|为)\s*{quote}(.*?){quote}",
        rf"(?:结束话术|结束边界|结尾).*?(?:到|至|为)\s*(.{{1,40}}?)(?:结束|为止|截止)",
    )

    def first(patterns: tuple[str, ...]) -> str:
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
            if match:
                value = str(match.group(1)).strip(" \\t\\r\\n\\\"'“”‘’「」『』")
                if value and not re.fullmatch(r"\d+(?:\.\d+)?\s*(?:秒|s)", value, re.IGNORECASE):
                    return value
        return ""

    start_phrase = first(start_patterns)
    end_phrase = first(end_patterns)
    number = r"(\d+(?:\.\d+)?)"
    start_match = re.search(
        rf"(?:开始话术|开始边界|开头|开始).*?(?:从|在|为|到)?\s*{number}\s*(?:秒|s)",
        text,
        re.IGNORECASE,
    )
    end_match = re.search(
        rf"(?:结束话术|结束边界|结尾|结束).*?(?:从|在|为|到|截止)?\s*{number}\s*(?:秒|s)",
        text,
        re.IGNORECASE,
    )
    requested_start_ms = round(float(start_match.group(1)) * 1000) if start_match else None
    requested_end_ms = round(float(end_match.group(1)) * 1000) if end_match else None
    if not start_phrase and not end_phrase and requested_start_ms is None and requested_end_ms is None:
        return {}
    constraints: dict[str, Any] = {
        "start_phrase": start_phrase,
        "end_phrase": end_phrase,
        "boundary_tolerance_ms": 120,
    }
    if requested_start_ms is not None:
        constraints["requested_start_ms"] = requested_start_ms
    if requested_end_ms is not None:
        constraints["requested_end_ms"] = requested_end_ms
    return constraints
