"""由 Skill 驱动的确定性内容分类和选片。"""

from __future__ import annotations

import json
import re
from typing import Any, Callable

from .contracts import ContractError
from .credentials import get_secret


def _keyword_score(text: str, category: dict[str, Any]) -> int:
    return sum(int(keyword in text) * max(len(keyword), 1) for keyword in category.get("keywords", []))


def classify_by_skill(sentences: list[dict[str, Any]], skill: dict[str, Any]) -> list[tuple[int, str]]:
    categories = sorted(skill["categories"], key=lambda item: (int(item["order"]), item["id"]))
    classified: list[tuple[int, str]] = []
    for index, sentence in enumerate(sentences):
        text = str(sentence.get("text", ""))
        scored = [(_keyword_score(text, category), -int(category["order"]), category["label"]) for category in categories]
        score, _, label = max(scored, default=(0, 0, "discard"))
        classified.append((index, label if score > 0 else "discard"))
    return classified


def classify_with_qwen(sentences: list[dict[str, Any]], skill: dict[str, Any]) -> list[tuple[int, str]]:
    from .model_runtime import ModelRouter, load_active_profile

    profile = load_active_profile()
    if profile is None:
        try:
            import dashscope
            from dashscope import Generation
        except ImportError as exc:
            raise ContractError("缺少 dashscope，无法执行正式模型分类") from exc
        api_key = get_secret("dashscope", "DASHSCOPE_API_KEY")
        if not api_key:
            raise ContractError("未设置 DASHSCOPE_API_KEY，正式生产禁止降级分类")
        dashscope.api_key = api_key
    definitions = []
    for category in sorted(skill["categories"], key=lambda item: int(item["order"])):
        definitions.append(
            f"- {category['label']}：{category.get('description', category.get('purpose', ''))}；"
            f"关键词仅作参考：{'、'.join(category.get('keywords', []))}"
        )
    definitions.append("- discard：冷场、重复、无关互动、明显口误或无法独立理解的内容")
    numbered = "\n".join(f"{index} | {item['text']}" for index, item in enumerate(sentences))
    prompt = (
        "你是直播切片内容分类器。只能依据下面的 Skill 分类，不得补写事实。\n\n"
        + "\n".join(definitions)
        + "\n\n句子列表：\n"
        + numbered
        + "\n\n只输出 JSON 数组，格式："
        + '[{"id":0,"category":"分类名称"}]。每个句子必须且只能出现一次。'
    )
    if profile:
        content = ModelRouter(profile).structured_text("segment_classification", prompt).strip()
    else:
        response = Generation.call(
            model=skill.get("models", {}).get("classification", "qwen-plus"),
            messages=[{"role": "user", "content": prompt}],
            result_format="message",
        )
        if response.status_code != 200:
            raise ContractError(f"分类 API 失败：{response.status_code}")
        content = response.output.choices[0].message.content.strip()
    match = re.search(r"\[[\s\S]*\]", content)
    if not match:
        raise ContractError("分类 API 未返回 JSON 数组")
    try:
        rows = json.loads(match.group(0))
        result = [(int(item["id"]), str(item["category"])) for item in rows]
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ContractError("分类 API 返回结构无效") from exc
    return normalize_model_classifications(result, sentences, skill)


def normalize_model_classifications(
    classifications: list[tuple[int, str]], sentences: list[dict[str, Any]], skill: dict[str, Any]
) -> list[tuple[int, str]]:
    allowed = {item["label"] for item in skill["categories"]} | {"discard"}
    normalized: dict[int, str] = {}
    for index, label in classifications:
        if 0 <= index < len(sentences) and label in allowed:
            normalized[index] = label
    if len(normalized) < max(1, int(len(sentences) * 0.7)):
        raise ContractError("模型分类覆盖率不足，禁止使用低质量结果继续生产")
    return sorted(normalized.items())


def select_segments(
    sentences: list[dict[str, Any]],
    skill: dict[str, Any],
    classifier: Callable[[list[dict[str, Any]], dict[str, Any]], list[tuple[int, str]]] | None = None,
) -> list[dict[str, Any]]:
    minimum_ms = int(skill.get("selection", {}).get("min_segment_ms", 1000))
    usable = [item for item in sentences if int(item.get("end", 0)) - int(item.get("start", 0)) >= minimum_ms]
    if not usable:
        raise ContractError("ASR 中没有达到最短时长的可用内容单元")
    raw = classifier(usable, skill) if classifier else classify_by_skill(usable, skill)
    classifications = normalize_model_classifications(raw, usable, skill) if classifier else raw
    grouped: dict[str, list[int]] = {item["label"]: [] for item in skill["categories"]}
    for index, label in classifications:
        if label in grouped:
            grouped[label].append(index)

    selected: list[dict[str, Any]] = []
    missing: list[str] = []
    for category in sorted(skill["categories"], key=lambda item: int(item["order"])):
        candidates = grouped[category["label"]]
        limit = max(0, int(category["max_count"]))
        chosen = candidates[:limit] if limit else []
        if category.get("required") and not chosen:
            missing.append(category["label"])
        for index in chosen:
            sentence = usable[index]
            selected.append(
                {
                    "category": category["label"],
                    "category_id": category["id"],
                    "purpose": category.get("purpose", category["label"]),
                    "text": sentence["text"],
                    "src_start_ms": int(sentence["start"]),
                    "src_end_ms": int(sentence["end"]),
                    "source": "asr",
                }
            )
    if missing:
        raise ContractError(f"缺少 Skill 必需内容，禁止随机素材兜底：{', '.join(missing)}")
    if not selected:
        raise ContractError("Skill 未选择出任何可用片段")
    return selected
