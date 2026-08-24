"""由 Skill 驱动的确定性内容分类和选片。"""

from __future__ import annotations

import json
import re
from typing import Any, Callable

from .contracts import ContractError
from .credentials import get_secret
from .asr_pipeline import semantic_classification_text


def _keyword_score(text: str, category: dict[str, Any]) -> int:
    return sum(int(keyword in text) * max(len(keyword), 1) for keyword in category.get("keywords", []))


def _classification_text(sentence: dict[str, Any], skill: dict[str, Any]) -> str:
    product_skill = any(item.get("id") == "product_demo" for item in skill.get("categories", []))
    if not product_skill:
        return str(sentence.get("text", ""))
    return str(sentence.get("classification_text") or semantic_classification_text(sentence.get("text", "")))


def classify_by_skill(sentences: list[dict[str, Any]], skill: dict[str, Any]) -> list[tuple[int, str]]:
    categories = sorted(skill["categories"], key=lambda item: (int(item["order"]), item["id"]))
    classified: list[tuple[int, str]] = []
    for index, sentence in enumerate(sentences):
        text = _classification_text(sentence, skill)
        scored = [(_keyword_score(text, category), -int(category["order"]), category["label"]) for category in categories]
        score, _, label = max(scored, default=(0, 0, "discard"))
        classified.append((index, label if score > 0 else "discard"))
    return classified


def classify_with_qwen(sentences: list[dict[str, Any]], skill: dict[str, Any]) -> list[tuple[int, str]]:
    from .dashscope_runtime import dashscope_request_options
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
    selection = skill.get("selection", {}) if isinstance(skill.get("selection"), dict) else {}
    discard_keywords = [str(item) for item in (selection.get("discard_keywords") or []) if str(item)]
    if discard_keywords:
        definitions.append("- 以下话术按人工反馈必须归为 discard：" + "、".join(discard_keywords))
    experience_summary = _reference_experience_prompt(skill)
    if experience_summary:
        definitions.append(experience_summary)
    price_policy = selection.get("price_policy", {})
    if isinstance(price_policy, dict) and price_policy.get("drop_if_above_cny") is not None:
        definitions.append(
            f"- 价格超过 {price_policy['drop_if_above_cny']} 元时归为 discard；"
            "带‘来’的临界价格按超过阈值处理；不超过阈值且来自原口播的价格、上车和链接不得仅因是购买引导而归为 discard"
        )
    numbered = "\n".join(
        f"{index} | {item['text']}" + (
            f"（语义归一化：{_classification_text(item, skill)}）"
            if _classification_text(item, skill) != str(item.get("text", "")) else ""
        )
        for index, item in enumerate(sentences)
    )
    prompt = (
        "你是直播切片内容分类器。只能依据下面的 Skill 分类，不得补写事实。\n\n"
        + "\n".join(definitions)
        + "\n\n句子列表：\n"
        + numbered
        + "\n\n补充判定：衣长、胸围、腰围、肩宽、袖长、尺码等数字是商品规格，应归商品展示；"
        + "仓库、中检仓、发货地、货源和供应链信息属于有效商品/货源信息；"
        + "能独立成立的观点、态度、品牌表达或自然收尾应归金句，不能只因它不是具体面料卖点就丢弃。"
        + "一句混有成交指令和后续有效内容时，应按主要有效内容分类，不得整句丢弃。"
        + "\n\n只输出 JSON 数组，格式："
        + '[{"id":0,"category":"分类名称"}]。每个句子必须且只能出现一次。'
    )

    def request_content(request_prompt: str) -> str:
        if profile:
            return ModelRouter(profile).structured_text("segment_classification", request_prompt).strip()
        from .model_runtime import role_model
        response = Generation.call(
            model=role_model(
                "segment_classification",
                skill.get("models", {}).get("classification", "qwen-plus"),
            ),
            messages=[{"role": "user", "content": request_prompt}],
            result_format="message",
            **dashscope_request_options(),
        )
        if response.status_code != 200:
            raise ContractError(f"分类 API 失败：{response.status_code}")
        return response.output.choices[0].message.content.strip()

    content = request_content(prompt)
    match = re.search(r"\[[\s\S]*\]", content)
    if not match:
        raise ContractError("分类 API 未返回 JSON 数组")
    try:
        rows = json.loads(match.group(0))
        result = [(int(item["id"]), str(item["category"])) for item in rows]
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ContractError("分类 API 返回结构无效") from exc

    # A short second pass is cheaper and safer than failing the whole task.
    # Give the model neighbouring context only for omitted sentence ids and
    # keep the original ids so the results merge deterministically.
    covered_ids = {index for index, _ in result if 0 <= index < len(sentences)}
    missing_ids = [index for index in range(len(sentences)) if index not in covered_ids]
    if missing_ids:
        retry_rows: list[str] = []
        for index in missing_ids:
            previous_text = str(sentences[index - 1].get("text") or "") if index > 0 else ""
            current_text = str(sentences[index].get("text") or "")
            next_text = str(sentences[index + 1].get("text") or "") if index + 1 < len(sentences) else ""
            retry_rows.append(
                f"{index} | 前文：{previous_text} | 待分类：{current_text} | 后文：{next_text}"
            )
        retry_prompt = (
            "你是直播切片内容分类器。第一次返回漏掉了部分句子。"
            "请结合前后文，只补齐下面列出的待分类句子，不得改写语音事实。\n\n"
            + "\n".join(definitions)
            + "\n\n待补齐句子：\n"
            + "\n".join(retry_rows)
            + "\n\n只输出 JSON 数组，保留上面的原始 id，格式："
            + '[{"id":0,"category":"分类名称"}]。每个待补齐 id 必须且只能出现一次。'
        )
        try:
            retry_content = request_content(retry_prompt)
            retry_match = re.search(r"\[[\s\S]*\]", retry_content)
            if retry_match:
                retry_data = json.loads(retry_match.group(0))
                result.extend(
                    (int(item["id"]), str(item["category"]))
                    for item in retry_data
                    if int(item["id"]) in missing_ids
                )
        except Exception as exc:
            print(f"[分类复判] 漏项自动复判未完成（{type(exc).__name__}），转本地上下文补全。", flush=True)
    return normalize_model_classifications(result, sentences, skill)


def _reference_experience_prompt(skill: dict[str, Any]) -> str:
    """Build a compact local preference summary for the remote classifier."""
    calibration = (
        skill.get("feedback_calibration")
        if isinstance(skill.get("feedback_calibration"), dict) else {}
    )
    preferences = (
        calibration.get("reference_audio_preferences")
        if isinstance(calibration.get("reference_audio_preferences"), dict) else {}
    )
    sample_count = int(preferences.get("sample_count") or 0)
    if sample_count <= 0:
        return ""

    def top_counted(values: Any, limit: int) -> list[str]:
        if not isinstance(values, dict):
            return []
        return [
            str(key)[:60] for key, value in sorted(
                values.items(), key=lambda item: (-int(item[1] or 0), str(item[0]))
            )[:limit]
            if str(key).strip() and int(value or 0) > 0
        ]

    positive: list[str] = []
    for value in [
        *(preferences.get("phrase_examples") or [])[:6],
        *top_counted(preferences.get("key_term_counts"), 8),
    ]:
        text = str(value or "").strip()[:80]
        if text and text not in positive:
            positive.append(text)
    negative: list[str] = []
    for value in [
        *(preferences.get("negative_phrase_examples") or [])[:6],
        *top_counted(preferences.get("negative_key_term_counts"), 8),
    ]:
        text = str(value or "").strip()[:80]
        if text and text not in negative:
            negative.append(text)
    structures = top_counted(preferences.get("structure_counts"), 5)
    lines = [f"- 本地成功样本经验（{sample_count} 条，仅作为分类偏好，不可替代原句事实）："]
    if positive:
        lines.append("  优先保留与这些成功话术语义接近的完整表达：" + "｜".join(positive[:8]))
    if negative:
        lines.append("  优先丢弃与这些人工删除话术语义接近的表达：" + "｜".join(negative[:8]))
    if structures:
        lines.append("  历史偏好结构：" + "、".join(structures))
    lines.append("  若本地正负经验冲突或无法确定，不要武断删除；保持最接近的业务分类，交给后续确定性规则自动判定。")
    return "\n".join(lines)


def normalize_model_classifications(
    classifications: list[tuple[int, str]], sentences: list[dict[str, Any]], skill: dict[str, Any]
) -> list[tuple[int, str]]:
    categories = [item for item in skill.get("categories", []) if isinstance(item, dict)]
    allowed = {str(item["label"]) for item in categories if item.get("label")} | {"discard"}
    aliases: dict[str, str] = {"discard": "discard", "丢弃": "discard", "删除": "discard", "废话": "discard", "无关": "discard"}
    common_aliases = {
        "hook": ("钩子", "爆点", "开头"),
        "pain_point": ("痛点",),
        "product_demo": ("商品展示", "产品展示", "展示衣服", "商品卖点", "卖点"),
        "quote": ("金句", "观点"),
        "price_cta": ("价格", "成交", "行动指令", "价格成交"),
    }
    for category in categories:
        label = str(category.get("label") or "").strip()
        category_id = str(category.get("id") or "").strip()
        if not label:
            continue
        aliases[label.casefold()] = label
        if category_id:
            aliases[category_id.casefold()] = label
            for alias in common_aliases.get(category_id, ()):
                aliases[str(alias).casefold()] = label

    normalized: dict[int, str] = {}
    for index, label in classifications:
        canonical = aliases.get(str(label or "").strip().casefold(), str(label or "").strip())
        if 0 <= index < len(sentences) and canonical in allowed:
            normalized[index] = canonical
            sentences[index]["classification_source"] = "model"

    # Step 3 has already proven these weak clauses are adjacent to a strong
    # product anchor without crossing a hard-filler barrier.  The remote model
    # may still label the isolated wording as discard; Step 4 must confirm the
    # contextual chain automatically instead of requesting a human decision.
    product_demo_label = next((
        str(category.get("label")) for category in categories
        if str(category.get("id") or "") == "product_demo" and category.get("label")
    ), None)
    if product_demo_label:
        for index, sentence in enumerate(sentences):
            step3_product_content = str(sentence.get("content_type") or "") in {
                "商品讲解", "商品细节"
            }
            if sentence.get("selection_state") == "context_keep" or (
                sentence.get("selection_state") == "keep" and step3_product_content
            ):
                normalized[index] = product_demo_label
                sentence["classification_source"] = "step3_context_confirmation"
                sentence["automatic_decision"] = "confirmed"
                sentence["automatic_reason"] = (
                    "strong_anchor_with_contextual_continuation"
                    if sentence.get("selection_state") == "context_keep"
                    else "step3_verified_product_semantics"
                )

    # Model output is advisory.  It can omit a row or return a category id
    # instead of the Chinese label even when the underlying judgement is
    # useful. Complete missing rows automatically, but never turn an unknown
    # spoken fragment into ``discard`` merely because the keyword fallback
    # has no match. Explicit discard rules are applied later by the candidate
    # generator; uncertain speech stays available for audio/visual evidence.
    missing = [index for index in range(len(sentences)) if index not in normalized]
    if missing:
        local = dict(classify_by_skill(sentences, skill))
        for index in missing:
            local_label = local.get(index, "discard")
            if local_label != "discard":
                normalized[index] = local_label
                sentences[index]["classification_source"] = "skill_completion"
                continue
            contextual_label = _contextual_completion_label(index, sentences, normalized, skill)
            normalized[index] = contextual_label
            sentences[index]["classification_source"] = "automatic_context_completion"
            sentences[index]["classification_uncertain"] = True
        ratio = len(normalized) - len(missing)
        coverage = ratio / max(1, len(sentences))
        print(
            f"[分类补全] 模型有效覆盖 {ratio}/{len(sentences)} ({coverage:.0%})，"
            f"其余 {len(missing)} 句已由本地 Skill 自动补齐；无需新增人工审核。",
            flush=True,
        )
    return sorted(normalized.items())


def _contextual_completion_label(
    index: int,
    sentences: list[dict[str, Any]],
    classified: dict[int, str],
    skill: dict[str, Any],
) -> str:
    """Keep an omitted spoken fragment in the safest useful category.

    Prefer an agreed neighbouring topic.  For a short ASR fragment, one close
    neighbour is enough.  Otherwise use product_demo for product-cutting
    skills, allowing visual evidence and explicit discard rules to decide it
    later instead of creating a premature hard boundary.
    """
    before = classified.get(index - 1)
    after = classified.get(index + 1)
    if before and before != "discard" and before == after:
        return before

    text = str(sentences[index].get("text") or "").strip()
    duration_ms = int(sentences[index].get("end_ms", sentences[index].get("end", 0))) - int(
        sentences[index].get("start_ms", sentences[index].get("start", 0))
    )
    if len(text) <= 18 or duration_ms <= 2400:
        for neighbour in (before, after):
            if neighbour and neighbour != "discard":
                return neighbour

    for category in skill.get("categories", []):
        if str(category.get("id") or "") == "product_demo" and category.get("label"):
            return str(category["label"])
    for category in sorted(skill.get("categories", []), key=lambda item: int(item.get("order", 0))):
        if category.get("label"):
            return str(category["label"])
    return "discard"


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
    allow_source_absence = bool(
        skill.get("selection", {}).get("allow_missing_required_when_source_absent")
        or skill.get("allow_missing_required_when_source_absent")
    )
    if missing and not allow_source_absence:
        raise ContractError(f"缺少 Skill 必需内容，禁止随机素材兜底：{', '.join(missing)}")
    if not selected:
        raise ContractError("Skill 未选择出任何可用片段")
    return selected
