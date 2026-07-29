"""Apply and verify Jianying subtitle styling on the real subtitle track."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any


FONT_PATH = Path(
    "C:/Users/JT/AppData/Local/JianyingPro/User Data/Cache/effect/"
    "1654203/50957d5102cb4f2ea1459e140826eb0c/HelloFont ID JiangHuTi.ttf"
)
FONT_ID = "7080097079397192228"
FONT_LIST = [{
    "category_id": "favoured",
    "category_name": "我的收藏",
    "effect_id": FONT_ID,
    "file_uri": "",
    "id": "9342442C-5214-4f90-87C0-FE6B41367998",
    "path": str(FONT_PATH).replace("\\", "/"),
}]

YELLOW = [1, 0.87, 0]
WHITE = [1, 1, 1]
STROKE = [{
    "content": {"solid": {"color": [0, 0, 0]}},
    "width": 0.08,
}]
NORMAL_SIZE = 13.0
KEYWORD_SIZE = 15.0
TEXT_SIZE = 42

YELLOW_KEYWORDS = [
    "一百", "二百", "三百", "四百", "五百", "六百", "七百", "八百", "九百",
    "一千", "两千", "三千", "四千", "五千", "六千", "七千", "八千", "九千", "一万",
    "十一", "十二", "十三", "十四", "十五", "十六", "十七", "十八", "十九",
    "二十", "三十", "四十", "五十", "六十", "七十", "八十", "九十",
    "亚麻", "天丝", "苎麻", "莱赛尔", "面料", "棉", "丝绸", "真丝", "桑蚕丝",
    "羊绒", "澳毛", "羊毛", "材质", "工艺", "供应链", "做工", "品质", "版型",
]


class SubtitleStyleError(RuntimeError):
    pass


def text_value(material: dict[str, Any]) -> str:
    content = material.get("content", "")
    if isinstance(content, dict):
        return str(content.get("text") or "")
    if isinstance(content, str) and content.lstrip().startswith("{"):
        try:
            value = json.loads(content)
            if isinstance(value, dict):
                return str(value.get("text") or "")
        except json.JSONDecodeError:
            pass
    return str(content or "")


def subtitle_material_ids(draft: dict[str, Any]) -> list[str]:
    ids: list[str] = []
    for track in draft.get("tracks", []):
        if track.get("type") != "text" or track.get("name") != "字幕":
            continue
        ids.extend(
            str(segment.get("material_id"))
            for segment in track.get("segments", [])
            if segment.get("material_id")
        )
    return ids


def highlight_styles(text: str) -> list[dict[str, Any]]:
    marked = [False] * len(text)
    for keyword in YELLOW_KEYWORDS:
        start = 0
        while keyword and (position := text.find(keyword, start)) >= 0:
            for index in range(position, min(len(text), position + len(keyword))):
                marked[index] = True
            start = position + 1
    styles: list[dict[str, Any]] = []
    index = 0
    while index < len(text):
        highlighted = marked[index]
        end = index + 1
        while end < len(text) and marked[end] == highlighted:
            end += 1
        styles.append({
            "fill": {"content": {"solid": {"color": YELLOW if highlighted else WHITE}}},
            "font": {"path": str(FONT_PATH).replace("\\", "/"), "id": FONT_ID},
            "strokes": copy.deepcopy(STROKE),
            "size": KEYWORD_SIZE if highlighted else NORMAL_SIZE,
            "range": [index, end],
        })
        index = end
    return styles


def apply_subtitle_style(draft: dict[str, Any]) -> int:
    wanted = set(subtitle_material_ids(draft))
    if not wanted:
        raise SubtitleStyleError("草稿中没有名为“字幕”的文字轨道")
    materials = {
        str(item.get("id")): item
        for item in (draft.get("materials") or {}).get("texts", [])
        if isinstance(item, dict) and item.get("id")
    }
    missing = sorted(wanted - materials.keys())
    if missing:
        raise SubtitleStyleError(f"字幕轨道引用了不存在的文字素材：{missing[0]}")
    applied = 0
    for material_id in wanted:
        material = materials[material_id]
        text = text_value(material).strip()
        if not text:
            raise SubtitleStyleError(f"字幕文字为空：{material_id}")
        styles = highlight_styles(text)
        material.update({
            "add_type": 1,
            "alignment": 1,
            "border_alpha": 1.0,
            "border_color": "#000000",
            "border_width": 0.08,
            "check_flag": 15,
            "content": json.dumps({"text": text, "styles": styles}, ensure_ascii=False),
            "font_size": NORMAL_SIZE,
            "font_path": str(FONT_PATH).replace("\\", "/"),
            "font_resource_id": FONT_ID,
            "fonts": copy.deepcopy(FONT_LIST),
            "global_alpha": 1.0,
            "is_rich_text": True,
            "text_alpha": 1.0,
            "text_size": TEXT_SIZE,
            "type": "text",
        })
        applied += 1
    return applied


def verify_subtitle_style(draft: dict[str, Any]) -> dict[str, Any]:
    wanted = subtitle_material_ids(draft)
    materials = {
        str(item.get("id")): item
        for item in (draft.get("materials") or {}).get("texts", [])
        if isinstance(item, dict) and item.get("id")
    }
    failures: list[str] = []
    for material_id in wanted:
        material = materials.get(material_id, {})
        try:
            content = json.loads(str(material.get("content") or ""))
        except json.JSONDecodeError:
            content = {}
        styles = content.get("styles", []) if isinstance(content, dict) else []
        if not material.get("is_rich_text") or not styles:
            failures.append(f"{material_id}:not_rich_text")
            continue
        if min(float(style.get("size") or 0) for style in styles) < NORMAL_SIZE:
            failures.append(f"{material_id}:size_too_small")
        if int(material.get("text_size") or 0) < TEXT_SIZE:
            failures.append(f"{material_id}:text_size_not_applied")
    return {
        "subtitle_count": len(wanted),
        "styled_count": len(wanted) - len(failures),
        "failures": failures,
        "verified": bool(wanted) and not failures,
    }

