"""Apply and verify Jianying subtitle styling on the real subtitle track."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

from subtitle_geometry import subtitle_normalized_position


FONT_PATH = Path(
    "C:/Users/JT/AppData/Local/JianyingPro/User Data/Cache/effect/"
    "1654203/50957d5102cb4f2ea1459e140826eb0c/HelloFont ID JiangHuTi.ttf"
)
FONT_ID = "7080097079397192228"
FONT_LIST = [{
    "category_id": "favoured",
    "category_name": "\u6211\u7684\u6536\u85cf",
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

# Keep every subtitle range at the user's configured 10pt size. Highlighting
# changes color only; it must not change the glyph size between ranges.
NORMAL_SIZE = 10.0
KEYWORD_SIZE = 10.0
TEXT_SIZE = 42

YELLOW_KEYWORDS = [
    "\u4e00\u767e", "\u4e8c\u767e", "\u4e09\u767e", "\u56db\u767e", "\u4e94\u767e",
    "\u516d\u767e", "\u4e03\u767e", "\u516b\u767e", "\u4e5d\u767e", "\u4e00\u5343",
    "\u4e24\u5343", "\u4e09\u5343", "\u56db\u5343", "\u4e94\u5343", "\u516d\u5343",
    "\u4e03\u5343", "\u516b\u5343", "\u4e5d\u5343", "\u4e00\u4e07", "\u5341\u4e00",
    "\u5341\u4e8c", "\u5341\u4e09", "\u5341\u56db", "\u5341\u4e94", "\u5341\u516d",
    "\u5341\u4e03", "\u5341\u516b", "\u5341\u4e5d", "\u4e8c\u5341", "\u4e09\u5341",
    "\u56db\u5341", "\u4e94\u5341", "\u516d\u5341", "\u4e03\u5341", "\u516b\u5341",
    "\u4e5d\u5341", "\u7206\u6b3e", "\u63a8\u8350", "\u4e9a\u9ebb", "\u5929\u4e1d",
    "\u82ce\u9ebb", "\u83b1\u8d5b\u5c14", "\u9762\u6599", "\u68c9", "\u4e1d\u7ef8",
    "\u771f\u4e1d", "\u6851\u8695\u4e1d", "\u7f8a\u7ed2", "\u6fb3\u6bdb", "\u7f8a\u6bdb",
    "\u6750\u8d28", "\u5de5\u827a", "\u4f9b\u5e94\u94fe", "\u505a\u5de5", "\u54c1\u8d28", "\u7248\u578b",
]


class SubtitleStyleError(RuntimeError):
    pass


def text_value(material: dict[str, Any]) -> str:
    """Return only the visible caption text, unwrapping old broken drafts.

    Jianying stores native rich text as a JSON string.  A previous writer
    could put that JSON string inside another ``text`` field, causing the
    whole structure to appear on the timeline.  Unwrap repeatedly so the
    repair path always starts from the real caption text.
    """
    value: Any = material.get("content", "")
    for _ in range(4):
        if isinstance(value, dict):
            if "text" not in value:
                break
            value = value.get("text", "")
            continue
        if isinstance(value, str) and value.lstrip().startswith("{"):
            try:
                decoded = json.loads(value)
            except json.JSONDecodeError:
                break
            if isinstance(decoded, dict) and "text" in decoded:
                value = decoded.get("text", "")
                continue
        break
    return str(value or "")


def _rich_content(value: Any) -> dict[str, Any] | None:
    if isinstance(value, dict):
        return value
    if not isinstance(value, str) or not value.lstrip().startswith("{"):
        return None
    try:
        decoded = json.loads(value)
    except json.JSONDecodeError:
        return None
    return decoded if isinstance(decoded, dict) else None


def _native_rich_text_capable(material: dict[str, Any]) -> bool:
    """Distinguish a Jianying-native text material from Step 7's legacy one.

    Step 7 intentionally creates a small, plaintext-compatible material.
    Marking that incomplete object as native rich text makes Jianying treat
    the JSON payload as visible text during migration.  Native materials
    carry all three of these schema fields after Jianying has created them.
    """
    return all(
        key in material
        for key in ("base_content", "caption_template_info", "words")
    )


def subtitle_material_ids(draft: dict[str, Any]) -> list[str]:
    ids: list[str] = []
    for track in draft.get("tracks", []):
        if track.get("type") != "text" or track.get("name") != "\u5b57\u5e55":
            continue
        ids.extend(
            str(segment.get("material_id"))
            for segment in track.get("segments", [])
            if segment.get("material_id")
        )
    return ids


def highlight_styles(text: str) -> list[dict[str, Any]]:
    """Create contiguous rich-text ranges, highlighting only selling points."""
    marked = [False] * len(text)
    marker_keywords = [
        "\u9762\u6599", "\u6750\u8d28", "\u7248\u578b", "\u505a\u5de5", "\u7ec6\u8282", "\u8d70\u7ebf",
        "\u526a\u88c1", "\u523a\u7ee3", "\u4e0a\u8eab", "\u7a7f\u7740\u6548\u679c", "\u642d\u914d",
        "\u900f\u6c14", "\u67d4\u8f6f", "\u54c1\u8d28", "\u5de5\u827a", "\u4ef7\u683c", "\u5230\u624b",
        "\u5143", "\u5757\u94b1", "\u4e00\u53f7\u94fe\u63a5", "\u4e8c\u53f7\u94fe\u63a5", "\u4e09\u53f7\u94fe\u63a5",
        "\u4e0a\u94fe\u63a5", "\u4e0a\u8f66", "\u4e0b\u5355", "\u62cd\u4e0b", "\u7206\u6b3e\u63a8\u8350",
    ]
    for keyword in (*YELLOW_KEYWORDS, *marker_keywords):
        start = 0
        while keyword and (position := text.find(keyword, start)) >= 0:
            for index in range(position, min(len(text), position + len(keyword))):
                marked[index] = True
            start = position + 1
    # Match prices and ranges as one visual unit, including Chinese "来" forms.
    for match in re.finditer(
        r"(?<![A-Za-z0-9])\d+(?:\.\d+)?(?:\s*\u5230\s*\d+(?:\.\d+)?)?(?:\u6765)?(?:\u5143|\u5757(?:\u94b1)?|\u6298|\u4ef6|\u5957)?",
        text,
    ):
        for index in range(match.start(), match.end()):
            marked[index] = True
    for match in re.finditer(
        r"[\u96f6\u4e00\u4e8c\u4e24\u4e09\u56db\u4e94\u516d\u4e03\u516b\u4e5d\u5341\u767e\u5343\u4e07]+(?:\u6765)?(?:\u5143|\u5757(?:\u94b1)?|\u6298|\u4ef6|\u5957)",
        text,
    ):
        for index in range(match.start(), match.end()):
            marked[index] = True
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
        raise SubtitleStyleError("\u8349\u7a3f\u4e2d\u6ca1\u6709\u540d\u4e3a\u201c\u5b57\u5e55\u201d\u7684\u6587\u5b57\u8f68\u9053")
    subtitle_transform = subtitle_normalized_position(draft)
    for track in draft.get("tracks", []):
        if track.get("type") == "text" and track.get("name") == "\u5b57\u5e55":
            for segment in track.get("segments", []):
                segment["transform"] = dict(subtitle_transform)
                clip = segment.setdefault("clip", {})
                clip.setdefault("flip", {"horizontal": False, "vertical": False})
                clip["transform"] = {"x": subtitle_transform["x"], "y": subtitle_transform["y"]}
    materials = {
        str(item.get("id")): item
        for item in (draft.get("materials") or {}).get("texts", [])
        if isinstance(item, dict) and item.get("id")
    }
    missing = sorted(wanted - materials.keys())
    if missing:
        raise SubtitleStyleError(f"\u5b57\u5e55\u8f68\u9053\u5f15\u7528\u4e86\u4e0d\u5b58\u5728\u7684\u6587\u5b57\u7d20\u6750\uff1a{missing[0]}")
    applied = 0
    for material_id in wanted:
        material = materials[material_id]
        text = text_value(material).strip()
        if not text:
            raise SubtitleStyleError(f"\u5b57\u5e55\u6587\u5b57\u4e3a\u7a7a\uff1a{material_id}")
        styles = highlight_styles(text)
        native_rich_text = _native_rich_text_capable(material)
        material.update({
            "add_type": 1,
            "alignment": 1,
            "bold": True,
            "border_alpha": 1.0,
            "border_color": "#000000",
            "border_width": 0.08,
            "check_flag": 15,
            # Step 7 materials use Jianying's legacy plaintext contract.  A
            # rich JSON payload is safe only after the material has the full
            # native schema; otherwise Jianying displays that JSON verbatim.
            "content": (
                json.dumps(
                    {"text": text, "styles": styles},
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                if native_rich_text
                else text
            ),
            "color": [1.0, 1.0, 1.0, 1.0],
            "font_size": NORMAL_SIZE,
            "font_path": str(FONT_PATH).replace("\\", "/"),
            "font_resource_id": FONT_ID,
            "fonts": copy.deepcopy(FONT_LIST),
            "global_alpha": 1.0,
            "is_rich_text": native_rich_text,
            "text_alpha": 1.0,
            "text_color": "#FFFFFF",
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
    expected = subtitle_normalized_position(draft)
    for track in draft.get("tracks", []):
        if track.get("type") != "text" or track.get("name") != "\u5b57\u5e55":
            continue
        for segment in track.get("segments", []):
            transform = (segment.get("clip") or {}).get("transform") or segment.get("transform") or {}
            if abs(float(transform.get("x", -1)) - expected["x"]) > 0.01 or abs(float(transform.get("y", -1)) - expected["y"]) > 0.01:
                failures.append(f"{segment.get('id', 'subtitle')}:position_not_applied")
                break
    for material_id in wanted:
        material = materials.get(material_id, {})
        raw_content = material.get("content", "")
        visible_text = text_value(material).strip()
        content = _rich_content(raw_content)
        nested = _rich_content(content.get("text")) if content else None
        if not visible_text:
            failures.append(f"{material_id}:empty_visible_text")
        if nested is not None:
            failures.append(f"{material_id}:nested_rich_text_visible")

        if material.get("is_rich_text"):
            styles = content.get("styles", []) if content else []
            direct_text = content.get("text") if content else None
            if not styles or not isinstance(direct_text, str):
                failures.append(f"{material_id}:not_rich_text")
            else:
                ranges = [style.get("range") for style in styles]
                valid_ranges = all(
                    isinstance(item, list)
                    and len(item) == 2
                    and all(isinstance(point, int) for point in item)
                    for item in ranges
                )
                contiguous = bool(ranges) and ranges[0][0] == 0 and ranges[-1][1] == len(direct_text)
                contiguous = contiguous and all(
                    ranges[index - 1][1] == ranges[index][0]
                    for index in range(1, len(ranges))
                )
                if not valid_ranges or not contiguous:
                    failures.append(f"{material_id}:style_range_mismatch")
                if min(float(style.get("size") or 0) for style in styles) < NORMAL_SIZE:
                    failures.append(f"{material_id}:size_too_small")
        elif content is not None:
            failures.append(f"{material_id}:structured_text_in_plain_material")

        if float(material.get("font_size") or 0) < NORMAL_SIZE:
            failures.append(f"{material_id}:font_size_not_applied")
        if int(material.get("text_size") or 0) < TEXT_SIZE:
            failures.append(f"{material_id}:text_size_not_applied")
    failed_ids = {
        failure.split(":", 1)[0]
        for failure in failures
    }
    return {
        "subtitle_count": len(wanted),
        "styled_count": len([item for item in wanted if item not in failed_ids]),
        "failures": failures,
        "verified": bool(wanted) and not failures,
    }
