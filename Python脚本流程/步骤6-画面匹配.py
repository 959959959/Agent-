#!/usr/bin/env python3
"""Step 6: scan the whole source and stitch clothing-display footage.

The audio and subtitle timeline is authoritative. This step only replaces the
video track, and every generated video segment uses the exact target start and
duration of the corresponding audio segment (or a subdivision of it).
"""

from __future__ import annotations

import base64
import copy
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path


FRAME_INTERVAL_MS = 500
# A clothing showcase must remain on screen long enough to be useful. Short
# flashes are not considered valid source fragments and must not be allocated.
MIN_DISPLAY_FRAGMENT_MS = 3000
ACTIVE_MULTI_TARGET_MS = 4500
ACTIVE_MULTI_MIN_MS = 3000
ACTIVE_MULTI_MAX_MS = 5000
ACTIVE_MULTI_FALLBACK_MIN_MS = 3400
ACTIVE_MULTI_SOURCE_GAP_MS = 500
ACTIVE_MULTI_GLOBAL_GRID_MS = 100
ACTIVE_MULTI_MIN_PLAYBACK_SPEED = 0.8
CACHE_VERSION = 7
DISPLAY_STATES = {
    "detail_demo",
    "effect_demo",
    "price_visible",
}
DISPLAY_WORDS = tuple(
    value
    for value in (
        "\u5c55\u793a\u4e2d",
        "\u4e3e\u8d77\u6765\u5c55\u793a",
        "\u62ff\u7740\u5c55\u793a",
        "\u62ff\u8d77\u5c55\u793a",
        "\u7ec6\u8282\u5c55\u793a",
        "\u4ef7\u683c\u5c55\u793a",
        "\u6548\u679c\u5c55\u793a",
        "\u8863\u670d\u5c55\u793a",
        "\u5c55\u5f00\u5168\u8c8c",
        "\u4e0a\u8eab\u5c55\u793a",
        "detail_demo",
        "effect_demo",
        "price_visible",
        "display",
    )
)
EXCLUDE_WORDS = tuple(
    value
    for value in (
        "\u5f00\u76d2",
        "\u6253\u76d2",
        "\u62ff\u8863\u670d",
        "\u62ff\u8d77\u672a\u5c55\u5f00",
        "\u6298\u53e0\u8863\u670d",
        "\u526a\u6807\u7b7e",
        "\u526a\u540a\u724c",
        "\u64a4\u6807\u7b7e",
        "\u4e22\u6389",
        "\u653e\u4e0b",
        "\u7a7a\u624b",
        "product_putdown",
        "invalid",
        "unknown",
    )
)


def _selection_policy() -> dict:
    skill_path = os.environ.get("LIVE_CLIP_SKILL", "")
    if not skill_path:
        return {
            "min_display_fragment_ms": MIN_DISPLAY_FRAGMENT_MS,
            "product_demo_only": True,
            "enforce_clothing_display_only": True,
            "_fashion_ecommerce": True,
        }
    try:
        skill = json.loads(Path(skill_path).read_text(encoding="utf-8"))
        rules = skill.get("selection", {}) if isinstance(skill, dict) else {}
        if not rules and isinstance(skill, dict):
            workflow = skill.get("workflow", {})
            overrides = workflow.get("skill_overrides", {}) if isinstance(workflow, dict) else {}
            rules = overrides.get("selection", {}) if isinstance(overrides, dict) else {}
        result = dict(rules) if isinstance(rules, dict) else {}
        result["_fashion_ecommerce"] = str(skill.get("live_type") or "") == "fashion_ecommerce"
        result["_visual_policy"] = (
            dict(skill.get("visual_policy", {}))
            if isinstance(skill.get("visual_policy"), dict)
            else {}
        )
        result["_quality_gates"] = (
            dict(skill.get("quality_gates", {}))
            if isinstance(skill.get("quality_gates"), dict)
            else {}
        )
        result["_human_review"] = (
            dict(skill.get("human_review", {}))
            if isinstance(skill.get("human_review"), dict)
            else {}
        )
        result["_output_modes"] = (
            copy.deepcopy(skill.get("output_modes", {}))
            if isinstance(skill.get("output_modes"), dict)
            else {}
        )
        experience = skill.get("experience_policy", {}) if isinstance(skill, dict) else {}
        result["_experience_visual"] = (
            copy.deepcopy(experience.get("visual", {}))
            if isinstance(experience, dict) and isinstance(experience.get("visual"), dict)
            else {}
        )
        result["_experience_flow"] = (
            copy.deepcopy(experience.get("flow", {}))
            if isinstance(experience, dict) and isinstance(experience.get("flow"), dict)
            else {}
        )
        return result
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return {
            "min_display_fragment_ms": MIN_DISPLAY_FRAGMENT_MS,
            "product_demo_only": True,
            "enforce_clothing_display_only": True,
            "_fashion_ecommerce": True,
        }


def _minimum_display_ms(policy: dict | None = None) -> int:
    value = (policy or {}).get("min_display_fragment_ms", MIN_DISPLAY_FRAGMENT_MS)
    try:
        # Four seconds is the production floor. A style may request a longer
        # hold, but may not silently re-enable rapid clothing flashes.
        fast_policy = (policy or {}).get("experience_assisted_export", {})
        if isinstance(fast_policy, dict) and fast_policy.get("enabled"):
            return max(1000, int(value))
        return max(MIN_DISPLAY_FRAGMENT_MS, int(value))
    except (TypeError, ValueError):
        return MIN_DISPLAY_FRAGMENT_MS


def _visual_matching_mode(policy: dict | None = None) -> str:
    value = str((policy or {}).get("visual_matching_mode", "repair_only") or "repair_only")
    return "active_multi" if value == "active_multi" else "repair_only"


def _policy_int(policy: dict, key: str, default: int, minimum: int = 0) -> int:
    try:
        return max(minimum, int(policy.get(key, default)))
    except (TypeError, ValueError):
        return max(minimum, int(default))


def _strict_product_display(policy: dict | None = None) -> bool:
    rules = policy or {}
    return bool(rules.get("product_demo_only", False)) or bool(
        rules.get("_fashion_ecommerce")
        and rules.get("enforce_clothing_display_only", True)
    )


def _uid() -> str:
    return str(uuid.uuid4()).upper()


def _find_source_video(draft_path: Path) -> Path | None:
    candidates = []
    for item in draft_path.iterdir():
        if item.suffix.lower() in {".mp4", ".mkv", ".mov", ".avi", ".flv"}:
            if item.is_file() and item.stat().st_size > 1024 and not item.name.lower().endswith("video_only.mp4"):
                candidates.append(item)
    if candidates:
        return candidates[0]
    return next((item for item in draft_path.iterdir() if item.suffix.lower() in {".mp4", ".mkv"}), None)


def _probe_duration_ms(source: Path) -> int:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(source)],
        capture_output=True,
        text=True,
    )
    try:
        return max(1, int(float(result.stdout.strip()) * 1000))
    except (TypeError, ValueError):
        return 1


def _source_signature(source: Path) -> dict[str, object]:
    stat = source.stat()
    return {"path": str(source.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _read_cache(path: Path, source: Path) -> dict[int, str]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {}
    if isinstance(payload, dict) and "frames" not in payload:
        return {int(key): str(value) for key, value in payload.items() if str(value).strip()}
    if not isinstance(payload, dict) or payload.get("version") != CACHE_VERSION:
        return {}
    if payload.get("source") != _source_signature(source) or payload.get("interval_ms") != FRAME_INTERVAL_MS:
        return {}
    frames = payload.get("frames")
    return {int(key): str(value) for key, value in frames.items() if str(value).strip()} if isinstance(frames, dict) else {}


def _write_cache(path: Path, source: Path, frames: dict[int, str], complete: bool) -> None:
    payload = {
        "version": CACHE_VERSION,
        "interval_ms": FRAME_INTERVAL_MS,
        "source": _source_signature(source),
        "complete": bool(complete),
        "frames": {str(key): value for key, value in sorted(frames.items())},
    }
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    os.replace(temporary, path)


def _response_label(response: object) -> str:
    if getattr(response, "status_code", None) != 200:
        return ""
    try:
        content = response.output.choices[0].message.content
        text = content[0].get("text", "") if isinstance(content, list) else str(content)
    except (AttributeError, IndexError, KeyError, TypeError):
        return ""
    return str(text).strip()


def _classify_frame(frame: Path, experience_visual: dict | None = None) -> str:
    """Ask the visual model for a closed label; return empty on failure."""
    try:
        from dashscope import MultiModalConversation
        from live_clip_agent.dashscope_runtime import dashscope_request_options
        from live_clip_agent.credentials import get_secret
        from live_clip_agent.model_runtime import role_model

        import dashscope
        dashscope.api_key = os.environ.get("DASHSCOPE_API_KEY") or get_secret("dashscope", "DASHSCOPE_API_KEY")
        if not dashscope.api_key:
            return ""

        encoded = base64.b64encode(frame.read_bytes()).decode("ascii")
        prompt = (
            "只看画面判断主播是否正在展示衣服。只输出JSON对象："
            '{"label":"展开全貌/细节展示/价格展示/效果展示/拿起未展开/开盒/剪标签/丢掉/其他商品/空手",'
            '"garment_type":"上衣/裙子/裤子/套装/其他/未知",'
            '"garment_color":"主色或未知","garment_pattern":"明显花型或纯色/未知",'
            '"product_signature":"当前主体商品的品类|主色|花型|显著版型或设计",'
            '"visible_product_signatures":["画面中每件已展开且清晰可见商品的品类|主色|花型|显著版型或设计"]}。'
            "只有衣服已从包装中取出并明确展示时才使用前四种展示标签；"
            "展开全貌必须能看到衣服已经展开后的主体轮廓，折叠、包装中、刚拿起或拆盒一律标拿起未展开或开盒。"
            "细节展示必须能看到已展开衣服的材质、领口、袖口、裙摆、腰头等真实细节。"
            "product_signature用于区分商品，不能把上衣、裙子、裤子或明显不同颜色花型判为同一件。"
            "若画面里同时出现上衣和裙子/裤子且每件都已展开并清晰可见，可标展开全貌或效果展示，"
            "并把每件商品分别写入visible_product_signatures；当前主体写入product_signature。"
            "衣服仍折叠、品类看不清或不能确定是否已经展开时，必须标为其他商品/拿起未展开，禁止猜测。"
        )
        if isinstance(experience_visual, dict) and experience_visual:
            prompt += (
                "\n\n本地成功成片画面偏好（只用于候选排序，不改变事实标签）："
                + json.dumps(experience_visual, ensure_ascii=False, separators=(",", ":"))[:3000]
                + "\n若当前画面无法确认偏好状态，请返回客观状态或unknown，不要为了迎合偏好猜测。"
            )
        response = MultiModalConversation.call(
            model=role_model("vision_match", "qwen-vl-plus"),
            messages=[{"role": "user", "content": [{"image": f"data:image/jpeg;base64,{encoded}"}, {"text": prompt}]}],
            result_format="message",
            **dashscope_request_options(),
        )
        raw = _response_label(response)
        start, end = raw.find("{"), raw.rfind("}")
        if start >= 0 and end > start:
            try:
                payload = json.loads(raw[start:end + 1])
                label = str(payload.get("label") or "").strip()
                signature = str(payload.get("product_signature") or "").strip()
                if not signature:
                    values = [
                        str(payload.get(key) or "").strip()
                        for key in ("garment_type", "garment_color", "garment_pattern")
                        if str(payload.get(key) or "").strip().lower()
                        not in {"", "未知", "其他", "unknown"}
                    ]
                    signature = "|".join(values) if len(values) >= 2 else ""
                if signature and all(
                    item.strip().lower() in {"", "未知", "其他", "unknown"}
                    for item in signature.replace("／", "|").split("|")
                ):
                    signature = ""
                visible = [
                    str(item or "").strip()
                    for item in (payload.get("visible_product_signatures") or [])
                    if str(item or "").strip()
                ]
                if signature and signature not in visible:
                    visible.insert(0, signature)
                suffix = f"#product={signature}" if signature else ""
                if visible:
                    suffix += "#visible_products=" + ";;".join(visible)
                return f"{label}{suffix}" if label else ""
            except (TypeError, ValueError, json.JSONDecodeError):
                return ""
        return raw
    except Exception as exc:
        print(f"visual frame failed: {type(exc).__name__}: {exc}", flush=True)
        return ""


def _labels_from_vision_events(path: Path, duration_ms: int) -> dict[int, str]:
    """Use the pre-analysis contract when cloud scanning is unavailable."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {}
    events = payload.get("events", []) if isinstance(payload, dict) else []
    labels: dict[int, str] = {}
    for event in events:
        if not isinstance(event, dict):
            continue
        state = str(event.get("state") or "")
        visible = bool(event.get("product_visible"))
        # The fallback contract is intentionally conservative: pickup and
        # generic product-appears frames may still be opening/handling shots.
        # Only explicit demo/price states qualify without a fresh frame-level
        # visual decision.
        if state not in DISPLAY_STATES or not visible:
            continue
        start = max(0, int(event.get("start_ms", 0)))
        end = min(duration_ms, max(start, int(event.get("end_ms", start + FRAME_INTERVAL_MS))))
        event_id = str(event.get("event_id") or start)
        product_id = str(event.get("product_id") or event.get("product_signature") or "").strip()
        visible_product_ids = [
            str(item).strip()
            for item in (
                event.get("visible_product_ids")
                or event.get("visible_product_signatures")
                or []
            )
            if str(item).strip()
        ]
        if product_id and product_id not in visible_product_ids:
            visible_product_ids.insert(0, product_id)
        fragment_id = f"product={product_id}" if product_id else f"event={event_id}"
        if visible_product_ids:
            fragment_id += "#visible_products=" + ";;".join(visible_product_ids)
        for timestamp in range(start, end, FRAME_INTERVAL_MS):
            # Keep the event identity in the label so adjacent visual states
            # remain separate complete fragments even when both show the same
            # garment.
            labels[timestamp] = f"{state or 'product_appears'}#{fragment_id}"
    return labels


def scan_full_video(
    source: Path,
    draft_path: Path,
    api_available: bool,
    experience_visual: dict | None = None,
) -> dict[int, str]:
    cache_path = draft_path / "_frame_full_cache.json"
    cached = _read_cache(cache_path, source)
    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and cached:
            duration_ms = _probe_duration_ms(source)
            expected = max(1, int((duration_ms + FRAME_INTERVAL_MS - 1) / FRAME_INTERVAL_MS))
            # ffmpeg's fps filter may legitimately emit one fewer terminal
            # sample when the source ends between 500 ms ticks.
            complete = bool(payload.get("complete")) or len(cached) >= max(1, expected - 1)
            if complete:
                if not payload.get("complete"):
                    _write_cache(cache_path, source, cached, True)
                print(f"loaded full-frame cache: {len(cached)} frames", flush=True)
                return cached
    except (OSError, ValueError, TypeError):
        pass

    duration_ms = _probe_duration_ms(source)
    if not api_available:
        event_labels = _labels_from_vision_events(draft_path / "vision_events.json", duration_ms)
        if event_labels:
            _write_cache(cache_path, source, event_labels, True)
            print(f"reused vision_events.json: {len(event_labels)} display frames", flush=True)
        return event_labels

    frame_dir = draft_path / f"_frame_full_scan_{os.getpid()}_{time.time_ns()}"
    shutil.rmtree(frame_dir, ignore_errors=True)
    frame_dir.mkdir(parents=True, exist_ok=True)
    frames = {}
    try:
        extraction = subprocess.run(
            ["ffmpeg", "-y", "-i", str(source), "-vf", "fps=2", "-q:v", "3", "-hide_banner", "-loglevel", "error", str(frame_dir / "frame_%06d.jpg")],
            capture_output=True,
            check=False,
        )
        image_paths = sorted(glob.glob(str(frame_dir / "frame_*.jpg")))
        expected = max(1, int((duration_ms + FRAME_INTERVAL_MS - 1) / FRAME_INTERVAL_MS))
        if extraction.returncode != 0 or len(image_paths) < max(1, expected - 1):
            raise RuntimeError(
                f"逐帧提取不完整：得到 {len(image_paths)} 帧，预期至少 {max(1, expected - 1)} 帧；"
                f"ffmpeg={extraction.returncode}: {extraction.stderr.decode(errors='ignore')[-300:]}"
            )
        print(f"full source scan: {len(image_paths)} frames", flush=True)
        for index, image in enumerate(image_paths):
            try:
                frame_number = int(Path(image).stem.rsplit("_", 1)[-1]) - 1
            except (TypeError, ValueError):
                frame_number = index
            timestamp = max(0, frame_number) * FRAME_INTERVAL_MS
            frames[timestamp] = _classify_frame(Path(image), experience_visual)
            _write_cache(cache_path, source, frames, False)
            print(f"  {timestamp / 1000:.1f}s {frames[timestamp] or 'unknown'} ({index + 1}/{len(image_paths)})", flush=True)
        complete = len(image_paths) >= max(1, expected - 1) and all(frames.get(key) for key in frames)
        _write_cache(cache_path, source, frames, complete)
        return frames
    finally:
        shutil.rmtree(frame_dir, ignore_errors=True)


def _is_display(label: str) -> bool:
    value = str(label or "").strip().lower()
    if not value or any(word.lower() in value for word in EXCLUDE_WORDS):
        return False
    return any(word.lower() in value for word in DISPLAY_WORDS)


def _is_open_garment_display(label: str) -> bool:
    """Require an unpacked, unfolded garment for detail narration."""
    value = str(label or "").strip().lower()
    if not _is_display(value):
        return False
    return any(
        word in value
        for word in (
            "展开全貌", "衣服展示", "细节展示", "效果展示", "上身展示",
            "detail_demo", "effect_demo",
        )
    )


def _fragment_key(label: str) -> str:
    """Return the visual-event identity used to join sampled frames."""
    value = str(label or "").strip().lower()
    # Cloud frame labels can legitimately alternate between pickup/detail
    # descriptions while the same garment remains on screen. Merge those
    # labels into one continuous display run. The fallback event contract adds
    # ``#event_id`` and therefore retains its explicit event boundaries.
    if "#event=" in value:
        return value.split("#product=", 1)[0]
    products = _frame_product_keys(value)
    product_types = sorted({
        product_type
        for product in products
        if (product_type := _normalized_product_type(product))
    })
    if product_types:
        # Colour/pattern wording often changes between adjacent samples even
        # though the same skirt remains on screen. Category continuity is the
        # useful boundary here; explicit vision event ids remain separate.
        return "product_types=" + "+".join(product_types)
    if products:
        return "product_type=generic_clothing"
    return value if "#" in value else "__display__"


def _visual_action(label: str) -> str | None:
    """Normalize Qwen frame labels into picture-editing action types."""
    value = str(label or "").strip().lower()
    if any(word in value for word in ("细节展示", "detail_demo")):
        return "detail"
    if any(word in value for word in ("效果展示", "effect_demo", "上身展示")):
        return "effect"
    if any(word in value for word in ("价格展示", "price_visible")):
        return "price"
    if any(word in value for word in ("开盒", "拆盒", "打开包装", "unbox")):
        return "unbox"
    if any(word in value for word in ("展开全貌", "衣服展示")):
        return "full"
    if any(word in value for word in ("拿起展示", "拿着展示", "举起来展示", "product_pickup")):
        return "full"
    return None


def _preferred_visual_action(meta: dict) -> str:
    """Choose a visual action from speech and the active subslot position."""
    # ``text`` is the current semantic child. Do not concatenate the parent's
    # full confirmed text: words from a later child (for example "细节" or
    # "一号链接") would otherwise leak into every earlier picture slot.
    text = str(
        meta.get("text")
        or meta.get("confirmed_text")
        or meta.get("subtitle")
        or meta.get("purpose")
        or ""
    )
    category = str(meta.get("category") or "")
    detail_words = (
        "细节", "工艺", "面料", "材质", "亚麻", "天丝", "真丝", "苎麻", "蛀麻",
        "纽扣", "扣子", "位置", "看清楚", "版型", "做工", "走线", "剪裁", "刺绣",
        "印花", "颜色", "色系", "尺码", "衣长", "裙长", "裤长", "胸围", "腰围",
        "肩宽", "袖长", "裙摆", "裤脚", "裤头", "腰头", "领口", "袖口", "内里",
        "弹力", "透气", "柔软", "垂感", "纹理", "褶皱", "显瘦", "遮肉", "修身",
        "宽松", "打结", "打个结", "整套去搭", "装法", "风格", "特色", "质感",
    )
    effect_words = ("上身", "效果", "显瘦", "版型", "搭配", "整体")
    try:
        index = int(meta.get("active_visual_subslot_index", 0) or 0)
        count = max(1, int(meta.get("active_visual_subslot_count", 1) or 1))
    except (TypeError, ValueError):
        index, count = 0, 1
    # Explicit narration semantics outrank generic long-sentence rotation.
    # Otherwise a sentence saying "细节/面料/看清楚" can be forced onto an
    # unboxing or wide shot simply because it happens to be a second subslot.
    if any(word in text for word in detail_words):
        return "detail"
    if any(word in text for word in effect_words):
        return "effect"
    if "价格" in category or any(word in text for word in ("价格", "到手价", "上车", "链接")):
        return "price"
    if count > 1:
        # Every narration slot must keep the product visibly displayed. Rotate
        # only among valid garment views; packaging/unboxing is never B-roll.
        rotation = ("full", "detail", "effect", "price")
        return rotation[index % len(rotation)]
    return "full"


def _action_overlap_ms(
    frames: dict[int, str], start_ms: int, end_ms: int, action: str | None
) -> int:
    if not action:
        return 0
    return sum(
        max(0, min(end_ms, timestamp + FRAME_INTERVAL_MS) - max(start_ms, timestamp))
        for timestamp, label in frames.items()
        if _visual_action(label) == action
    )


def _dominant_visual_action(frames: dict[int, str], start_ms: int, end_ms: int) -> str | None:
    durations = {
        action: _action_overlap_ms(frames, start_ms, end_ms, action)
        for action in ("detail", "effect", "price", "unbox", "full")
    }
    action, duration = max(durations.items(), key=lambda item: item[1])
    return action if duration > 0 else None


def _product_key(label: str) -> str | None:
    value = str(label or "").strip().lower()
    marker = "#product="
    if marker not in value:
        return None
    key = value.split(marker, 1)[1].split("#", 1)[0].strip()
    return key or None


def _frame_product_keys(label: str) -> list[str]:
    value = str(label or "").strip().lower()
    keys: list[str] = []
    primary = _product_key(value)
    if primary:
        keys.append(primary)
    marker = "#visible_products="
    if marker in value:
        encoded = value.split(marker, 1)[1].split("#", 1)[0]
        keys.extend(item.strip() for item in encoded.split(";;") if item.strip())
    return list(dict.fromkeys(keys))


_UNKNOWN_IDENTITY_VALUES = {"", "未知", "其他", "unknown", "none", "null"}


def _canonical_identity_attribute(value: str, attribute: str) -> str | None:
    compact = re.sub(r"[\s_-]+", "", str(value or "").strip().lower())
    if compact in _UNKNOWN_IDENTITY_VALUES:
        return None
    aliases = {
        "color": (
            ("black", ("黑", "black")),
            ("white", ("白", "米白", "象牙", "white", "ivory")),
            ("brown", ("棕", "咖", "褐", "brown", "coffee")),
            ("yellow", ("黄", "金", "yellow", "gold")),
            ("green", ("绿", "green")),
            ("blue", ("蓝", "blue")),
            ("red", ("红", "酒红", "red", "burgundy")),
            ("pink", ("粉", "pink")),
            ("gray", ("灰", "gray", "grey")),
            ("purple", ("紫", "purple")),
        ),
        "pattern": (
            ("solid", ("纯色", "素色", "solid")),
            ("floral", ("花卉", "花朵", "碎花", "印花", "floral", "flower")),
            ("stripe", ("条纹", "stripe")),
            ("plaid", ("格纹", "格子", "plaid", "check")),
            ("dot", ("波点", "圆点", "dot")),
        ),
    }
    for normalized, tokens in aliases.get(attribute, ()):
        if any(token in compact for token in tokens):
            return normalized
    return compact


def _product_identity_parts(value: str | None) -> dict[str, str | None]:
    raw = str(value or "").strip()
    if not raw or raw.lower() in _UNKNOWN_IDENTITY_VALUES:
        return {"raw": raw, "kind": "unknown", "type": None, "color": None, "pattern": None, "feature": None}
    pieces = [item.strip() for item in raw.replace("／", "|").split("|")]
    product_type = _normalized_product_type(pieces[0] if pieces else raw)
    if not product_type:
        product_type = _normalized_product_type(raw)
    structured = bool("|" in raw or product_type)
    return {
        "raw": raw,
        "kind": "structured" if structured else "opaque",
        "type": product_type,
        "color": _canonical_identity_attribute(pieces[1], "color") if len(pieces) > 1 else None,
        "pattern": _canonical_identity_attribute(pieces[2], "pattern") if len(pieces) > 2 else None,
        "feature": (
            re.sub(r"[\s_-]+", "", pieces[3].lower())
            if len(pieces) > 3 and pieces[3].lower() not in _UNKNOWN_IDENTITY_VALUES
            else None
        ),
    }


def _product_identity_decision(
    expected: str | None,
    observed: str | None,
    *,
    observed_conflict: bool = False,
) -> dict[str, object]:
    """Return pass/review/block without treating detail framing as identity."""
    expected_parts = _product_identity_parts(expected)
    observed_parts = _product_identity_parts(observed)
    if observed_conflict:
        return {
            "decision": "block",
            "reason": "候选画面区间包含多个相互冲突的商品身份",
            "expected_product_id": expected,
            "observed_product_id": observed,
        }
    if expected_parts["kind"] == "unknown" or observed_parts["kind"] == "unknown":
        return {
            "decision": "review",
            "reason": "商品身份信息不足，不能仅凭同品类自动通过",
            "expected_product_id": expected,
            "observed_product_id": observed,
        }
    if str(expected_parts["raw"]).casefold() == str(observed_parts["raw"]).casefold():
        return {
            "decision": "pass",
            "reason": "商品身份标识完全一致",
            "expected_product_id": expected,
            "observed_product_id": observed,
        }
    if expected_parts["kind"] == "opaque" and observed_parts["kind"] == "opaque":
        return {
            "decision": "block",
            "reason": "已知商品标识不一致",
            "expected_product_id": expected,
            "observed_product_id": observed,
        }
    if expected_parts["kind"] != observed_parts["kind"]:
        return {
            "decision": "review",
            "reason": "口播商品标识与画面签名无法可靠互相映射",
            "expected_product_id": expected,
            "observed_product_id": observed,
        }
    expected_type = expected_parts["type"]
    observed_type = observed_parts["type"]
    if expected_type and observed_type and expected_type != observed_type:
        return {
            "decision": "block",
            "reason": f"商品品类冲突：要求 {expected_type}，画面为 {observed_type}",
            "expected_product_id": expected,
            "observed_product_id": observed,
        }
    for attribute, label in (("color", "主色"), ("pattern", "花型"), ("feature", "显著设计")):
        left = expected_parts[attribute]
        right = observed_parts[attribute]
        if left and right and left != right:
            return {
                "decision": "block",
                "reason": f"同品类商品的{label}身份冲突：要求 {left}，画面为 {right}",
                "expected_product_id": expected,
                "observed_product_id": observed,
            }
    compared = [
        attribute
        for attribute in ("color", "pattern", "feature")
        if expected_parts[attribute] and observed_parts[attribute]
    ]
    if expected_type and observed_type and len(compared) >= 2:
        return {
            "decision": "pass",
            "reason": "商品品类及可识别身份属性一致",
            "expected_product_id": expected,
            "observed_product_id": observed,
        }
    return {
        "decision": "review",
        "reason": "同品类但缺少足够颜色/花型身份信息，需要人工确认",
        "expected_product_id": expected,
        "observed_product_id": observed,
    }


def _range_product_identity(
    frames: dict[int, str],
    start_ms: int,
    end_ms: int,
    expected_product_id: str | None = None,
) -> tuple[str | None, bool, list[str]]:
    raw_keys = [
        key
        for timestamp, label in frames.items()
        if start_ms <= timestamp < end_ms
        for key in _frame_product_keys(label)
    ]
    if not raw_keys:
        return None, False, []
    unique = list(dict.fromkeys(raw_keys))
    if expected_product_id:
        decisions = [
            (_product_identity_decision(expected_product_id, key), key)
            for key in unique
        ]
        passed = [key for decision, key in decisions if decision["decision"] == "pass"]
        if passed:
            return passed[0], False, unique
        review = [key for decision, key in decisions if decision["decision"] == "review"]
        if review:
            return review[0], False, unique
        return unique[0], True, unique
    representative = unique[0]
    conflict = False
    for candidate in unique[1:]:
        comparison = _product_identity_decision(representative, candidate)
        if comparison["decision"] == "block":
            conflict = True
            break
        if comparison["decision"] == "pass":
            continue
        representative = None
    return representative, conflict, unique


def _dominant_visual_product_identity(meta: dict) -> str | None:
    source_start = int(meta.get("src_start_ms", 0) or 0)
    source_end = int(meta.get("src_end_ms", source_start) or source_start)
    durations: dict[str, int] = {}
    for event in meta.get("visual_events", []) or []:
        if not isinstance(event, dict) or not event.get("product_visible", True):
            continue
        identity = str(event.get("product_id") or event.get("product_signature") or "").strip()
        if not identity:
            continue
        event_start = int(event.get("start_ms", source_start) or source_start)
        event_end = int(event.get("end_ms", event_start) or event_start)
        overlap = max(0, min(source_end, event_end) - max(source_start, event_start))
        if overlap:
            durations[identity] = durations.get(identity, 0) + overlap
    if not durations:
        return None
    ordered = sorted(durations.items(), key=lambda item: (-item[1], item[0]))
    if len(ordered) > 1:
        comparison = _product_identity_decision(ordered[0][0], ordered[1][0])
        if ordered[0][1] == ordered[1][1] or comparison["decision"] == "block":
            return None
    return ordered[0][0]


def _requested_product_identity(meta: dict) -> str | None:
    explicit = str(meta.get("product_id") or "").strip()
    return explicit or _dominant_visual_product_identity(meta)


def _normalized_product_type(value: str) -> str | None:
    compact = str(value or "").strip().lower().replace("／", "|")
    if not compact:
        return None
    aliases = (
        ("outfit", ("套装", "整套", "一整套", "outfit", "look")),
        ("skirt", ("连衣裙", "半身裙", "裙子", "裙摆", "长裙", "短裙", "dress", "skirt")),
        ("trousers", ("长裤", "短裤", "裤子", "裤", "trousers", "pants")),
        ("top", ("上衣", "t恤", "衬衫", "针织", "外套", "马甲", "背心", "top", "shirt", "vest")),
    )
    for normalized, names in aliases:
        if any(name in compact for name in names):
            return normalized
    return None


def _narrated_product_type(meta: dict) -> str | None:
    """Return only a concrete product category explicitly present in speech."""
    # Explicit nouns in narration are authoritative. Generic words such as
    # 衣服/商品/面料 intentionally impose no category restriction.
    # Active-multi subslots carry their own semantic ``text`` while the parent
    # ``confirmed_text`` may contain later clauses about another garment. Do
    # not concatenate them, otherwise a later word such as “裙子” leaks into
    # every earlier generic slot.
    text = str(
        meta.get("text")
        or meta.get("confirmed_text")
        or meta.get("subtitle")
        or meta.get("purpose")
        or ""
    )
    # A product noun in an unavailable/rejected clause describes what cannot be
    # shown, not the garment the picture should match.  Strip only that local
    # phrase, then let source-aligned visual evidence decide the actual product.
    unavailable = re.compile(
        r"(?:连衣裙|半身裙|裙子|长裙|短裙|长裤|短裤|裤子|上衣|外套|马甲|背心)"
        r"(?:没码|没有码|没货|没有货|卖完了?|没了|不卖了?|下架了?)"
    )
    positive_text = unavailable.sub("", text)
    # Measurements for both an upper and a lower garment describe an outfit,
    # even when the speaker never says the literal word "套装". Treating
    # "裤长101，衣长66" as trousers-only rejects the correct full-outfit
    # footage and leaves the CTA without a visual candidate.
    explicit_top = bool(re.search(r"(?:衣长|上衣|马甲|背心|衬衫|外套)", positive_text))
    explicit_bottom = bool(re.search(r"(?:裤长|裤子|长裤|短裤|阔腿裤)", positive_text))
    if explicit_top and explicit_bottom:
        return "outfit"
    product_type = _normalized_product_type(positive_text)
    # “一整套去搭/整套搭配” describes a styling action, not necessarily a
    # literal set category. Let the source-aligned model evidence resolve the
    # garment instead of demanding a non-existent ``outfit`` visual class.
    if product_type == "outfit" and re.search(r"(?:一整套|整套).{0,4}(?:去搭|搭配)", positive_text):
        return None
    return product_type


def _spoken_product_type(meta: dict) -> str | None:
    narrated = _narrated_product_type(meta)
    if narrated:
        return narrated
    return _normalized_product_type(str(meta.get("product_id") or ""))


def _dominant_visual_product_type(meta: dict) -> str | None:
    """Infer the narrated product from Step 4's source-aligned vision evidence."""
    source_start = int(meta.get("src_start_ms", 0) or 0)
    source_end = int(meta.get("src_end_ms", source_start) or source_start)
    durations: dict[str, int] = {}
    for event in meta.get("visual_events", []) or []:
        if not isinstance(event, dict) or not event.get("product_visible", True):
            continue
        product_type = _normalized_product_type(
            "|".join(
                str(event.get(key) or "")
                for key in ("garment_type", "product_id", "product_signature")
            )
        )
        if not product_type:
            continue
        event_start = int(event.get("start_ms", source_start) or source_start)
        event_end = int(event.get("end_ms", event_start) or event_start)
        overlap = max(0, min(source_end, event_end) - max(source_start, event_start))
        if overlap:
            durations[product_type] = durations.get(product_type, 0) + overlap
    if not durations:
        return None
    ordered = sorted(durations.items(), key=lambda item: (-item[1], item[0]))
    if len(ordered) > 1 and ordered[0][1] == ordered[1][1]:
        return None
    return ordered[0][0]


def _requested_product_type(meta: dict) -> str | None:
    """Return the strict product category for one audio slot."""
    spoken = _spoken_product_type(meta)
    visual = _dominant_visual_product_type(meta)
    # "一整套去搭" is often styling language, not a claim that the garment is
    # a set. Concrete spoken nouns remain authoritative; otherwise prefer the
    # source-aligned visual majority over a generic outfit phrase.
    if spoken in {"skirt", "top", "trousers", "outfit"}:
        return spoken
    return visual or spoken


def _interval_product_keys(
    frames: dict[int, str], intervals: list[tuple[int, int]]
) -> dict[tuple[int, int], str | None]:
    result: dict[tuple[int, int], str | None] = {}
    for interval in intervals:
        start, end = interval
        keys = {
            key
            for timestamp, label in frames.items()
            if start <= timestamp < end
            for key in _frame_product_keys(label)
        }
        types = {_normalized_product_type(key) for key in keys}
        types.discard(None)
        if len(keys) == 1:
            result[interval] = next(iter(keys))
        elif len(types) == 1:
            result[interval] = f"{next(iter(types))}|未知|未知"
        else:
            result[interval] = None
    return result


def _nearest_available_product_type(
    meta: dict,
    intervals: list[tuple[int, int]],
    interval_products: dict[tuple[int, int], str | None],
) -> str | None:
    """Choose the closest real display category for generic narration.

    Step 4 visual metadata is sampled around candidate boundaries and can be
    stale or noisy. When that inferred category has no valid continuous
    footage anywhere, generic narration should use the closest category that
    the full Step 6 scan actually observed. Explicit spoken nouns never enter
    this fallback.
    """
    source_start = int(meta.get("src_start_ms", 0) or 0)
    source_end = int(meta.get("src_end_ms", source_start) or source_start)
    source_midpoint = (source_start + source_end) / 2
    scores: dict[str, tuple[int, float, int]] = {}
    for interval in intervals:
        product_type = _normalized_product_type(interval_products.get(interval) or "")
        if not product_type:
            continue
        start, end = interval
        overlap = max(0, min(end, source_end) - max(start, source_start))
        distance = abs((start + end) / 2 - source_midpoint)
        duration = end - start
        score = (overlap, -distance, duration)
        if product_type not in scores or score > scores[product_type]:
            scores[product_type] = score
    if not scores:
        return None
    return max(scores, key=lambda value: scores[value])


def display_intervals(
    frames: dict[int, str], duration_ms: int,
    min_fragment_ms: int = MIN_DISPLAY_FRAGMENT_MS,
) -> list[tuple[int, int]]:
    timestamps = sorted(timestamp for timestamp, label in frames.items() if timestamp < duration_ms and _is_display(label))
    intervals: list[tuple[int, int]] = []
    for index, timestamp in enumerate(timestamps):
        start, end = timestamp, min(duration_ms, timestamp + FRAME_INTERVAL_MS)
        label = frames.get(timestamp, "")
        previous_timestamp = timestamps[index - 1] if index else None
        previous_label = frames.get(previous_timestamp, "") if previous_timestamp is not None else ""
        # Adjacent samples from the same event are one complete fragment. An
        # event-id suffix deliberately prevents different garment actions from
        # being merged merely because their states are both display states.
        if intervals and start <= intervals[-1][1] and _fragment_key(previous_label) == _fragment_key(label):
            intervals[-1] = (intervals[-1][0], max(intervals[-1][1], end))
        else:
            intervals.append((start, end))
    return [
        (start, end)
        for start, end in intervals
        if end - start >= max(MIN_DISPLAY_FRAGMENT_MS, int(min_fragment_ms))
    ]


def experience_display_intervals(
    frames: dict[int, str], duration_ms: int, min_fragment_ms: int,
) -> list[tuple[int, int]]:
    """Fallback to continuous model-confirmed product presence for fast export."""
    timestamps = sorted(
        timestamp for timestamp, label in frames.items()
        if timestamp < duration_ms
        and not any(word.lower() in str(label or "").lower() for word in EXCLUDE_WORDS)
        and ("#product=" in str(label or "") or "#visible_products=" in str(label or ""))
    )
    intervals: list[tuple[int, int]] = []
    for timestamp in timestamps:
        end = min(duration_ms, timestamp + FRAME_INTERVAL_MS)
        if intervals and timestamp <= intervals[-1][1]:
            intervals[-1] = (intervals[-1][0], max(intervals[-1][1], end))
        else:
            intervals.append((timestamp, end))
    return [(start, end) for start, end in intervals if end - start >= max(1000, int(min_fragment_ms))]


def product_type_intervals(
    frames: dict[int, str],
    duration_ms: int,
    product_type: str,
) -> list[tuple[int, int]]:
    """Return continuous natural-speed ranges that show one exact category.

    Unlike ``display_intervals``, this includes handling/opening frames when
    the visual model still identifies the requested garment. This supplies
    continuity without filling a skirt narration with a different garment.
    """
    wanted = _normalized_product_type(product_type)
    if not wanted:
        return []
    timestamps = sorted(
        timestamp
        for timestamp, label in frames.items()
        if timestamp < duration_ms
        and any(
            _normalized_product_type(item) == wanted
            for item in _frame_product_keys(label)
        )
    )
    intervals: list[tuple[int, int]] = []
    for timestamp in timestamps:
        end = min(duration_ms, timestamp + FRAME_INTERVAL_MS)
        if intervals and timestamp <= intervals[-1][1]:
            intervals[-1] = (intervals[-1][0], max(intervals[-1][1], end))
        else:
            intervals.append((timestamp, end))
    return [(start, end) for start, end in intervals if end - start >= FRAME_INTERVAL_MS]


def open_garment_intervals(
    frames: dict[int, str],
    duration_ms: int,
    product_type: str,
    min_fragment_ms: int = MIN_DISPLAY_FRAGMENT_MS,
) -> list[tuple[int, int]]:
    """Return continuous unfolded same-category garment ranges."""
    wanted = _normalized_product_type(product_type)
    if not wanted:
        return []
    timestamps = sorted(
        timestamp
        for timestamp, label in frames.items()
        if timestamp < duration_ms
        and _is_open_garment_display(label)
        and any(
            _normalized_product_type(item) == wanted
            for item in _frame_product_keys(label)
        )
    )
    intervals: list[tuple[int, int]] = []
    for timestamp in timestamps:
        end = min(duration_ms, timestamp + FRAME_INTERVAL_MS)
        if intervals and timestamp <= intervals[-1][1]:
            intervals[-1] = (intervals[-1][0], max(intervals[-1][1], end))
        else:
            intervals.append((timestamp, end))
    floor = max(MIN_DISPLAY_FRAGMENT_MS, int(min_fragment_ms))
    return [(start, end) for start, end in intervals if end - start >= floor]


def identity_compatible_open_garment_intervals(
    frames: dict[int, str],
    duration_ms: int,
    product_type: str,
    expected_product_id: str | None,
    min_fragment_ms: int = FRAME_INTERVAL_MS,
) -> list[tuple[int, int]]:
    """Build continuous displayed-product runs without crossing identity conflicts."""
    wanted = _normalized_product_type(product_type)
    if not wanted:
        return []
    intervals: list[tuple[int, int]] = []
    current_identity: str | None = None
    for timestamp in sorted(frames):
        label = frames[timestamp]
        product_keys = [
            item
            for item in _frame_product_keys(label)
            if _normalized_product_type(item) == wanted
        ]
        observed = None
        if expected_product_id and product_keys:
            ranked_keys = sorted(
                product_keys,
                key=lambda item: {
                    "pass": 0,
                    "review": 1,
                    "block": 2,
                }[_product_identity_decision(expected_product_id, item)["decision"]],
            )
            observed = ranked_keys[0]
        elif product_keys:
            observed = product_keys[0]
        valid = bool(
            timestamp < duration_ms
            and _is_open_garment_display(label)
            and observed
            and _product_identity_decision(expected_product_id, observed)["decision"] != "block"
        )
        conflicts_with_run = bool(
            valid
            and current_identity
            and observed
            and _product_identity_decision(current_identity, observed)["decision"] == "block"
        )
        if (
            valid
            and not conflicts_with_run
            and intervals
            and timestamp <= intervals[-1][1]
        ):
            intervals[-1] = (
                intervals[-1][0], min(duration_ms, timestamp + FRAME_INTERVAL_MS)
            )
            current_identity = current_identity or observed
        elif valid:
            intervals.append((timestamp, min(duration_ms, timestamp + FRAME_INTERVAL_MS)))
            current_identity = observed
        else:
            current_identity = None
    floor = max(FRAME_INTERVAL_MS, int(min_fragment_ms))
    return [(start, end) for start, end in intervals if end - start >= floor]


def _is_continuity_broll(label: str) -> bool:
    """Continuity footage is valid only while a product is displayed."""
    return _is_display(label)


def continuity_product_intervals(
    frames: dict[int, str], duration_ms: int, product_type: str | None
) -> list[tuple[int, int]]:
    """Return garment-display continuity; packaging and handling are excluded."""
    wanted = _normalized_product_type(product_type or "")
    timestamps = sorted(
        timestamp
        for timestamp, label in frames.items()
        if timestamp < duration_ms
        and _is_continuity_broll(label)
        and (
            not wanted
            or any(
                _normalized_product_type(item) == wanted
                for item in _frame_product_keys(label)
            )
        )
    )
    intervals: list[tuple[int, int]] = []
    for timestamp in timestamps:
        end = min(duration_ms, timestamp + FRAME_INTERVAL_MS)
        if intervals and timestamp <= intervals[-1][1]:
            intervals[-1] = (intervals[-1][0], max(intervals[-1][1], end))
        else:
            intervals.append((timestamp, end))
    return [(start, end) for start, end in intervals if end > start]


def _range_matches_product_type(
    frames: dict[int, str], start_ms: int, end_ms: int, product_type: str
) -> bool:
    wanted = _normalized_product_type(product_type)
    observed = {
        _normalized_product_type(item)
        for timestamp, label in frames.items()
        if start_ms <= timestamp < end_ms
        for item in _frame_product_keys(label)
    }
    observed.discard(None)
    return bool(wanted and observed and wanted in observed)


def _step4_range_is_compatible(
    frames: dict[int, str],
    start_ms: int,
    end_ms: int,
    product_type: str,
    max_mismatch_ms: int = 500,
) -> bool:
    """Accept Step 4 footage unless a real cross-category run is substantial."""
    wanted = _normalized_product_type(product_type)
    if not wanted or end_ms <= start_ms:
        return False
    matched_ms = 0
    mismatched_ms = 0
    for timestamp, label in sorted(frames.items()):
        sample_start = max(start_ms, timestamp)
        sample_end = min(end_ms, timestamp + FRAME_INTERVAL_MS)
        if sample_end <= sample_start:
            continue
        observed = {
            _normalized_product_type(item)
            for item in _frame_product_keys(label)
        }
        observed.discard(None)
        if wanted in observed:
            matched_ms += sample_end - sample_start
        elif observed:
            mismatched_ms += sample_end - sample_start
    return bool(matched_ms and mismatched_ms <= max(0, int(max_mismatch_ms)))


def _quality_range_is_compatible(
    frames: dict[int, str],
    start_ms: int,
    end_ms: int,
    requested_product: str,
    transition_mismatch_ms: int,
) -> bool:
    """Verify an open same-category range with bounded transition noise."""
    wanted = _normalized_product_type(requested_product)
    if not wanted or end_ms <= start_ms:
        return False
    matched_ms = 0
    longest_mismatch_ms = 0
    current_mismatch_ms = 0
    for timestamp, label in sorted(frames.items()):
        sample_start = max(start_ms, timestamp)
        sample_end = min(end_ms, timestamp + FRAME_INTERVAL_MS)
        if sample_end <= sample_start:
            continue
        observed = {
            _normalized_product_type(item) for item in _frame_product_keys(label)
        }
        observed.discard(None)
        if _is_open_garment_display(label) and wanted in observed:
            matched_ms += sample_end - sample_start
            current_mismatch_ms = 0
        else:
            current_mismatch_ms += sample_end - sample_start
            longest_mismatch_ms = max(longest_mismatch_ms, current_mismatch_ms)
    return bool(
        matched_ms
        and longest_mismatch_ms <= max(0, int(transition_mismatch_ms))
    )


def _subtract_used_ranges(
    interval: tuple[int, int], used: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    pieces = [interval]
    for used_start, used_end in used:
        updated: list[tuple[int, int]] = []
        for start, end in pieces:
            if used_end <= start or used_start >= end:
                updated.append((start, end))
                continue
            if start < used_start:
                updated.append((start, used_start))
            if used_end < end:
                updated.append((used_end, end))
        pieces = updated
    return [(start, end) for start, end in pieces if end > start]


def _allocate_natural_product_ranges(
    intervals: list[tuple[int, int]],
    meta: dict,
    target_duration_ms: int,
    used: list[tuple[int, int]],
    min_source_start_ms: int = 0,
    boundary_overlap_ms: int = 0,
) -> list[tuple[int, int]]:
    """Fill one audio slot with unique exact-category footage at 1.0x speed."""
    if target_duration_ms <= 0:
        return []
    source_start = int(meta.get("src_start_ms", 0) or 0)
    source_end = int(meta.get("src_end_ms", source_start) or source_start)
    source_midpoint = (source_start + source_end) / 2
    allowed_overlap = max(0, int(boundary_overlap_ms))
    effective_used = [
        (
            start,
            max(start, end - allowed_overlap)
            if end == min_source_start_ms and allowed_overlap
            else end,
        )
        for start, end in used
    ]
    forward_floor = max(0, min_source_start_ms - allowed_overlap)
    available = [
        (max(piece[0], forward_floor), piece[1])
        for interval in intervals
        for piece in _subtract_used_ranges(interval, effective_used)
        if piece[1] > max(piece[0], forward_floor)
    ]

    def score(item: tuple[int, int]) -> tuple[int, float, int]:
        start, end = item
        overlap = max(0, min(end, source_end) - max(start, source_start))
        midpoint = (start + end) / 2
        return overlap, -abs(midpoint - source_midpoint), end - start

    available.sort(key=score, reverse=True)
    remaining = target_duration_ms
    selected: list[tuple[int, int]] = []
    for start, end in available:
        if remaining <= 0:
            break
        length = end - start
        if length <= remaining:
            take = (start, end)
        else:
            center = max(start + remaining / 2, min(end - remaining / 2, source_midpoint))
            take_start = max(start, min(end - remaining, int(round(center - remaining / 2))))
            take = (take_start, take_start + remaining)
        selected.append(take)
        remaining -= take[1] - take[0]
    if remaining > 0:
        return []
    selected.sort(key=lambda item: (item[0], item[1]))
    used.extend(selected)
    return selected


def _allocate_reusable_display_ranges(
    intervals: list[tuple[int, int]],
    meta: dict,
    target_duration_ms: int,
    used: list[tuple[int, int]],
) -> list[tuple[int, int, bool]]:
    """Cover narration with displayed-product footage, reusing when needed."""
    if target_duration_ms <= 0 or not intervals:
        return []
    source_start = int(meta.get("src_start_ms", 0) or 0)
    source_end = int(meta.get("src_end_ms", source_start) or source_start)
    source_midpoint = (source_start + source_end) / 2

    def score(item: tuple[int, int]) -> tuple[int, float, int]:
        start, end = item
        overlap = max(0, min(end, source_end) - max(start, source_start))
        return overlap, -abs((start + end) / 2 - source_midpoint), end - start

    ranked = sorted(intervals, key=score, reverse=True)
    result: list[tuple[int, int, bool]] = []
    remaining = target_duration_ms
    cursor = 0
    while remaining > 0:
        start, end = ranked[cursor % len(ranked)]
        take_ms = min(remaining, end - start)
        if take_ms <= 0:
            return []
        center = max(start + take_ms / 2, min(end - take_ms / 2, source_midpoint))
        take_start = max(start, min(end - take_ms, int(round(center - take_ms / 2))))
        take_end = take_start + take_ms
        reused = any(
            max(take_start, previous_start) < min(take_end, previous_end)
            for previous_start, previous_end in used
        ) or any(
            max(take_start, previous_start) < min(take_end, previous_end)
            for previous_start, previous_end, _previous_reused in result
        )
        result.append((take_start, take_end, reused))
        used.append((take_start, take_end))
        remaining -= take_ms
        cursor += 1
    return result


def _allocate_active_display_range(
    intervals: list[tuple[int, int]],
    meta: dict,
    target_duration_ms: int,
    used: list[tuple[int, int]],
    min_source_start_ms: int = 0,
    source_gap_ms: int = ACTIVE_MULTI_SOURCE_GAP_MS,
    frames: dict[int, str] | None = None,
    preferred_action: str | None = None,
    require_preferred_action: bool = False,
) -> list[tuple[int, int]]:
    """Choose one unused, forward-only display take for an active visual slot.

    Active multi-select intentionally leaves a short source-time gap between
    neighbouring takes.  That prevents several independently scored slots from
    collapsing back into one visually continuous source range in Jianying.
    """
    if target_duration_ms <= 0:
        return []
    source_start = int(meta.get("src_start_ms", 0) or 0)
    source_end = int(meta.get("src_end_ms", source_start) or source_start)
    source_midpoint = (source_start + source_end) / 2
    forward_floor = max(
        0,
        int(min_source_start_ms) + (max(0, int(source_gap_ms)) if used else 0),
    )
    generic_candidates: list[tuple[tuple[int, float, int], tuple[int, int]]] = []
    action_candidates: list[tuple[tuple[int, float, int, int], tuple[int, int]]] = []
    for interval in intervals:
        for piece_start, piece_end in _subtract_used_ranges(interval, used):
            piece_start = max(piece_start, forward_floor)
            if piece_end - piece_start < target_duration_ms:
                continue
            ideal_start = int(round(source_midpoint - target_duration_ms / 2))
            take_start = max(piece_start, min(piece_end - target_duration_ms, ideal_start))
            take_end = take_start + target_duration_ms
            overlap = max(0, min(take_end, source_end) - max(take_start, source_start))
            distance = abs((take_start + take_end) / 2 - source_midpoint)
            generic_candidates.append(((overlap, -distance, piece_end - piece_start), (take_start, take_end)))
            if frames and preferred_action:
                anchors = [
                    timestamp
                    for timestamp, label in frames.items()
                    if piece_start <= timestamp < piece_end
                    and _visual_action(label) == preferred_action
                ]
                for anchor in anchors:
                    action_start = max(
                        piece_start,
                        min(piece_end - target_duration_ms, int(round(anchor + FRAME_INTERVAL_MS / 2 - target_duration_ms / 2))),
                    )
                    action_end = action_start + target_duration_ms
                    action_overlap = _action_overlap_ms(
                        frames, action_start, action_end, preferred_action
                    )
                    semantic_overlap = max(
                        0, min(action_end, source_end) - max(action_start, source_start)
                    )
                    action_distance = abs((action_start + action_end) / 2 - source_midpoint)
                    action_candidates.append((
                        (semantic_overlap, -action_distance, action_overlap, piece_end - piece_start),
                        (action_start, action_end),
                    ))
    if preferred_action and require_preferred_action and not action_candidates:
        return []
    candidates = action_candidates or generic_candidates
    if not candidates:
        return []
    candidates.sort(key=lambda item: item[0], reverse=True)
    selected = candidates[0][1]
    used.append(selected)
    return [selected]


def _is_price_or_quote_slot(meta: dict) -> bool:
    """Return whether a narration slot may use coherent supporting B-roll."""
    category = str(meta.get("category") or meta.get("purpose") or "").strip().lower()
    structure = str(meta.get("structure_role") or meta.get("role") or "").strip().lower()
    text = "".join(str(meta.get(key) or "") for key in ("text", "confirmed_text", "subtitle"))
    return bool(
        any(word in category for word in ("价格", "金句", "购买引导", "成交"))
        or any(word in structure for word in ("price", "quote", "cta", "hook"))
        or any(word in text for word in ("价格", "上车", "链接", "到手", "拿下"))
    )


def _requires_open_garment_display(meta: dict) -> bool:
    """Return whether narration is describing garment details or fit."""
    text = str(
        meta.get("text")
        or meta.get("confirmed_text")
        or meta.get("subtitle")
        or meta.get("purpose")
        or ""
    )
    detail_words = (
        "面料", "材质", "版型", "做工", "细节", "走线", "剪裁", "刺绣",
        "印花", "纽扣", "扣子", "内里", "里衬", "弹力", "透气", "显瘦", "遮肉",
        "修身", "宽松", "颜色", "色系", "衣长", "裙长", "裤长", "袖长", "腰围",
        "胸围", "肩宽", "尺码", "成分", "克重", "厚度", "薄款", "柔软", "垂感",
        "纹理", "褶皱", "质感", "上身", "试穿", "穿着效果", "裙摆", "裤脚",
        "裤头", "腰头", "领口", "袖口", "打结", "打个结", "整套去搭", "装法",
        "风格", "特色", "纱", "苎麻", "蛀麻", "纯棉", "长绒棉", "棉麻", "亚麻",
        "羊毛", "天丝", "真丝", "桑蚕丝", "聚酯", "氨纶",
    )
    return any(word in text for word in detail_words)


def _interval_overlap_ms(
    start_ms: int, end_ms: int, intervals: list[tuple[int, int]]
) -> int:
    return sum(
        max(0, min(end_ms, interval_end) - max(start_ms, interval_start))
        for interval_start, interval_end in intervals
    )


def _active_global_candidates(
    slot: dict,
    intervals: list[tuple[int, int]],
    interval_products: dict[tuple[int, int], str | None],
    frames: dict[int, str],
    duration_ms: int,
    allow_continuity_broll: bool,
) -> list[dict[str, object]]:
    """Enumerate natural-speed candidates without consuming source footage.

    Candidate generation is deliberately independent for every picture slot.
    The global planner below decides all slots together, which prevents an
    early narration slot from greedily consuming footage required later.
    """
    target = slot.get("target_timerange") or {}
    target_duration_ms = max(1, int(target.get("duration", 0) or 0) // 1000)
    meta = slot.get("meta") if isinstance(slot.get("meta"), dict) else {}
    narrated_product = _narrated_product_type(meta)
    requested_product = _requested_product_type(meta)
    requested_product_identity = _requested_product_identity(meta)
    requested_product_source = (
        "narration"
        if narrated_product
        else "step4_visual_or_metadata"
        if requested_product
        else "generic"
    )
    identity_match_product_id = requested_product_identity
    # A category-only identity (for example, ``上衣|未知|未知``) is not an
    # exact product claim. Treat it as unknown so continuous same-category
    # footage can be retained for WARN/review instead of being split into
    # unusably short identity fragments.
    identity_parts = _product_identity_parts(requested_product_identity)
    if (
        narrated_product
        and requested_product_identity
        and identity_parts.get("type")
        and identity_parts.get("type") != narrated_product
    ):
        # Explicit speech is authoritative. Step 4 visual identity can be
        # stale after silence compaction (for example a vest identity attached
        # to "裤长101，衣长66"). Keep the spoken category gate and discard
        # only the conflicting identity attributes.
        requested_product_identity = None
        identity_match_product_id = None
        identity_parts = _product_identity_parts(None)
    if (
        requested_product_identity
        and identity_parts.get("kind") == "structured"
        and identity_parts.get("type")
        and not any(identity_parts.get(key) for key in ("color", "pattern", "feature"))
    ):
        requested_product_identity = None
        identity_match_product_id = None
    same_category_display = [
        item for item in intervals
        if requested_product
        and interval_products.get(item)
        and _product_keys_match(requested_product, str(interval_products[item]))
    ]
    # Do not let noisy Step 4 category metadata make the whole timeline
    # impossible when narration never names a concrete garment. Infer a safe
    # replacement only from real, continuous display ranges found by the full
    # Step 6 scan. Explicit narration remains a strict, non-relaxable gate.
    if not narrated_product and not same_category_display:
        available_product = _nearest_available_product_type(
            meta, intervals, interval_products
        )
        if available_product:
            requested_product = available_product
            requested_product_source = "full_scan_nearest_available"
            # Generic narration cannot prove that stale Step-4 metadata names
            # the current product. Once the full scan safely replaces that
            # category, exact identity becomes unknown/review instead of a
            # false cross-product block.
            requested_product_identity = None
            identity_match_product_id = None
            same_category_display = [
                item
                for item in intervals
                if interval_products.get(item)
                and _product_keys_match(
                    requested_product, str(interval_products[item])
                )
            ]
    # Universal visual contract: every narration class, including price and
    # CTA, must use an unpacked/unfolded display of the exact product category.
    # The model-reviewed full-source scan may contribute disjoint ranges from
    # anywhere in the source, but packaging, pickup-only and cross-category
    # footage are never relaxed into the pool.
    if not requested_product:
        return []
    candidate_ranges = identity_compatible_open_garment_intervals(
        frames,
        duration_ms,
        requested_product,
        requested_product_identity,
    )
    # When identity attributes are unknown, the identity scanner may split a
    # continuous same-category showcase into many short fragments (for
    # example, colour/pattern labels changing frame to frame).  The contract
    # treats that as WARN, not as a hard lack of footage: use the already
    # model-reviewed continuous display intervals, while keeping the observed
    # identity decision downstream as review.
    if requested_product_identity is None:
        category_display_ranges = [
            item
            for item in intervals
            if interval_products.get(item)
            and _product_keys_match(requested_product, str(interval_products[item]))
        ]
        open_category_ranges = identity_compatible_open_garment_intervals(
            frames, duration_ms, requested_product, None
        )
        # Coalesce same-category open-garment fragments and bridge at most one
        # missing 500 ms sample. This tolerates a brief model omission without
        # permitting footage from another garment category.
        merged_open_ranges: list[tuple[int, int]] = []
        for start, end in open_category_ranges:
            if merged_open_ranges and start <= merged_open_ranges[-1][1] + FRAME_INTERVAL_MS:
                merged_open_ranges[-1] = (
                    merged_open_ranges[-1][0], max(merged_open_ranges[-1][1], end)
                )
            else:
                merged_open_ranges.append((start, end))
        if merged_open_ranges:
            candidate_ranges = merged_open_ranges
    if (
        not candidate_ranges
        and requested_product_identity
        and requested_product_source != "narration"
    ):
        # A category-correct take with insufficient identity evidence is a
        # WARN/review case, not a hard mismatch. Keep the requested identity
        # on the slot so downstream product_match reports the uncertainty,
        # while searching only within the spoken product category.
        candidate_ranges = identity_compatible_open_garment_intervals(
            frames,
            duration_ms,
            requested_product,
            None,
        )
        if candidate_ranges:
            requested_product_source = f"{requested_product_source}_category_only_review"
            identity_match_product_id = None
    if not candidate_ranges:
        return []
    same_product_continuity = candidate_ranges
    supporting_slot = _is_price_or_quote_slot(meta)
    source_start = int(meta.get("src_start_ms", 0) or 0)
    source_end = int(meta.get("src_end_ms", source_start) or source_start)
    source_midpoint = (source_start + source_end) / 2
    preferred_action = _preferred_visual_action(meta)
    if preferred_action == "unbox":
        preferred_action = "full"
    candidates: dict[tuple[int, int], dict[str, object]] = {}
    grid_ms = max(1, ACTIVE_MULTI_GLOBAL_GRID_MS)
    for interval_start, interval_end in candidate_ranges:
        interval_duration_ms = interval_end - interval_start
        source_take_ms = min(target_duration_ms, interval_duration_ms)
        playback_speed = source_take_ms / max(1, target_duration_ms)
        # If one narration hold is slightly longer than the model-approved
        # continuous display, use the complete 4s+ display and stretch it only
        # within a conservative bound. This is the scarcity fallback requested
        # for disjoint 4–5 second showcase shots with transitions.
        minimum_source_ms = min(target_duration_ms, MIN_DISPLAY_FRAGMENT_MS)
        if (
            source_take_ms < minimum_source_ms
            or playback_speed < ACTIVE_MULTI_MIN_PLAYBACK_SPEED
        ):
            continue
        latest_start = interval_end - source_take_ms
        if latest_start < interval_start:
            continue
        ideal_start = int(round(source_midpoint - source_take_ms / 2))
        starts = {
            interval_start,
            latest_start,
            max(interval_start, min(latest_start, ideal_start)),
        }
        first_grid = ((interval_start + grid_ms - 1) // grid_ms) * grid_ms
        starts.update(range(first_grid, latest_start + 1, grid_ms))
        for timestamp, label in frames.items():
            if interval_start <= timestamp < interval_end and _visual_action(label):
                action_start = int(round(timestamp + FRAME_INTERVAL_MS / 2 - source_take_ms / 2))
                starts.add(max(interval_start, min(latest_start, action_start)))

        for take_start in starts:
            take_end = take_start + source_take_ms
            semantic_overlap = max(
                0, min(take_end, source_end) - max(take_start, source_start)
            )
            distance = abs((take_start + take_end) / 2 - source_midpoint)
            preferred_overlap = _action_overlap_ms(
                frames, take_start, take_end, preferred_action
            )
            display_overlap = _interval_overlap_ms(
                take_start, take_end, candidate_ranges
            )
            same_product_overlap = _interval_overlap_ms(
                take_start, take_end, same_product_continuity
            )
            selected_action = _dominant_visual_action(frames, take_start, take_end)
            if display_overlap < source_take_ms or selected_action == "unbox":
                continue
            observed_product_identity, observed_identity_conflict, observed_product_ids = (
                _range_product_identity(
                    frames, take_start, take_end, identity_match_product_id
                )
            )
            identity = _product_identity_decision(
                identity_match_product_id,
                observed_product_identity,
                # With no exact identity claim, frame-level attribute churn
                # remains a WARN/review signal; only an explicit identity
                # claim makes a conflicting observed identity a hard block.
                observed_conflict=(
                    observed_identity_conflict
                    if identity_match_product_id is not None
                    else False
                ),
            )
            if identity["decision"] == "block":
                continue
            detail_alignment = (
                "pass"
                if not preferred_action or selected_action == preferred_action
                else "warn"
            )
            score = (
                semantic_overlap * 5.0
                + preferred_overlap * 4.0
                + same_product_overlap * 2.5
                + display_overlap * 1.5
                - distance * 0.15
                + (100_000 if identity["decision"] == "pass" else 0)
                + (2_000 if detail_alignment == "pass" else 0)
            )
            key = (take_start, take_end)
            item = {
                "range": key,
                "score": score,
                "requested_product": requested_product,
                "requested_product_identity": requested_product_identity,
                "requested_product_source": requested_product_source,
                "observed_product_identity": observed_product_identity,
                "observed_product_ids": observed_product_ids,
                "product_identity_decision": identity["decision"],
                "product_identity_reason": identity["reason"],
                "detail_alignment": detail_alignment,
                "requires_open_garment_display": True,
                "preferred_action": preferred_action,
                "selected_action": selected_action,
                "supporting_slot": supporting_slot,
                # Keep the narration kind alongside each visual candidate so
                # the global planner can apply learned whole-clip flow pairs.
                "slot_meta": copy.deepcopy(meta),
                "playback_speed": playback_speed,
                "match_mode": (
                    "active_multi_open_same_category"
                    if playback_speed >= 0.999
                    else "active_multi_open_same_category_stretched"
                ),
            }
            previous = candidates.get(key)
            if previous is None or float(item["score"]) > float(previous["score"]):
                candidates[key] = item
    return sorted(
        candidates.values(),
        key=lambda item: (item["range"][0], item["range"][1]),
    )


def _plan_active_multi_ranges(
    visual_slots: list[dict],
    intervals: list[tuple[int, int]],
    interval_products: dict[tuple[int, int], str | None],
    frames: dict[int, str],
    duration_ms: int,
    allow_continuity_broll: bool,
    preferred_gap_ms: int = ACTIVE_MULTI_SOURCE_GAP_MS,
    allow_source_reuse: bool = False,
    experience_visual: dict | None = None,
    experience_flow: dict | None = None,
) -> list[dict[str, object]]:
    """Allocate every active picture slot across the complete source.

    Dynamic programming makes full timeline coverage the hard requirement.
    Unique footage, the configured source gap and action variety are scoring
    preferences. When reuse is enabled, disjoint reviewed ranges may be chosen
    in any source order; the edited timeline remains forward while its B-roll
    may jump around the source and Step 8 places transitions at those joins.
    """
    if not visual_slots:
        return []
    layers = [
        _active_global_candidates(
            slot,
            intervals,
            interval_products,
            frames,
            duration_ms,
            allow_continuity_broll,
        )
        for slot in visual_slots
    ]
    experience_visual = experience_visual if isinstance(experience_visual, dict) else {}
    experience_flow = experience_flow if isinstance(experience_flow, dict) else {}
    state_to_action = {
        "detail_demo": "detail",
        "effect_demo": "effect",
        "price_visible": "price",
        "product_appears": "full",
        "full_display": "full",
    }
    opening_action = state_to_action.get(str(experience_visual.get("preferred_opening_state") or ""))
    ending_action = state_to_action.get(str(experience_visual.get("preferred_ending_state") or ""))
    preferred_kind_transitions = experience_flow.get("preferred_content_kind_transitions") or {}
    if not isinstance(preferred_kind_transitions, dict):
        preferred_kind_transitions = {}
    transition_total = sum(max(0, int(value or 0)) for value in preferred_kind_transitions.values()) or 1
    # Model labels remain factual; paired experience is applied afterwards as
    # a bounded reranking bonus, matching the Step-4 calibration pattern.
    for layer_index, layer in enumerate(layers):
        preferred = opening_action if layer_index == 0 else (
            ending_action if layer_index == len(layers) - 1 else None
        )
        if not preferred:
            continue
        for candidate in layer:
            if candidate.get("selected_action") == preferred:
                candidate["score"] = float(candidate["score"]) + 4000.0
                candidate["experience_preference_applied"] = True
    missing = [index for index, candidates in enumerate(layers) if not candidates]
    if missing:
        # Candidate scarcity is not a reason to stop an otherwise valid
        # narration. Collapse consecutive same-product target slots into one
        # hold and retry at the caller; do not fabricate unrelated footage.
        raise RuntimeError(
            "主动多选画面全局分配失败：以下画面槽没有同品类候选："
            + ", ".join(str(index) for index in missing)
        )

    scores: list[list[float]] = [[float("-inf")] * len(layer) for layer in layers]
    parents: list[list[int]] = [[-1] * len(layer) for layer in layers]
    for candidate_index, candidate in enumerate(layers[0]):
        scores[0][candidate_index] = float(candidate["score"])

    preferred_gap_ms = max(0, int(preferred_gap_ms))
    for layer_index in range(1, len(layers)):
        previous_layer = layers[layer_index - 1]
        for candidate_index, candidate in enumerate(layers[layer_index]):
            current_start = int(candidate["range"][0])
            current_action = candidate.get("selected_action")
            best_score = float("-inf")
            best_parent = -1
            for previous_index, previous in enumerate(previous_layer):
                previous_score = scores[layer_index - 1][previous_index]
                if previous_score == float("-inf"):
                    continue
                previous_start = int(previous["range"][0])
                previous_end = int(previous["range"][1])
                current_end = int(candidate["range"][1])
                # Unique-footage styles retain the chronological non-overlap
                # contract. Reuse-enabled active matching may jump to any
                # model-approved range in the full source.
                if not allow_source_reuse and current_start < previous_end:
                    continue
                gap = min(
                    abs(current_start - previous_end),
                    abs(previous_start - current_end),
                )
                transition_score = 0.0
                if preferred_gap_ms:
                    transition_score += min(gap, preferred_gap_ms) * 0.8
                    transition_score -= max(0, gap - preferred_gap_ms) * 0.05
                # Prefer fresh footage, while keeping overlap/reuse available as
                # a fallback that preserves all audio.
                overlap_ms = max(
                    0,
                    min(previous_end, current_end)
                    - max(previous_start, current_start),
                )
                # Reuse remains legal, but exact/large repetition should lose
                # to a coherent later shot whenever one exists.
                transition_score -= overlap_ms * 8.0
                if current_action and previous.get("selected_action"):
                    transition_score += 1200 if current_action != previous.get("selected_action") else -350
                previous_meta = previous_layer[previous_index].get("slot_meta") or {}
                current_meta = candidate.get("slot_meta") or {}
                previous_kind = str(previous_meta.get("audio_content_kind") or previous_meta.get("content_kind") or "").strip()
                current_kind = str(current_meta.get("audio_content_kind") or current_meta.get("content_kind") or "").strip()
                if previous_kind and current_kind and preferred_kind_transitions:
                    pair = f"{previous_kind}->{current_kind}"
                    pair_count = max(0, int(preferred_kind_transitions.get(pair, 0) or 0))
                    transition_score += 1800.0 * pair_count / transition_total
                    if pair_count == 0:
                        transition_score -= 160.0
                total = previous_score + float(candidate["score"]) + transition_score
                if total > best_score:
                    best_score = total
                    best_parent = previous_index
            if best_parent >= 0:
                scores[layer_index][candidate_index] = best_score
                parents[layer_index][candidate_index] = best_parent

    last_index = max(range(len(layers[-1])), key=lambda index: scores[-1][index])
    if scores[-1][last_index] == float("-inf"):
        candidate_counts = ", ".join(str(len(layer)) for layer in layers)
        required_ms = sum(
            max(1, int((slot.get("target_timerange") or {}).get("duration", 0) or 0) // 1000)
            for slot in visual_slots
        )
        raise RuntimeError(
            "主动多选画面全局分配失败：无法为全部 "
            f"{len(visual_slots)} 个槽分配展开同品类素材（共需 {required_ms}ms；"
            f"各槽候选数 {candidate_counts}）"
        )

    plan: list[dict[str, object]] = []
    cursor = last_index
    for layer_index in range(len(layers) - 1, -1, -1):
        plan.append(dict(layers[layer_index][cursor]))
        cursor = parents[layer_index][cursor]
    plan.reverse()
    previous_ranges: list[tuple[int, int]] = []
    for item_index, item in enumerate(plan):
        start, end = item["range"]
        item["reused"] = any(
            max(start, previous_start) < min(end, previous_end)
            for previous_start, previous_end in previous_ranges
        )
        if item_index > 0 and preferred_kind_transitions:
            previous_meta = plan[item_index - 1].get("slot_meta") or {}
            current_meta = item.get("slot_meta") or {}
            previous_kind = str(previous_meta.get("audio_content_kind") or previous_meta.get("content_kind") or "").strip()
            current_kind = str(current_meta.get("audio_content_kind") or current_meta.get("content_kind") or "").strip()
            pair = f"{previous_kind}->{current_kind}" if previous_kind and current_kind else ""
            item["flow_transition_preference"] = pair or None
            item["flow_transition_preference_applied"] = bool(
                pair and int(preferred_kind_transitions.get(pair, 0) or 0) > 0
            )
        previous_ranges.append((start, end))
    return plan


def _plan_continuous_active_ranges(
    visual_slots: list[dict],
    intervals: list[tuple[int, int]],
    interval_products: dict[tuple[int, int], str | None],
    frames: dict[int, str],
    duration_ms: int,
    allow_continuity_broll: bool,
    experience_visual: dict | None = None,
    experience_flow: dict | None = None,
) -> list[dict[str, object]] | None:
    """Prefer one uninterrupted unfolded take for each same-product run.

    This is the first-tier planner.  It returns ``None`` when any consecutive
    same-category run cannot fit inside one model-approved continuous source
    interval; the caller may then use the full-source disjoint planner and add
    transitions.  Category changes naturally start a new continuous run.
    """
    if not visual_slots:
        return []
    resolved: list[dict[str, object]] = []
    for slot in visual_slots:
        candidates = _active_global_candidates(
            slot,
            intervals,
            interval_products,
            frames,
            duration_ms,
            allow_continuity_broll,
        )
        if not candidates:
            return None
        resolved.append(candidates[0])

    plan: list[dict[str, object]] = []
    group_start = 0
    while group_start < len(visual_slots):
        product = str(resolved[group_start].get("requested_product") or "")
        product_identity = str(
            resolved[group_start].get("requested_product_identity") or ""
        )
        group_end = group_start + 1
        while (
            group_end < len(visual_slots)
            and str(resolved[group_end].get("requested_product") or "") == product
            and str(
                resolved[group_end].get("requested_product_identity") or ""
            ) == product_identity
        ):
            group_end += 1
        durations = [
            max(1, int((slot.get("target_timerange") or {}).get("duration", 0) or 0) // 1000)
            for slot in visual_slots[group_start:group_end]
        ]
        total_ms = sum(durations)
        continuous: list[dict[str, object]] = []
        for start, end in identity_compatible_open_garment_intervals(
            frames,
            duration_ms,
            product,
            product_identity or None,
        ):
            if end - start < total_ms:
                continue
            observed, observed_conflict, observed_ids = _range_product_identity(
                frames, start, end, product_identity or None
            )
            identity = _product_identity_decision(
                product_identity or None,
                observed,
                observed_conflict=observed_conflict,
            )
            if identity["decision"] == "block":
                continue
            continuous.append({
                "range": (start, end),
                "identity": identity,
                "observed_product_identity": observed,
                "observed_product_ids": observed_ids,
            })
        if not continuous:
            return None

        source_starts = [
            int((slot.get("meta") or {}).get("src_start_ms", 0) or 0)
            for slot in visual_slots[group_start:group_end]
        ]
        source_ends = [
            int((slot.get("meta") or {}).get("src_end_ms", start) or start)
            for slot, start in zip(visual_slots[group_start:group_end], source_starts)
        ]
        semantic_midpoint = (min(source_starts) + max(source_ends)) / 2

        def interval_score(item: dict[str, object]) -> tuple[int, int, float, int]:
            start, end = item["range"]
            overlap = max(0, min(end, max(source_ends)) - max(start, min(source_starts)))
            identity_bonus = 1 if item["identity"]["decision"] == "pass" else 0
            return identity_bonus, overlap, -abs((start + end) / 2 - semantic_midpoint), -start

        selected_continuous = max(continuous, key=interval_score)
        interval_start, interval_end = selected_continuous["range"]
        take_start = int(round(semantic_midpoint - total_ms / 2))
        take_start = max(interval_start, min(interval_end - total_ms, take_start))
        experience_visual = experience_visual if isinstance(experience_visual, dict) else {}
        state_to_action = {
            "detail_demo": "detail", "effect_demo": "effect",
            "price_visible": "price", "product_appears": "full",
            "full_display": "full",
        }
        opening_action = state_to_action.get(str(experience_visual.get("preferred_opening_state") or ""))
        ending_action = state_to_action.get(str(experience_visual.get("preferred_ending_state") or ""))
        if opening_action or ending_action:
            latest = interval_end - total_ms
            starts = {take_start, interval_start, latest}
            starts.update(range(interval_start, latest + 1, FRAME_INTERVAL_MS))
            first_duration = durations[0]
            last_duration = durations[-1]

            def experience_score(start: int) -> tuple[int, float]:
                score = 0
                if opening_action and _dominant_visual_action(
                    frames, start, start + first_duration
                ) == opening_action:
                    score += 1
                if ending_action and _dominant_visual_action(
                    frames, start + total_ms - last_duration, start + total_ms
                ) == ending_action:
                    score += 1
                return score, -abs((start + total_ms / 2) - semantic_midpoint)

            preferred_start = max(starts, key=experience_score)
            if experience_score(preferred_start)[0] > 0:
                take_start = preferred_start
        cursor = take_start
        for offset, slot_duration in enumerate(durations):
            base = dict(resolved[group_start + offset])
            take_end = cursor + slot_duration
            observed, observed_conflict, observed_ids = _range_product_identity(
                frames, cursor, take_end, product_identity or None
            )
            identity = _product_identity_decision(
                product_identity or None,
                observed,
                observed_conflict=observed_conflict,
            )
            selected_action = _dominant_visual_action(frames, cursor, take_end)
            preferred_action = str(base.get("preferred_action") or "") or None
            base.update({
                "range": (cursor, take_end),
                "selected_action": selected_action,
                "observed_product_identity": observed,
                "observed_product_ids": observed_ids,
                "product_identity_decision": identity["decision"],
                "product_identity_reason": identity["reason"],
                "detail_alignment": (
                    "pass"
                    if not preferred_action or selected_action == preferred_action
                    else "warn"
                ),
                "match_mode": "active_multi_continuous_open_same_category",
                "reused": False,
            })
            plan.append(base)
            cursor = take_end
        group_start = group_end
    return plan


def _allocate_display(
    intervals: list[tuple[int, int]],
    duration_ms: int,
    used: list[tuple[int, int]],
    min_fragment_ms: int = MIN_DISPLAY_FRAGMENT_MS,
) -> tuple[list[tuple[int, int, bool]], bool]:
    """Allocate complete visual events to one target audio slot.

    The old implementation sliced the final event at ``duration_ms`` and then
    looped the longest event when the voice-over was longer than the available
    display footage. Both behaviours are wrong for clothing showcases: the
    first cuts an action mid-gesture and the second creates an obvious replay.
    Allocate each complete source interval at most once. The caller maps the
    returned intervals to the target duration, so a short but valid display
    take is gently time-stretched instead of duplicated.
    """
    if duration_ms <= 0:
        return [], False
    candidates = [
        item
        for item in intervals
        if item[1] > item[0]
        and item[1] - item[0] >= max(MIN_DISPLAY_FRAGMENT_MS, int(min_fragment_ms))
    ]
    if not candidates:
        return [], False

    available = [item for item in candidates if not any(
        max(item[0], used_item[0]) < min(item[1], used_item[1]) for used_item in used
    )]
    result: list[tuple[int, int, bool]] = []
    source_total_ms = 0
    reused_any = False

    # Consume unused events in source order first. Every tuple remains a full
    # detected event; no endpoint is shortened to fit the voice-over.
    for item in available:
        result.append((*item, False))
        used.append(item)
        source_total_ms += item[1] - item[0]
        if source_total_ms >= duration_ms:
            return result, reused_any

    # Do not silently loop a source interval.  Returning the unique complete
    # intervals is intentional: match_video will stretch the final interval
    # across any remaining target time, preserving audio/subtitle alignment
    # without presenting the exact same clothing action twice.
    return result, reused_any


def _audio_segments(draft: dict) -> list[dict]:
    return next((track.get("segments", []) for track in draft.get("tracks", []) if track.get("type") == "audio"), [])


def _visual_slots(step4: list[dict], audio_segments: list[dict]) -> list[dict]:
    """Expand merged narration clips into semantic picture-editing slots.

    Step 4 may keep adjacent narration as one gapless audio clip.  Its
    ``semantic_children`` retain the internal selling-point boundaries.  Step 6
    owns those visible cuts and must never force one product category across the
    entire merged audio duration.
    """
    slots: list[dict] = []
    for audio_index, audio in enumerate(audio_segments):
        target = audio.get("target_timerange") or {}
        parent_start_us = int(target.get("start", 0) or 0)
        parent_duration_us = max(1, int(target.get("duration", 0) or 0))
        parent_end_us = parent_start_us + parent_duration_us
        parent_meta = step4[audio_index] if audio_index < len(step4) and isinstance(step4[audio_index], dict) else {}
        children = parent_meta.get("semantic_children") if isinstance(parent_meta, dict) else None
        if not isinstance(children, list) or not children:
            children = [parent_meta]
        cursor_us = parent_start_us
        for child_index, raw_child in enumerate(children):
            child = dict(raw_child) if isinstance(raw_child, dict) else {}
            child_start_us = max(
                parent_start_us,
                int(child.get("target_start_ms", cursor_us // 1000) or 0) * 1000,
            )
            child_end_us = min(
                parent_end_us,
                int(child.get("target_end_ms", parent_end_us // 1000) or 0) * 1000,
            )
            if child_index == 0:
                child_start_us = parent_start_us
            if child_index == len(children) - 1:
                child_end_us = parent_end_us
            child_start_us = max(cursor_us, child_start_us)
            if child_end_us <= child_start_us:
                continue
            if parent_meta.get("speech_only_timeline"):
                # ``semantic_children`` were authored before Step 4 removed
                # long silence.  Their text/source bounds can therefore span
                # several new audio fragments.  The compacted parent is the
                # authoritative record for this audio piece; keep child-only
                # visual evidence, but never let stale child timing/text
                # overwrite it.
                meta = {**child, **parent_meta}
            else:
                meta = {**parent_meta, **child}
            meta.pop("semantic_children", None)
            slots.append({
                "audio_index": audio_index,
                "child_index": child_index,
                "target_timerange": {
                    "start": child_start_us,
                    "duration": child_end_us - child_start_us,
                },
                "meta": meta,
            })
            cursor_us = child_end_us
        if cursor_us < parent_end_us:
            # Invalid or rounded child metadata must not leave the narration
            # without picture coverage. Extend the nearest semantic slot.
            if slots and slots[-1]["audio_index"] == audio_index:
                slot_target = slots[-1]["target_timerange"]
                slot_target["duration"] = parent_end_us - int(slot_target["start"])
            else:
                slots.append({
                    "audio_index": audio_index,
                    "child_index": 0,
                    "target_timerange": {"start": parent_start_us, "duration": parent_duration_us},
                    "meta": dict(parent_meta),
                })
    return slots


def _coalesce_compatible_audio_visual_slots(
    slots: list[dict], *, across_audio_same_product: bool = False,
) -> list[dict]:
    """Hold one picture across related semantic or speech-only audio pieces.

    Semantic children remain valuable evidence for subtitles and product-type
    checks, but cutting the picture at every child creates the rapid jumping
    seen in older outputs. Adjacent children of the same narration clip may
    share one continuous garment shot unless they explicitly name different
    product categories.

    Step 4 can also remove a long silent gap from one narration unit and emit
    several consecutive audio clips.  Those clips share
    ``speech_only_group_id``.  That boundary is an audio edit only: it must not
    become a picture cut.  Merge the pieces back into one visual hold before
    Step 6 applies its own picture pacing.
    """
    result: list[dict] = []
    for raw in slots:
        slot = copy.deepcopy(raw)
        if not result:
            result.append(slot)
            continue
        previous = result[-1]
        previous_target = previous.get("target_timerange") or {}
        current_target = slot.get("target_timerange") or {}
        previous_end = int(previous_target.get("start", 0)) + int(previous_target.get("duration", 0))
        current_start = int(current_target.get("start", -1))
        previous_meta = previous.get("meta") if isinstance(previous.get("meta"), dict) else {}
        current_meta = slot.get("meta") if isinstance(slot.get("meta"), dict) else {}
        previous_speech_group = str(
            previous_meta.get("speech_only_group_id") or ""
        ).strip()
        current_speech_group = str(
            current_meta.get("speech_only_group_id") or ""
        ).strip()
        same_speech_only_group = bool(
            previous_speech_group
            and previous_speech_group == current_speech_group
            and previous_meta.get("speech_only_timeline")
            and current_meta.get("speech_only_timeline")
        )
        same_audio_block = previous.get("audio_index") == slot.get("audio_index")
        previous_product = _requested_product_type(previous_meta)
        current_product = _requested_product_type(current_meta)
        previous_identity = _requested_product_identity(previous_meta)
        current_identity = _requested_product_identity(current_meta)
        product_conflict = bool(
            previous_product and current_product
            and not _product_keys_match(previous_product, current_product)
        )
        if previous_identity and current_identity:
            product_conflict = product_conflict or bool(
                _product_identity_decision(previous_identity, current_identity)["decision"]
                == "block"
            )
        if same_speech_only_group:
            previous_narrated_product = _narrated_product_type(previous_meta)
            current_narrated_product = _narrated_product_type(current_meta)
            # A CTA tail such as "挂车上链接" has no spoken category. Its
            # copied Step-4 visual identity must not split one speech-only
            # group back at the audio cut we just decoupled. Preserve a cut
            # only when both sides explicitly narrate different garments.
            product_conflict = bool(
                previous_narrated_product
                and current_narrated_product
                and not _product_keys_match(
                    previous_narrated_product, current_narrated_product
                )
            )
        same_product_across_audio = bool(
            across_audio_same_product
            and not product_conflict
            and previous_end == current_start
            and (previous_product or current_product)
            and (
                not previous_product
                or not current_product
                or _product_keys_match(previous_product, current_product)
            )
        )
        if (
            not (same_audio_block or same_speech_only_group or same_product_across_audio)
            or previous_end != current_start
            or product_conflict
        ):
            result.append(slot)
            continue

        previous_target["duration"] = (
            int(current_target.get("start", 0))
            + int(current_target.get("duration", 0))
            - int(previous_target.get("start", 0))
        )
        previous["target_timerange"] = previous_target
        if same_speech_only_group or same_product_across_audio:
            audio_indices = list(
                previous.get("audio_indices") or [previous.get("audio_index")]
            )
            current_audio_indices = list(
                slot.get("audio_indices") or [slot.get("audio_index")]
            )
            for audio_index in current_audio_indices:
                if audio_index not in audio_indices:
                    audio_indices.append(audio_index)
            previous["audio_indices"] = audio_indices
        combined = dict(previous_meta)
        left_text = str(previous_meta.get("text") or "")
        right_text = str(current_meta.get("text") or "")
        combined["text"] = left_text + right_text
        combined["src_start_ms"] = min(
            int(previous_meta.get("src_start_ms", 0) or 0),
            int(current_meta.get("src_start_ms", previous_meta.get("src_start_ms", 0)) or 0),
        )
        combined["src_end_ms"] = max(
            int(previous_meta.get("src_end_ms", 0) or 0),
            int(current_meta.get("src_end_ms", 0) or 0),
        )
        for field in ("structure", "visual_events"):
            values = list(previous_meta.get(field) or []) + list(current_meta.get(field) or [])
            unique_values = []
            seen = set()
            for value in values:
                # Visual events are dictionaries, while structure entries are
                # strings.  Canonical JSON gives both a stable, hashable key
                # without discarding the original value.
                key = json.dumps(value, ensure_ascii=False, sort_keys=True)
                if key in seen:
                    continue
                seen.add(key)
                unique_values.append(value)
            combined[field] = unique_values
        if not combined.get("product_id") and current_meta.get("product_id"):
            combined["product_id"] = current_meta["product_id"]
        combined["coalesced_semantic_texts"] = list(
            previous_meta.get("coalesced_semantic_texts") or [left_text]
        ) + [right_text]
        combined["coalesced_semantic_child_count"] = int(
            previous_meta.get("coalesced_semantic_child_count", 1) or 1
        ) + 1
        if same_speech_only_group:
            combined["speech_only_visual_hold"] = True
            combined["speech_only_visual_audio_indices"] = list(
                previous.get("audio_indices") or []
            )
        if same_product_across_audio:
            combined["long_same_product_visual_hold"] = True
            combined["long_visual_audio_indices"] = list(
                previous.get("audio_indices") or []
            )
        previous["meta"] = combined
    return result


def _active_multi_visual_slots(
    slots: list[dict],
    target_ms: int = ACTIVE_MULTI_TARGET_MS,
    min_ms: int = ACTIVE_MULTI_MIN_MS,
    max_ms: int = ACTIVE_MULTI_MAX_MS,
) -> list[dict]:
    """Create picture-only subslots without changing narration boundaries.

    Long semantic narration is divided into balanced visual holds.  Very short
    same-product tails are absorbed by the previous hold so active selection
    does not create a distracting one-second cut at an audio boundary.
    """
    target_us = max(1, int(target_ms)) * 1000
    min_us = max(1, int(min_ms)) * 1000
    max_us = max(min_us, int(max_ms) * 1000)
    expanded: list[dict] = []
    for slot in slots:
        target = slot.get("target_timerange") or {}
        slot_start_us = int(target.get("start", 0) or 0)
        slot_duration_us = max(1, int(target.get("duration", 0) or 0))
        piece_count = max(1, (slot_duration_us + max_us - 1) // max_us)
        while piece_count > 1 and slot_duration_us // piece_count < min_us:
            piece_count -= 1
        # Prefer the configured target when it can add useful variety without
        # producing holds shorter than the continuity floor.
        target_count = max(1, int(round(slot_duration_us / target_us)))
        if target_count > piece_count and slot_duration_us // target_count >= min_us:
            piece_count = target_count
        base_duration, remainder = divmod(slot_duration_us, piece_count)
        meta = slot.get("meta") if isinstance(slot.get("meta"), dict) else {}
        source_start_ms = int(meta.get("src_start_ms", 0) or 0)
        source_end_ms = int(meta.get("src_end_ms", source_start_ms) or source_start_ms)
        source_duration_ms = max(0, source_end_ms - source_start_ms)
        cursor_us = slot_start_us
        consumed_us = 0
        for piece_index in range(piece_count):
            duration_us = base_duration + (1 if piece_index < remainder else 0)
            piece_meta = dict(meta)
            if source_duration_ms:
                rel_start = consumed_us / slot_duration_us
                rel_end = (consumed_us + duration_us) / slot_duration_us
                piece_meta["src_start_ms"] = source_start_ms + int(round(source_duration_ms * rel_start))
                piece_meta["src_end_ms"] = source_start_ms + int(round(source_duration_ms * rel_end))
            piece_meta["active_visual_subslot_index"] = piece_index
            piece_meta["active_visual_subslot_count"] = piece_count
            expanded.append({
                **slot,
                "target_timerange": {"start": cursor_us, "duration": duration_us},
                "meta": piece_meta,
            })
            cursor_us += duration_us
            consumed_us += duration_us

    result: list[dict] = []
    for slot in expanded:
        duration_us = int((slot.get("target_timerange") or {}).get("duration", 0) or 0)
        if duration_us < min_us and result:
            previous = result[-1]
            previous_target = previous.get("target_timerange") or {}
            current_target = slot.get("target_timerange") or {}
            previous_end = int(previous_target.get("start", 0)) + int(previous_target.get("duration", 0))
            same_product = _requested_product_type(previous.get("meta") or {}) == _requested_product_type(slot.get("meta") or {})
            if previous_end == int(current_target.get("start", -1)) and same_product:
                previous_target["duration"] = int(previous_target.get("duration", 0)) + duration_us
                previous["target_timerange"] = previous_target
                previous_meta = previous.get("meta") or {}
                current_meta = slot.get("meta") or {}
                previous_meta["src_end_ms"] = max(
                    int(previous_meta.get("src_end_ms", 0) or 0),
                    int(current_meta.get("src_end_ms", 0) or 0),
                )
                previous_meta["active_visual_merged_short_tail"] = True
                previous["meta"] = previous_meta
                continue
        result.append(slot)
    return result


def _single_display_for_audio(
    intervals: list[tuple[int, int]],
    meta: dict,
    audio_index: int,
    target_duration_ms: int | None = None,
    interval_products: dict[tuple[int, int], str | None] | None = None,
    used_intervals: set[tuple[int, int]] | None = None,
) -> tuple[int, int] | None:
    """Choose one suitable product-display interval for one selected audio."""
    if not intervals:
        return None
    source_start = int(meta.get("src_start_ms", 0) or 0)
    source_end = int(meta.get("src_end_ms", source_start) or source_start)
    source_midpoint = (source_start + source_end) / 2
    eligible = list(intervals)
    products = interval_products or {}
    requested_product = _requested_product_type(meta)
    if requested_product:
        eligible = [
            item for item in eligible
            if products.get(item) and _product_keys_match(requested_product, str(products[item]))
        ]
        if not eligible:
            return None

    if not eligible:
        return None

    unused = [item for item in eligible if item not in (used_intervals or set())]
    if unused:
        eligible = unused

    def score(item: tuple[int, int]) -> tuple[int, float, int]:
        start, end = item
        overlap = max(0, min(end, source_end) - max(start, source_start))
        midpoint = (start + end) / 2
        # Prefer the display actually occurring under this speech; otherwise
        # choose the nearest valid display. Stable index breaks exact ties.
        return overlap, -abs(midpoint - source_midpoint), -(audio_index % max(1, len(intervals)))

    start, end = max(eligible, key=score)
    desired = max(MIN_DISPLAY_FRAGMENT_MS, int(target_duration_ms or 0))
    if desired and end - start > desired:
        center = max(start + desired / 2, min(end - desired / 2, source_midpoint))
        cropped_start = max(start, min(end - desired, int(round(center - desired / 2))))
        return cropped_start, cropped_start + desired
    return start, end


def _product_keys_match(left: str, right: str) -> bool:
    left_type = _normalized_product_type(left)
    right_type = _normalized_product_type(right)
    if not left_type or not right_type:
        return False
    return left_type == right_type


def _main_audio_track(draft: dict) -> dict | None:
    return next(
        (
            track for track in draft.get("tracks", [])
            if track.get("type") == "audio" and track.get("name") != "__liveclip_bgm__"
        ),
        None,
    )


def _audio_is_source_aligned(draft: dict, source_duration_ms: int) -> bool:
    """Detect the Step 2 extracted source audio contract.

    Source audio is cut from the same video and therefore may be trimmed using
    the selected visual source ranges. Generated voice-over files do not have
    the same duration and continue using the original target timeline.
    """
    track = _main_audio_track(draft)
    if not track or not track.get("segments"):
        return False
    material_ids = {str(segment.get("material_id") or "") for segment in track.get("segments", [])}
    for material in (draft.get("materials", {}).get("audios", []) or []):
        if str(material.get("id") or "") not in material_ids:
            continue
        path = Path(str(material.get("path") or ""))
        if not path.is_file():
            continue
        duration = _probe_duration_ms(path)
        if abs(duration - source_duration_ms) <= 200:
            return True
    return False


def _remap_audio_and_subtitles(
    draft: dict,
    mappings: list[dict[str, int]],
    output_duration_us: int,
) -> None:
    """Apply one source-to-target map to the original audio and text tracks."""
    main_audio = _main_audio_track(draft)
    if main_audio is not None:
        template = copy.deepcopy((main_audio.get("segments") or [{}])[0])
        rebuilt = []
        for mapping in mappings:
            segment = copy.deepcopy(template)
            segment["id"] = _uid()
            segment["source_timerange"] = {
                "start": mapping["source_start_us"],
                "duration": mapping["source_duration_us"],
            }
            segment["target_timerange"] = {
                "start": mapping["target_start_us"],
                "duration": mapping["target_duration_us"],
            }
            rebuilt.append(segment)
        main_audio["segments"] = rebuilt

    for track in draft.get("tracks", []):
        if track.get("type") != "audio" or track is main_audio:
            continue
        if track.get("name") == "__liveclip_bgm__":
            segments = track.get("segments") or []
            if not segments:
                continue
            segment = copy.deepcopy(segments[0])
            segment["id"] = _uid()
            source_duration = int((segment.get("source_timerange") or {}).get("duration", output_duration_us))
            duration = min(max(1, source_duration), max(1, output_duration_us))
            segment["source_timerange"] = {"start": 0, "duration": duration}
            segment["target_timerange"] = {"start": 0, "duration": max(1, output_duration_us)}
            track["segments"] = [segment]

    for track in draft.get("tracks", []):
        if track.get("type") != "text":
            continue
        original_segments = list(track.get("segments") or [])
        rebuilt = []
        for original in original_segments:
            target = original.get("target_timerange") or {}
            original_start = int(target.get("start", 0))
            original_end = original_start + int(target.get("duration", 0))
            if original_end <= original_start:
                continue
            for mapping in mappings:
                source_start = mapping["source_start_us"]
                source_end = source_start + mapping["source_duration_us"]
                overlap_start = max(original_start, source_start)
                overlap_end = min(original_end, source_end)
                if overlap_end <= overlap_start:
                    continue
                segment = copy.deepcopy(original)
                segment["id"] = _uid()
                segment["target_timerange"] = {
                    "start": mapping["target_start_us"] + (overlap_start - source_start),
                    "duration": overlap_end - overlap_start,
                }
                rebuilt.append(segment)
        track["segments"] = rebuilt


def _template_video_segment(track: dict) -> dict:
    segments = track.get("segments") or []
    return copy.deepcopy(segments[0]) if segments else {"material_id": "", "clip": {"flip": {"horizontal": False, "vertical": False}}}


def _make_video_segment(
    template: dict,
    source_start_us: int,
    source_duration_us: int,
    target_start_us: int,
    target_duration_us: int,
    reused: bool,
) -> dict:
    segment = copy.deepcopy(template)
    segment["id"] = _uid()
    segment["source_timerange"] = {"start": int(source_start_us), "duration": int(source_duration_us)}
    segment["target_timerange"] = {"start": int(target_start_us), "duration": int(target_duration_us)}
    segment["speed"] = max(0.05, min(16.0, float(source_duration_us) / max(1, target_duration_us)))
    clip = segment.setdefault("clip", {})
    flip = clip.setdefault("flip", {"horizontal": False, "vertical": False})
    # Reusing a display event must not mirror the clothing or change its
    # orientation. Keep the marker only for diagnostics.
    flip["horizontal"] = False
    flip["vertical"] = False
    segment["visible"] = True
    return segment


def _is_visual_candidate_scarcity_error(exc: BaseException) -> bool:
    message = str(exc)
    return any(
        token in message
        for token in (
            "主动多选画面全局分配失败",
            "没有同品类候选",
            "同品类自然速度画面仅",
            "商品展示画面门禁失败",
            "未找到连续不少于",
        )
    )


def _source_aligned_step4_fallback(
    draft_dir: Path,
    draft_file: Path,
    draft: dict,
    video_track: dict,
    template: dict,
    audio_segments: list[dict],
    step4: list[dict],
    source_duration_ms: int,
    reason: str,
) -> bool:
    """Keep each narration unit's original picture when B-roll is scarce.

    This is a deterministic non-fatal degradation: it never changes audio or
    subtitles and never substitutes an unrelated garment.  The source frame
    follows the exact Step-4 speech range, so lips/action may be less polished
    than a matched display take but synchronization remains correct.
    """
    output_segments = []
    selected_ranges = []
    audio_end_us = 0
    source_duration_us = max(1, int(source_duration_ms)) * 1000
    for index, audio in enumerate(audio_segments):
        target = audio.get("target_timerange") or {}
        target_start_us = max(0, int(target.get("start", audio_end_us) or 0))
        target_duration_us = max(1, int(target.get("duration", 0) or 0))
        audio_end_us = max(audio_end_us, target_start_us + target_duration_us)
        meta = step4[index] if index < len(step4) and isinstance(step4[index], dict) else {}
        source_start_us = max(0, int(meta.get("src_start_ms", 0) or 0) * 1000)
        if source_start_us + target_duration_us > source_duration_us:
            source_start_us = max(0, source_duration_us - target_duration_us)
        usable_duration_us = min(target_duration_us, max(1, source_duration_us - source_start_us))
        if usable_duration_us < target_duration_us:
            # Only possible for a malformed source-duration probe.  Keep exact
            # target coverage without changing the narration timeline.
            source_start_us = max(0, source_duration_us - usable_duration_us)
        segment = _make_video_segment(
            template,
            source_start_us,
            usable_duration_us,
            target_start_us,
            target_duration_us,
            False,
        )
        output_segments.append(segment)
        selected_ranges.append({
            "audio_index": index,
            "source_range_ms": [
                source_start_us // 1000,
                (source_start_us + usable_duration_us) // 1000,
            ],
            "requested_product_type": None,
            "requested_product_id": None,
            "product_identity_decision": "unverified_source_aligned",
            "product_identity_reason": "同品类候选不足，保留该句原始时刻画面",
            "match_mode": "source_aligned_candidate_scarcity_fallback",
            "playback_speed": usable_duration_us / max(1, target_duration_us),
            "reused": False,
        })
    if not output_segments:
        return False
    backup = draft_file.with_suffix(draft_file.suffix + ".before_step6.bak")
    shutil.copy2(draft_file, backup)
    video_track["segments"] = output_segments
    draft["duration"] = audio_end_us
    product_match = {
        "decision": "pass",
        "formal_output_allowed": True,
        "requires_human_review": False,
        "block_reasons": [],
        "review_reasons": [],
        "degraded": True,
        "degradation_mode": "source_aligned_step4_visuals",
        "product_match_verified": False,
        "reason": reason,
    }
    quality = {
        "schema_version": 7,
        "passed": True,
        **product_match,
        "strict_product_display": False,
        "matching_mode": "source_aligned_candidate_scarcity_fallback",
        "selected_display_ranges": selected_ranges,
        "output_segment_count": len(output_segments),
        "audio_video_alignment_preserved": True,
        "audio_or_subtitle_modified": False,
    }
    (draft_dir / "step6_visual_quality.json").write_text(
        json.dumps(quality, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (draft_dir / "step6_product_match.json").write_text(
        json.dumps(
            {"schema_version": 2, **product_match, "selected_display_ranges": selected_ranges},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    for name in ("draft_content.json", "draft_info.json", "template-2.tmp"):
        (draft_dir / name).write_text(
            json.dumps(draft, ensure_ascii=False, indent=4), encoding="utf-8"
        )
    print(
        "步骤6自动降级：同品类展示画面不足，已改用每句口播的原始时刻画面；"
        f"音频/字幕未改动，覆盖 {audio_end_us / 1_000_000:.3f}s。原因：{reason}",
        flush=True,
    )
    return True


def _product_match_summary(
    visual_slots: list[dict],
    selected_display_ranges: list[dict[str, object]],
    policy: dict,
) -> dict[str, object]:
    visual_policy = (
        policy.get("_visual_policy", {})
        if isinstance(policy.get("_visual_policy"), dict)
        else {}
    )
    modes = (
        policy.get("_output_modes", {})
        if isinstance(policy.get("_output_modes"), dict)
        else {}
    )
    outfit_policy = (
        modes.get("outfit_bundle", {})
        if isinstance(modes.get("outfit_bundle"), dict)
        else {}
    )
    spoken_product_ids: set[str] = set()
    declared_product_ids: set[str] = set()
    outfit_group_ids: set[str] = set()
    product_group_ids: dict[str, set[str]] = {}
    for slot in visual_slots:
        meta = slot.get("meta") if isinstance(slot.get("meta"), dict) else {}
        product_id = str(meta.get("product_id") or "").strip()
        if product_id:
            spoken_product_ids.add(product_id)
        declared_product_ids.update(
            str(item).strip()
            for item in (meta.get("outfit_product_ids") or [])
            if str(item).strip()
        )
        group_id = str(meta.get("outfit_group_id") or "").strip()
        if product_id and group_id:
            outfit_group_ids.add(group_id)
            product_group_ids.setdefault(product_id, set()).add(group_id)
    expected_product_ids = declared_product_ids or spoken_product_ids
    identity_decisions = [
        str(item.get("product_identity_decision") or "review")
        for item in selected_display_ranges
    ]
    block_reasons: list[str] = []
    review_reasons: list[str] = []
    maximum_items = max(1, int(outfit_policy.get("max_items", 3) or 3))
    output_mode = "outfit_bundle" if len(expected_product_ids) > 1 else "single_product"
    if len(expected_product_ids) > maximum_items:
        block_reasons.append(
            f"穿搭组合包含 {len(expected_product_ids)} 件商品，超过最多 {maximum_items} 件"
        )
    if len(spoken_product_ids) > 1 and (
        len(outfit_group_ids) != 1
        or any(not product_group_ids.get(product_id) for product_id in spoken_product_ids)
    ):
        block_reasons.append("多商品口播缺少唯一、明确的同一穿搭关系")
    missing_spoken = sorted(expected_product_ids - spoken_product_ids)
    if missing_spoken:
        block_reasons.append("穿搭商品缺少完整口播单元：" + "、".join(missing_spoken))
    if "block" in identity_decisions:
        block_reasons.append("至少一个画面槽发生商品身份冲突")
    unknown_action = str(
        visual_policy.get("unknown_identity_action")
        or (policy.get("_quality_gates", {}) or {}).get("unknown_product_action")
        or "review"
    )
    human_review = (
        policy.get("_human_review", {})
        if isinstance(policy.get("_human_review"), dict)
        else {}
    )
    quality_gates = (
        policy.get("_quality_gates", {})
        if isinstance(policy.get("_quality_gates"), dict)
        else {}
    )
    human_review_required = bool(
        human_review.get("required", True)
        or quality_gates.get("require_human_review", False)
    )
    if not expected_product_ids:
        review_reasons.append("音频方案没有可验证的商品身份")
    missing_visible: list[str] = []
    for product_id in sorted(expected_product_ids):
        if not any(
            str(item.get("requested_product_id") or "") == product_id
            and str(item.get("product_identity_decision") or "") == "pass"
            for item in selected_display_ranges
        ):
            missing_visible.append(product_id)
    if missing_visible:
        review_reasons.append(
            "以下商品尚无身份明确的可见画面：" + "、".join(missing_visible)
        )
    if "review" in identity_decisions:
        review_reasons.append("至少一个画面槽只能确认同品类，不能确认同一商品")
    if block_reasons:
        decision = "block"
    elif review_reasons and unknown_action == "block":
        decision = "block"
        block_reasons.extend(review_reasons)
    elif review_reasons and human_review_required:
        decision = "review"
    else:
        decision = "pass"
    detail_warnings = [
        {
            "visual_slot_index": item.get("visual_slot_index"),
            "preferred_visual_action": item.get("preferred_visual_action"),
            "selected_visual_action": item.get("selected_visual_action"),
        }
        for item in selected_display_ranges
        if str(item.get("detail_alignment") or "") == "warn"
    ]
    return {
        "decision": decision,
        "formal_output_allowed": decision == "pass",
        "requires_human_review": decision == "review",
        "unknown_identity_auto_accepted": bool(
            review_reasons and decision == "pass" and not human_review_required
        ),
        "human_review_required": human_review_required,
        "output_mode": output_mode,
        "expected_product_ids": sorted(expected_product_ids),
        "spoken_product_ids": sorted(spoken_product_ids),
        "visible_verified_product_ids": sorted(expected_product_ids - set(missing_visible)),
        "outfit_group_ids": sorted(outfit_group_ids),
        "max_outfit_items": maximum_items,
        "block_reasons": block_reasons,
        "review_reasons": list(dict.fromkeys(review_reasons)),
        "detail_alignment_mode": str(
            visual_policy.get("detail_alignment") or "ranking_only"
        ),
        "detail_warning_count": len(detail_warnings),
        "detail_warnings": detail_warnings,
    }


def _load_human_visual_overrides(
    draft_dir: Path,
) -> dict[int, object]:
    override_path = draft_dir / "step6_human_visual_overrides.json"
    if not override_path.is_file():
        return {}
    try:
        payload = json.loads(override_path.read_text(encoding="utf-8"))
        overrides: dict[int, object] = {}
        for item in payload.get("items", []):
            if not isinstance(item, dict) or item.get("plan_order") is None:
                continue
            selected_visuals = item.get("selected_visuals")
            if isinstance(selected_visuals, list):
                values = [value for value in selected_visuals if isinstance(value, dict)]
            elif isinstance(item.get("selected_visual"), dict):
                values = [item["selected_visual"]]
            else:
                values = []
            if values:
                # Keep the legacy single-object shape for callers and old
                # evidence, while allowing new plans to carry an ordered list.
                overrides[int(item["plan_order"])] = values if len(values) > 1 else values[0]
        return overrides
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Invalid human visual override evidence: {exc}") from exc


def _human_override_values(raw: object) -> list[dict]:
    if isinstance(raw, list):
        return [value for value in raw if isinstance(value, dict)]
    if isinstance(raw, dict):
        return [raw]
    return []


def _align_visual_slots_to_human_overrides(
    visual_slots: list[dict],
    human_visual_overrides: dict[int, object],
) -> list[dict]:
    """Keep an approved picture sequence aligned after Step 4 timing drift.

    Step 4 can remove or restore a few hundred milliseconds of boundary padding
    when an approved plan is materialized.  Active-multi then may choose a
    different number of picture slots at the four-second floor.  Repartition
    the current target timeline to the already approved source ranges instead
    of applying an old slot position to a newly sized hold.
    """
    if not visual_slots or not human_visual_overrides:
        return visual_slots

    aligned: list[dict] = []
    cursor = 0
    while cursor < len(visual_slots):
        audio_index = int(visual_slots[cursor].get("audio_index", cursor))
        group_end = cursor + 1
        while (
            group_end < len(visual_slots)
            and int(visual_slots[group_end].get("audio_index", group_end)) == audio_index
        ):
            group_end += 1
        group = visual_slots[cursor:group_end]
        overrides = _human_override_values(human_visual_overrides.get(audio_index))
        ranges = [value.get("source_range_ms") or [] for value in overrides]
        valid_ranges = all(
            isinstance(value, list)
            and len(value) == 2
            and int(value[1]) > int(value[0])
            for value in ranges
        )
        if len(overrides) <= 1 or not valid_ranges:
            aligned.extend(group)
            cursor = group_end
            continue

        target_durations = [
            max(1, int((slot.get("target_timerange") or {}).get("duration", 0) or 0))
            for slot in group
        ]
        source_durations_us = [
            (int(value[1]) - int(value[0])) * 1000 for value in ranges
        ]
        total_target_us = sum(target_durations)
        total_source_us = sum(source_durations_us)
        already_fits = (
            len(group) == len(overrides)
            and all(
                target_duration <= source_duration
                for target_duration, source_duration in zip(
                    target_durations, source_durations_us
                )
            )
        )
        if already_fits:
            aligned.extend(group)
            cursor = group_end
            continue
        if total_target_us > total_source_us:
            raise RuntimeError(
                "人工审核画面总时长不足以覆盖审核后的语音："
                f"画面 {total_source_us // 1000}ms，语音 {total_target_us // 1000}ms；"
                "需要重新审核画面范围"
            )

        # Preserve every approved picture and shrink only by the common timing
        # ratio.  This guarantees that no target hold exceeds its verified
        # source range, including the 3-slot -> 2-slot boundary regression.
        allocated = [
            max(1, total_target_us * duration // total_source_us)
            for duration in source_durations_us
        ]
        remainder = total_target_us - sum(allocated)
        for index in range(len(allocated)):
            if remainder <= 0:
                break
            capacity = source_durations_us[index] - allocated[index]
            addition = min(remainder, max(0, capacity))
            allocated[index] += addition
            remainder -= addition
        if remainder:
            raise RuntimeError("人工审核画面槽位重映射失败：无法保持完整语音时长")

        group_start_us = int(
            (group[0].get("target_timerange") or {}).get("start", 0) or 0
        )
        group_boundaries: list[tuple[int, int, dict]] = []
        elapsed = 0
        for slot, duration in zip(group, target_durations):
            group_boundaries.append((elapsed, elapsed + duration, slot))
            elapsed += duration

        target_cursor_us = group_start_us
        relative_cursor_us = 0
        for override_index, duration_us in enumerate(allocated):
            midpoint = relative_cursor_us + duration_us // 2
            template = next(
                (
                    slot
                    for start, end, slot in group_boundaries
                    if start <= midpoint < end
                ),
                group[-1],
            )
            rebuilt = copy.deepcopy(template)
            rebuilt["audio_index"] = audio_index
            rebuilt["target_timerange"] = {
                "start": target_cursor_us,
                "duration": duration_us,
            }
            meta = rebuilt.get("meta") if isinstance(rebuilt.get("meta"), dict) else {}
            meta = dict(meta)
            meta["active_visual_subslot_index"] = override_index
            meta["active_visual_subslot_count"] = len(overrides)
            rebuilt["meta"] = meta
            aligned.append(rebuilt)
            target_cursor_us += duration_us
            relative_cursor_us += duration_us

        cursor = group_end

    return aligned


def match_video(draft_path: str | Path) -> bool:
    draft_dir = Path(draft_path).expanduser().resolve()
    draft_file = draft_dir / "draft_content.json"
    segments_file = draft_dir / "step4_segments.json"
    if not draft_file.is_file() or not segments_file.is_file():
        print("draft_content.json or step4_segments.json is missing")
        return False
    source = _find_source_video(draft_dir)
    if source is None:
        print("source video is missing")
        return False

    draft = json.loads(draft_file.read_text(encoding="utf-8-sig"))
    step4 = json.loads(segments_file.read_text(encoding="utf-8-sig"))
    audio_segments = _audio_segments(draft)
    video_track = next((track for track in draft.get("tracks", []) if track.get("type") == "video"), None)
    if not audio_segments or video_track is None:
        print("audio track or video track is missing")
        return False

    events_only = os.environ.get("LIVE_CLIP_VISION_EVENTS_ONLY", "").strip().lower() in {
        "1", "true", "yes", "on"
    }
    api_available = False if events_only else bool(os.environ.get("DASHSCOPE_API_KEY"))
    if not api_available and not events_only:
        try:
            from live_clip_agent.credentials import get_secret
            api_available = bool(get_secret("dashscope", "DASHSCOPE_API_KEY"))
        except Exception:
            api_available = False
    try:
        import dashscope  # noqa: F401
    except ImportError:
        api_available = False
    if events_only:
        print("visual matching locked to reviewed vision_events.json", flush=True)
    selection_policy = _selection_policy()
    minimum_display_ms = _minimum_display_ms(selection_policy)
    strict_product_display = _strict_product_display(selection_policy)
    require_model_visual_matching = bool(
        selection_policy.get("require_model_visual_matching", strict_product_display)
    )
    if require_model_visual_matching and (events_only or not api_available):
        raise RuntimeError(
            "画面匹配门禁失败：当前任务要求大模型逐帧严格识别，"
            "但视觉模型不可用；禁止使用本地事件或随机画面降级。"
        )
    matching_mode = _visual_matching_mode(selection_policy)
    active_target_ms = _policy_int(
        selection_policy, "active_multi_target_ms", ACTIVE_MULTI_TARGET_MS, 1000
    )
    active_min_ms = _policy_int(
        selection_policy, "active_multi_min_ms", ACTIVE_MULTI_MIN_MS, 1000
    )
    active_max_ms = _policy_int(
        selection_policy, "active_multi_max_ms", ACTIVE_MULTI_MAX_MS, active_min_ms
    )
    active_source_gap_ms = _policy_int(
        selection_policy, "active_multi_source_gap_ms", ACTIVE_MULTI_SOURCE_GAP_MS, 0
    )
    # Product-invisible continuity footage is forbidden for every narration
    # class. Repeating a verified display take is the only scarcity fallback.
    allow_continuity_broll = False
    allow_source_reuse = bool(selection_policy.get("allow_source_reuse", True))
    try:
        transition_mismatch_ms = max(
            0, int(selection_policy.get("max_step4_transition_mismatch_ms", 500))
        )
    except (TypeError, ValueError):
        transition_mismatch_ms = 500
    try:
        adjacent_transition_overlap_ms = max(
            0, int(selection_policy.get("max_adjacent_visual_transition_overlap_ms", 500))
        )
    except (TypeError, ValueError):
        adjacent_transition_overlap_ms = 500
    frames = scan_full_video(
        source,
        draft_dir,
        api_available,
        selection_policy.get("_experience_visual"),
    )
    duration_ms = _probe_duration_ms(source)
    intervals = display_intervals(frames, duration_ms, minimum_display_ms)
    fast_policy = selection_policy.get("experience_assisted_export", {})
    experience_visual_fallback = bool(
        isinstance(fast_policy, dict)
        and fast_policy.get("enabled")
        and fast_policy.get("allow_unresolved_visual_fallback", False)
    )
    if not intervals and experience_visual_fallback:
        intervals = experience_display_intervals(frames, duration_ms, minimum_display_ms)
        if intervals:
            strict_product_display = False
            print("experience-assisted visual fallback: using verified product-presence intervals", flush=True)
    interval_products = _interval_product_keys(frames, intervals)
    print(
        f"display intervals: {len(intervals)}; minimum {minimum_display_ms}ms; "
        f"strict={strict_product_display}; model_review={require_model_visual_matching}",
        flush=True,
    )
    if strict_product_display and not intervals:
        return _source_aligned_step4_fallback(
            draft_dir,
            draft_file,
            draft,
            video_track,
            _template_video_segment(video_track),
            audio_segments,
            step4,
            duration_ms,
            "衣服展示画面门禁失败：未找到连续不少于 "
            f"{minimum_display_ms / 1000:g} 秒的有效衣服展示片段",
        )
    # Narration is authoritative. Audio and subtitles remain untouched; only
    # exact-category footage may fill a slot whose product can be resolved.
    source_aligned_audio = False

    template = _template_video_segment(video_track)
    original_video_segments = list(video_track.get("segments") or [])
    visual_slots = _visual_slots(step4, audio_segments)
    if not visual_slots:
        raise RuntimeError("画面匹配失败：第四步没有提供可用的语义画面边界")
    semantic_slot_count = len(visual_slots)
    visual_slots = _coalesce_compatible_audio_visual_slots(
        visual_slots,
        across_audio_same_product=bool(
            selection_policy.get("prefer_long_same_product_visual_holds", False)
        ),
    )
    coalesced_slot_count = len(visual_slots)
    coalesced_visual_slots = copy.deepcopy(visual_slots)
    if matching_mode == "active_multi":
        visual_slots = _active_multi_visual_slots(
            visual_slots,
            target_ms=active_target_ms,
            min_ms=active_min_ms,
            max_ms=active_max_ms,
        )
    print(
        f"visual semantic slots: {semantic_slot_count}; coalesced visual groups: {coalesced_slot_count}; "
        f"active picture slots: {len(visual_slots)} "
        f"from {len(audio_segments)} narration clips; mode={matching_mode}",
        flush=True,
    )
    human_visual_overrides = _load_human_visual_overrides(draft_dir)
    visual_slots = _align_visual_slots_to_human_overrides(
        visual_slots, human_visual_overrides
    )
    output_segments: list[dict] = []
    mappings: list[dict[str, int]] = []
    used_source_ranges: list[tuple[int, int]] = []
    selected_display_ranges: list[dict[str, object]] = []
    active_global_plan: list[dict[str, object]] = []
    if matching_mode == "active_multi":
        active_global_plan = _plan_continuous_active_ranges(
            visual_slots,
            intervals,
            interval_products,
            frames,
            duration_ms,
            allow_continuity_broll,
            selection_policy.get("_experience_visual"),
            selection_policy.get("_experience_flow"),
        ) or []
        if active_global_plan:
            print(
                f"continuous same-category plan ready: {len(active_global_plan)} picture slots; "
                "single uninterrupted source run preferred",
                flush=True,
            )
        try:
            if not active_global_plan:
                print(
                    "continuous same-category display is insufficient; "
                    "planning full-source disjoint holds with transitions",
                    flush=True,
                )
                active_global_plan = _plan_active_multi_ranges(
                    visual_slots,
                    intervals,
                    interval_products,
                    frames,
                    duration_ms,
                    allow_continuity_broll,
                    active_source_gap_ms,
                    allow_source_reuse,
                    selection_policy.get("_experience_visual"),
                    selection_policy.get("_experience_flow"),
                )
        except RuntimeError as primary_error:
            # If no single continuous take can cover a regular 4–5 second
            # hold, split the narration once more at the 500 ms scan
            # tolerance. This keeps useful shots around four seconds and lets
            # Step 8 transition between disjoint full-source ranges instead of
            # deleting narration or accepting folded/wrong-category footage.
            fallback_slots = _active_multi_visual_slots(
                copy.deepcopy(coalesced_visual_slots),
                target_ms=max(3500, active_target_ms - 500),
                # The full-source model scan is sampled every 500 ms and slot
                # division adds up to 100 ms of rounding.  Permit that bounded
                # tolerance only after a regular 4–5 s plan is impossible.
                # The underlying approved source runs still obey the display-fragment gate.
                min_ms=max(
                    ACTIVE_MULTI_FALLBACK_MIN_MS,
                    active_min_ms - FRAME_INTERVAL_MS - ACTIVE_MULTI_GLOBAL_GRID_MS,
                ),
                max_ms=active_max_ms,
            )
            if len(fallback_slots) <= len(visual_slots):
                # Dynamic slot reduction: one narration clip with one valid
                # category may use one continuous picture hold.  This keeps
                # every spoken word, avoids duplicate pseudo-shots, and lets
                # the downstream planner stretch the last unique fragment.
                reduced_slots = _coalesce_compatible_audio_visual_slots(
                    copy.deepcopy(visual_slots),
                    across_audio_same_product=bool(
                        selection_policy.get("prefer_long_same_product_visual_holds", False)
                    ),
                )
                if len(reduced_slots) >= len(visual_slots):
                    reduced_slots = [copy.deepcopy(visual_slots[0])]
                    first_target = reduced_slots[0]["target_timerange"]
                    last_target = visual_slots[-1]["target_timerange"]
                    first_target["duration"] = (
                        int(last_target["start"]) + int(last_target["duration"])
                        - int(first_target["start"])
                    )
                    reduced_slots[0]["meta"]["automatic_visual_degradation"] = (
                        "single_valid_product_hold"
                    )
                print(
                    f"active multi candidates insufficient; reducing picture slots "
                    f"{len(visual_slots)} -> {len(reduced_slots)} automatically",
                    flush=True,
                )
                visual_slots = reduced_slots
                try:
                    active_global_plan = _plan_active_multi_ranges(
                        visual_slots,
                        intervals,
                        interval_products,
                        frames,
                        duration_ms,
                        allow_continuity_broll,
                        active_source_gap_ms,
                        True,
                        selection_policy.get("_experience_visual"),
                        selection_policy.get("_experience_flow"),
                    )
                except RuntimeError as reduced_error:
                    if not _is_visual_candidate_scarcity_error(reduced_error):
                        raise
                    return _source_aligned_step4_fallback(
                        draft_dir, draft_file, draft, video_track, template,
                        audio_segments, step4, duration_ms, str(reduced_error),
                    )
                fallback_slots = []
            if active_global_plan:
                pass
            elif len(fallback_slots) <= len(visual_slots):
                raise primary_error
            else:
                print(
                    "continuous 4-5s same-category display unavailable; "
                    f"retrying {len(fallback_slots)} disjoint display holds with transitions",
                    flush=True,
                )
                visual_slots = fallback_slots
                try:
                    active_global_plan = _plan_active_multi_ranges(
                        visual_slots,
                        intervals,
                        interval_products,
                        frames,
                        duration_ms,
                        allow_continuity_broll,
                        active_source_gap_ms,
                        allow_source_reuse,
                        selection_policy.get("_experience_visual"),
                        selection_policy.get("_experience_flow"),
                    )
                except RuntimeError as fallback_error:
                    if not _is_visual_candidate_scarcity_error(fallback_error):
                        raise
                    return _source_aligned_step4_fallback(
                        draft_dir, draft_file, draft, video_track, template,
                        audio_segments, step4, duration_ms, str(fallback_error),
                    )
        if not all(
            item.get("match_mode") == "active_multi_continuous_open_same_category"
            for item in active_global_plan
        ):
            print(
                f"active multi global plan ready: {len(active_global_plan)} picture slots; "
                "full-source disjoint footage approved",
                flush=True,
            )
    total_end_us = 0
    last_source_end_ms = 0
    # Preserve a small, verified same-category candidate pool for the human
    # review step.  The editor can then replace a weak shot without inventing
    # an arbitrary source range or bypassing Step 6 identity evidence.
    visual_candidate_pools: dict[int, list[dict[str, object]]] = {}
    if matching_mode == "active_multi":
        for candidate_slot_index, candidate_slot in enumerate(visual_slots):
            pool = _active_global_candidates(
                candidate_slot,
                intervals,
                interval_products,
                frames,
                duration_ms,
                allow_continuity_broll,
            )
            ranked_pool = sorted(
                pool,
                key=lambda item: (
                    1 if item.get("product_identity_decision") == "pass" else 0,
                    float(item.get("score", 0.0)),
                ),
                reverse=True,
            )
            visual_candidate_pools[candidate_slot_index] = [
                {
                    "source_range_ms": [int(item["range"][0]), int(item["range"][1])],
                    "requested_product_type": item.get("requested_product"),
                    "requested_product_id": item.get("requested_product_identity"),
                    "requested_product_source": item.get("requested_product_source"),
                    "observed_product_id": item.get("observed_product_identity"),
                    "observed_product_ids": list(item.get("observed_product_ids") or []),
                    "product_identity_decision": item.get("product_identity_decision"),
                    "product_identity_reason": item.get("product_identity_reason"),
                    "preferred_visual_action": item.get("preferred_action"),
                    "selected_visual_action": item.get("selected_action"),
                    "detail_alignment": item.get("detail_alignment"),
                    "match_mode": item.get("match_mode"),
                    "playback_speed": item.get("playback_speed"),
                    "candidate_score": item.get("score"),
                }
                for item in ranked_pool[:6]
            ]
    for index, slot in enumerate(visual_slots):
        target = slot.get("target_timerange") or {}
        target_start_us = int(target.get("start", total_end_us))
        target_duration_us = max(1, int(target.get("duration", 0)))
        target_duration_ms = max(1, target_duration_us // 1000)
        meta = slot.get("meta") if isinstance(slot.get("meta"), dict) else {}
        parent_audio_index = int(slot.get("audio_index", index))
        parent_audio_indices = [
            int(value)
            for value in (slot.get("audio_indices") or [parent_audio_index])
        ]
        requested_product = _requested_product_type(meta)
        requested_product_identity = _requested_product_identity(meta)
        identity_parts = _product_identity_parts(requested_product_identity)
        if (
            requested_product_identity
            and identity_parts.get("kind") == "structured"
            and identity_parts.get("type")
            and not any(identity_parts.get(key) for key in ("color", "pattern", "feature"))
        ):
            requested_product_identity = None
        requested_product_source = (
            "narration"
            if _narrated_product_type(meta)
            else "step4_visual_or_metadata"
            if requested_product
            else "generic"
        )
        requires_open_display = _requires_open_garment_display(meta)
        preserve_original_segment = False
        chunks: list[tuple[int, int, bool]] = []
        preferred_action: str | None = _preferred_visual_action(meta)
        selected_anchor_action: str | None = None
        baseline_segment = next(
            (
                segment for segment in original_video_segments
                if int((segment.get("target_timerange") or {}).get("start", -1)) == target_start_us
                and int((segment.get("target_timerange") or {}).get("duration", -1)) == target_duration_us
            ),
            None,
        )
        baseline_source = (baseline_segment or {}).get("source_timerange") or {}
        baseline_target = (baseline_segment or {}).get("target_timerange") or {}
        baseline_aligned = bool(
            baseline_segment
            and int(baseline_target.get("start", target_start_us)) == target_start_us
            and int(baseline_target.get("duration", target_duration_us)) == target_duration_us
            and int(baseline_source.get("duration", 0) or 0) > 0
        )
        if matching_mode == "active_multi":
            planned = active_global_plan[index]
            selected = [tuple(planned["range"])]
            planned_reused = bool(planned.get("reused"))
            requested_product = str(planned.get("requested_product") or requested_product or "") or None
            requested_product_identity = str(
                planned.get("requested_product_identity")
                or requested_product_identity
                or ""
            ) or None
            identity_parts = _product_identity_parts(requested_product_identity)
            if (
                requested_product_identity
                and identity_parts.get("kind") == "structured"
                and identity_parts.get("type")
                and not any(identity_parts.get(key) for key in ("color", "pattern", "feature"))
            ):
                requested_product_identity = None
            requested_product_source = str(
                planned.get("requested_product_source")
                or requested_product_source
            )
            requires_open_display = bool(
                planned.get("requires_open_garment_display", requires_open_display)
            )
            preferred_action = str(planned.get("preferred_action") or "") or None
            selected_anchor_action = str(planned.get("selected_action") or "") or None
            match_mode = str(planned.get("match_mode") or "active_multi_display")
            used_source_ranges.extend(selected)
            chunks = [(start, end, planned_reused) for start, end in selected]
            print(
                f"  visual slot {index} (audio {parent_audio_index}): global-selected {requested_product or 'clothing'} "
                f"action={selected_anchor_action or 'display'} "
                + ("reused " if planned_reused else "")
                + ", ".join(f"{start / 1000:.1f}-{end / 1000:.1f}s" for start, end in selected),
                flush=True,
            )
        elif requires_open_display:
            # Active global matching may infer a missing subslot category from
            # the model-reviewed full-source display pool.  Repair-only mode
            # has no such plan, so its unresolved-category gate belongs here,
            # after the active plan has had a chance to supply the category.
            if not requested_product:
                if matching_mode == "repair_only":
                    fallback_product = _nearest_available_product_type(
                        meta, intervals, interval_products
                    )
                    if fallback_product:
                        requested_product = fallback_product
                        requested_product_source = "full_scan_nearest_available"
                        requested_product_identity = None
                        print(
                            f"  visual slot {index} (audio {parent_audio_index}): "
                            f"repair-only fallback picked nearest real product {requested_product}",
                            flush=True,
                        )
                if not requested_product:
                    raise RuntimeError(
                    f"音画品类门禁失败：语义画面段 {index}（音频 {parent_audio_index}）是商品细节口播，"
                    "但无法从明确口播或真实画面证据确定衣服品类"
                )
            compatible = identity_compatible_open_garment_intervals(
                frames,
                duration_ms,
                requested_product,
                requested_product_identity,
                minimum_display_ms,
            )
            if baseline_aligned:
                original_start = max(0, int(baseline_source.get("start", 0) or 0) // 1000)
                original_end = min(
                    duration_ms,
                    original_start + int(baseline_source.get("duration", 0) or 0) // 1000,
                )
            else:
                original_start = max(0, int(meta.get("src_start_ms", 0) or 0))
                original_end = min(
                    duration_ms,
                    int(meta.get("src_end_ms", original_start) or original_start),
                )
            original_duration = original_end - original_start
            original_unused = not any(
                max(original_start, start) < min(original_end, end)
                for start, end in used_source_ranges
            )
            keep_step4 = bool(
                original_unused
                and original_start >= last_source_end_ms
                and abs(original_duration - target_duration_ms) <= 1
                and _step4_range_is_compatible(
                    frames,
                    original_start,
                    original_end,
                    requested_product,
                    transition_mismatch_ms,
                )
                and _interval_overlap_ms(
                    original_start, original_end, compatible
                ) >= original_duration
            )
            if keep_step4:
                selected = [(original_start, original_end)]
                used_source_ranges.extend(selected)
                match_mode = "semantic_source_preserved"
                preserve_original_segment = baseline_segment is not None
                print(
                    f"  visual slot {index} (audio {parent_audio_index}): kept {requested_product} footage "
                    f"{original_start / 1000:.1f}-{original_end / 1000:.1f}s at 1.0x",
                    flush=True,
                )
            else:
                selected = _allocate_natural_product_ranges(
                    compatible,
                    meta,
                    target_duration_ms,
                    used_source_ranges,
                    last_source_end_ms,
                    adjacent_transition_overlap_ms,
                )
                if not selected and allow_source_reuse:
                    repeated = _allocate_reusable_display_ranges(
                        compatible,
                        meta,
                        target_duration_ms,
                        used_source_ranges,
                    )
                    if repeated:
                        chunks = repeated
                        selected = [(start, end) for start, end, _reused in repeated]
                        match_mode = "local_open_product_reuse"
                if not selected:
                    available_ms = sum(
                        max(0, end - max(start, last_source_end_ms))
                        for start, end in compatible
                    )
                    raise RuntimeError(
                        f"音画品类门禁失败：语义画面段 {index}（音频 {parent_audio_index}）要求 {requested_product}，"
                        f"前向同品类自然速度画面仅 {available_ms}ms，目标 {target_duration_ms}ms；"
                        "禁止跨品类、倒序跳转或慢放填充"
                    )
                if not chunks:
                    match_mode = "local_open_product_repair"
                print(
                    f"  visual slot {index} (audio {parent_audio_index}): repaired with forward-only {requested_product} footage at 1.0x -> "
                    + ", ".join(f"{start / 1000:.1f}-{end / 1000:.1f}s" for start, end in selected),
                    flush=True,
                )
            if match_mode != "local_open_product_reuse":
                chunks = [(start, end, False) for start, end in selected]
        else:
            eligible_intervals = (
                identity_compatible_open_garment_intervals(
                    frames,
                    duration_ms,
                    requested_product,
                    requested_product_identity,
                    minimum_display_ms,
                )
                if requested_product
                else intervals
            )
            chunks = _allocate_reusable_display_ranges(
                eligible_intervals,
                meta,
                target_duration_ms,
                used_source_ranges,
            )
            if not chunks:
                raise RuntimeError(
                    f"商品展示门禁失败：语义画面段 {index}（音频 {parent_audio_index}）"
                    f"需要 {target_duration_ms}ms 商品展示画面；禁止使用拆盒、包装、空手或纯人物素材"
                )
            match_mode = (
                "display_reuse" if any(reused for _start, _end, reused in chunks)
                else "display_only"
            )
            print(
                f"  visual slot {index} (audio {parent_audio_index}): product display only "
                + ("with reuse" if match_mode == "display_reuse" else "without reuse"),
                flush=True,
            )

        # A narration unit can contain multiple ordered picture slots.  Pick
        # the override for this slot, while retaining support for the legacy
        # single-visual override format.
        slot_position = sum(
            1
            for previous_slot in visual_slots[:index]
            if int(previous_slot.get("audio_index", -1)) == parent_audio_index
        )
        raw_audio_overrides = human_visual_overrides.get(parent_audio_index)
        audio_overrides = _human_override_values(raw_audio_overrides)
        human_override = (
            audio_overrides[slot_position]
            if slot_position < len(audio_overrides)
            else (audio_overrides[0] if len(audio_overrides) == 1 else None)
        )
        if human_override:
            source_range = human_override.get("source_range_ms") or []
            if not isinstance(source_range, list) or len(source_range) != 2:
                raise RuntimeError("Human visual override is missing its verified source range")
            override_start, override_end = int(source_range[0]), int(source_range[1])
            if override_end - override_start < target_duration_ms:
                raise RuntimeError(
                    "Human visual override is shorter than the approved narration unit"
                )
            override_end = override_start + target_duration_ms
            chunks = [(override_start, override_end, True)]
            requested_product = str(
                human_override.get("requested_product_type") or requested_product or ""
            ) or None
            requested_product_identity = str(
                human_override.get("requested_product_id")
                or requested_product_identity
                or ""
            ) or None
            match_mode = "human_verified_visual_override"
            selected_anchor_action = str(
                human_override.get("selected_anchor_action") or ""
            ) or selected_anchor_action

        cursor_us = target_start_us
        for chunk_index, (chunk_start, chunk_end, chunk_reused) in enumerate(chunks):
            observed_product_identity, observed_identity_conflict, observed_product_ids = (
                _range_product_identity(
                    frames, chunk_start, chunk_end, requested_product_identity
                )
            )
            identity = _product_identity_decision(
                requested_product_identity,
                observed_product_identity,
                observed_conflict=(
                    observed_identity_conflict
                    if requested_product_identity is not None
                    else False
                ),
            )
            if identity["decision"] == "block":
                raise RuntimeError(
                    f"商品身份门禁失败：语义画面段 {index}（音频 {parent_audio_index}）"
                    f"{identity['reason']}"
                )
            source_duration_us = max(1, chunk_end - chunk_start) * 1000
            target_chunk_us = (
                target_duration_us
                if matching_mode == "active_multi" and len(chunks) == 1
                else source_duration_us
            )
            source_start_us = int(chunk_start * 1000)
            if preserve_original_segment and len(chunks) == 1 and chunk_index == 0:
                preserved = copy.deepcopy(baseline_segment)
                source_range = preserved.get("source_timerange") or {}
                target_range = preserved.get("target_timerange") or {}
                exact = (
                    int(source_range.get("start", 0) or 0) == source_start_us
                    and int(source_range.get("duration", -1)) == source_duration_us
                    and int(target_range.get("start", -1)) == cursor_us
                    and int(target_range.get("duration", -1)) == target_chunk_us
                )
                output_segments.append(
                    preserved if exact else _make_video_segment(
                        template,
                        source_start_us,
                        source_duration_us,
                        cursor_us,
                        target_chunk_us,
                        chunk_reused,
                    )
                )
            else:
                output_segments.append(_make_video_segment(
                    template,
                    source_start_us,
                    source_duration_us,
                    cursor_us,
                    target_chunk_us,
                    chunk_reused,
                ))
            created_segment = output_segments[-1]
            extra_info = created_segment.get("extra_info")
            if not isinstance(extra_info, dict):
                extra_info = {}
            extra_info.update({
                "liveclip_requested_product_id": requested_product_identity,
                "liveclip_requested_product_type": requested_product,
                "liveclip_observed_product_id": observed_product_identity,
                "liveclip_product_identity_decision": identity["decision"],
                "liveclip_visual_slot_index": index,
            })
            created_segment["extra_info"] = extra_info
            visual_evidence = {
                "audio_index": parent_audio_index,
                "audio_indices": parent_audio_indices,
                "visual_slot_index": index,
                "source_range_ms": [chunk_start, chunk_end],
                "requested_product_type": requested_product,
                "requested_product_id": requested_product_identity,
                "requested_product_source": requested_product_source,
                "observed_product_id": observed_product_identity,
                "observed_product_ids": observed_product_ids,
                "product_identity_decision": identity["decision"],
                "product_identity_reason": identity["reason"],
                "outfit_group_id": meta.get("outfit_group_id"),
                "requires_open_garment_display": requires_open_display,
                "preferred_visual_action": preferred_action,
                "selected_visual_action": _dominant_visual_action(
                    frames, chunk_start, chunk_end
                ),
                "selected_anchor_action": selected_anchor_action,
                "detail_alignment": (
                    str(planned.get("detail_alignment") or "")
                    if matching_mode == "active_multi"
                    else (
                        "pass"
                        if not preferred_action
                        or _dominant_visual_action(frames, chunk_start, chunk_end)
                        == preferred_action
                        else "warn"
                    )
                ) or "warn",
                "match_mode": match_mode,
                "human_visual_override": bool(human_override),
                "playback_speed": source_duration_us / max(1, target_chunk_us),
                "reused": bool(chunk_reused),
            }
            candidate_pool = visual_candidate_pools.get(index, [])
            if not any(
                item.get("source_range_ms") == visual_evidence["source_range_ms"]
                for item in candidate_pool
            ):
                candidate_pool = [
                    {
                        key: visual_evidence.get(key)
                        for key in (
                            "source_range_ms", "requested_product_type",
                            "requested_product_id", "requested_product_source",
                            "observed_product_id", "observed_product_ids",
                            "product_identity_decision", "product_identity_reason",
                            "preferred_visual_action", "selected_visual_action",
                            "detail_alignment", "match_mode", "playback_speed",
                        )
                    }
                ] + candidate_pool
            visual_evidence["visual_candidate_ranges"] = candidate_pool[:6]
            selected_display_ranges.append(visual_evidence)
            cursor_us += target_chunk_us
            last_source_end_ms = chunk_end
        if abs(cursor_us - (target_start_us + target_duration_us)) > 1_000:
            raise RuntimeError(
                f"自然速度覆盖门禁失败：语义画面段 {index} 视频结束 {cursor_us}，"
                f"目标结束 {target_start_us + target_duration_us}"
            )
        total_end_us = max(total_end_us, target_start_us + target_duration_us)

    product_match = _product_match_summary(
        visual_slots, selected_display_ranges, selection_policy
    )
    if product_match["decision"] == "block":
        raise RuntimeError(
            "商品身份/穿搭门禁失败："
            + "；".join(str(item) for item in product_match["block_reasons"])
        )

    backup = draft_file.with_suffix(draft_file.suffix + ".before_step6.bak")
    shutil.copy2(draft_file, backup)
    video_track["segments"] = output_segments
    if source_aligned_audio and mappings:
        _remap_audio_and_subtitles(draft, mappings, total_end_us)
        draft["duration"] = total_end_us
        print(f"audio/subtitle rebuilt: {len(mappings)} synchronized source ranges", flush=True)
    else:
        # Step 4 intentionally leaves the full source picture in the draft.
        # Once Step 6 has built the semantic visual timeline, close the project
        # to the narration duration instead of retaining that temporary length.
        draft["duration"] = total_end_us
    audio_end_us = max(
        (
            int((item.get("target_timerange") or {}).get("start", 0))
            + int((item.get("target_timerange") or {}).get("duration", 0))
            for item in _audio_segments(draft)
        ),
        default=0,
    )
    video_end_us = max(
        (
            int((item.get("target_timerange") or {}).get("start", 0))
            + int((item.get("target_timerange") or {}).get("duration", 0))
            for item in output_segments
        ),
        default=0,
    )
    if video_end_us + 1_000 < audio_end_us:
        raise RuntimeError(
            f"画面覆盖门禁失败：视频到 {video_end_us / 1_000_000:.3f}s，"
            f"音频到 {audio_end_us / 1_000_000:.3f}s"
        )
    if strict_product_display:
        invalid_ranges = []
        invalid_speeds = []
        human_confirmed_ranges = []
        for segment, evidence in zip(output_segments, selected_display_ranges):
            source_range = segment.get("source_timerange") or {}
            start_ms = int(source_range.get("start", 0)) // 1000
            end_ms = (int(source_range.get("start", 0)) + int(source_range.get("duration", 0))) // 1000
            requested_product = evidence.get("requested_product_type")
            requires_open_display = bool(
                evidence.get("requires_open_garment_display")
            )
            compatible = True
            if requested_product and requires_open_display:
                compatible = _quality_range_is_compatible(
                    frames,
                    start_ms,
                    end_ms,
                    str(requested_product),
                    transition_mismatch_ms,
                )
            human_confirmed = bool(evidence.get("human_visual_override")) or str(
                evidence.get("match_mode") or ""
            ) == "human_verified_visual_override"
            display_coverage_ms = _interval_overlap_ms(start_ms, end_ms, intervals)
            if human_confirmed:
                human_confirmed_ranges.append((start_ms, end_ms))
            elif requested_product and requires_open_display:
                # Active-multi selection already chooses open-garment ranges.
                # Revalidate the exact requested category here with the same
                # one-frame transition tolerance.  The old generic display
                # interval check used a coarser state list and could reject a
                # correctly selected skirt range as literal
                # "displayed_product" after selection had succeeded.
                if not compatible:
                    invalid_ranges.append((start_ms, end_ms, str(requested_product)))
            elif display_coverage_ms < end_ms - start_ms:
                invalid_ranges.append((start_ms, end_ms, "displayed_product"))
            elif requires_open_display:
                invalid_ranges.append((start_ms, end_ms, "opened_garment"))
            speed = float(segment.get("speed", 1.0))
            if speed < ACTIVE_MULTI_MIN_PLAYBACK_SPEED or speed > 1.001:
                invalid_speeds.append((start_ms, end_ms, segment.get("speed")))
        if invalid_ranges:
            raise RuntimeError(
                "音画品类门禁失败：时间线包含错误品类源区间 "
                + ", ".join(
                    f"{start / 1000:g}-{end / 1000:g}s(要求 {product})"
                    for start, end, product in invalid_ranges
                )
            )
        if invalid_speeds:
            raise RuntimeError(
                "自然速度门禁失败："
                + ", ".join(
                    f"{start / 1000:g}-{end / 1000:g}s(speed={speed})"
                    for start, end, speed in invalid_speeds
                )
            )
    (draft_dir / "step6_visual_quality.json").write_text(
        json.dumps(
            {
                "schema_version": 6,
                "passed": product_match["decision"] == "pass",
                "decision": product_match["decision"],
                "formal_output_allowed": product_match["formal_output_allowed"],
                "requires_human_review": product_match["requires_human_review"],
                "strict_product_display": strict_product_display,
                "product_identity_gate": "exact_identity_or_review",
                "strict_product_type_match": "all_slots_same_product_identity",
                "detail_alignment_mode": "ranking_only",
                "all_narration_requires_displayed_product": True,
                "unboxing_or_packaging_broll_allowed": False,
                "natural_speed_only": False,
                "minimum_playback_speed": ACTIVE_MULTI_MIN_PLAYBACK_SPEED,
                "matching_mode": matching_mode,
                "experience_policy_applied": bool(
                    selection_policy.get("_experience_visual")
                    or selection_policy.get("_experience_flow")
                ),
                "experience_visual": selection_policy.get("_experience_visual", {}),
                "semantic_slot_count": semantic_slot_count,
                "coalesced_visual_group_count": coalesced_slot_count,
                # Retain the old field for readers of schema v6.  Its value
                # now represents visual groups, not physical audio clips.
                "coalesced_audio_hold_count": coalesced_slot_count,
                "active_picture_slot_count": len(visual_slots),
                "active_multi_target_ms": active_target_ms,
                "active_multi_min_ms": active_min_ms,
                "active_multi_max_ms": active_max_ms,
                "active_multi_source_gap_ms": active_source_gap_ms,
                "active_multi_global_planning": matching_mode == "active_multi",
                "active_multi_global_reservation_count": len(active_global_plan),
                "allow_continuity_broll_when_visual_diversity_insufficient": allow_continuity_broll,
                "allow_source_reuse": allow_source_reuse,
                "max_step4_transition_mismatch_ms": transition_mismatch_ms,
                "max_adjacent_visual_transition_overlap_ms": adjacent_transition_overlap_ms,
                "minimum_display_fragment_ms": minimum_display_ms,
                "valid_display_intervals_ms": [list(item) for item in intervals],
                "display_product_keys": {
                    f"{start}-{end}": interval_products.get((start, end))
                    for start, end in intervals
                },
                "selected_display_ranges": selected_display_ranges,
                "human_confirmed_display_ranges_ms": [
                    list(item) for item in human_confirmed_ranges
                ] if strict_product_display else [],
                "product_match": product_match,
                "used_source_range_count": len(used_source_ranges),
                "reused_display_count": sum(
                    1 for item in selected_display_ranges if item.get("reused")
                ),
                "slow_motion_count": sum(
                    1
                    for item in selected_display_ranges
                    if float(item.get("playback_speed", 1.0)) < 0.999
                ),
                "preserved_step4_count": sum(
                    1 for item in selected_display_ranges
                    if str(item.get("match_mode", "")).startswith("step4_preserved")
                ),
                "repaired_range_count": sum(
                    1 for item in selected_display_ranges
                    if item.get("match_mode") == "local_product_repair"
                ),
                "active_selected_range_count": sum(
                    1 for item in selected_display_ranges
                    if str(item.get("match_mode", "")).startswith("active_multi")
                ),
                "continuity_broll_range_count": sum(
                    1 for item in selected_display_ranges
                    if item.get("match_mode") in {
                        "active_multi_continuity_broll",
                        "active_multi_supporting_broll",
                    }
                ),
                "output_segment_count": len(output_segments),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (draft_dir / "step6_product_match.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                **product_match,
                "selected_display_ranges": selected_display_ranges,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    for name in ("draft_content.json", "draft_info.json", "template-2.tmp"):
        (draft_dir / name).write_text(json.dumps(draft, ensure_ascii=False, indent=4), encoding="utf-8")
    print(
        f"video rebuilt: {len(output_segments)} segments; coverage "
        f"{video_end_us / 1_000_000:.3f}/{audio_end_us / 1_000_000:.3f}s; "
        + ("audio/subtitle synchronized" if source_aligned_audio and mappings else "audio/subtitle timeline preserved"),
        flush=True,
    )
    return True


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        raise SystemExit(1)
    raise SystemExit(0 if match_video(sys.argv[1]) else 1)
