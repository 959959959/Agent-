"""Pre-selection visual event contract and low-cost frame aggregation."""

from __future__ import annotations

import base64
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Iterable, TypeVar

from .scene_detection import detect_scene_boundaries


VALID_STATES = {
    "product_appears", "product_pickup", "detail_demo", "effect_demo",
    "price_visible", "product_putdown", "invalid",
}

T = TypeVar("T")

_SCORE_LABELS = {
    "very_low": 0.1,
    "low": 0.25,
    "medium": 0.5,
    "high": 0.75,
    "very_high": 0.9,
}


def _normalized_score(value: Any) -> float:
    if isinstance(value, str):
        normalized = value.strip().lower().replace(" ", "_").replace("-", "_")
        if normalized in _SCORE_LABELS:
            return _SCORE_LABELS[normalized]
    try:
        score = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, score))


def _bounded_env_int(name: str, default: int, minimum: int, maximum: int) -> int:
    try:
        value = int(os.environ.get(name, "").strip() or default)
    except ValueError:
        value = default
    return max(minimum, min(value, maximum))


def normalize_observation(observation: dict[str, Any], timestamp_ms: int) -> dict[str, Any]:
    state = str(observation.get("state", "unknown"))
    confidence = _normalized_score(observation.get("confidence", 0.0))
    risk_flags = list(observation.get("risk_flags") or [])
    if state not in VALID_STATES:
        state = "unknown"
        risk_flags.append("vision_unavailable")
    product_identity = str(observation.get("product_identity") or "unknown").strip().lower()
    if product_identity not in {"matched", "unknown", "conflict"}:
        product_identity = "unknown"
        risk_flags.append("vision_invalid_product_identity")
    display_validity = str(observation.get("display_validity") or "unknown").strip().lower()
    if display_validity not in {"valid", "invalid", "unknown"}:
        display_validity = "unknown"
        risk_flags.append("vision_invalid_display_validity")
    detail_alignment: float | str = observation.get(
        "detail_alignment_score", "not_applicable"
    )
    if str(detail_alignment).strip().lower() == "not_applicable":
        detail_alignment = "not_applicable"
    else:
        try:
            detail_alignment = max(0.0, min(1.0, float(detail_alignment)))
        except (TypeError, ValueError):
            detail_alignment = "not_applicable"
            risk_flags.append("vision_invalid_detail_alignment")
    garment_type = str(observation.get("garment_type") or "").strip()
    garment_color = str(observation.get("garment_color") or "").strip()
    garment_pattern = str(observation.get("garment_pattern") or "").strip()
    product_signature = str(observation.get("product_signature") or "").strip()
    if not product_signature:
        unknown = {"", "未知", "其他", "unknown"}
        values = [
            value for value in (garment_type, garment_color, garment_pattern)
            if value.lower() not in unknown
        ]
        product_signature = "|".join(values) if len(values) >= 2 else ""
    product_id = observation.get("product_id") or product_signature or None
    return {
        "timestamp_ms": int(timestamp_ms),
        "state": state,
        "product_visible": bool(observation.get("product_visible", state in {"product_appears", "product_pickup", "detail_demo", "effect_demo"})),
        "product_display": observation.get("product_display", state if state in {"detail_demo", "effect_demo"} else None),
        "anchor_visible": observation.get("anchor_visible"),
        "price_visible": bool(observation.get("price_visible", state == "price_visible")),
        "ocr_text": [str(item) for item in observation.get("ocr_text", [])],
        "motion_score": _normalized_score(observation.get("motion_score", 0.0)),
        "visual_quality": _normalized_score(observation.get("visual_quality", 0.0)),
        "confidence": confidence,
        "garment_type": garment_type or None,
        "garment_color": garment_color or None,
        "garment_pattern": garment_pattern or None,
        "product_signature": product_signature or None,
        "product_id": product_id,
        "product_identity": product_identity,
        "display_validity": display_validity,
        "detail_alignment_score": detail_alignment,
        "risk_flags": sorted(set(risk_flags)),
    }


def aggregate_observations(
    observations: Iterable[dict[str, Any]], *, sample_interval_ms: int = 2_000
) -> dict[str, Any]:
    """Merge consecutive sampled observations into structured visual events."""
    rows = sorted(
        (normalize_observation(item, int(item.get("timestamp_ms", 0))) for item in observations),
        key=lambda item: item["timestamp_ms"],
    )
    events: list[dict[str, Any]] = []
    for row in rows:
        if (
            events
            and events[-1]["state"] == row["state"]
            and events[-1].get("product_id") == row.get("product_id")
            and row["timestamp_ms"] <= events[-1]["end_ms"] + sample_interval_ms
        ):
            event = events[-1]
            count = int(event.pop("_samples")) + 1
            event["end_ms"] = row["timestamp_ms"] + sample_interval_ms
            for key in ("motion_score", "visual_quality", "confidence"):
                event[key] = round((float(event[key]) * (count - 1) + float(row[key])) / count, 4)
            event["ocr_text"] = sorted(set(event["ocr_text"] + row["ocr_text"]))
            event["risk_flags"] = sorted(set(event["risk_flags"] + row["risk_flags"]))
            event["_samples"] = count
            continue
        event = {key: value for key, value in row.items() if key != "timestamp_ms"}
        event.update({"event_id": f"vision_{len(events):05d}", "start_ms": row["timestamp_ms"], "end_ms": row["timestamp_ms"] + sample_interval_ms, "_samples": 1})
        events.append(event)
    for event in events:
        event.pop("_samples", None)
    return {"schema_version": 1, "sample_interval_ms": sample_interval_ms, "events": events}


def overlapping_events(events: Iterable[dict[str, Any]], start_ms: int, end_ms: int) -> list[dict[str, Any]]:
    return [event for event in events if int(event.get("end_ms", 0)) > start_ms and int(event.get("start_ms", 0)) < end_ms]


def aggregate_scene_observations(
    observations: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    """Create exact visual events from scene-level multi-frame observations."""
    events: list[dict[str, Any]] = []
    for item in sorted(observations, key=lambda row: int(row.get("start_ms", 0))):
        start = int(item.get("start_ms", 0))
        end = int(item.get("end_ms", start))
        if end <= start:
            continue
        normalized = normalize_observation(item, start)
        event = {key: value for key, value in normalized.items() if key != "timestamp_ms"}
        event.update({
            "event_id": f"vision_{len(events):05d}",
            "start_ms": start,
            "end_ms": end,
            "scene_ids": [str(item.get("scene_id") or "")],
            "boundary_source": str(item.get("boundary_source") or "candidate_windows"),
            "analysis_mode": "scene_sequence",
        })
        if (
            events
            and events[-1]["state"] == event["state"]
            and events[-1].get("product_id") == event.get("product_id")
            and events[-1].get("product_identity") == event.get("product_identity")
            and events[-1].get("display_validity") == event.get("display_validity")
            and start <= int(events[-1]["end_ms"]) + 100
        ):
            previous = events[-1]
            previous["end_ms"] = max(int(previous["end_ms"]), end)
            previous["scene_ids"].extend(event["scene_ids"])
            previous["risk_flags"] = sorted(set(previous["risk_flags"] + event["risk_flags"]))
            previous["ocr_text"] = sorted(set(previous["ocr_text"] + event["ocr_text"]))
            for key in ("motion_score", "visual_quality", "confidence"):
                previous[key] = round((float(previous[key]) + float(event[key])) / 2, 4)
            continue
        events.append(event)
    return {"schema_version": 2, "events": events}


def _sample_scene_timestamps(scene: dict[str, Any], count: int) -> list[int]:
    start = int(scene.get("start_ms", 0))
    end = int(scene.get("end_ms", start))
    if end <= start:
        return []
    if count <= 1:
        return [start + (end - start) // 2]
    # Stay away from exact cut frames, which often contain transition blends.
    return sorted({
        min(end - 1, start + round((end - start) * (index + 1) / (count + 1)))
        for index in range(count)
    })


def _uniform_cap(items: list[T], maximum: int) -> list[T]:
    if maximum <= 0 or len(items) <= maximum:
        return items
    if maximum == 1:
        return [items[len(items) // 2]]
    indexes = {
        round(index * (len(items) - 1) / (maximum - 1))
        for index in range(maximum)
    }
    return [items[index] for index in sorted(indexes)]


def _extract_frame(source: Path, timestamp: int, destination: Path) -> bool:
    result = subprocess.run(
        [
            "ffmpeg", "-y", "-ss", f"{timestamp / 1000:.3f}", "-i", str(source),
            "-frames:v", "1", "-q:v", "3", "-hide_banner", "-loglevel", "error",
            str(destination),
        ],
        capture_output=True,
    )
    return result.returncode == 0 and destination.is_file()


def _multimodal_response_text(content: Any) -> str:
    if isinstance(content, list):
        return "".join(
            str(item.get("text", "")) if isinstance(item, dict) else str(item)
            for item in content
        )
    return str(content)


def analyze_candidate_windows(
    video: str | Path,
    windows: Iterable[dict[str, Any]],
    analyzer=None,
    *,
    sample_interval_ms: int = 2_000,
    sequence_analyzer: Callable[[list[Path], dict[str, Any]], dict[str, Any]] | None = None,
    scene_detector=None,
) -> dict[str, Any]:
    """Analyze candidate windows using shot-level sequences with frame fallback."""
    window_list = list(windows)
    use_sequence = sequence_analyzer is not None or (
        analyzer is None
        and os.environ.get("LIVE_CLIP_VISION_SEQUENCE", "1").strip().lower()
        not in {"0", "false", "off", "no"}
    )
    if use_sequence:
        return _analyze_candidate_scenes(
            video,
            window_list,
            sequence_analyzer=sequence_analyzer,
            scene_detector=scene_detector,
        )
    return _analyze_candidate_frames(
        video, window_list, analyzer=analyzer, sample_interval_ms=sample_interval_ms
    )


def _analyze_candidate_frames(
    video: str | Path,
    windows: Iterable[dict[str, Any]],
    *,
    analyzer=None,
    sample_interval_ms: int = 2_000,
) -> dict[str, Any]:
    """Legacy single-frame analysis retained as a controlled compatibility path."""
    source = Path(video)
    observations: list[dict[str, Any]] = []
    analyze = analyzer or _dashscope_analyzer
    # Default to no aggregate cap: candidate windows already bound the analysis
    # scope, while source videos and requested output durations can vary widely.
    # Operators may still opt into caps through environment variables.
    max_frames = _bounded_env_int("LIVE_CLIP_VISION_MAX_FRAMES", 0, 0, 10_000)
    budget_seconds = _bounded_env_int("LIVE_CLIP_VISION_BUDGET_SECONDS", 0, 0, 86_400)
    timestamps = sorted({
        timestamp
        for window in windows
        for timestamp in range(
            int(window.get("start_ms", 0)),
            int(window.get("end_ms", window.get("start_ms", 0))),
            sample_interval_ms,
        )
    })
    if max_frames and len(timestamps) > max_frames:
        indexes = {
            round(index * (len(timestamps) - 1) / (max_frames - 1))
            for index in range(max_frames)
        } if max_frames > 1 else {0}
        timestamps = [timestamps[index] for index in sorted(indexes)]
    deadline = time.monotonic() + budget_seconds if budget_seconds else None
    with tempfile.TemporaryDirectory(prefix="liveclip-vision-") as temp:
        frame_dir = Path(temp)
        for index, timestamp in enumerate(timestamps, start=1):
            if deadline is not None and time.monotonic() >= deadline:
                observations.append({
                    "timestamp_ms": timestamp,
                    "state": "unknown",
                    "risk_flags": ["vision_time_budget_exceeded"],
                })
                print(f"[视觉分析] 已达到 {budget_seconds}s 总时限，停止剩余抽帧", flush=True)
                break
            print(f"[视觉分析] {index}/{len(timestamps)}，时间点 {timestamp / 1000:.1f}s", flush=True)
            frame = frame_dir / f"frame_{timestamp:012d}.jpg"
            if not _extract_frame(source, timestamp, frame):
                observations.append({"timestamp_ms": timestamp, "state": "unknown", "risk_flags": ["frame_extract_failed"]})
                continue
            try:
                observation = analyze(frame)
            except Exception as exc:
                print(f"[视觉分析] 请求失败：{type(exc).__name__}: {exc}", flush=True)
                observation = {"state": "unknown", "risk_flags": ["vision_unavailable"]}
            observations.append({**observation, "timestamp_ms": timestamp})
    result = aggregate_observations(observations, sample_interval_ms=sample_interval_ms)
    result["analysis_scope"] = "candidate_windows"
    result["analysis_mode"] = "single_frame"
    return result


def _analyze_candidate_scenes(
    video: str | Path,
    windows: list[dict[str, Any]],
    *,
    sequence_analyzer: Callable[[list[Path], dict[str, Any]], dict[str, Any]] | None,
    scene_detector=None,
) -> dict[str, Any]:
    source = Path(video)
    detection = detect_scene_boundaries(source, windows, detector=scene_detector)
    scenes = list(detection.get("scenes") or [])
    # DashScope's Qwen3-VL video modality requires 4-2000 sequence images.
    # The previous default/cap of three made every sequence request invalid.
    frames_per_scene = _bounded_env_int("LIVE_CLIP_VISION_FRAMES_PER_SCENE", 4, 4, 8)
    max_frames = _bounded_env_int("LIVE_CLIP_VISION_MAX_FRAMES", 0, 0, 10_000)
    budget_seconds = _bounded_env_int("LIVE_CLIP_VISION_BUDGET_SECONDS", 0, 0, 86_400)
    samples = [
        (scene, timestamp)
        for scene in scenes
        for timestamp in _sample_scene_timestamps(scene, frames_per_scene)
    ]
    samples = _uniform_cap(samples, max_frames)
    grouped: dict[str, tuple[dict[str, Any], list[int]]] = {}
    for scene, timestamp in samples:
        scene_id = str(scene["scene_id"])
        if scene_id not in grouped:
            grouped[scene_id] = (scene, [])
        grouped[scene_id][1].append(timestamp)
    analyze = sequence_analyzer or _dashscope_sequence_analyzer
    observations: list[dict[str, Any]] = []
    deadline = time.monotonic() + budget_seconds if budget_seconds else None
    with tempfile.TemporaryDirectory(prefix="liveclip-scenes-") as temp:
        frame_dir = Path(temp)
        for index, (scene, timestamps) in enumerate(grouped.values(), start=1):
            if deadline is not None and time.monotonic() >= deadline:
                observations.append({
                    **scene,
                    "state": "unknown",
                    "risk_flags": ["vision_time_budget_exceeded"],
                })
                break
            print(
                f"[视觉分析] 镜头 {index}/{len(grouped)}，"
                f"{int(scene['start_ms']) / 1000:.1f}s-"
                f"{int(scene['end_ms']) / 1000:.1f}s，多帧 {len(timestamps)} 张",
                flush=True,
            )
            frames: list[Path] = []
            for timestamp in timestamps:
                frame = frame_dir / f"{scene['scene_id']}_{timestamp:012d}.jpg"
                if _extract_frame(source, timestamp, frame):
                    frames.append(frame)
            if not frames:
                observations.append({
                    **scene, "state": "unknown", "risk_flags": ["frame_extract_failed"]
                })
                continue
            try:
                observation = analyze(frames, scene)
            except Exception as exc:
                print(f"[视觉分析] 镜头级请求失败：{type(exc).__name__}: {exc}", flush=True)
                try:
                    observation = _dashscope_analyzer(frames[len(frames) // 2])
                    observation["risk_flags"] = sorted(set(
                        list(observation.get("risk_flags") or [])
                        + ["vision_sequence_fallback"]
                    ))
                except Exception:
                    observation = {
                        "state": "unknown",
                        "risk_flags": ["vision_unavailable", "vision_sequence_failed"],
                    }
            observations.append({**scene, **observation})
    result = aggregate_scene_observations(observations)
    result.update({
        "analysis_scope": "candidate_scenes",
        "analysis_mode": "scene_sequence",
        "scene_detection": {
            key: value for key, value in detection.items() if key != "scenes"
        },
        "scenes": scenes,
        "sampled_frame_count": len(samples),
    })
    return result


def _dashscope_analyzer(frame: Path) -> dict[str, Any]:
    from dashscope import MultiModalConversation

    from .dashscope_runtime import dashscope_request_options
    from .model_runtime import role_model

    encoded = base64.b64encode(frame.read_bytes()).decode("ascii")
    prompt = (
        "分析服装带货直播单帧。只输出 JSON 对象，字段：state（只能是 product_appears、product_pickup、"
        "detail_demo、effect_demo、price_visible、product_putdown、invalid）、product_visible、"
        "anchor_visible、price_visible、ocr_text（数组）、motion_score、visual_quality、confidence、"
        "garment_type（如上衣/裙子/裤子/套装）、garment_color、garment_pattern、product_signature。"
        "product_signature必须由品类、颜色和明显花型组成，用于判断前后是否为同一件商品；"
        "看不清时 state 必须为 invalid，不得猜测。"
    )
    response = MultiModalConversation.call(
        model=role_model("vision_match", "qwen-vl-plus"),
        messages=[{"role": "user", "content": [{"image": f"data:image/jpeg;base64,{encoded}"}, {"text": prompt}]}],
        result_format="message",
        **dashscope_request_options(),
    )
    if getattr(response, "status_code", 500) != 200:
        return {"state": "unknown", "risk_flags": ["vision_unavailable"]}
    content = response.output.choices[0].message.content
    text = _multimodal_response_text(content)
    match_start, match_end = text.find("{"), text.rfind("}")
    if match_start < 0 or match_end <= match_start:
        return {"state": "unknown", "risk_flags": ["vision_invalid_response"]}
    try:
        return json.loads(text[match_start:match_end + 1])
    except json.JSONDecodeError:
        return {"state": "unknown", "risk_flags": ["vision_invalid_response"]}


def _dashscope_sequence_analyzer(
    frames: list[Path], scene: dict[str, Any]
) -> dict[str, Any]:
    """Analyze ordered frames as one video segment using Qwen3-VL semantics."""
    # Extraction or an operator frame cap can still leave fewer than the four
    # images required by the video endpoint. Use the supported image endpoint
    # instead of sending a request that DashScope will reject with HTTP 400.
    if len(frames) < 4:
        if not frames:
            return {
                "state": "unknown",
                "risk_flags": ["frame_extract_failed", "vision_sequence_insufficient_frames"],
            }
        fallback = _dashscope_analyzer(frames[len(frames) // 2])
        fallback["risk_flags"] = sorted(set(
            list(fallback.get("risk_flags") or [])
            + ["vision_sequence_insufficient_frames", "vision_sequence_fallback"]
        ))
        return fallback

    from dashscope import MultiModalConversation

    from .dashscope_runtime import dashscope_request_options
    from .model_runtime import role_model

    encoded_frames = [
        f"data:image/jpeg;base64,{base64.b64encode(frame.read_bytes()).decode('ascii')}"
        for frame in frames
    ]
    context = "；".join(str(item) for item in scene.get("context_texts", []) if item)[:1200]
    prompt = (
        f"按时间顺序分析这段服装带货直播镜头（{int(scene.get('start_ms', 0)) / 1000:.2f}s-"
        f"{int(scene.get('end_ms', 0)) / 1000:.2f}s）。同期候选口播：{context or '未提供'}。"
        "只输出一个 JSON 对象。字段：state（只能是 product_appears、product_pickup、detail_demo、"
        "effect_demo、price_visible、product_putdown、invalid）、product_visible、anchor_visible、"
        "price_visible、ocr_text（数组）、motion_score、visual_quality、confidence、garment_type、"
        "garment_color、garment_pattern、product_signature、product_identity（matched、unknown、conflict）、"
        "display_validity（valid、invalid、unknown）、detail_alignment_score（0到1或not_applicable）。"
        "必须综合前中后三帧判断连续动作；拆包、包装、空手、商品完全遮挡或未展开应判 display_validity=invalid；"
        "只有画面证据明确时才能判 matched 或 conflict，无法确认必须判 unknown，不得猜测。"
    )
    response = MultiModalConversation.call(
        model=role_model("vision_match", "qwen3-vl-flash"),
        messages=[{"role": "user", "content": [
            {"video": encoded_frames}, {"text": prompt},
        ]}],
        result_format="message",
        **dashscope_request_options(),
    )
    if getattr(response, "status_code", 500) != 200:
        return {"state": "unknown", "risk_flags": ["vision_unavailable"]}
    content = response.output.choices[0].message.content
    text = _multimodal_response_text(content)
    match_start, match_end = text.find("{"), text.rfind("}")
    if match_start < 0 or match_end <= match_start:
        return {"state": "unknown", "risk_flags": ["vision_invalid_response"]}
    try:
        return json.loads(text[match_start:match_end + 1])
    except json.JSONDecodeError:
        return {"state": "unknown", "risk_flags": ["vision_invalid_response"]}
