"""Pre-selection visual event contract and low-cost frame aggregation."""

from __future__ import annotations

import base64
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Iterable


VALID_STATES = {
    "product_appears", "product_pickup", "detail_demo", "effect_demo",
    "price_visible", "product_putdown", "invalid",
}


def normalize_observation(observation: dict[str, Any], timestamp_ms: int) -> dict[str, Any]:
    state = str(observation.get("state", "unknown"))
    confidence = max(0.0, min(1.0, float(observation.get("confidence", 0.0))))
    risk_flags = list(observation.get("risk_flags") or [])
    if state not in VALID_STATES:
        state = "unknown"
        risk_flags.append("vision_unavailable")
    return {
        "timestamp_ms": int(timestamp_ms),
        "state": state,
        "product_visible": bool(observation.get("product_visible", state in {"product_appears", "product_pickup", "detail_demo", "effect_demo"})),
        "product_display": observation.get("product_display", state if state in {"detail_demo", "effect_demo"} else None),
        "anchor_visible": observation.get("anchor_visible"),
        "price_visible": bool(observation.get("price_visible", state == "price_visible")),
        "ocr_text": [str(item) for item in observation.get("ocr_text", [])],
        "motion_score": max(0.0, min(1.0, float(observation.get("motion_score", 0.0)))),
        "visual_quality": max(0.0, min(1.0, float(observation.get("visual_quality", 0.0)))),
        "confidence": confidence,
        "product_id": observation.get("product_id"),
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
        if events and events[-1]["state"] == row["state"] and row["timestamp_ms"] <= events[-1]["end_ms"] + sample_interval_ms:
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


def analyze_candidate_windows(
    video: str | Path,
    windows: Iterable[dict[str, Any]],
    analyzer=None,
    *,
    sample_interval_ms: int = 2_000,
) -> dict[str, Any]:
    """Analyze only preselected windows, limiting cloud calls for long lives."""
    source = Path(video)
    observations: list[dict[str, Any]] = []
    analyze = analyzer or _dashscope_analyzer
    with tempfile.TemporaryDirectory(prefix="liveclip-vision-") as temp:
        frame_dir = Path(temp)
        seen: set[int] = set()
        for window in windows:
            start = int(window.get("start_ms", 0))
            end = int(window.get("end_ms", start))
            for timestamp in range(start, end, sample_interval_ms):
                if timestamp in seen:
                    continue
                seen.add(timestamp)
                frame = frame_dir / f"frame_{timestamp:012d}.jpg"
                result = subprocess.run(
                    ["ffmpeg", "-y", "-ss", f"{timestamp / 1000:.3f}", "-i", str(source), "-frames:v", "1", "-q:v", "3", "-hide_banner", "-loglevel", "error", str(frame)],
                    capture_output=True,
                )
                if result.returncode or not frame.is_file():
                    observations.append({"timestamp_ms": timestamp, "state": "unknown", "risk_flags": ["frame_extract_failed"]})
                    continue
                try:
                    observation = analyze(frame)
                except Exception:
                    observation = {"state": "unknown", "risk_flags": ["vision_unavailable"]}
                observations.append({**observation, "timestamp_ms": timestamp})
    result = aggregate_observations(observations, sample_interval_ms=sample_interval_ms)
    result["analysis_scope"] = "candidate_windows"
    return result


def _dashscope_analyzer(frame: Path) -> dict[str, Any]:
    from dashscope import MultiModalConversation

    from .model_runtime import role_model

    encoded = base64.b64encode(frame.read_bytes()).decode("ascii")
    prompt = (
        "分析服装带货直播单帧。只输出 JSON 对象，字段：state（只能是 product_appears、product_pickup、"
        "detail_demo、effect_demo、price_visible、product_putdown、invalid）、product_visible、"
        "anchor_visible、price_visible、ocr_text（数组）、motion_score、visual_quality、confidence。"
        "看不清时 state 必须为 invalid，不得猜测。"
    )
    response = MultiModalConversation.call(
        model=role_model("vision_match", "qwen-vl-plus"),
        messages=[{"role": "user", "content": [{"image": f"data:image/jpeg;base64,{encoded}"}, {"text": prompt}]}],
        result_format="message",
    )
    if getattr(response, "status_code", 500) != 200:
        return {"state": "unknown", "risk_flags": ["vision_unavailable"]}
    content = response.output.choices[0].message.content
    text = content[0].get("text", "") if isinstance(content, list) else str(content)
    match_start, match_end = text.find("{"), text.rfind("}")
    if match_start < 0 or match_end <= match_start:
        return {"state": "unknown", "risk_flags": ["vision_invalid_response"]}
    try:
        return json.loads(text[match_start:match_end + 1])
    except json.JSONDecodeError:
        return {"state": "unknown", "risk_flags": ["vision_invalid_response"]}
