"""Candidate-bounded scene detection for visual analysis.

PySceneDetect is deliberately loaded lazily.  Packaged clients can still run
with candidate-window boundaries when the optional detector is unavailable,
while production installations get real shot boundaries once the dependency
is present.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable, Iterable


SceneDetector = Callable[[Path, int, int], Iterable[tuple[int, int]]]


def _env_float(name: str, default: float, minimum: float, maximum: float) -> float:
    try:
        value = float(os.environ.get(name, "").strip() or default)
    except ValueError:
        value = default
    return max(minimum, min(value, maximum))


def _normalize_windows(windows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for index, window in enumerate(windows):
        start = max(0, int(window.get("start_ms", 0)))
        end = int(window.get("end_ms", start))
        if end <= start:
            continue
        normalized.append({
            "window_id": str(
                window.get("candidate_id")
                or window.get("window_id")
                or f"window_{index + 1:05d}"
            ),
            "start_ms": start,
            "end_ms": end,
            "text": str(window.get("text") or "").strip(),
        })
    return sorted(normalized, key=lambda item: (item["start_ms"], item["end_ms"]))


def _merge_ranges(windows: list[dict[str, Any]], gap_ms: int) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for window in windows:
        start, end = int(window["start_ms"]), int(window["end_ms"])
        if merged and start <= merged[-1][1] + gap_ms:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _fallback_scenes(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    return list(ranges)


def _pyscenedetect_window(source: Path, start_ms: int, end_ms: int) -> list[tuple[int, int]]:
    from scenedetect import AdaptiveDetector, FrameTimecode, SceneManager, open_video

    video = open_video(str(source))
    frame_rate = float(video.frame_rate)
    manager = SceneManager()
    manager.add_detector(AdaptiveDetector(
        adaptive_threshold=_env_float("LIVE_CLIP_SCENE_THRESHOLD", 3.0, 0.1, 255.0),
        min_scene_len=max(1, round(
            _env_float("LIVE_CLIP_SCENE_MIN_MS", 1_000, 100, 60_000)
            * frame_rate / 1000
        )),
    ))
    start_time = FrameTimecode(start_ms / 1000, fps=frame_rate)
    video.seek(start_time)
    manager.detect_scenes(
        video,
        end_time=FrameTimecode(end_ms / 1000, fps=frame_rate),
        show_progress=False,
    )
    scenes = [
        (
            max(start_ms, round(scene_start.get_seconds() * 1000)),
            min(end_ms, round(scene_end.get_seconds() * 1000)),
        )
        for scene_start, scene_end in manager.get_scene_list(start_in_scene=True)
    ]
    return [(start, end) for start, end in scenes if end > start] or [(start_ms, end_ms)]


def detect_scene_boundaries(
    video: str | Path,
    windows: Iterable[dict[str, Any]],
    *,
    detector: SceneDetector | None = None,
) -> dict[str, Any]:
    """Detect shots only inside candidate ranges and preserve candidate context."""
    source = Path(video)
    normalized = _normalize_windows(windows)
    gap_ms = max(0, int(_env_float("LIVE_CLIP_SCENE_WINDOW_MERGE_MS", 250, 0, 10_000)))
    ranges = _merge_ranges(normalized, gap_ms)
    enabled = os.environ.get("LIVE_CLIP_SCENE_DETECTION", "1").strip().lower() not in {
        "0", "false", "off", "no",
    }
    risk_flags: list[str] = []
    status = "detected"
    backend = "pyscenedetect"
    raw_scenes: list[tuple[int, int]] = []
    if not ranges:
        return {
            "schema_version": 1,
            "status": "empty",
            "backend": backend,
            "scenes": [],
            "risk_flags": [],
        }
    if not enabled:
        status = "fallback"
        backend = "candidate_windows"
        risk_flags.append("scene_detection_disabled")
        raw_scenes = _fallback_scenes(ranges)
    else:
        detect = detector or _pyscenedetect_window
        try:
            for start, end in ranges:
                raw_scenes.extend(detect(source, start, end))
        except (ImportError, ModuleNotFoundError):
            status = "fallback"
            backend = "candidate_windows"
            risk_flags.append("scene_detection_unavailable")
            raw_scenes = _fallback_scenes(ranges)
        except Exception as exc:
            status = "fallback"
            backend = "candidate_windows"
            risk_flags.extend(["scene_detection_failed", type(exc).__name__])
            raw_scenes = _fallback_scenes(ranges)

    scenes: list[dict[str, Any]] = []
    for start, end in sorted(raw_scenes):
        if end <= start:
            continue
        contexts = [
            window for window in normalized
            if int(window["end_ms"]) > start and int(window["start_ms"]) < end
        ]
        scenes.append({
            "scene_id": f"scene_{len(scenes) + 1:05d}",
            "start_ms": int(start),
            "end_ms": int(end),
            "duration_ms": int(end - start),
            "boundary_source": backend,
            "window_ids": [item["window_id"] for item in contexts],
            "context_texts": [item["text"] for item in contexts if item["text"]],
        })
    return {
        "schema_version": 1,
        "status": status,
        "backend": backend,
        "scenes": scenes,
        "risk_flags": sorted(set(risk_flags)),
    }
