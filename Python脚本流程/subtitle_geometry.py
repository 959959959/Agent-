"""Shared subtitle design-space geometry for Jianying drafts."""

from __future__ import annotations

from typing import Any


# User-facing Jianying position-panel coordinates, in canvas pixels. Jianying
# persists these values as normalized coordinates (pixel / canvas dimension).
SUBTITLE_DESIGN_X = 0.0
SUBTITLE_DESIGN_Y = -700.0
DEFAULT_CANVAS_WIDTH = 1080.0
DEFAULT_CANVAS_HEIGHT = 1920.0


def subtitle_normalized_position(
    canvas: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Convert the requested Jianying panel position to draft coordinates.

    The position panel reports pixel coordinates from the canvas top-left and
    accepts negative values. Draft JSON stores the same values normalized by
    the canvas dimensions, so the conversion must not add a 0.5 center offset
    or clamp negative coordinates.
    """
    source = canvas or {}
    config = source.get("canvas_config") if isinstance(source, dict) else None
    config = config if isinstance(config, dict) else source
    width = config.get("canvas_width") or config.get("width")
    height = config.get("canvas_height") or config.get("height")
    if not width or not height:
        materials = source.get("materials", {}) if isinstance(source, dict) else {}
        videos = materials.get("videos", []) if isinstance(materials, dict) else []
        first_video = videos[0] if videos else {}
        width = width or first_video.get("width")
        height = height or first_video.get("height")
    width = float(width or DEFAULT_CANVAS_WIDTH)
    height = float(height or DEFAULT_CANVAS_HEIGHT)
    if width <= 0 or height <= 0:
        width, height = DEFAULT_CANVAS_WIDTH, DEFAULT_CANVAS_HEIGHT
    return {
        "x": SUBTITLE_DESIGN_X / width,
        "y": SUBTITLE_DESIGN_Y / height,
        "scale_x": 1.0,
        "scale_y": 1.0,
        "rotation": 0.0,
    }
