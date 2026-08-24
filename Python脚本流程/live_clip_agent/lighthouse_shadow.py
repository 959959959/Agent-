"""Optional Lighthouse/Moment-DETR shadow inference adapter.

Lighthouse is deliberately optional because its published dependency pins do
not match the packaged Python runtime.  A separate compatible environment can
produce the same JSON contract, while the desktop client remains functional.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


DEFAULT_QUERIES = (
    "an attention grabbing sales hook about the product",
    "a clear product feature quality material or fit explanation",
    "a price comparison scarcity or strong value statement",
    "a direct call to action asking viewers to buy or respond",
)


def run_shadow(video: str | Path, destination: str | Path) -> dict[str, Any]:
    target = Path(destination)
    checkpoint = Path(os.environ.get("LIGHTHOUSE_MOMENT_DETR_CKPT", "")).expanduser()
    if not checkpoint.is_file():
        return _write(target, {
            "schema_version": 1,
            "status": "unavailable",
            "engine": "lighthouse_moment_detr",
            "reason": "checkpoint_not_configured",
            "windows": [],
        })
    try:
        import torch
        from lighthouse.models import MomentDETRPredictor
    except Exception as exc:
        return _write(target, {
            "schema_version": 1,
            "status": "unavailable",
            "engine": "lighthouse_moment_detr",
            "reason": f"runtime_import_failed:{type(exc).__name__}:{exc}",
            "windows": [],
        })
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        predictor = MomentDETRPredictor(
            str(checkpoint), device=device, feature_name="clip"
        )
        encoded = predictor.encode_video(str(Path(video).resolve()))
        windows: list[dict[str, Any]] = []
        for query in DEFAULT_QUERIES:
            prediction = predictor.predict(query, encoded) or {}
            for row in prediction.get("pred_relevant_windows") or []:
                if not isinstance(row, (list, tuple)) or len(row) < 3:
                    continue
                windows.append({
                    "start": float(row[0]),
                    "end": float(row[1]),
                    "score": float(row[2]),
                    "query": query,
                })
        windows.sort(key=lambda item: -item["score"])
        return _write(target, {
            "schema_version": 1,
            "status": "available",
            "engine": "lighthouse_moment_detr",
            "checkpoint": str(checkpoint),
            "device": device,
            "windows": windows[:200],
        })
    except Exception as exc:
        return _write(target, {
            "schema_version": 1,
            "status": "failed",
            "engine": "lighthouse_moment_detr",
            "reason": f"{type(exc).__name__}:{exc}",
            "windows": [],
        })


def _write(path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload
