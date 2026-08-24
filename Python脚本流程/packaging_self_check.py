"""Frozen-build dependency smoke check; not part of the normal client UI."""

from __future__ import annotations

import json
from importlib.metadata import version


def main() -> int:
    import librosa
    import torch
    from funasr import AutoModel
    from live_clip_agent.subtitle_qc import build_subtitle_qc_report

    # Resolve lazy librosa exports that FunASR uses while loading audio.
    if not callable(librosa.load) or AutoModel is None or not callable(build_subtitle_qc_report):
        raise RuntimeError("packaged subtitle dependencies are incomplete")
    print(json.dumps({
        "ok": True,
        "funasr": version("funasr"),
        "librosa": version("librosa"),
        "torch": str(torch.__version__),
        "cuda_available": bool(torch.cuda.is_available()),
        "subtitle_qc": True,
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
