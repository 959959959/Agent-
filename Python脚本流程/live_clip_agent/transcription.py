"""Cross-platform transcription workspace used before platform project generation."""

from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path

from .asr_pipeline import normalize_asr_result


def extract_audio(video: Path, work_dir: Path) -> Path:
    work_dir.mkdir(parents=True, exist_ok=True)
    audio = work_dir / "audio.mp3"
    result = subprocess.run(
        ["ffmpeg", "-y", "-i", str(video), "-vn", "-acodec", "libmp3lame", str(audio)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode or not audio.is_file():
        raise RuntimeError(result.stderr.strip() or "音频提取失败")
    return audio


def transcribe(
    video: Path,
    work_dir: Path,
    root: Path,
    hotwords: dict | None = None,
    *,
    min_coverage: float | None = None,
) -> Path:
    extract_audio(video, work_dir)
    if hotwords:
        (work_dir / "hotwords.json").write_text(
            json.dumps(hotwords, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    script = root / "步骤3-ASR转写.py"
    if not script.is_file():
        script = root / "Python脚本流程" / "步骤3-ASR转写.py"
    spec = importlib.util.spec_from_file_location("live_clip_asr", script)
    if spec is None or spec.loader is None:
        raise RuntimeError("无法加载 ASR 工具")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if min_coverage is not None:
        module.ASR_MIN_COVERAGE = max(0.0, min(1.0, float(min_coverage)))
    if not module.do_asr(str(work_dir)):
        detail = str(getattr(module, "LAST_ASR_ERROR", "") or "").strip()
        raise RuntimeError(f"ASR 转写失败：{detail}" if detail else "ASR 转写失败")
    result = work_dir / "asr_result.json"
    if not result.is_file():
        raise RuntimeError("ASR 未生成结构化结果")
    raw = json.loads(result.read_text(encoding="utf-8"))
    normalized_source = dict(raw)
    # Keep the complete ASR stream.  selection_sentences intentionally omits
    # price/CTA lines, but those lines can occur in the middle of one product
    # explanation and must remain available to the continuous-take selector.
    normalized_source["sentences"] = raw.get("sentences", raw.get("selection_sentences", []))
    v2_path = work_dir / "asr_result_v2.json"
    v2_path.write_text(
        json.dumps(normalize_asr_result(normalized_source, hotwords), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return v2_path
