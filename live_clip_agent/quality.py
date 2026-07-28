"""正式目录前的机器质量门禁。"""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Callable

from .timeline import validate_timeline


@dataclass(frozen=True)
class GateResult:
    gate: str
    passed: bool
    message: str
    details: dict[str, Any]


def probe_media(path: Path) -> dict[str, Any]:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration,size:stream=index,codec_type,codec_name,width,height,r_frame_rate,duration",
        "-of",
        "json",
        str(path),
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=60)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or "ffprobe 失败")
    return json.loads(result.stdout)


def run_quality_gates(
    output: str | Path,
    timeline: dict[str, Any],
    skill: dict[str, Any],
    probe: Callable[[Path], dict[str, Any]] = probe_media,
) -> dict[str, Any]:
    target = Path(output).expanduser().resolve()
    results: list[GateResult] = []
    try:
        validate_timeline(timeline)
        results.append(GateResult("traceability", True, "时间线可追溯且无同源重叠", {}))
    except Exception as exc:
        results.append(GateResult("traceability", False, str(exc), {}))

    duration_seconds = timeline.get("duration_ms", 0) / 1000
    limits = skill["duration"]
    duration_ok = limits["min_seconds"] <= duration_seconds <= limits["max_seconds"]
    results.append(
        GateResult(
            "content_duration",
            duration_ok,
            "成片时长符合 Skill" if duration_ok else "成片时长超出 Skill 范围",
            {"actual_seconds": duration_seconds, "limits": limits},
        )
    )

    required = {item["label"] for item in skill["categories"] if item.get("required")}
    present = {clip.get("category") for clip in timeline.get("clips", [])}
    category_labels = {item.get("id"): item.get("label") for item in skill["categories"]}
    for clip in timeline.get("clips", []):
        present.update(category_labels.get(category_id) for category_id in (clip.get("structure") or []))
    present.discard(None)
    missing = sorted(required - present)
    results.append(
        GateResult(
            "required_structure",
            not missing,
            "必需内容结构完整" if not missing else f"缺少必需分类：{', '.join(missing)}",
            {"required": sorted(required), "present": sorted(str(item) for item in present)},
        )
    )

    if not target.is_file() or target.stat().st_size == 0:
        results.append(GateResult("technical_media", False, "导出文件不存在或为空", {"path": str(target)}))
    else:
        try:
            media = probe(target)
            streams = media.get("streams", [])
            video_streams = [item for item in streams if item.get("codec_type") == "video"]
            audio_streams = [item for item in streams if item.get("codec_type") == "audio"]
            media_duration = float(media.get("format", {}).get("duration") or 0)
            tolerance = float(skill.get("quality_gates", {}).get("duration_tolerance_seconds", 0.5))
            passed = bool(video_streams and audio_streams) and abs(media_duration - duration_seconds) <= tolerance
            results.append(
                GateResult(
                    "technical_media",
                    passed,
                    "媒体可解码且音视频轨完整" if passed else "媒体轨道或时长不符合要求",
                    {
                        "media_duration_seconds": media_duration,
                        "timeline_duration_seconds": duration_seconds,
                        "video_streams": len(video_streams),
                        "audio_streams": len(audio_streams),
                        "tolerance_seconds": tolerance,
                    },
                )
            )
        except Exception as exc:
            results.append(GateResult("technical_media", False, f"媒体探测失败：{exc}", {}))

    quality_policy = skill.get("quality_gates", {}) if isinstance(skill.get("quality_gates"), dict) else {}
    # These gates are evidence-driven and never replace a failed technical/content gate.
    clips = timeline.get("clips", []) if isinstance(timeline.get("clips"), list) else []
    subtitle_count = sum(1 for clip in clips if clip.get("subtitle") or clip.get("text"))
    results.append(GateResult(
        "subtitle_coverage",
        not quality_policy.get("require_subtitle_coverage", False) or subtitle_count >= len(clips),
        "字幕覆盖证据完整" if subtitle_count >= len(clips) else "存在缺少字幕证据的片段",
        {"clips": len(clips), "subtitle_evidence": subtitle_count},
    ))
    source_ranges = [
        (int(clip.get("source_start_ms", 0)), int(clip.get("source_end_ms", 0)))
        for clip in clips
        if clip.get("source_start_ms") is not None and clip.get("source_end_ms") is not None
    ]
    duplicate_sources = len(source_ranges) - len(set(source_ranges))
    results.append(GateResult(
        "source_uniqueness",
        not quality_policy.get("require_source_uniqueness", False) or duplicate_sources == 0,
        "来源片段唯一" if duplicate_sources == 0 else "存在重复来源片段",
        {"duplicate_ranges": duplicate_sources},
    ))

    confidence_values = [
        float(clip["subtitle_confidence"])
        for clip in clips if clip.get("subtitle_confidence") is not None
    ]
    minimum_confidence = float(quality_policy.get("min_subtitle_confidence", 0.0))
    average_confidence = sum(confidence_values) / len(confidence_values) if confidence_values else None
    confidence_ok = (
        not quality_policy.get("require_subtitle_confidence", False)
        or (average_confidence is not None and average_confidence >= minimum_confidence)
    )
    results.append(GateResult(
        "subtitle_confidence",
        confidence_ok,
        "字幕置信度达标" if confidence_ok else "字幕置信度证据缺失或低于阈值",
        {"average": average_confidence, "minimum": minimum_confidence, "measured_clips": len(confidence_values)},
    ))

    risk_flags = sorted({str(flag) for clip in clips for flag in (clip.get("risk_flags") or [])})
    number_risks = [flag for flag in risk_flags if flag in {"unverified_number_or_price", "price_ocr_mismatch"}]
    number_ok = not quality_policy.get("require_verified_numbers", False) or not number_risks
    results.append(GateResult(
        "subtitle_numbers",
        number_ok,
        "金额、折扣和型号已通过证据检查" if number_ok else "存在未复核的金额、折扣或型号",
        {"risk_flags": number_risks},
    ))

    visual_scores = [float(clip["visual_score"]) for clip in clips if clip.get("visual_score") is not None]
    minimum_visual = float(quality_policy.get("min_visual_score", 0.0))
    average_visual = sum(visual_scores) / len(visual_scores) if visual_scores else None
    visual_ok = (
        not quality_policy.get("require_visual_evidence", False)
        or (average_visual is not None and average_visual >= minimum_visual and "no_product_visual" not in risk_flags)
    )
    results.append(GateResult(
        "visual_match",
        visual_ok,
        "商品画面与内容证据匹配" if visual_ok else "商品画面证据不足或不匹配",
        {"average": average_visual, "minimum": minimum_visual, "risk_flags": risk_flags},
    ))

    product_ok = not quality_policy.get("require_product_consistency", False) or not (
        {"multiple_products", "product_mismatch", "price_ocr_mismatch"} & set(risk_flags)
    )
    results.append(GateResult(
        "product_consistency",
        product_ok,
        "商品与口播一致" if product_ok else "候选片段存在商品或价格不一致风险",
        {"risk_flags": risk_flags},
    ))
    report = {
        "schema_version": 1,
        "passed": all(item.passed for item in results),
        "output": str(target),
        "gates": [asdict(item) for item in results],
        "policy": quality_policy,
    }
    return report


def promote_output(output: str | Path, report: dict[str, Any], official_dir: Path, failed_dir: Path) -> Path:
    source = Path(output).resolve()
    destination_dir = official_dir if report.get("passed") else failed_dir
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / source.name
    if source.is_file() and source != destination:
        shutil.copy2(source, destination)
    report_path = destination_dir / f"{source.stem}.quality.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return destination
