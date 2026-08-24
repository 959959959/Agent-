"""正式目录前的机器质量门禁。"""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Callable

from .timeline import validate_timeline
from .learning_strategy import score_timeline_against_strategy


def _append_strategy_gate(report: dict[str, Any], quality_policy: dict[str, Any]) -> None:
    """Turn the reference-fit score into a hard production gate when configured."""
    comparison = report.get("strategy_comparison")
    if not isinstance(comparison, dict):
        return
    selected = comparison.get("selected") or {}
    score = selected.get("score")
    minimum = quality_policy.get("strategy_score_min")
    if score is None or minimum is None:
        return
    try:
        score_value = float(score)
        minimum_value = float(minimum)
    except (TypeError, ValueError):
        return
    passed = score_value >= minimum_value
    report["gates"].append(asdict(GateResult(
        "strategy_fit",
        passed,
        "对标策略评分达到门槛" if passed else "对标策略评分低于成片质量门槛",
        {
            "score": round(score_value, 4),
            "minimum": round(minimum_value, 4),
            "selected_mode": comparison.get("selected_mode", "baseline"),
            "strategy_id": comparison.get("strategy_id"),
        },
    )))


def _append_delivery_gate(report: dict[str, Any], quality_policy: dict[str, Any], skill: dict[str, Any]) -> None:
    """Promote required delivery evidence failures into the top-level gate."""
    delivery = report.get("delivery_evidence")
    if not isinstance(delivery, dict) or not delivery:
        return
    required = quality_policy.get("required_delivery_evidence")
    if not isinstance(required, list) or not required:
        packaging = skill.get("packaging", {}) if isinstance(skill, dict) else {}
        required = packaging.get("required_features") if isinstance(packaging, dict) else []
    required = [str(item) for item in (required or []) if str(item).strip()]
    if quality_policy.get("require_human_review") and "human_review" not in required:
        required.append("human_review")
    if quality_policy.get("require_product_identity") or quality_policy.get("require_valid_product_display"):
        if "product_display" not in required:
            required.append("product_display")
    required = list(dict.fromkeys(required))
    if not required:
        return
    failed = []
    for feature in required:
        evidence = delivery.get(feature)
        # Transition is conditional: Step 8 intentionally waives it when the
        # visual plan contains no cross-product switch.  Keep that decision
        # auditable without turning a valid same-product cut into a failure.
        if (
            feature == "transition"
            and isinstance(evidence, dict)
            and evidence.get("required") is False
        ):
            continue
        if not isinstance(evidence, dict) or not bool(evidence.get("passed")):
            failed.append({
                "feature": feature,
                "failure_reasons": list((evidence or {}).get("failure_reasons") or [])
                if isinstance(evidence, dict) else ["missing_evidence"],
            })
    report["gates"].append(asdict(GateResult(
        "delivery_evidence",
        not failed,
        "交付证据全部通过" if not failed else "字幕、BGM、转场或商品展示等交付证据未通过",
        {
            "required": required,
            "failed": failed,
            "evidence": {feature: delivery.get(feature) for feature in required},
        },
    )))


def _refresh_report_status(report: dict[str, Any]) -> None:
    report["passed"] = all(bool(item.get("passed")) for item in report.get("gates", []))
    if "status" in report:
        report["status"] = "passed" if report["passed"] else "failed"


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


def _run_minimum_viability_gates(
    target: Path,
    timeline: dict[str, Any],
    skill: dict[str, Any],
    quality_policy: dict[str, Any],
    probe: Callable[[Path], dict[str, Any]],
    delivery_evidence: dict[str, Any] | None,
) -> dict[str, Any]:
    results: list[GateResult] = []
    minimum_seconds = float((skill.get("duration") or {}).get("min_seconds", 8))
    timeline_seconds = float(timeline.get("duration_ms", 0) or 0) / 1000
    clips = timeline.get("clips", []) if isinstance(timeline.get("clips"), list) else []
    has_verified_product_content = any(
        str(clip.get("category_id") or "") == "product_demo"
        or "product_demo" in {str(value) for value in (clip.get("structure") or [])}
        or str(clip.get("category") or "") in {"展示衣服", "商品讲解", "商品细节", "product"}
        for clip in clips
    )
    degraded_short = bool(0 < timeline_seconds < minimum_seconds and has_verified_product_content)
    duration_ok = timeline_seconds >= minimum_seconds or degraded_short
    results.append(GateResult(
        "content_duration",
        duration_ok,
        (
            "素材有效但不足最低时长，按短片降级交付"
            if degraded_short else
            "成片时长不低于最低要求" if duration_ok else "成片时长低于最低要求"
        ),
        {
            "actual_seconds": timeline_seconds,
            "minimum_seconds": minimum_seconds,
            "minimum_viability_only": True,
            "degraded_short": degraded_short,
            "degradation_reason": "source_material_duration_insufficient" if degraded_short else None,
            "verified_product_content": has_verified_product_content,
        },
    ))
    if not target.is_file() or target.stat().st_size == 0:
        results.append(GateResult(
            "technical_media",
            False,
            "导出文件不存在或为空",
            {"path": str(target), "minimum_viability_only": True},
        ))
    else:
        try:
            media = probe(target)
            streams = media.get("streams", [])
            video_streams = [item for item in streams if item.get("codec_type") == "video"]
            audio_streams = [item for item in streams if item.get("codec_type") == "audio"]
            media_duration = float(media.get("format", {}).get("duration") or 0)
            failures: list[str] = []
            if not video_streams:
                failures.append("missing_video_stream")
            if not audio_streams:
                failures.append("missing_audio_stream")
            if media_duration < minimum_seconds and not degraded_short:
                failures.append("media_duration_below_minimum")
            results.append(GateResult(
                "technical_media",
                not failures,
                "导出文件非空，且音视频轨完整" if not failures else "导出文件不满足最低媒体要求",
                {
                    "media_duration_seconds": media_duration,
                    "minimum_seconds": minimum_seconds,
                    "video_streams": len(video_streams),
                    "audio_streams": len(audio_streams),
                    "failure_reasons": failures,
                    "minimum_viability_only": True,
                },
            ))
        except Exception as exc:
            results.append(GateResult("technical_media", False, f"媒体探测失败：{exc}", {}))
    report = {
        "schema_version": 1,
        "passed": all(item.passed for item in results),
        "status": "passed_degraded" if degraded_short and all(item.passed for item in results) else (
            "passed" if all(item.passed for item in results) else "failed"
        ),
        "warnings": ["source_material_duration_insufficient"] if degraded_short else [],
        "output": str(target),
        "gates": [asdict(item) for item in results],
        "policy": quality_policy,
        "delivery_evidence": delivery_evidence if isinstance(delivery_evidence, dict) else {},
    }
    learning_strategy = skill.get("learning_strategy") if isinstance(skill, dict) else None
    if isinstance(learning_strategy, dict):
        active = learning_strategy.get("active") or {}
        selected = learning_strategy.get("selected") or active
        candidate = learning_strategy.get("candidate") or selected
        selected_result = score_timeline_against_strategy(timeline, report, selected.get("profile") or {})
        baseline_result = score_timeline_against_strategy(timeline, report, active.get("profile") or {})
        candidate_result = score_timeline_against_strategy(timeline, report, candidate.get("profile") or {})
        report["strategy_comparison"] = {
            "strategy_id": selected.get("strategy_id"),
            "active_strategy_id": active.get("strategy_id"),
            "candidate_strategy_id": candidate.get("strategy_id"),
            "selected_mode": learning_strategy.get("selected_mode", "baseline"),
            "selected": selected_result,
            "baseline": baseline_result,
            "candidate": candidate_result,
            "delta": round(selected_result["score"] - baseline_result["score"], 4),
        }
    _append_delivery_gate(report, quality_policy, skill)
    _append_strategy_gate(report, quality_policy)
    _refresh_report_status(report)
    return report


def run_quality_gates(
    output: str | Path,
    timeline: dict[str, Any],
    skill: dict[str, Any],
    probe: Callable[[Path], dict[str, Any]] = probe_media,
    edit_spec: dict[str, Any] | None = None,
    delivery_evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    target = Path(output).expanduser().resolve()
    results: list[GateResult] = []
    quality_policy = skill.get("quality_gates", {}) if isinstance(skill.get("quality_gates"), dict) else {}
    if quality_policy.get("minimum_viability_only", False):
        return _run_minimum_viability_gates(
            target, timeline, skill, quality_policy, probe, delivery_evidence
        )
    try:
        validate_timeline(timeline)
        results.append(GateResult("traceability", True, "时间线可追溯且无同源重叠", {}))
    except Exception as exc:
        results.append(GateResult("traceability", False, str(exc), {}))

    duration_seconds = timeline.get("duration_ms", 0) / 1000
    limits = skill["duration"]
    duration_policy = limits if isinstance(limits, dict) else {}
    required_for_duration = {item["label"] for item in skill["categories"] if item.get("required")}
    present_for_duration = {clip.get("category") for clip in timeline.get("clips", [])}
    category_labels_for_duration = {item.get("id"): item.get("label") for item in skill["categories"]}
    for clip in timeline.get("clips", []):
        present_for_duration.update(
            category_labels_for_duration.get(category_id)
            for category_id in (clip.get("structure") or [])
        )
        present_for_duration.update(clip.get("roles") or [])
    present_for_duration.discard(None)
    required_content_complete = not (required_for_duration - present_for_duration)
    allow_short = bool(duration_policy.get("allow_short_when_required_content_complete", False))
    short_min_seconds = float(duration_policy.get("short_min_seconds", 1.0))
    normal_duration_ok = limits["min_seconds"] <= duration_seconds <= limits["max_seconds"]
    flexible_short_ok = (
        allow_short
        and duration_seconds < limits["min_seconds"]
        and duration_seconds >= short_min_seconds
        and required_content_complete
    )
    review_delivery = (
        delivery_evidence.get("human_review", {})
        if isinstance(delivery_evidence, dict)
        else {}
    )
    approved_short_ok = bool(
        allow_short
        and review_delivery.get("passed")
        and review_delivery.get("accept_short")
        and 0 < duration_seconds < limits["min_seconds"]
        and duration_seconds <= limits["max_seconds"]
    )
    duration_ok = normal_duration_ok or flexible_short_ok or approved_short_ok
    results.append(
        GateResult(
            "content_duration",
            duration_ok,
            "成片时长符合 Skill" if duration_ok else "成片时长超出 Skill 范围",
            {
                "actual_seconds": duration_seconds,
                "limits": limits,
                "normal_duration_ok": normal_duration_ok,
                "flexible_short_ok": flexible_short_ok,
                "human_approved_short_ok": approved_short_ok,
                "required_content_complete": required_content_complete,
                "short_min_seconds": short_min_seconds,
            },
        )
    )

    required = {item["label"] for item in skill["categories"] if item.get("required")}
    present = {clip.get("category") for clip in timeline.get("clips", [])}
    category_labels = {item.get("id"): item.get("label") for item in skill["categories"]}
    for clip in timeline.get("clips", []):
        present.update(category_labels.get(category_id) for category_id in (clip.get("structure") or []))
        present.update(clip.get("roles") or [])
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

    quality_policy = skill.get("quality_gates", {}) if isinstance(skill.get("quality_gates"), dict) else {}
    if not target.is_file() or target.stat().st_size == 0:
        results.append(GateResult("technical_media", False, "导出文件不存在或为空", {"path": str(target)}))
    else:
        try:
            media = probe(target)
            streams = media.get("streams", [])
            video_streams = [item for item in streams if item.get("codec_type") == "video"]
            audio_streams = [item for item in streams if item.get("codec_type") == "audio"]
            media_duration = float(media.get("format", {}).get("duration") or 0)
            quality_gates = skill.get("quality_gates", {})
            tolerance = float(quality_gates.get("duration_tolerance_seconds", 0.5))
            # Short-form exports commonly carry a small container/codec tail
            # after the Jianying timeline ends.  For the requested 10–30 s
            # delivery range, allow the configured relaxed tolerance while
            # keeping the original strict threshold outside that range.
            relaxed_tolerance = quality_gates.get("duration_tolerance_seconds_10_30")
            if (
                relaxed_tolerance is not None
                and 10.0 <= duration_seconds <= 30.0
            ):
                tolerance = max(tolerance, float(relaxed_tolerance))
            duration_delta = media_duration - duration_seconds
            failure_reasons: list[str] = []
            if not video_streams:
                failure_reasons.append("missing_video_stream")
            if not audio_streams:
                failure_reasons.append("missing_audio_stream")
            if media_duration <= 0:
                failure_reasons.append("invalid_media_duration")
            if abs(duration_delta) > tolerance:
                failure_reasons.append("duration_mismatch")
            vertical_details = []
            for stream in video_streams:
                width = int(stream.get("width") or 0)
                height = int(stream.get("height") or 0)
                vertical_details.append({"width": width, "height": height})
                if quality_policy.get("require_vertical_video", False) and not (
                    width > 0 and height > width
                ):
                    failure_reasons.append("video_not_vertical")
            passed = not failure_reasons
            results.append(
                GateResult(
                    "technical_media",
                    passed,
                    "媒体可解码且音视频轨完整" if passed else "媒体轨道或时长不符合要求",
                    {
                        "media_duration_seconds": media_duration,
                        "timeline_duration_seconds": duration_seconds,
                        "duration_delta_seconds": duration_delta,
                        "video_streams": len(video_streams),
                        "audio_streams": len(audio_streams),
                        "tolerance_seconds": tolerance,
                        "video_dimensions": vertical_details,
                        "failure_reasons": failure_reasons,
                        "stream_summary": [
                            {
                                "index": item.get("index"),
                                "codec_type": item.get("codec_type"),
                                "codec_name": item.get("codec_name"),
                                "duration": item.get("duration"),
                            }
                            for item in streams
                        ],
                    },
                )
            )
        except Exception as exc:
            results.append(GateResult("technical_media", False, f"媒体探测失败：{exc}", {}))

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
    exact_duplicate_sources = len(source_ranges) - len(set(source_ranges))
    overlapping_sources = sum(
        1
        for index, left in enumerate(source_ranges)
        for right in source_ranges[index + 1:]
        if left != right and left[0] < right[1] and right[0] < left[1]
    )
    duplicate_sources = exact_duplicate_sources + overlapping_sources
    results.append(GateResult(
        "source_uniqueness",
        not quality_policy.get("require_source_uniqueness", False) or duplicate_sources == 0,
        "来源片段唯一" if duplicate_sources == 0 else "存在重复来源片段",
        {
            "duplicate_ranges": duplicate_sources,
            "exact_duplicate_ranges": exact_duplicate_sources,
            "overlapping_ranges": overlapping_sources,
        },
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
    results.append(_human_review_boundary_gate(timeline, edit_spec))
    delivery = delivery_evidence if isinstance(delivery_evidence, dict) else {}
    required_packaging = set(quality_policy.get("required_packaging_evidence") or [])
    packaging_failures = sorted(
        feature
        for feature in required_packaging
        if not bool((delivery.get(feature) or {}).get("passed"))
    )
    results.append(GateResult(
        "required_packaging",
        not packaging_failures,
        "Required packaging evidence is complete" if not packaging_failures
        else "Required packaging evidence is missing or invalid",
        {
            "required": sorted(required_packaging),
            "failed": packaging_failures,
            "failure_reasons": [
                f"missing_or_invalid_{feature}" for feature in packaging_failures
            ],
            "evidence": {feature: delivery.get(feature) for feature in sorted(required_packaging)},
        },
    ))
    flower_required = bool(quality_policy.get("forbid_flower_text", False))
    flower_evidence = delivery.get("flower_text") or {}
    flower_ok = not flower_required or bool(flower_evidence.get("passed"))
    results.append(GateResult(
        "flower_text_disabled",
        flower_ok,
        "Flower text is absent" if flower_ok else "Flower text remains in the final draft",
        dict(flower_evidence),
    ))
    review_required = bool(quality_policy.get("require_human_review", False))
    review_ok = not review_required or (
        bool(review_delivery.get("passed"))
        and str(review_delivery.get("decision_source") or "human") == "human"
    )
    results.append(GateResult(
        "human_review_snapshot",
        review_ok,
        "Decision snapshot is valid" if review_ok
        else "Decision snapshot is missing, invalid, or not permitted by the review policy",
        dict(review_delivery),
    ))
    product_required = bool(
        quality_policy.get("require_product_identity", False)
        or quality_policy.get("require_valid_product_display", False)
    )
    product_delivery = delivery.get("product_display") or {}
    product_delivery_ok = not product_required or bool(product_delivery.get("passed"))
    results.append(GateResult(
        "product_display_evidence",
        product_delivery_ok,
        "Product identity and display evidence are approved" if product_delivery_ok
        else "Product identity or valid display evidence did not pass",
        dict(product_delivery),
    ))
    report = {
        "schema_version": 1,
        "passed": all(item.passed for item in results),
        "output": str(target),
        "gates": [asdict(item) for item in results],
        "policy": quality_policy,
        "delivery_evidence": delivery,
    }
    learning_strategy = skill.get("learning_strategy") if isinstance(skill, dict) else None
    if isinstance(learning_strategy, dict):
        active = learning_strategy.get("active") or {}
        selected = learning_strategy.get("selected") or active
        candidate = learning_strategy.get("candidate") or selected
        selected_result = score_timeline_against_strategy(
            timeline, report, selected.get("profile") or {}
        )
        baseline_result = score_timeline_against_strategy(
            timeline, report, active.get("profile") or {}
        )
        candidate_result = score_timeline_against_strategy(
            timeline, report, candidate.get("profile") or {}
        )
        report["strategy_comparison"] = {
            "strategy_id": selected.get("strategy_id"),
            "active_strategy_id": active.get("strategy_id"),
            "candidate_strategy_id": candidate.get("strategy_id"),
            "selected_mode": learning_strategy.get("selected_mode", "baseline"),
            "selected": selected_result,
            "baseline": baseline_result,
            "candidate": candidate_result,
            "delta": round(selected_result["score"] - baseline_result["score"], 4),
        }
    _append_delivery_gate(report, quality_policy, skill)
    _append_strategy_gate(report, quality_policy)
    _refresh_report_status(report)
    return report


def _human_review_boundary_gate(
    timeline: dict[str, Any], edit_spec: dict[str, Any] | None,
) -> GateResult:
    constraints = (edit_spec or {}).get("human_review_constraints", {})
    if not isinstance(constraints, dict) or not constraints:
        return GateResult("human_review_boundary", True, "无人工审核边界要求", {})
    clips = timeline.get("clips", []) if isinstance(timeline.get("clips"), list) else []
    actual_start = min((int(clip.get("source_start_ms", 0)) for clip in clips), default=None)
    actual_end = max((int(clip.get("source_end_ms", 0)) for clip in clips), default=None)
    tolerance = int(constraints.get("boundary_tolerance_ms", 120) or 120)
    evidence_start, evidence_end = _timeline_human_review_bounds(timeline)
    expected_start = constraints.get("resolved_start_ms")
    if expected_start is None:
        expected_start = evidence_start
    if expected_start is None and not constraints.get("start_phrase"):
        expected_start = constraints.get("requested_start_ms")
    expected_end = constraints.get("resolved_end_ms")
    if expected_end is None:
        expected_end = evidence_end
    if expected_end is None and not constraints.get("end_phrase"):
        expected_end = constraints.get("requested_end_ms")
    checks: dict[str, Any] = {
        "expected_start_ms": expected_start,
        "actual_start_ms": actual_start,
        "expected_end_ms": expected_end,
        "actual_end_ms": actual_end,
        "tolerance_ms": tolerance,
        "start_phrase": constraints.get("start_phrase", ""),
        "end_phrase": constraints.get("end_phrase", ""),
        "timeline_evidence_start_ms": evidence_start,
        "timeline_evidence_end_ms": evidence_end,
    }
    start_ok = expected_start is None or (
        actual_start is not None and abs(actual_start - int(expected_start)) <= tolerance
    )
    end_ok = expected_end is None or (
        actual_end is not None and abs(actual_end - int(expected_end)) <= tolerance
    )
    phrase_resolution_ok = not constraints.get("start_phrase") or expected_start is not None
    phrase_resolution_ok = phrase_resolution_ok and (
        not constraints.get("end_phrase") or expected_end is not None
    )
    passed = bool(start_ok and end_ok and phrase_resolution_ok)
    failures = []
    if constraints.get("start_phrase") and expected_start is None:
        failures.append("start phrase not found")
    if constraints.get("end_phrase") and expected_end is None:
        failures.append("end phrase not found")
    if not start_ok:
        failures.append("start timestamp mismatch")
    if not end_ok:
        failures.append("end timestamp mismatch")
    checks["failure_reasons"] = failures
    message = "人工审核边界已按要求执行" if passed else (
        "人工审核边界未按要求执行: " + "; ".join(failures)
    )
    return GateResult("human_review_boundary", passed, message, checks)


def _timeline_human_review_bounds(timeline: dict[str, Any]) -> tuple[int | None, int | None]:
    """Read resolved reviewer bounds persisted by candidate generation."""
    starts: list[int] = []
    ends: list[int] = []
    for clip in timeline.get("clips", []) if isinstance(timeline.get("clips"), list) else []:
        evidence = clip.get("evidence") if isinstance(clip, dict) else None
        boundary = evidence.get("boundary_evidence") if isinstance(evidence, dict) else None
        constraints = boundary.get("human_review_constraints") if isinstance(boundary, dict) else None
        if not isinstance(constraints, dict):
            continue
        start = _optional_int(constraints.get("resolved_start_ms"))
        end = _optional_int(constraints.get("resolved_end_ms"))
        if start is not None:
            starts.append(start)
        if end is not None:
            ends.append(end)
    return (min(starts) if starts else None, max(ends) if ends else None)


def _optional_int(value: Any) -> int | None:
    try:
        return None if value in (None, "") else int(value)
    except (TypeError, ValueError):
        return None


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
