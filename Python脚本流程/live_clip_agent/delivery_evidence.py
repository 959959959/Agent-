"""Collect deterministic V1 delivery evidence from the final Jianying draft."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from jianying_compat import read_draft_content

from .bgm_library import verify_bgm_mapping
from .review_plan import verify_approved_snapshot


class DraftExportReadinessError(RuntimeError):
    """Raised before export when required packaging tracks are incomplete."""


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _read_best_draft_representation(draft_path: Path) -> tuple[dict[str, Any], str]:
    """Choose the richest readable Jianying mirror after an export.

    Jianying may update ``draft_content.json`` and ``draft_info.json`` at
    slightly different times.  The first readable file is not necessarily the
    final one: it can be a valid but incomplete mirror with no BGM/transition
    tracks.  Prefer the representation containing the agent tracks/evidence,
    while retaining the normal compatibility reader as a fallback.
    """
    candidates: list[tuple[dict[str, Any], str]] = []
    for name in ("draft_content.json", "draft_info.json", "draft_content.json.bak", "template-2.tmp"):
        path = draft_path / name
        value = _read_json(path)
        if value:
            candidates.append((value, str(path)))
    backup_root = draft_path / ".backup"
    if backup_root.is_dir():
        for path in sorted(backup_root.glob("*.load.bak"), key=lambda item: item.stat().st_mtime, reverse=True):
            value = _read_json(path)
            if value:
                candidates.append((value, str(path)))
    if not candidates:
        return read_draft_content(draft_path), str(draft_path)

    def score(value: dict[str, Any]) -> tuple[int, int, int]:
        tracks = value.get("tracks") or []
        names = {str(track.get("name") or "") for track in tracks if isinstance(track, dict)}
        evidence = (value.get("liveclip_evidence") or {}).get("bgm") or {}
        materials = value.get("materials") or {}
        audios = materials.get("audios") or [] if isinstance(materials, dict) else []
        transitions = materials.get("transitions") or [] if isinstance(materials, dict) else []
        # BGM evidence/track is decisive; then prefer richer timeline mirrors.
        return (
            int(bool(evidence)) * 100 + int("__liveclip_bgm__" in names) * 80
            + int("__liveclip_sfx__" in names or "__sfx__" in names) * 15,
            len(tracks) + len(audios) + len(transitions),
            sum(len(track.get("segments") or []) for track in tracks if isinstance(track, dict)),
        )

    return max(candidates, key=lambda item: score(item[0]))


def _read_current_draft_representation(draft_path: Path) -> tuple[dict[str, Any], str]:
    """Read the newest live mirror without falling back to historical backups.

    Export-time evidence may use the richest mirror because Jianying can seal
    one JSON file. Pre-export readiness must instead describe the draft that
    would be exported now; an older rich backup must never hide missing tracks.
    """
    candidates: list[tuple[int, dict[str, Any], str]] = []
    for name in ("draft_content.json", "draft_info.json", "template-2.tmp"):
        path = draft_path / name
        value = _read_json(path)
        if not value:
            continue
        try:
            modified_ns = path.stat().st_mtime_ns
        except OSError:
            modified_ns = 0
        candidates.append((modified_ns, value, str(path)))
    if not candidates:
        return {}, ""
    _, value, source = max(candidates, key=lambda item: item[0])
    return value, source


def _subtitle_evidence(draft: dict[str, Any], draft_dir: Path) -> dict[str, Any]:
    quality = _read_json(draft_dir / "subtitle_quality.json")
    text_segments = sum(
        len(track.get("segments") or [])
        for track in draft.get("tracks", [])
        if track.get("type") == "text"
    )
    subtitle_count = int(quality.get("subtitle_count") or 0)
    passed = bool(quality.get("passed")) and subtitle_count > 0 and text_segments > 0
    return {
        "passed": passed,
        "subtitle_count": subtitle_count,
        "draft_text_segment_count": text_segments,
        "quality": quality,
        "failure_reasons": [] if passed else ["subtitle_evidence_missing_or_invalid"],
    }


def _transition_evidence(draft: dict[str, Any]) -> dict[str, Any]:
    materials = {
        str(item.get("id")): item
        for item in (draft.get("materials") or {}).get("transitions", [])
        if isinstance(item, dict) and item.get("id")
    }
    video_tracks = [
        track for track in draft.get("tracks", [])
        if track.get("type") == "video" and track.get("name") != "__liveclip_flash_black__"
    ]
    video_segments = [
        segment for track in video_tracks for segment in (track.get("segments") or [])
    ]
    applied_ids: set[str] = set()
    for segment in video_segments:
        transition = segment.get("transition") or {}
        if transition.get("id"):
            applied_ids.add(str(transition["id"]))
        for material_id in segment.get("extra_material_refs") or []:
            if str(material_id) in materials:
                applied_ids.add(str(material_id))
    plan = draft.get("liveclip_transition_plan")
    required_count = None
    required_indices: list[int] = []
    if isinstance(plan, dict):
        try:
            required_count = max(0, int(plan.get("required_transition_count", 0) or 0))
        except (TypeError, ValueError):
            required_count = 0
        required_indices = [int(item) for item in (plan.get("required_indices") or [])]
    # Older drafts have no explicit plan; retain the historical evidence rule
    # for them. New drafts are conditional: zero planned product switches is a
    # deliberate waiver, not a failed transition.
    if required_count is None and len(video_segments) <= 1:
        # Backward-compatible inference for drafts produced before Step 8
        # started persisting its transition plan: one visual segment cannot
        # contain a cross-product boundary, so no transition is required.
        required_count = 0
    required = required_count is None or required_count > 0
    passed = (len(applied_ids) >= required_count) if required_count is not None else bool(applied_ids)
    return {
        "passed": passed,
        "required": required,
        "waived": not required,
        "expected_transition_count": required_count,
        "required_indices": required_indices,
        "video_segment_count": len(video_segments),
        "transition_material_count": len(materials),
        "applied_transition_count": len(applied_ids),
        "applied_transition_ids": sorted(applied_ids),
        "failure_reasons": [] if passed else ["transition_not_applied"],
    }


def _flower_evidence(draft: dict[str, Any]) -> dict[str, Any]:
    materials = (draft.get("materials") or {}).get("texts", [])
    flower_material_ids = {
        str(item.get("id"))
        for item in materials
        if isinstance(item, dict)
        and item.get("id")
        and (item.get("text_effect_id") or item.get("text_effect_path"))
    }
    flower_track_count = 0
    flower_segment_count = 0
    for track in draft.get("tracks", []):
        segments = track.get("segments") or []
        count = sum(
            1 for segment in segments
            if str(segment.get("material_id")) in flower_material_ids
        )
        if track.get("name") == "__liveclip_flower__" or count:
            flower_track_count += 1
            flower_segment_count += count or len(segments)
    passed = flower_track_count == 0 and flower_segment_count == 0
    return {
        "passed": passed,
        "flower_track_count": flower_track_count,
        "flower_segment_count": flower_segment_count,
        "flower_material_count": len(flower_material_ids),
        "failure_reasons": [] if passed else ["flower_text_present"],
    }


def _review_evidence(
    snapshot_path: Path, timeline: dict[str, Any]
) -> dict[str, Any]:
    if not snapshot_path.is_file():
        return {
            "passed": False,
            "snapshot_present": False,
            "decision_source": "none",
            "accept_short": False,
            "failure_reasons": ["approved_snapshot_missing"],
        }
    try:
        snapshot = verify_approved_snapshot(snapshot_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return {
            "passed": False,
            "snapshot_present": True,
            "decision_source": "unknown",
            "accept_short": False,
            "failure_reasons": ["approved_snapshot_invalid"],
            "error": str(exc),
        }
    items = snapshot.get("items") or []
    clips = timeline.get("clips") or []
    failures: list[str] = []
    if len(items) != len(clips):
        failures.append("approved_unit_count_changed")
    for item, clip in zip(items, clips):
        candidate_id = str((clip.get("evidence") or {}).get("candidate_id") or "")
        if candidate_id != str(item.get("item_id") or ""):
            failures.append("approved_unit_order_changed")
        if (
            int(clip.get("source_start_ms", -1)) < int(item.get("src_start_ms", 0))
            or int(clip.get("source_end_ms", -1)) > int(item.get("src_end_ms", 0))
        ):
            failures.append("approved_boundary_expanded")
    return {
        "passed": not failures,
        "snapshot_present": True,
        "decision_source": str(snapshot.get("decision_source") or "human"),
        "decision": str(snapshot.get("decision") or "HUMAN_APPROVED"),
        "snapshot_sha256": snapshot.get("snapshot_sha256"),
        "accept_short": bool(snapshot.get("accept_short")),
        "approved_total_duration_ms": snapshot.get("total_duration_ms"),
        "approved_item_count": len(items),
        "timeline_item_count": len(clips),
        "failure_reasons": sorted(set(failures)),
    }


def _product_evidence(draft_dir: Path, review: dict[str, Any]) -> dict[str, Any]:
    product = _read_json(draft_dir / "step6_product_match.json")
    visual = _read_json(draft_dir / "step6_visual_quality.json")
    decision = str(product.get("decision") or "").strip().upper()
    product_passed = decision == "PASS" or (decision == "REVIEW" and review.get("passed"))
    visual_passed = bool(visual.get("passed")) or bool(
        decision == "REVIEW"
        and review.get("passed")
        and visual.get("selected_display_ranges")
        and visual.get("valid_display_intervals_ms")
    )
    failures: list[str] = []
    if not product_passed:
        failures.append("product_identity_not_approved")
    if not visual_passed:
        failures.append("valid_product_display_not_verified")
    return {
        "passed": not failures,
        "decision": decision,
        "human_review_resolved_unknown_identity": bool(
            decision == "REVIEW" and review.get("passed")
        ),
        "visual_quality_passed": visual_passed,
        "expected_product_ids": product.get("expected_product_ids") or [],
        "visible_verified_product_ids": product.get("visible_verified_product_ids") or [],
        "detail_warnings": product.get("detail_warnings") or [],
        "failure_reasons": failures,
    }


def collect_delivery_evidence(
    draft_dir: str | Path,
    task_work_dir: str | Path,
    timeline: dict[str, Any],
    *,
    prefer_current: bool = False,
) -> dict[str, Any]:
    draft_path = Path(draft_dir).resolve()
    work_path = Path(task_work_dir).resolve()
    # Jianying 8.9 seals ``draft_content.json`` after the editor/exporter
    # touches a project.  The readable representation then lives in
    # ``draft_info.json`` (or a retained backup).  Reading only the primary
    # file made every track look absent and falsely failed subtitle/BGM/
    # transition delivery gates after a successful export.
    try:
        if prefer_current:
            draft, draft_source = _read_current_draft_representation(draft_path)
        else:
            draft, draft_source = _read_best_draft_representation(draft_path)
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError):
        draft = {}
        draft_source = ""
    policy_snapshot = work_path / "plan_decision.snapshot.json"
    human_snapshot = work_path / "approved_plan.snapshot.json"
    review = _review_evidence(
        policy_snapshot if policy_snapshot.is_file() else human_snapshot,
        timeline,
    )
    try:
        bgm = verify_bgm_mapping(draft, draft_path)
    except (OSError, ValueError, TypeError) as exc:
        bgm = {"verified": False, "failures": ["bgm_evidence_error"], "error": str(exc)}
    evidence = {
        "schema_version": 1,
        "subtitle": _subtitle_evidence(draft, draft_path),
        "bgm": {
            "passed": bool(bgm.get("verified")),
            **bgm,
            "failure_reasons": list(bgm.get("failures") or []),
        },
        "transition": _transition_evidence(draft),
        "flower_text": _flower_evidence(draft),
        "human_review": review,
        "product_display": _product_evidence(draft_path, review),
        "draft_source": draft_source,
    }
    evidence["passed"] = all(
        bool(evidence[key].get("passed"))
        for key in (
            "subtitle", "bgm", "transition", "flower_text",
            "human_review", "product_display",
        )
    )
    output = work_path / "delivery_evidence.json"
    output.write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
    return evidence


def require_draft_export_readiness(
    draft_dir: str | Path,
    task_work_dir: str | Path,
    timeline: dict[str, Any],
    skill: dict[str, Any],
) -> dict[str, Any]:
    """Block the export click until all required packaging evidence exists."""
    evidence = collect_delivery_evidence(
        draft_dir, task_work_dir, timeline, prefer_current=True
    )
    quality_policy = skill.get("quality_gates") or {}
    required = quality_policy.get("required_delivery_evidence")
    if not isinstance(required, list) or not required:
        required = quality_policy.get("required_packaging_evidence")
    if not isinstance(required, list) or not required:
        packaging = skill.get("packaging_rules") or {}
        required = packaging.get("required_features") if isinstance(packaging, dict) else []
    required = list(dict.fromkeys(str(item) for item in (required or []) if str(item)))
    failures: list[dict[str, Any]] = []
    for feature in required:
        item = evidence.get(feature)
        if (
            feature == "transition"
            and isinstance(item, dict)
            and item.get("required") is False
        ):
            continue
        if not isinstance(item, dict) or not bool(item.get("passed")):
            failures.append({
                "feature": feature,
                "failure_reasons": list((item or {}).get("failure_reasons") or [])
                if isinstance(item, dict) else ["missing_evidence"],
            })
    readiness = {
        "schema_version": 1,
        "passed": not failures,
        "required": required,
        "failures": failures,
        "draft": str(Path(draft_dir).resolve()),
        "draft_source": evidence.get("draft_source"),
    }
    work_path = Path(task_work_dir).resolve()
    (work_path / "export_readiness.json").write_text(
        json.dumps(readiness, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if failures:
        failed_names = "、".join(item["feature"] for item in failures)
        raise DraftExportReadinessError(
            f"导出前草稿完整性门禁失败：缺少或无效的 {failed_names}；已阻止半成品导出。"
        )
    return evidence
