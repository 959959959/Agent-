"""V1 real-material acceptance inventory and metric aggregation.

The acceptance report deliberately separates deterministic delivery evidence
from human labels.  Missing human evidence is UNKNOWN, never an implicit pass.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable


MEDIA_SUFFIXES = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
FORMAL_V1_GATES = {
    "technical_media",
    "content_duration",
    "required_packaging",
    "flower_text_disabled",
    "human_review_snapshot",
    "product_display_evidence",
}
SCENARIO_TARGETS = {
    "single_product": 10,
    "top_skirt": 6,
    "top_pants": 6,
    "three_item_outfit": 3,
    "content_insufficient": 2,
    "repeat_or_product_switch": 3,
}
FIRST_PLAN_RATINGS = {"direct", "minor", "major", "unusable"}


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _parse_time(value: Any) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None


def _elapsed_seconds(start: Any, end: Any) -> float | None:
    left, right = _parse_time(start), _parse_time(end)
    if left is None or right is None:
        return None
    value = (right - left).total_seconds()
    return round(value, 3) if value >= 0 else None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_for_task(task_dir: Path, state: dict[str, Any]) -> tuple[str, str]:
    source = state.get("source") if isinstance(state.get("source"), dict) else {}
    source_hash = str(source.get("sha256") or "").strip().lower()
    source_path = str(source.get("path") or "")
    candidates = [
        path for path in (task_dir / "input").glob("*")
        if path.is_file() and path.suffix.lower() in MEDIA_SUFFIXES
    ]
    staged = candidates[0] if candidates else None
    if staged is not None:
        source_path = str(staged.resolve())
        if not source_hash:
            source_hash = _sha256(staged)
    if not source_hash:
        source_hash = f"unknown:{task_dir.name}"
    return source_hash, source_path


def _gate_map(quality: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(item.get("gate")): item
        for item in quality.get("gates", [])
        if isinstance(item, dict) and item.get("gate")
    }


def _gate_passed(gates: dict[str, dict[str, Any]], name: str) -> bool | None:
    gate = gates.get(name)
    return bool(gate.get("passed")) if gate is not None else None


def _duration(gates: dict[str, dict[str, Any]], delivery: dict[str, Any]) -> float | None:
    details = (gates.get("content_duration") or {}).get("details") or {}
    value = details.get("actual_seconds")
    if value is None:
        approved = (delivery.get("human_review") or {}).get("approved_total_duration_ms")
        value = float(approved) / 1000 if approved is not None else None
    try:
        return round(float(value), 3) if value is not None else None
    except (TypeError, ValueError):
        return None


def _review_changes(plan: dict[str, Any], snapshot: dict[str, Any]) -> dict[str, Any]:
    if not plan or not snapshot:
        return {
            "available": False,
            "confirmation_seconds": None,
            "operation_count": None,
            "derived_rating": None,
        }
    originals = {
        str(item.get("item_id")): item
        for item in plan.get("items", []) if isinstance(item, dict)
    }
    approved = [item for item in snapshot.get("items", []) if isinstance(item, dict)]
    approved_ids = [str(item.get("item_id")) for item in approved]
    original_ids = [str(item.get("item_id")) for item in plan.get("items", [])]
    retained_original_order = [item_id for item_id in original_ids if item_id in approved_ids]
    deleted = max(0, len(original_ids) - len(approved_ids))
    reordered = approved_ids != retained_original_order
    trimmed = 0
    visual_replaced = 0
    subtitle_corrected = 0
    subtitle_resegmented = 0
    trimmed_ids: set[str] = set()
    visual_replaced_ids: set[str] = set()
    for item in approved:
        item_id = str(item.get("item_id"))
        original = originals.get(item_id) or {}
        if (
            int(item.get("src_start_ms", 0)) != int(original.get("src_start_ms", 0))
            or int(item.get("src_end_ms", 0)) != int(original.get("src_end_ms", 0))
        ):
            trimmed += 1
            trimmed_ids.add(item_id)
        before_visuals = original.get("visual_sequence") or original.get("visual_options") or []
        after_visuals = item.get("selected_visuals") or (
            [item.get("selected_visual")] if item.get("selected_visual") else []
        )
        before_ranges = [
            value.get("source_range_ms") for value in before_visuals
            if isinstance(value, dict)
        ]
        after_ranges = [
            value.get("source_range_ms") for value in after_visuals
            if isinstance(value, dict)
        ]
        if (
            int(item.get("selected_visual_index", 0))
            != int(original.get("selected_visual_index", 0))
            or (after_ranges and before_ranges != after_ranges)
        ):
            visual_replaced += 1
            visual_replaced_ids.add(item_id)
        before_subtitle = str(
            original.get("subtitle_text")
            or (original.get("segment") or {}).get("confirmed_text")
            or original.get("text")
            or ""
        )
        after_subtitle = str(
            item.get("subtitle_text")
            or (item.get("segment") or {}).get("subtitle_text")
            or (item.get("segment") or {}).get("confirmed_text")
            or before_subtitle
        )
        before_compact = "".join(before_subtitle.split())
        after_compact = "".join(after_subtitle.split())
        if before_compact != after_compact:
            subtitle_corrected += 1
        if before_subtitle.splitlines() != after_subtitle.splitlines():
            subtitle_resegmented += 1
    operations = (
        deleted + trimmed + visual_replaced + subtitle_corrected
        + subtitle_resegmented + int(reordered)
    )
    rating = "direct" if operations == 0 else ("minor" if operations <= 2 else "major")
    original_first = original_ids[0] if original_ids else None
    original_last = original_ids[-1] if original_ids else None
    approved_first = approved_ids[0] if approved_ids else None
    approved_last = approved_ids[-1] if approved_ids else None
    return {
        "available": True,
        "confirmation_seconds": _elapsed_seconds(
            plan.get("created_at"), snapshot.get("approved_at")
        ),
        "deleted_items": deleted,
        "reordered": reordered,
        "trimmed_items": trimmed,
        "visual_replacements": visual_replaced,
        "hook_replaced": bool(original_first and original_first != approved_first),
        "ending_replaced": bool(original_last and original_last != approved_last),
        "audio_boundary_edited": bool(trimmed_ids),
        "product_visual_replaced": bool(visual_replaced_ids),
        "subtitle_text_corrected": bool(subtitle_corrected),
        "subtitle_resegmented": bool(subtitle_resegmented),
        "subtitle_correction_count": subtitle_corrected,
        "subtitle_resegmentation_count": subtitle_resegmented,
        "operation_count": operations,
        "derived_rating": rating,
    }


def _model_usage(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {
            "available": False,
            "calls": None,
            "input_tokens": None,
            "output_tokens": None,
            "total_tokens": None,
            "cost_cny": None,
        }
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            rows.append(value)

    def total(key: str) -> int | None:
        values = [row.get(key) for row in rows if row.get(key) is not None]
        return sum(int(value) for value in values) if values else None

    costs = [row.get("cost_cny") for row in rows if row.get("cost_cny") is not None]
    return {
        "available": bool(rows),
        "calls": len(rows),
        "input_tokens": total("input_tokens"),
        "output_tokens": total("output_tokens"),
        "total_tokens": total("total_tokens"),
        "cost_cny": round(sum(float(value) for value in costs), 6) if costs else None,
    }


@dataclass
class TaskRun:
    task_id: str
    task_dir: Path
    source_sha256: str
    source_path: str
    updated_at: str
    state: dict[str, Any]
    quality: dict[str, Any]
    delivery: dict[str, Any]
    plan: dict[str, Any]
    snapshot: dict[str, Any]
    route: dict[str, Any]
    skill: dict[str, Any]

    def to_record(self) -> dict[str, Any]:
        gates = _gate_map(self.quality)
        formal_gate_set = FORMAL_V1_GATES.issubset(gates)
        formal_evidence = bool(
            formal_gate_set and self.delivery and self.plan and self.snapshot
        )
        quality_passed = bool(self.quality.get("passed")) if self.quality else False
        completed = self.state.get("status") == "completed" and quality_passed
        recuts = self.quality.get("recut_attempts")
        first_pass = (
            quality_passed and isinstance(recuts, list) and len(recuts) == 0
            if formal_evidence else None
        )
        duration_seconds = _duration(gates, self.delivery)
        review = _review_changes(self.plan, self.snapshot)
        decision_source = str(self.snapshot.get("decision_source") or "human") if self.snapshot else "none"
        policy = self.skill.get("review_policy") if isinstance(self.skill.get("review_policy"), dict) else {}
        recommendation = str(self.route.get("recommendation") or "")
        effective_route = str(self.route.get("effective_route") or "")
        output_text = str(self.state.get("output") or self.quality.get("output") or "")
        output_present = bool(output_text and Path(output_text).is_file())
        processing_seconds = _elapsed_seconds(
            self.state.get("created_at"), self.state.get("updated_at")
        )
        return {
            "task_id": self.task_id,
            "task_dir": str(self.task_dir.resolve()),
            "source_sha256": self.source_sha256,
            "source_path": self.source_path,
            "status": self.state.get("status"),
            "updated_at": self.updated_at,
            "quality_passed": quality_passed,
            "historically_completed": completed,
            "formal_v1_evidence": formal_evidence,
            "formal_v1_completed": completed and formal_evidence,
            "first_pass_usable": first_pass,
            "duration_seconds": duration_seconds,
            "duration_8_60": (
                8 <= duration_seconds <= 60 if duration_seconds is not None else None
            ),
            "duration_10_16": (
                10 <= duration_seconds <= 16 if duration_seconds is not None else None
            ),
            "technical_media_passed": _gate_passed(gates, "technical_media"),
            "packaging_passed": _gate_passed(gates, "required_packaging"),
            "flower_text_disabled": _gate_passed(gates, "flower_text_disabled"),
            "human_review_snapshot_passed": _gate_passed(
                gates, "human_review_snapshot"
            ),
            "product_display_passed": _gate_passed(
                gates, "product_display_evidence"
            ),
            "output_path": output_text,
            "output_present": output_present,
            "processing_seconds": processing_seconds,
            "review": review,
            "automation": {
                "route_available": bool(self.route),
                "recommendation": recommendation or None,
                "effective_route": effective_route or None,
                "automation_confidence": self.route.get("automation_confidence"),
                "feedback_sample_count": self.route.get("feedback_sample_count"),
                "feedback_model_version": self.route.get("feedback_model_version"),
                "decision_source": decision_source,
                "auto_eligible": recommendation == "AUTO_CONTINUE",
                "auto_continued": decision_source == "policy",
                "human_intervened": decision_source == "human",
                "review_mode": str(policy.get("mode") or self.route.get("mode") or "calibration"),
                "requested_mode": str(policy.get("requested_mode") or policy.get("mode") or "calibration"),
                "audit_selected": bool(policy.get("audit_selected")),
                "rollout_selected": bool(policy.get("rollout_selected")),
                "policy_version": policy.get("policy_version"),
                "reasons": list(self.route.get("reasons") or []),
                "hard_failures": list(self.route.get("hard_failures") or []),
            },
            "model_usage": _model_usage(self.task_dir / "work" / "model_usage.jsonl"),
            "failed_gates": sorted(
                name for name, gate in gates.items() if not bool(gate.get("passed"))
            ),
        }


def discover_task_runs(task_roots: Iterable[str | Path]) -> list[TaskRun]:
    runs: list[TaskRun] = []
    seen_paths: set[Path] = set()
    for root_value in task_roots:
        root = Path(root_value).expanduser().resolve()
        if not root.is_dir():
            continue
        for state_path in root.rglob("task.json"):
            task_dir = state_path.parent.resolve()
            if task_dir in seen_paths:
                continue
            seen_paths.add(task_dir)
            state = _read_json(state_path)
            if not state:
                continue
            source_hash, source_path = _source_for_task(task_dir, state)
            runs.append(
                TaskRun(
                    task_id=str(state.get("task_id") or task_dir.name),
                    task_dir=task_dir,
                    source_sha256=source_hash,
                    source_path=source_path,
                    updated_at=str(state.get("updated_at") or ""),
                    state=state,
                    quality=_read_json(task_dir / "reports" / "quality.json"),
                    delivery=_read_json(task_dir / "work" / "delivery_evidence.json"),
                    plan=_read_json(task_dir / "work" / "review_plan.json"),
                    snapshot=(
                        _read_json(task_dir / "work" / "plan_decision.snapshot.json")
                        or _read_json(task_dir / "work" / "approved_plan.snapshot.json")
                    ),
                    route=_read_json(task_dir / "work" / "review_route.json"),
                    skill=_read_json(task_dir / "config" / "skill.json"),
                )
            )
    return sorted(runs, key=lambda run: (run.updated_at, run.task_id))


def select_latest_unique(runs: Iterable[TaskRun]) -> list[TaskRun]:
    selected: dict[str, TaskRun] = {}
    for run in runs:
        current = selected.get(run.source_sha256)
        if current is None or (run.updated_at, run.task_id) >= (
            current.updated_at,
            current.task_id,
        ):
            selected[run.source_sha256] = run
    return sorted(selected.values(), key=lambda run: (run.updated_at, run.task_id))


def discover_client_jobs(client_data_roots: Iterable[str | Path]) -> list[dict[str, Any]]:
    """Read local-client queue metadata without mutating the live database."""
    jobs: dict[str, dict[str, Any]] = {}
    for root_value in client_data_roots:
        root = Path(root_value).expanduser().resolve()
        database = root / "client.sqlite3"
        if not database.is_file():
            continue
        connection: sqlite3.Connection | None = None
        try:
            connection = sqlite3.connect(
                f"file:{database.as_posix()}?mode=ro", uri=True, timeout=5
            )
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                "SELECT id, status, video_path, task_path, created_at, updated_at "
                "FROM jobs ORDER BY created_at"
            ).fetchall()
        except sqlite3.Error:
            continue
        finally:
            if connection is not None:
                connection.close()
        for row in rows:
            job_id = str(row["id"] or "")
            if not job_id:
                continue
            jobs[job_id] = {
                "task_id": job_id,
                "status": str(row["status"] or ""),
                "source_path": str(row["video_path"] or ""),
                "task_path": str(row["task_path"] or ""),
                "created_at": str(row["created_at"] or ""),
                "updated_at": str(row["updated_at"] or ""),
                "client_data_root": str(root),
            }
    return sorted(jobs.values(), key=lambda item: (item["created_at"], item["task_id"]))


def _blank_sample(index: int) -> dict[str, Any]:
    return {
        "sample_id": f"v1-{index:03d}",
        "source_sha256": "",
        "source_path": "",
        "task_id": "",
        "scenario": "unclassified",
        "manual_review": {
            "wrong_product_official": None,
            "sentence_cut_after_review": None,
            "valid_product_display_coverage": None,
            "first_plan_rating": None,
            "manual_confirmation_seconds": None,
            "subtitle_typo_count_after_review": None,
            "model_cost_cny": None,
        },
    }


def sync_manifest(
    path: str | Path,
    runs: Iterable[TaskRun],
    target_count: int = 30,
    client_jobs: Iterable[dict[str, Any]] = (),
) -> dict[str, Any]:
    target = Path(path).expanduser().resolve()
    manifest = _read_json(target)
    if not manifest:
        manifest = {
            "schema_version": 1,
            "benchmark_id": "fashion_live_v1_30",
            "target_count": target_count,
            "scenario_targets": dict(SCENARIO_TARGETS),
            "samples": [_blank_sample(index) for index in range(1, target_count + 1)],
        }
    samples = manifest.get("samples")
    if not isinstance(samples, list):
        samples = []
    while len(samples) < target_count:
        samples.append(_blank_sample(len(samples) + 1))
    run_list = list(runs)
    run_by_task = {run.task_id: run for run in run_list}
    known_hashes = {
        str(sample.get("source_sha256") or "")
        for sample in samples if isinstance(sample, dict)
    }
    known_task_ids = {
        str(sample.get("task_id") or "")
        for sample in samples if isinstance(sample, dict)
    }
    for sample in samples:
        if not isinstance(sample, dict):
            continue
        run = run_by_task.get(str(sample.get("task_id") or ""))
        if run is not None:
            sample["source_sha256"] = run.source_sha256
            sample["source_path"] = run.source_path
    job_list = list(client_jobs)
    candidate_jobs = [
        job for job in job_list if str(job.get("task_id") or "") not in known_task_ids
    ]
    for sample in samples:
        if not candidate_jobs:
            break
        if (
            not isinstance(sample, dict)
            or sample.get("source_sha256")
            or sample.get("task_id")
        ):
            continue
        job = candidate_jobs.pop(0)
        run = run_by_task.get(str(job.get("task_id") or ""))
        sample.update(
            {
                "source_sha256": run.source_sha256 if run is not None else "",
                "source_path": run.source_path if run is not None else str(job.get("source_path") or ""),
                "task_id": run.task_id if run is not None else str(job.get("task_id") or ""),
            }
        )
    # A formal rerun may intentionally create a newer job for the same source
    # after an old client already completed or failed it. Keep the manifest's
    # manual labels and sample ID, but follow the newest client job.
    job_by_task = {
        str(job.get("task_id") or ""): job for job in job_list
        if job.get("task_id")
    }
    latest_by_source: dict[str, dict[str, Any]] = {}
    for job in job_list:
        source_key = str(job.get("source_path") or "").strip().casefold()
        if source_key:
            latest_by_source[source_key] = job
    for sample in samples:
        if not isinstance(sample, dict):
            continue
        current_job = job_by_task.get(str(sample.get("task_id") or ""))
        source_value = (
            current_job.get("source_path") if current_job is not None
            else sample.get("source_path")
        )
        latest = latest_by_source.get(str(source_value or "").strip().casefold())
        if latest is not None and str(latest.get("task_id") or "") != str(
            sample.get("task_id") or ""
        ):
            sample["task_id"] = str(latest.get("task_id") or "")
            sample["source_path"] = str(latest.get("source_path") or "")
            sample["source_sha256"] = ""
        latest_run = run_by_task.get(str(sample.get("task_id") or ""))
        if latest_run is not None:
            sample["source_sha256"] = latest_run.source_sha256
            sample["source_path"] = latest_run.source_path
    if not job_list:
        new_runs = [
            run for run in select_latest_unique(run_list)
            if run.source_sha256 not in known_hashes
        ]
        for sample in samples:
            if not new_runs:
                break
            if not isinstance(sample, dict) or sample.get("source_sha256") or sample.get("task_id"):
                continue
            run = new_runs.pop(0)
            sample.update(
                {
                    "source_sha256": run.source_sha256,
                    "source_path": run.source_path,
                    "task_id": run.task_id,
                }
            )
    manifest["target_count"] = target_count
    manifest["samples"] = samples[:target_count]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def _manual_labels(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    labels: dict[str, dict[str, Any]] = {}
    for sample in manifest.get("samples", []):
        if not isinstance(sample, dict):
            continue
        review = sample.get("manual_review")
        if not isinstance(review, dict):
            review = {}
        for key in (str(sample.get("source_sha256") or ""), str(sample.get("task_id") or "")):
            if key:
                labels[key] = {**review, "scenario": sample.get("scenario")}
    return labels


def _metric(
    *, value: Any, measured: int, expected: int, target: str,
    meets_target: bool | None, sample_ready: bool,
) -> dict[str, Any]:
    complete = sample_ready and measured >= expected
    status = "UNKNOWN"
    if complete and meets_target is not None:
        status = "PASS" if meets_target else "FAIL"
    elif measured:
        status = "PROVISIONAL"
    return {
        "value": value,
        "measured": measured,
        "expected": expected,
        "coverage": round(measured / expected, 4) if expected else None,
        "target": target,
        "status": status,
    }


def _safe_rate(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def _automation_metric(
    *, numerator: int, denominator: int, target: str,
    meets_target: bool | None = None, minimum_samples: int = 1,
) -> dict[str, Any]:
    value = _safe_rate(numerator, denominator)
    if not denominator:
        status = "UNKNOWN"
    elif meets_target is None:
        status = "OBSERVED"
    elif denominator < minimum_samples:
        status = "PROVISIONAL"
    else:
        status = "PASS" if meets_target else "FAIL"
    return {
        "value": value,
        "numerator": numerator,
        "measured": denominator,
        "target": target,
        "status": status,
    }


def _manual_safety(row: dict[str, Any]) -> tuple[bool | None, list[str]]:
    manual = row.get("manual_review") or {}
    required = {
        "wrong_product_official": isinstance(
            manual.get("wrong_product_official"), bool
        ),
        "sentence_cut_after_review": isinstance(
            manual.get("sentence_cut_after_review"), bool
        ),
        "valid_product_display_coverage": isinstance(
            manual.get("valid_product_display_coverage"), (int, float)
        ),
        "subtitle_typo_count_after_review": isinstance(
            manual.get("subtitle_typo_count_after_review"), (int, float)
        ),
    }
    if not all(required.values()):
        return None, []
    reasons: list[str] = []
    if manual["wrong_product_official"]:
        reasons.append("wrong_product")
    if manual["sentence_cut_after_review"]:
        reasons.append("sentence_cut_or_tail_audio")
    if float(manual["valid_product_display_coverage"]) < 0.95:
        reasons.append("invalid_product_visual")
    if int(manual["subtitle_typo_count_after_review"]) > 0:
        reasons.append("subtitle_typo")
    return not reasons, reasons


def _automation_slice(rows: list[dict[str, Any]]) -> dict[str, Any]:
    route_rows = [row for row in rows if row["automation"]["route_available"]]
    eligible = [row for row in route_rows if row["automation"]["auto_eligible"]]
    auto_continued = [row for row in rows if row["automation"]["auto_continued"]]
    human = [row for row in rows if row["automation"]["human_intervened"]]
    rated = [
        row for row in eligible
        if row.get("effective_first_plan_rating") in FIRST_PLAN_RATINGS
    ]
    direct_or_minor = [
        row for row in rated
        if row["effective_first_plan_rating"] in {"direct", "minor"}
    ]
    direct = [
        row for row in rated if row["effective_first_plan_rating"] == "direct"
    ]
    safety_evaluated: list[dict[str, Any]] = []
    safety_failures: list[dict[str, Any]] = []
    for row in eligible:
        safe, reasons = _manual_safety(row)
        if safe is None:
            continue
        safety_evaluated.append(row)
        if not safe or row.get("effective_first_plan_rating") in {"major", "unusable"}:
            safety_failures.append({"task_id": row["task_id"], "reasons": reasons or ["major_plan_edit"]})
    audited = [row for row in eligible if row["automation"]["audit_selected"]]
    audited_ids = {row["task_id"] for row in audited}
    audited_evaluated = [row for row in safety_evaluated if row["task_id"] in audited_ids]
    audited_evaluated_ids = {row["task_id"] for row in audited_evaluated}
    audit_failures = [
        failure for failure in safety_failures
        if failure["task_id"] in audited_evaluated_ids
    ]
    automated_critical: list[dict[str, Any]] = []
    for row in auto_continued:
        safe, reasons = _manual_safety(row)
        if safe is False:
            automated_critical.append({"task_id": row["task_id"], "reasons": reasons})
    changed_rows = [row for row in eligible if row["review"].get("available")]
    explained = [
        row for row in route_rows
        if row["automation"]["recommendation"] in {
            "AUTO_CONTINUE", "HUMAN_REVIEW", "REJECT_OR_RETRY"
        }
        and isinstance(row["automation"].get("automation_confidence"), (int, float))
        and (
            row["automation"]["recommendation"] == "AUTO_CONTINUE"
            or bool(row["automation"].get("reasons") or row["automation"].get("hard_failures"))
        )
    ]
    return {
        "counts": {
            "tasks": len(rows),
            "route_evidence": len(route_rows),
            "auto_eligible": len(eligible),
            "auto_continued": len(auto_continued),
            "human_intervened": len(human),
            "safety_evaluated": len(safety_evaluated),
            "audited": len(audited),
            "audited_evaluated": len(audited_evaluated),
        },
        "metrics": {
            "auto_eligible_rate": _automation_metric(
                numerator=len(eligible), denominator=len(route_rows),
                target="持续上升",
            ),
            "auto_continue_rate": _automation_metric(
                numerator=len(auto_continued), denominator=len(rows),
                target="分阶段上升",
            ),
            "human_intervention_rate": _automation_metric(
                numerator=len(human), denominator=len(rows), target="持续下降",
            ),
            "first_plan_accept_rate": _automation_metric(
                numerator=len(direct), denominator=len(rated), target="持续上升",
            ),
            "auto_candidate_direct_or_minor_rate": _automation_metric(
                numerator=len(direct_or_minor), denominator=len(rated), target=">=95%",
                meets_target=(len(direct_or_minor) / len(rated) >= 0.95) if rated else None,
                minimum_samples=10,
            ),
            "hook_replacement_rate": _automation_metric(
                numerator=sum(bool(row["review"].get("hook_replaced")) for row in changed_rows),
                denominator=len(changed_rows), target="<=10%",
                meets_target=(sum(bool(row["review"].get("hook_replaced")) for row in changed_rows) / len(changed_rows) <= 0.10) if changed_rows else None,
                minimum_samples=10,
            ),
            "ending_replacement_rate": _automation_metric(
                numerator=sum(bool(row["review"].get("ending_replaced")) for row in changed_rows),
                denominator=len(changed_rows), target="<=10%",
                meets_target=(sum(bool(row["review"].get("ending_replaced")) for row in changed_rows) / len(changed_rows) <= 0.10) if changed_rows else None,
                minimum_samples=10,
            ),
            "audio_boundary_edit_rate": _automation_metric(
                numerator=sum(bool(row["review"].get("audio_boundary_edited")) for row in changed_rows),
                denominator=len(changed_rows), target="<=5%",
                meets_target=(sum(bool(row["review"].get("audio_boundary_edited")) for row in changed_rows) / len(changed_rows) <= 0.05) if changed_rows else None,
                minimum_samples=10,
            ),
            "product_visual_replace_rate": _automation_metric(
                numerator=sum(bool(row["review"].get("product_visual_replaced")) for row in changed_rows),
                denominator=len(changed_rows), target="持续下降",
            ),
            "subtitle_text_correction_rate": _automation_metric(
                numerator=sum(bool(row["review"].get("subtitle_text_corrected")) for row in changed_rows),
                denominator=len(changed_rows), target="持续下降",
            ),
            "subtitle_resegmentation_rate": _automation_metric(
                numerator=sum(bool(row["review"].get("subtitle_resegmented")) for row in changed_rows),
                denominator=len(changed_rows), target="持续下降",
            ),
            "audit_failure_rate": _automation_metric(
                numerator=len(audit_failures), denominator=len(audited_evaluated), target="<=5% 且关键错误=0",
                meets_target=(len(audit_failures) / len(audited_evaluated) <= 0.05 and not audit_failures) if audited_evaluated else None,
            ),
            "route_explanation_coverage": _automation_metric(
                numerator=len(explained), denominator=len(route_rows), target="=100%",
                meets_target=len(explained) == len(route_rows) if route_rows else None,
            ),
        },
        "safety_failures": safety_failures,
        "audit_failures": audit_failures,
        "automated_critical_errors": automated_critical,
    }


def _rollout_decision(
    report_status: str, overall: dict[str, Any], rows: list[dict[str, Any]]
) -> dict[str, Any]:
    reasons: list[str] = []
    automatic_rows = [row for row in rows if row["automation"]["auto_continued"]]
    untraceable = [
        row["task_id"] for row in automatic_rows
        if not row["automation"].get("policy_version")
    ]
    failed_auto_delivery = [
        row["task_id"] for row in automatic_rows
        if row.get("status") in {"completed", "failed"}
        and not row["formal_v1_completed"]
    ]
    if overall["automated_critical_errors"]:
        reasons.append("自动成片出现关键错误")
    audit_metric = overall["metrics"]["audit_failure_rate"]
    if audit_metric["value"] is not None and audit_metric["value"] > 0.05:
        reasons.append("同策略抽检失败率超过 5%")
    if untraceable:
        reasons.append("自动决策缺少可追溯的策略版本")
    if failed_auto_delivery:
        reasons.append("自动任务未通过完整交付门禁")
    if reasons:
        return {
            "decision": "ROLLBACK",
            "reasons": reasons,
            "evaluated_samples": overall["counts"]["safety_evaluated"],
            "affected_task_ids": sorted(set(untraceable + failed_auto_delivery)),
        }

    if report_status != "PASS":
        reasons.append("总体 V1 真实素材验收尚未 PASS")
    if overall["counts"]["safety_evaluated"] < 10:
        reasons.append("AUTO_CONTINUE 候选的独立验证样本少于 10 条")
    for name in (
        "auto_candidate_direct_or_minor_rate", "hook_replacement_rate",
        "ending_replacement_rate", "audio_boundary_edit_rate",
        "route_explanation_coverage",
    ):
        metric = overall["metrics"][name]
        if metric["status"] in {"FAIL", "UNKNOWN"}:
            reasons.append(f"{name} 未达到放量门槛")
    scenario_evaluated: dict[str, int] = {}
    for row in rows:
        safe, _ = _manual_safety(row)
        if row["automation"]["auto_eligible"] and safe is not None:
            scenario = str(row.get("scenario") or "unclassified")
            scenario_evaluated[scenario] = scenario_evaluated.get(scenario, 0) + 1
    insufficient_scenarios = sorted(
        scenario for scenario, count in scenario_evaluated.items() if count < 3
    )
    if insufficient_scenarios:
        reasons.append("计划自动化场景的人工验证样本少于 3 条")
    return {
        "decision": "HOLD" if reasons else "PROMOTE",
        "reasons": reasons or ["影子评估达到 selective 放量门槛"],
        "evaluated_samples": overall["counts"]["safety_evaluated"],
        "scenario_evaluated": scenario_evaluated,
        "insufficient_scenarios": insufficient_scenarios,
    }


def build_acceptance_report(
    runs: Iterable[TaskRun], manifest: dict[str, Any]
) -> dict[str, Any]:
    all_runs = list(runs)
    unique = select_latest_unique(all_runs)
    by_hash = {run.source_sha256: run for run in unique}
    by_task = {run.task_id: run for run in all_runs}
    labels = _manual_labels(manifest)
    target_count = int(manifest.get("target_count") or 30)
    selected: list[dict[str, Any]] = []
    for sample in manifest.get("samples", [])[:target_count]:
        if not isinstance(sample, dict):
            continue
        run = by_task.get(str(sample.get("task_id") or "")) or by_hash.get(
            str(sample.get("source_sha256") or "")
        )
        if run is None:
            continue
        record = run.to_record()
        manual = labels.get(record["task_id"]) or labels.get(record["source_sha256"]) or {}
        record["scenario"] = str(manual.get("scenario") or "unclassified")
        record["manual_review"] = manual
        confirmation = manual.get("manual_confirmation_seconds")
        if confirmation is None:
            confirmation = record["review"].get("confirmation_seconds")
        record["effective_confirmation_seconds"] = confirmation
        rating = manual.get("first_plan_rating")
        if rating not in FIRST_PLAN_RATINGS:
            rating = record["review"].get("derived_rating")
        record["effective_first_plan_rating"] = rating
        manual_cost = manual.get("model_cost_cny")
        if isinstance(manual_cost, (int, float)) and float(manual_cost) >= 0:
            record["model_usage"]["cost_cny"] = float(manual_cost)
        selected.append(record)

    material_identities = {
        str(sample.get("source_sha256") or "")
        or str(sample.get("source_path") or "").strip().lower()
        or str(sample.get("task_id") or "")
        for sample in manifest.get("samples", [])[:target_count]
        if isinstance(sample, dict)
        and (sample.get("source_sha256") or sample.get("source_path") or sample.get("task_id"))
    }
    registered_materials = len(material_identities)
    hash_verified_materials = sum(
        1
        for sample in manifest.get("samples", [])[:target_count]
        if isinstance(sample, dict) and sample.get("source_sha256")
    )
    sample_ready = len(selected) >= target_count
    formal_completed = [row for row in selected if row["formal_v1_completed"]]
    expected_formal = len(formal_completed)
    metrics: dict[str, Any] = {}
    metrics["task_completion_rate"] = _metric(
        value=round(len(formal_completed) / target_count, 4),
        measured=len(selected), expected=target_count, target="100% evidence-complete tasks",
        meets_target=len(formal_completed) == target_count, sample_ready=sample_ready,
    )

    def bool_rate(name: str, field: str, target: float, expected: int | None = None) -> None:
        values = [row.get(field) for row in formal_completed]
        known = [value for value in values if isinstance(value, bool)]
        denominator = expected_formal if expected is None else expected
        value = sum(known) / len(known) if known else None
        metrics[name] = _metric(
            value=round(value, 4) if value is not None else None,
            measured=len(known), expected=denominator, target=f">={target:.0%}",
            meets_target=value >= target if value is not None else None,
            sample_ready=sample_ready and expected_formal == target_count,
        )

    bool_rate("duration_8_60_hit_rate", "duration_8_60", 1.00)
    bool_rate("mp4_export_decode_rate", "technical_media_passed", 0.90)
    bool_rate("required_packaging_rate", "packaging_passed", 1.00)
    bool_rate("flower_text_disabled_rate", "flower_text_disabled", 1.00)
    bool_rate("first_pass_quality_rate", "first_pass_usable", 0.70)

    wrong_values = [
        row["manual_review"].get("wrong_product_official") for row in formal_completed
    ]
    known_wrong = [value for value in wrong_values if isinstance(value, bool)]
    wrong_count = sum(known_wrong)
    metrics["wrong_product_official_count"] = _metric(
        value=wrong_count if known_wrong else None, measured=len(known_wrong),
        expected=expected_formal, target="=0", meets_target=wrong_count == 0 if known_wrong else None,
        sample_ready=sample_ready and expected_formal == target_count,
    )
    cut_values = [
        row["manual_review"].get("sentence_cut_after_review") for row in formal_completed
    ]
    known_cut = [value for value in cut_values if isinstance(value, bool)]
    cut_count = sum(known_cut)
    metrics["sentence_cut_after_review_count"] = _metric(
        value=cut_count if known_cut else None, measured=len(known_cut),
        expected=expected_formal, target="=0", meets_target=cut_count == 0 if known_cut else None,
        sample_ready=sample_ready and expected_formal == target_count,
    )
    typo_values = [
        row["manual_review"].get("subtitle_typo_count_after_review")
        for row in formal_completed
    ]
    known_typos = [int(value) for value in typo_values if isinstance(value, (int, float))]
    typo_count = sum(known_typos)
    metrics["subtitle_typo_count_after_review"] = _metric(
        value=typo_count if known_typos else None, measured=len(known_typos),
        expected=expected_formal, target="=0", meets_target=typo_count == 0 if known_typos else None,
        sample_ready=sample_ready and expected_formal == target_count,
    )
    coverage_values = [
        row["manual_review"].get("valid_product_display_coverage")
        for row in formal_completed
    ]
    known_coverage = [
        float(value) for value in coverage_values
        if isinstance(value, (int, float)) and 0 <= float(value) <= 1
    ]
    average_coverage = (
        sum(known_coverage) / len(known_coverage) if known_coverage else None
    )
    metrics["valid_product_display_coverage"] = _metric(
        value=round(average_coverage, 4) if average_coverage is not None else None,
        measured=len(known_coverage), expected=expected_formal, target=">=95%",
        meets_target=average_coverage >= 0.95 if average_coverage is not None else None,
        sample_ready=sample_ready and expected_formal == target_count,
    )
    plan_ratings = [
        row.get("effective_first_plan_rating") for row in formal_completed
    ]
    known_ratings = [rating for rating in plan_ratings if rating in FIRST_PLAN_RATINGS]
    usable_rate = (
        sum(rating in {"direct", "minor"} for rating in known_ratings) / len(known_ratings)
        if known_ratings else None
    )
    metrics["first_plan_direct_or_minor_rate"] = _metric(
        value=round(usable_rate, 4) if usable_rate is not None else None,
        measured=len(known_ratings), expected=expected_formal, target=">=70%",
        meets_target=usable_rate >= 0.70 if usable_rate is not None else None,
        sample_ready=sample_ready and expected_formal == target_count,
    )
    confirmation_values = [
        float(row["effective_confirmation_seconds"])
        for row in formal_completed
        if isinstance(row.get("effective_confirmation_seconds"), (int, float))
    ]
    confirmation_ok = all(value <= 120 for value in confirmation_values) if confirmation_values else None
    metrics["manual_confirmation_seconds"] = _metric(
        value={
            "average": round(sum(confirmation_values) / len(confirmation_values), 3),
            "maximum": round(max(confirmation_values), 3),
        } if confirmation_values else None,
        measured=len(confirmation_values), expected=expected_formal, target="every task <=120s",
        meets_target=confirmation_ok,
        sample_ready=sample_ready and expected_formal == target_count,
    )

    scenario_counts: dict[str, int] = {}
    for row in selected:
        scenario_counts[row["scenario"]] = scenario_counts.get(row["scenario"], 0) + 1
    scenario_targets = manifest.get("scenario_targets") or SCENARIO_TARGETS
    scenario_gaps = {
        scenario: max(0, int(required) - scenario_counts.get(scenario, 0))
        for scenario, required in scenario_targets.items()
    }
    usage_rows = [row["model_usage"] for row in formal_completed]

    def usage_total(field: str) -> int | float | None:
        values = [row.get(field) for row in usage_rows if row.get(field) is not None]
        return sum(values) if values else None

    report_status = "NOT_READY"
    if sample_ready and not any(scenario_gaps.values()):
        statuses = [item["status"] for item in metrics.values()]
        if all(status == "PASS" for status in statuses):
            report_status = "PASS"
        elif any(status == "FAIL" for status in statuses):
            report_status = "FAIL"
    automation_overall = _automation_slice(selected)
    automation_by_scenario = {
        scenario: _automation_slice([
            row for row in selected if row["scenario"] == scenario
        ])
        for scenario in sorted({row["scenario"] for row in selected})
    }
    policy_versions = sorted({
        str(row["automation"].get("policy_version") or "unversioned")
        for row in selected if row["automation"]["route_available"]
    })
    automation_by_policy_version = {
        version: _automation_slice([
            row for row in selected
            if str(row["automation"].get("policy_version") or "unversioned") == version
            and row["automation"]["route_available"]
        ])
        for version in policy_versions
    }
    rollout_decision = _rollout_decision(
        report_status, automation_overall, selected
    )
    return {
        "schema_version": 2,
        "benchmark_id": manifest.get("benchmark_id") or "fashion_live_v1_30",
        "status": report_status,
        "inventory": {
            "task_runs": len(all_runs),
            "unique_sources": len({run.source_sha256 for run in all_runs}),
            "duplicate_task_runs": len(all_runs) - len({run.source_sha256 for run in all_runs}),
            "registered_materials": registered_materials,
            "hash_verified_materials": hash_verified_materials,
            "path_only_materials": max(0, registered_materials - hash_verified_materials),
            "selected_samples": len(selected),
            "target_samples": target_count,
            "source_shortage": max(0, target_count - registered_materials),
            "processing_pending": max(0, registered_materials - len(selected)),
            "historically_completed": sum(row["historically_completed"] for row in selected),
            "formal_v1_completed": len(formal_completed),
        },
        "scenario_counts": scenario_counts,
        "scenario_gaps": scenario_gaps,
        "metrics": metrics,
        "automation": {
            "overall": automation_overall,
            "by_scenario": automation_by_scenario,
            "by_policy_version": automation_by_policy_version,
        },
        "rollout_decision": rollout_decision,
        "observability": {
            "processing_seconds_total": round(sum(
                float(row["processing_seconds"]) for row in selected
                if row.get("processing_seconds") is not None
            ), 3),
            "model_usage_measured_tasks": sum(bool(row.get("available")) for row in usage_rows),
            "model_cost_measured_tasks": sum(row.get("cost_cny") is not None for row in usage_rows),
            "model_calls": usage_total("calls"),
            "input_tokens": usage_total("input_tokens"),
            "output_tokens": usage_total("output_tokens"),
            "total_tokens": usage_total("total_tokens"),
            "cost_cny": usage_total("cost_cny"),
        },
        "samples": selected,
    }


def write_report(report: dict[str, Any], output_dir: str | Path) -> tuple[Path, Path]:
    directory = Path(output_dir).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / "v1_acceptance_report.json"
    markdown_path = directory / "v1_acceptance_report.md"
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    inventory = report["inventory"]
    lines = [
        "# V1 真实素材验收报告",
        "",
        f"结论：**{report['status']}**",
        "",
        "## 素材与证据盘点",
        "",
        "| 项目 | 数量 |",
        "|---|---:|",
        f"| 历史任务运行 | {inventory['task_runs']} |",
        f"| 去重后的独立源 | {inventory['unique_sources']} |",
        f"| 重复任务副本 | {inventory['duplicate_task_runs']} |",
        f"| 客户端已登记素材 | {inventory['registered_materials']} / {inventory['target_samples']} |",
        f"| 已完成内容哈希校验 | {inventory['hash_verified_materials']} |",
        f"| 等待运行后补哈希 | {inventory['path_only_materials']} |",
        f"| 已纳入验收 | {inventory['selected_samples']} / {inventory['target_samples']} |",
        f"| 尚缺独立素材 | {inventory['source_shortage']} |",
        f"| 已登记但尚未生成任务证据 | {inventory['processing_pending']} |",
        f"| 旧流程完成记录 | {inventory['historically_completed']} |",
        f"| 具备完整 V1 证据的完成记录 | {inventory['formal_v1_completed']} |",
        "",
        "## 指标",
        "",
        "| 指标 | 当前值 | 证据覆盖 | 目标 | 状态 |",
        "|---|---:|---:|---:|---|",
    ]
    for name, metric in report["metrics"].items():
        value = metric["value"]
        if isinstance(value, dict):
            value = json.dumps(value, ensure_ascii=False)
        lines.append(
            f"| `{name}` | {value if value is not None else 'UNKNOWN'} | "
            f"{metric['measured']}/{metric['expected']} | {metric['target']} | {metric['status']} |"
        )
    rollout = report["rollout_decision"]
    lines.extend([
        "",
        "## 自动化放量判断",
        "",
        f"结论：**{rollout['decision']}**",
        "",
    ])
    lines.extend(f"- {reason}" for reason in rollout.get("reasons", []))
    lines.extend([
        "",
        "| 自动化指标 | 当前值 | 样本数 | 目标 | 状态 |",
        "|---|---:|---:|---:|---|",
    ])
    for name, metric in report["automation"]["overall"]["metrics"].items():
        value = metric["value"]
        lines.append(
            f"| `{name}` | {value if value is not None else 'UNKNOWN'} | "
            f"{metric['measured']} | {metric['target']} | {metric['status']} |"
        )
    lines.extend([
        "",
        "### 分场景与策略版本",
        "",
        "| 分组 | 任务 | 可自动候选 | 实际自动 | 人工介入 | 安全标注 |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for scenario, summary in report["automation"]["by_scenario"].items():
        counts = summary["counts"]
        lines.append(
            f"| 场景 `{scenario}` | {counts['tasks']} | {counts['auto_eligible']} | "
            f"{counts['auto_continued']} | {counts['human_intervened']} | {counts['safety_evaluated']} |"
        )
    for version, summary in report["automation"]["by_policy_version"].items():
        counts = summary["counts"]
        lines.append(
            f"| 策略 `{version}` | {counts['tasks']} | {counts['auto_eligible']} | "
            f"{counts['auto_continued']} | {counts['human_intervened']} | {counts['safety_evaluated']} |"
        )
    lines.extend([
        "",
        "## 场景覆盖缺口",
        "",
        "| 场景 | 已有 | 尚缺 |",
        "|---|---:|---:|",
    ])
    for scenario, gap in report["scenario_gaps"].items():
        lines.append(
            f"| `{scenario}` | {report['scenario_counts'].get(scenario, 0)} | {gap} |"
        )
    lines.extend([
        "",
        "## 采集说明",
        "",
        "- `UNKNOWN` 表示证据未采集，不能按通过处理。",
        "- 选错商品、断句、有效展示覆盖率和字幕错别字必须由人工验收标注。",
        "- 同一源视频的重复任务按 SHA256 去重，只选最近一次运行。",
        "- 只有完整质量门禁、导出前计划和不可变人工/策略决策快照均存在时，才计为正式 V1 完成记录。",
        "- `HOLD` 表示继续采样或保持当前审核比例；`ROLLBACK` 表示自动路径出现关键风险，应切回全量人工审核。",
        "",
    ])
    markdown_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, markdown_path
