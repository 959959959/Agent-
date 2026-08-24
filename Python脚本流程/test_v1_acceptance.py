from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from live_clip_agent.acceptance import (
    build_acceptance_report,
    discover_client_jobs,
    discover_task_runs,
    sync_manifest,
)


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


class V1AcceptanceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _task(self, task_id: str, source_hash: str, *, formal: bool) -> Path:
        task = self.root / "tasks" / task_id
        task.mkdir(parents=True)
        state = {
            "task_id": task_id,
            "status": "completed",
            "created_at": "2026-08-01T00:00:00+00:00",
            "updated_at": "2026-08-01T00:03:00+00:00",
            "source": {"sha256": source_hash, "path": "source.mp4"},
        }
        _write(task / "task.json", state)
        gates = [
            {"gate": "technical_media", "passed": True},
            {"gate": "content_duration", "passed": True, "details": {"actual_seconds": 16}},
        ]
        if formal:
            gates.extend(
                {"gate": name, "passed": True}
                for name in (
                    "required_packaging", "flower_text_disabled",
                    "human_review_snapshot", "product_display_evidence",
                )
            )
        _write(task / "reports" / "quality.json", {
            "passed": True, "gates": gates, "recut_attempts": [],
        })
        if formal:
            _write(task / "work" / "delivery_evidence.json", {"passed": True})
            _write(task / "work" / "review_plan.json", {
                "created_at": "2026-08-01T00:01:00+00:00",
                "items": [{"item_id": "a", "src_start_ms": 0, "src_end_ms": 16000}],
            })
            _write(task / "work" / "approved_plan.snapshot.json", {
                "approved_at": "2026-08-01T00:02:00+00:00",
                "items": [{"item_id": "a", "src_start_ms": 0, "src_end_ms": 16000}],
            })
        return task

    def _add_auto_candidate_evidence(
        self, task: Path, *, decision_source: str = "human", audit_selected: bool = False
    ) -> None:
        _write(task / "work" / "review_route.json", {
            "recommendation": "AUTO_CONTINUE",
            "effective_route": (
                "AUTO_CONTINUE" if decision_source == "policy" else "HUMAN_REVIEW"
            ),
            "automation_confidence": 0.97,
            "feedback_sample_count": 30,
            "feedback_model_version": "feedback-v1",
            "reasons": [],
            "hard_failures": [],
        })
        _write(task / "config" / "skill.json", {
            "review_policy": {
                "mode": "selective" if decision_source == "policy" else "calibration",
                "requested_mode": "selective",
                "audit_selected": audit_selected,
                "rollout_selected": decision_source == "policy" or audit_selected,
                "policy_version": "policy-v1",
            }
        })
        if decision_source == "policy":
            approved = json.loads(
                (task / "work" / "approved_plan.snapshot.json").read_text()
            )
            approved["decision_source"] = "policy"
            _write(task / "work" / "plan_decision.snapshot.json", approved)

    def test_deduplicates_sources_and_prefers_latest_task(self) -> None:
        first = self._task("first", "same", formal=False)
        second = self._task("second", "same", formal=True)
        state = json.loads((second / "task.json").read_text())
        state["updated_at"] = "2026-08-02T00:00:00+00:00"
        _write(second / "task.json", state)
        runs = discover_task_runs([self.root / "tasks"])
        manifest = sync_manifest(self.root / "manifest.json", runs, target_count=1)
        report = build_acceptance_report(runs, manifest)
        self.assertEqual(2, report["inventory"]["task_runs"])
        self.assertEqual(1, report["inventory"]["unique_sources"])
        self.assertEqual("second", report["samples"][0]["task_id"])
        self.assertEqual(1, report["inventory"]["formal_v1_completed"])

    def test_missing_human_labels_remain_unknown(self) -> None:
        self._task("formal", "unique", formal=True)
        runs = discover_task_runs([self.root / "tasks"])
        manifest = sync_manifest(self.root / "manifest.json", runs, target_count=1)
        report = build_acceptance_report(runs, manifest)
        self.assertEqual(
            "UNKNOWN", report["metrics"]["wrong_product_official_count"]["status"]
        )
        self.assertEqual(
            "UNKNOWN", report["metrics"]["subtitle_typo_count_after_review"]["status"]
        )

    def test_complete_manual_labels_can_pass_one_sample_benchmark(self) -> None:
        self._task("formal", "unique", formal=True)
        runs = discover_task_runs([self.root / "tasks"])
        manifest = sync_manifest(self.root / "manifest.json", runs, target_count=1)
        sample = manifest["samples"][0]
        sample["scenario"] = "single_product"
        sample["manual_review"].update({
            "wrong_product_official": False,
            "sentence_cut_after_review": False,
            "valid_product_display_coverage": 1.0,
            "first_plan_rating": "direct",
            "manual_confirmation_seconds": 60,
            "subtitle_typo_count_after_review": 0,
        })
        manifest["scenario_targets"] = {"single_product": 1}
        report = build_acceptance_report(runs, manifest)
        self.assertEqual("PASS", report["status"])
        self.assertEqual("HOLD", report["rollout_decision"]["decision"])

    def test_ten_clean_shadow_candidates_can_be_promoted(self) -> None:
        for index in range(10):
            task = self._task(f"formal-{index}", f"unique-{index}", formal=True)
            self._add_auto_candidate_evidence(task)
        runs = discover_task_runs([self.root / "tasks"])
        manifest = sync_manifest(self.root / "manifest.json", runs, target_count=10)
        manifest["scenario_targets"] = {"single_product": 10}
        for sample in manifest["samples"]:
            sample["scenario"] = "single_product"
            sample["manual_review"].update({
                "wrong_product_official": False,
                "sentence_cut_after_review": False,
                "valid_product_display_coverage": 1.0,
                "first_plan_rating": "direct",
                "manual_confirmation_seconds": 60,
                "subtitle_typo_count_after_review": 0,
            })
        report = build_acceptance_report(runs, manifest)
        self.assertEqual("PASS", report["status"])
        self.assertEqual("PROMOTE", report["rollout_decision"]["decision"])
        self.assertEqual(
            10, report["automation"]["overall"]["counts"]["auto_eligible"]
        )
        self.assertEqual(
            1.0,
            report["automation"]["overall"]["metrics"]
            ["auto_candidate_direct_or_minor_rate"]["value"],
        )

    def test_critical_error_in_automatic_output_requires_rollback(self) -> None:
        task = self._task("automatic", "unique", formal=True)
        self._add_auto_candidate_evidence(task, decision_source="policy")
        runs = discover_task_runs([self.root / "tasks"])
        manifest = sync_manifest(self.root / "manifest.json", runs, target_count=1)
        manifest["scenario_targets"] = {"single_product": 1}
        sample = manifest["samples"][0]
        sample["scenario"] = "single_product"
        sample["manual_review"].update({
            "wrong_product_official": True,
            "sentence_cut_after_review": False,
            "valid_product_display_coverage": 1.0,
            "first_plan_rating": "direct",
            "manual_confirmation_seconds": 60,
            "subtitle_typo_count_after_review": 0,
        })
        report = build_acceptance_report(runs, manifest)
        self.assertEqual("ROLLBACK", report["rollout_decision"]["decision"])
        self.assertEqual(
            "automatic",
            report["automation"]["overall"]["automated_critical_errors"][0]["task_id"],
        )

    def test_queued_client_jobs_fill_manifest_before_task_state_exists(self) -> None:
        jobs = [
            {
                "task_id": "queued-1",
                "status": "queued",
                "source_path": "source-1.mp4",
                "created_at": "2026-08-01T00:00:00+00:00",
            },
            {
                "task_id": "queued-2",
                "status": "queued",
                "source_path": "source-2.mp4",
                "created_at": "2026-08-01T00:01:00+00:00",
            },
        ]
        manifest = sync_manifest(
            self.root / "manifest.json", [], target_count=2, client_jobs=jobs
        )
        report = build_acceptance_report([], manifest)
        self.assertEqual(2, report["inventory"]["registered_materials"])
        self.assertEqual(2, report["inventory"]["processing_pending"])
        self.assertEqual(0, report["inventory"]["source_shortage"])

    def test_discovers_live_client_queue_read_only(self) -> None:
        data = self.root / "client"
        data.mkdir()
        connection = sqlite3.connect(data / "client.sqlite3")
        connection.execute(
            "CREATE TABLE jobs ("
            "id TEXT, status TEXT, video_path TEXT, task_path TEXT, "
            "created_at TEXT, updated_at TEXT)"
        )
        connection.execute(
            "INSERT INTO jobs VALUES (?, ?, ?, ?, ?, ?)",
            ("job-1", "queued", "one.mp4", None, "2026-08-01", "2026-08-01"),
        )
        connection.commit()
        connection.close()
        jobs = discover_client_jobs([data])
        self.assertEqual(1, len(jobs))
        self.assertEqual("queued", jobs[0]["status"])
        self.assertEqual("one.mp4", jobs[0]["source_path"])

    def test_manifest_follows_newest_rerun_for_same_source(self) -> None:
        old = {
            "task_id": "old-task",
            "status": "failed",
            "source_path": "same-source.mp4",
            "created_at": "2026-08-01T00:00:00+00:00",
        }
        manifest_path = self.root / "manifest.json"
        manifest = sync_manifest(
            manifest_path, [], target_count=1, client_jobs=[old]
        )
        manifest["samples"][0]["manual_review"]["wrong_product_official"] = False
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        new = {
            "task_id": "new-task",
            "status": "queued",
            "source_path": "same-source.mp4",
            "created_at": "2026-08-02T00:00:00+00:00",
        }
        updated = sync_manifest(
            manifest_path, [], target_count=1, client_jobs=[old, new]
        )
        self.assertEqual("new-task", updated["samples"][0]["task_id"])
        self.assertFalse(
            updated["samples"][0]["manual_review"]["wrong_product_official"]
        )


if __name__ == "__main__":
    unittest.main()
