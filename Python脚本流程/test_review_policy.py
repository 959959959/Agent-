from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from live_clip_agent.cli import _automatic_policy_route, _should_wait_for_plan_review
from live_clip_agent.review_policy import (
    apply_review_policy,
    rollback_review_policy,
    validate_review_policy,
)


SKILL = {
    "human_review": {"required": True},
    "quality_gates": {"require_human_review": True},
}


class ReviewPolicyTests(unittest.TestCase):
    def test_calibration_forces_zero_rollout_and_full_audit(self) -> None:
        policy = validate_review_policy({
            "mode": "calibration",
            "max_auto_share": 0.8,
            "audit_sample_rate": 0.1,
        })
        self.assertEqual(policy["max_auto_share"], 0.0)
        self.assertEqual(policy["audit_sample_rate"], 1.0)

    def test_selective_rollout_changes_only_the_task_snapshot(self) -> None:
        policy = validate_review_policy({
            "mode": "selective",
            "max_auto_share": 1.0,
            "audit_sample_rate": 0.0,
        })
        effective, snapshot = apply_review_policy(SKILL, policy, "task-1")
        self.assertEqual(snapshot["requested_mode"], "selective")
        self.assertEqual(snapshot["mode"], "selective")
        self.assertTrue(snapshot["rollout_selected"])
        self.assertFalse(effective["human_review"]["required"])
        self.assertFalse(effective["quality_gates"]["require_human_review"])
        self.assertTrue(SKILL["human_review"]["required"])

    def test_audit_sample_returns_the_task_to_calibration(self) -> None:
        policy = validate_review_policy({
            "mode": "selective",
            "max_auto_share": 1.0,
            "audit_sample_rate": 1.0,
        })
        effective, snapshot = apply_review_policy(SKILL, policy, "task-2")
        self.assertTrue(snapshot["audit_selected"])
        self.assertEqual(snapshot["mode"], "calibration")
        self.assertTrue(effective["human_review"]["required"])

    def test_manual_rollback_is_safe_default(self) -> None:
        policy = rollback_review_policy()
        self.assertEqual(policy["mode"], "calibration")
        self.assertEqual(policy["max_auto_share"], 0.0)
        self.assertEqual(policy["audit_sample_rate"], 1.0)

    def test_automatic_mode_skips_soft_review_but_keeps_hard_failures(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            work_dir = Path(temporary)
            skill = {
                "review_policy": {"mode": "automatic"},
            }
            (work_dir / "review_route.json").write_text(
                json.dumps({
                    "effective_route": "HUMAN_REVIEW",
                    "hard_failures": [],
                    "automation_confidence": 0.61,
                }, ensure_ascii=False),
                encoding="utf-8",
            )
            self.assertFalse(_should_wait_for_plan_review(skill, work_dir))
            route = _automatic_policy_route(skill, work_dir)
            self.assertEqual(route["effective_route"], "AUTO_CONTINUE")
            self.assertTrue(route["automatic_review_bypassed"])

            (work_dir / "review_route.json").write_text(
                json.dumps({
                    "effective_route": "HUMAN_REVIEW",
                    "hard_failures": ["visual_match_failed:x"],
                }, ensure_ascii=False),
                encoding="utf-8",
            )
            self.assertTrue(_should_wait_for_plan_review(skill, work_dir))
            self.assertEqual(
                _automatic_policy_route(skill, work_dir)["hard_failures"],
                ["visual_match_failed:x"],
            )


if __name__ == "__main__":
    unittest.main()
