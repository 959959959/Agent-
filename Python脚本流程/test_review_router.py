from __future__ import annotations

import unittest
import json
from pathlib import Path

from live_clip_agent.review_router import route_selection_plan


SKILL = {
    "review_policy": {
        "mode": "calibration",
        "auto_continue_threshold": 0.92,
        "review_threshold": 0.75,
        "min_feedback_samples": 3,
    }
}


class ReviewRouterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.plan = {
            "duration_decision": "pass",
            "product_identity_status": "known",
            "segments": [{"candidate_id": "c1"}],
        }
        self.candidates = [{
            "candidate_id": "c1",
            "auto_review": {"status": "approved", "confidence": 0.97},
            "multimodal_review": {"decision": "approve", "confidence": 0.96},
        }]

    def test_calibration_keeps_effective_route_human_but_records_auto_recommendation(self) -> None:
        route = route_selection_plan(
            self.plan, self.candidates, SKILL,
            feedback_calibration={"sample_count": 3}, task_id="task-1",
        )
        self.assertEqual(route["recommendation"], "AUTO_CONTINUE")
        self.assertEqual(route["effective_route"], "HUMAN_REVIEW")
        self.assertTrue(route["shadow_only"])

    def test_unknown_identity_is_review_even_when_score_is_high(self) -> None:
        plan = {**self.plan, "product_identity_status": "review"}
        route = route_selection_plan(plan, self.candidates, {**SKILL, "review_policy": {**SKILL["review_policy"], "mode": "selective"}}, feedback_calibration={"sample_count": 3})
        self.assertEqual(route["recommendation"], "HUMAN_REVIEW")
        self.assertIn("product_identity_uncertain", route["reasons"])

    def test_rejected_candidate_is_hard_block(self) -> None:
        candidates = [{"candidate_id": "c1", "auto_review": {"status": "rejected", "confidence": 0.99}}]
        route = route_selection_plan(self.plan, candidates, {**SKILL, "review_policy": {**SKILL["review_policy"], "mode": "selective"}}, feedback_calibration={"sample_count": 3})
        self.assertEqual(route["recommendation"], "REJECT_OR_RETRY")
        self.assertEqual(route["effective_route"], "REJECT_OR_RETRY")

    def test_unverified_audio_reject_routes_to_human_review(self) -> None:
        candidates = [{
            "candidate_id": "c1",
            "auto_review": {
                "status": "rejected", "confidence": 0.2,
                "reasons": ["subtitle_incorrect"],
            },
            "multimodal_review": {
                "decision": "reject", "confidence": 0.9,
                "audio_evidence_available": False,
                "reasons": ["subtitle_incorrect"],
            },
        }]
        selective = {
            **SKILL,
            "review_policy": {**SKILL["review_policy"], "mode": "selective"},
        }

        route = route_selection_plan(
            self.plan, candidates, selective,
            feedback_calibration={"sample_count": 3},
        )

        self.assertEqual(route["recommendation"], "HUMAN_REVIEW")
        self.assertEqual(route["effective_route"], "HUMAN_REVIEW")
        self.assertEqual(route["hard_failures"], [])
        self.assertIn("audio_evidence_uncertain:c1", route["reasons"])

    def test_verified_audio_reject_stays_blocked(self) -> None:
        candidates = [{
            "candidate_id": "c1",
            "auto_review": {"status": "rejected", "confidence": 0.9},
            "multimodal_review": {
                "decision": "reject", "confidence": 0.9,
                "audio_evidence_available": True,
                "reasons": ["subtitle_incorrect"],
            },
        }]

        route = route_selection_plan(
            self.plan, candidates, SKILL,
            feedback_calibration={"sample_count": 3},
        )

        self.assertEqual(route["recommendation"], "REJECT_OR_RETRY")
        self.assertTrue(route["hard_failures"])

    def test_insufficient_samples_prevent_auto_recommendation(self) -> None:
        route = route_selection_plan(self.plan, self.candidates, SKILL, feedback_calibration={"sample_count": 2})
        self.assertEqual(route["recommendation"], "HUMAN_REVIEW")
        self.assertIn("insufficient_feedback_samples", route["reasons"])

    def test_model_local_experience_conflict_always_routes_to_human_review(self) -> None:
        candidates = [{
            **self.candidates[0],
            "experience_rescued": True,
            "risk_flags": ["model_local_experience_conflict"],
        }]
        selective = {
            **SKILL,
            "review_policy": {**SKILL["review_policy"], "mode": "selective"},
        }
        route = route_selection_plan(
            self.plan, candidates, selective,
            feedback_calibration={"sample_count": 3},
        )
        self.assertEqual(route["effective_route"], "HUMAN_REVIEW")
        self.assertIn("model_local_experience_conflict:c1", route["reasons"])

    def test_paired_experience_fast_export_can_continue_with_insufficient_feedback(self) -> None:
        candidate = {
            "candidate_id": "c1",
            "auto_review": {"status": "needs_review", "confidence": 0.5, "reasons": ["subtitle_incorrect"]},
            "multimodal_review": {"decision": "needs_human_review", "confidence": 0.0, "reasons": ["subtitle_incorrect"]},
            "local_experience": {"positive_similarity": 0.9},
            "reference_audio_fit": 0.9,
            "experience_export": {"reference_similarity": 0.9},
        }
        skill = {
            **SKILL,
            "selection": {"experience_assisted_export": {"enabled": True, "minimum_reference_similarity": 0.65}},
        }
        route = route_selection_plan(self.plan, [candidate], skill, feedback_calibration={"sample_count": 0})
        self.assertEqual(route["effective_route"], "AUTO_CONTINUE")
        self.assertTrue(route["experience_assisted_export"])

    def test_route_artifact_schema_declares_the_three_routes(self) -> None:
        schema_path = Path(__file__).resolve().parents[1] / "schemas" / "plan_decision.schema.json"
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        self.assertEqual(
            schema["properties"]["recommendation"]["enum"],
            ["AUTO_CONTINUE", "HUMAN_REVIEW", "REJECT_OR_RETRY"],
        )


if __name__ == "__main__":
    unittest.main()
