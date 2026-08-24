from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from live_clip_agent.feedback_store import FeedbackStore
from live_clip_agent.review_plan import build_plan_feedback


class PlanFeedbackTests(unittest.TestCase):
    def setUp(self) -> None:
        self.plan = {
            "task_id": "task-1",
            "plan_sha256": "source-hash",
            "items": [
                {
                    "item_id": "hook-1",
                    "order": 0,
                    "text": "开头",
                    "src_start_ms": 0,
                    "src_end_ms": 4000,
                    "segment": {"product_id": "sku-1"},
                    "visual_sequence": [{"source_range_ms": [0, 4000]}],
                },
                {
                    "item_id": "demo-1",
                    "order": 1,
                    "text": "商品细节",
                    "src_start_ms": 5000,
                    "src_end_ms": 14000,
                    "segment": {"product_id": "sku-1"},
                    "visual_sequence": [{"source_range_ms": [5000, 14000]}],
                },
            ],
        }

    def test_builds_structured_diff_for_approval(self) -> None:
        snapshot = {
            "snapshot_sha256": "final-hash",
            "items": [
                {
                    "item_id": "demo-1",
                    "order": 0,
                    "src_start_ms": 5500,
                    "src_end_ms": 13500,
                    "segment": {"product_id": "sku-1"},
                    "selected_visuals": [{"source_range_ms": [15000, 23000]}],
                }
            ],
        }
        feedback = build_plan_feedback(self.plan, snapshot)
        kinds = {item["edit_type"] for item in feedback["operations"]}
        self.assertEqual(feedback["source_plan_sha256"], "source-hash")
        self.assertEqual(feedback["final_plan_sha256"], "final-hash")
        self.assertTrue({"delete_segment", "reorder_segment", "trim_audio_start", "trim_audio_end", "replace_visual"} <= kinds)

    def test_rejection_is_a_negative_plan_example(self) -> None:
        feedback = build_plan_feedback(self.plan, outcome="rejected", reason="商品画面不一致")
        self.assertEqual(feedback["outcome"], "rejected")
        self.assertEqual(feedback["operations"][0]["edit_type"], "reject_plan")
        self.assertEqual(feedback["metadata"]["reason"], "商品画面不一致")

    def test_records_subtitle_typo_and_sentence_break_changes(self) -> None:
        snapshot = {
            "snapshot_sha256": "subtitle-final",
            "items": [
                {
                    "item_id": "hook-1", "order": 0,
                    "src_start_ms": 0, "src_end_ms": 4000,
                    "subtitle_text": "开头修正\n第二句",
                    "segment": {"product_id": "sku-1"},
                    "selected_visuals": [{"source_range_ms": [0, 4000]}],
                },
                {
                    "item_id": "demo-1", "order": 1,
                    "src_start_ms": 5000, "src_end_ms": 14000,
                    "subtitle_text": "商品\n细节",
                    "segment": {"product_id": "sku-1"},
                    "selected_visuals": [{"source_range_ms": [5000, 14000]}],
                },
            ],
        }
        operations = build_plan_feedback(self.plan, snapshot)["operations"]
        kinds = [item["edit_type"] for item in operations]
        self.assertIn("correct_subtitle", kinds)
        self.assertIn("resegment_subtitle", kinds)

    def test_store_is_idempotent_and_decodes_operations(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            store = FeedbackStore(Path(temporary) / "knowledge.db")
            first = store.record_plan_feedback(
                "task-1", "source-hash", "final-hash", [{"edit_type": "replace_hook"}], skill_id="fashion_live_cn"
            )
            second = store.record_plan_feedback(
                "task-1", "source-hash", "final-hash", [{"edit_type": "replace_hook"}], skill_id="fashion_live_cn"
            )
            self.assertEqual(first, second)
            rows = store.list_plan_feedback(skill_id="fashion_live_cn")
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["operations"], [{"edit_type": "replace_hook"}])

    def test_model_false_positive_review_is_calibration_signal(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            store = FeedbackStore(Path(temporary) / "knowledge.db")
            for index in range(3):
                store.record_review(
                    session_id=f"session-{index}",
                    candidate_id="candidate-1",
                    skill_id="fashion_live_cn",
                    category_id="product_demo",
                    status="satisfied",
                    reason_codes=["model_false_positive:asr_incorrect"],
                    original_start_ms=0,
                    original_end_ms=8000,
                )
            calibration = store.feedback_calibration("fashion_live_cn")
            self.assertEqual(
                calibration["model_false_positive_counts"],
                {"asr_incorrect": 3},
            )

    def test_whole_plan_subtitle_breaks_become_reusable_calibration(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            store = FeedbackStore(Path(temporary) / "knowledge.db")
            store.record_plan_feedback(
                "task-1",
                "source-hash",
                "break-final",
                [{
                    "edit_type": "resegment_subtitle",
                    "before": ["商品细节然后报价"],
                    "after": ["商品细节", "然后报价"],
                }],
                skill_id="fashion_live_cn",
                outcome="approved",
            )
            calibration = store.feedback_calibration("fashion_live_cn")
            profile = calibration["subtitle_segmentation"]
            self.assertEqual(profile["sample_count"], 1)
            self.assertEqual(profile["boundary_count"], 1)
            self.assertIn("然后", profile["preferred_connectors"])
            policy = store.apply_feedback_calibration({}, "fashion_live_cn")["experience_policy"]
            self.assertIn("然后", policy["asr"]["segmentation"]["preferred_connectors"])


if __name__ == "__main__":
    unittest.main()
