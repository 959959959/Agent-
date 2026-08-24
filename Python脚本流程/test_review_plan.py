from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from live_clip_agent.review_plan import (
    approve_review_plan,
    build_review_plan,
    create_policy_decision_snapshot,
    materialize_approved_segments,
    validate_materialized_approved_segments,
    verify_approved_snapshot,
)
from live_clip_agent.subtitle_segmentation import confirmed_text_subtitle_parts


class ReviewPlanTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.draft = self.root / "draft"
        self.work = self.root / "work"
        self.draft.mkdir()
        self.work.mkdir()
        segments = [
            {
                "candidate_id": "hook-1",
                "category_id": "hook",
                "text": "hook",
                "src_start_ms": 0,
                "src_end_ms": 8000,
                "src_dur_ms": 8000,
            },
            {
                "candidate_id": "demo-1",
                "category_id": "product_demo",
                "text": "product",
                "src_start_ms": 10000,
                "src_end_ms": 18000,
                "src_dur_ms": 8000,
            },
        ]
        evidence = {
            "decision": "PASS",
            "output_mode": "single_product",
            "expected_product_ids": ["sku-1"],
            "visible_verified_product_ids": ["sku-1"],
            "selected_display_ranges": [
                {
                    "audio_index": 0,
                    "product_id": "sku-1",
                    "source_range_ms": [20000, 28000],
                },
                {
                    "audio_index": 1,
                    "product_id": "sku-1",
                    "source_range_ms": [30000, 38000],
                },
            ],
        }
        (self.draft / "step4_segments.json").write_text(
            json.dumps(segments), encoding="utf-8"
        )
        (self.draft / "step6_product_match.json").write_text(
            json.dumps(evidence), encoding="utf-8"
        )
        self.plan = build_review_plan("task-1", self.draft, self.work)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def approve(self, payload: dict) -> dict:
        return approve_review_plan(
            self.plan, payload, self.work / "approved_plan.snapshot.json"
        )

    def test_builds_review_plan_with_product_and_visual_evidence(self) -> None:
        self.assertEqual("awaiting_review", self.plan["status"])
        self.assertEqual("PASS", self.plan["product_match"]["decision"])
        self.assertEqual(2, len(self.plan["items"]))
        self.assertEqual("sku-1", self.plan["items"][1]["visual_sequence"][0]["product_id"])
        self.assertEqual([], self.plan["items"][1]["visual_options"])
        self.assertTrue(self.plan["plan_sha256"])

    def test_preserve_supplement_candidates_are_visible_and_opt_in(self) -> None:
        segments = json.loads((self.draft / "step4_segments.json").read_text(encoding="utf-8"))
        segments[0]["human_preserved"] = True
        (self.draft / "step4_segments.json").write_text(
            json.dumps(segments), encoding="utf-8"
        )
        (self.work / "reselection_context.json").write_text(
            json.dumps({
                "mode": "preserve_and_supplement",
                "preserved_items": [{"src_start_ms": 0, "src_end_ms": 8000}],
            }), encoding="utf-8"
        )
        (self.work / "selection_fallback.json").write_text(
            json.dumps({"mode": "preserve_and_supplement", "candidate_ids": ["supp-1"]}),
            encoding="utf-8",
        )
        (self.work / "ranked_candidates.json").write_text(
            json.dumps({"candidates": [{
                "candidate_id": "supp-1", "start_ms": 18000, "end_ms": 20000,
                "text": "补选商品说明", "structure": ["product_demo"],
                "categories": ["product_demo"], "content_score": 0.42,
                "visual_events": [], "risk_flags": [],
            }]}), encoding="utf-8",
        )
        plan = build_review_plan("task-1", self.draft, self.work)
        supplement = next(item for item in plan["items"] if item["item_id"] == "supp-1")
        self.assertFalse(supplement["enabled"])
        self.assertTrue(supplement["review_only_candidate"])
        self.assertIn("supp-1", plan["supplement_review"]["candidate_ids"])
        self.assertIn("ranked_candidates", plan["source_artifacts"])
        snapshot = approve_review_plan(
            plan,
            {"items": [
                {"item_id": "hook-1"},
                {"item_id": "demo-1"},
                {"item_id": "supp-1", "enabled": True},
            ]},
            self.work / "approved_plan.snapshot.json",
        )
        self.assertEqual(["hook-1", "demo-1", "supp-1"], [item["item_id"] for item in snapshot["items"]])
        self.assertTrue(snapshot["items"][2]["segment"]["human_preserved"])

    def test_active_multi_visual_ranges_are_preserved_as_a_sequence(self) -> None:
        evidence_path = self.draft / "step6_product_match.json"
        evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
        evidence["selected_display_ranges"] = [
            {
                "audio_index": 1,
                "visual_slot_index": 0,
                "product_id": "sku-1",
                "source_range_ms": [30000, 34000],
            },
            {
                "audio_index": 1,
                "visual_slot_index": 1,
                "product_id": "sku-1",
                "source_range_ms": [35000, 39000],
            },
        ]
        evidence_path.write_text(json.dumps(evidence), encoding="utf-8")
        plan = build_review_plan("task-1", self.draft, self.work)
        self.assertEqual(2, len(plan["items"][1]["visual_sequence"]))
        self.assertEqual([], plan["items"][1]["visual_options"])

        snapshot = approve_review_plan(
            plan,
            {
                "items": [
                    {"item_id": "hook-1"},
                    {"item_id": "demo-1"},
                ]
            },
            self.work / "approved_plan.snapshot.json",
        )
        self.assertEqual(2, len(snapshot["items"][1]["selected_visuals"]))
        self.assertIsNone(snapshot["items"][1]["selected_visual"])
        materialize_approved_segments(snapshot, self.draft)
        overrides = json.loads(
            (self.draft / "step6_human_visual_overrides.json").read_text(encoding="utf-8")
        )
        self.assertEqual(2, len(overrides["items"][1]["selected_visuals"]))
        self.assertIsNone(overrides["items"][1]["selected_visual"])

    def test_sequence_can_replace_one_visual_with_verified_candidate(self) -> None:
        evidence_path = self.draft / "step6_product_match.json"
        evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
        evidence["selected_display_ranges"][1]["visual_candidate_ranges"] = [
            {
                "source_range_ms": [40000, 48000],
                "requested_product_type": "top",
                "product_identity_decision": "pass",
            },
        ]
        evidence_path.write_text(json.dumps(evidence), encoding="utf-8")
        plan = build_review_plan("task-1", self.draft, self.work)
        options = plan["items"][1]["visual_sequence"][0]["visual_options"]
        self.assertEqual([[30000, 38000], [40000, 48000]], [item["source_range_ms"] for item in options])
        snapshot = approve_review_plan(
            plan,
            {
                "items": [
                    {"item_id": "hook-1"},
                    {"item_id": "demo-1", "selected_visual_indices": [1], "selected_visual_ranges": [[40000, 48000]]},
                ]
            },
            self.work / "approved_plan.snapshot.json",
        )
        self.assertEqual([40000, 48000], snapshot["items"][1]["selected_visuals"][0]["source_range_ms"])

    def test_sequence_accepts_explicit_human_custom_visual_range(self) -> None:
        evidence_path = self.draft / "step6_product_match.json"
        evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
        evidence["selected_display_ranges"][1]["visual_candidate_ranges"] = [
            {"source_range_ms": [40000, 48000], "product_identity_decision": "pass"},
        ]
        evidence_path.write_text(json.dumps(evidence), encoding="utf-8")
        plan = build_review_plan("task-1", self.draft, self.work)
        snapshot = approve_review_plan(
            plan,
            {
                "items": [
                    {"item_id": "hook-1"},
                    {
                        "item_id": "demo-1",
                        "selected_visual_indices": [0],
                        "selected_visual_ranges": [[31000, 39000]],
                        "human_visual_overrides": [True],
                    },
                ]
            },
            self.work / "approved_plan.snapshot.json",
        )
        selected = snapshot["items"][1]["selected_visuals"][0]
        self.assertEqual([31000, 39000], selected["source_range_ms"])
        self.assertTrue(selected["human_visual_override"])
        self.assertEqual("human_confirmed", selected["product_identity_decision"])

    def test_sequence_allows_small_display_rounding_loss(self) -> None:
        """A legacy two-decimal review control may lose a few milliseconds."""
        snapshot = approve_review_plan(
            self.plan,
            {
                "items": [
                    {"item_id": "hook-1"},
                    {
                        "item_id": "demo-1",
                        "selected_visual_indices": [0],
                        "selected_visual_ranges": [[30000, 37990]],
                        "human_visual_overrides": [True],
                    },
                ]
            },
            self.work / "approved_plan.snapshot.json",
        )
        selected = snapshot["items"][1]["selected_visuals"][0]
        self.assertEqual([30000, 37990], selected["source_range_ms"])

    def test_sequence_rejects_meaningful_human_visual_shortening(self) -> None:
        with self.assertRaisesRegex(ValueError, "人工画面范围不能短于"):
            approve_review_plan(
                self.plan,
                {
                    "items": [
                        {"item_id": "hook-1"},
                        {
                            "item_id": "demo-1",
                            "selected_visual_indices": [0],
                            "selected_visual_ranges": [[30000, 37980]],
                            "human_visual_overrides": [True],
                        },
                    ]
                },
                self.work / "approved_plan.snapshot.json",
            )

    def test_human_custom_visual_range_cannot_exceed_source_duration(self) -> None:
        with self.assertRaisesRegex(ValueError, "原视频时长"):
            approve_review_plan(
                self.plan,
                {
                    "items": [
                        {"item_id": "hook-1"},
                        {
                            "item_id": "demo-1",
                            "selected_visual_indices": [0],
                            "selected_visual_ranges": [[35000, 43000]],
                            "human_visual_overrides": [True],
                        },
                    ]
                },
                self.work / "approved_plan.snapshot.json",
            )

    def test_sequence_cannot_use_unverified_visual_range(self) -> None:
        evidence_path = self.draft / "step6_product_match.json"
        evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
        evidence["selected_display_ranges"][1]["visual_candidate_ranges"] = [
            {"source_range_ms": [40000, 48000], "product_identity_decision": "pass"},
        ]
        evidence_path.write_text(json.dumps(evidence), encoding="utf-8")
        plan = build_review_plan("task-1", self.draft, self.work)
        with self.assertRaisesRegex(ValueError, "verified candidates"):
            self.approve_plan = approve_review_plan(
                plan,
                {"items": [{"item_id": "hook-1"}, {"item_id": "demo-1", "selected_visual_indices": [2]}]},
                self.work / "approved_plan.snapshot.json",
            )

    def test_approval_allows_reorder_and_inner_boundary_trim(self) -> None:
        snapshot = self.approve(
            {
                "items": [
                    {"item_id": "demo-1", "src_start_ms": 11000, "src_end_ms": 18000},
                    {"item_id": "hook-1", "src_start_ms": 1000, "src_end_ms": 8000},
                ]
            }
        )
        self.assertEqual(14000, snapshot["total_duration_ms"])
        self.assertEqual(["demo-1", "hook-1"], [item["item_id"] for item in snapshot["items"]])
        verified = verify_approved_snapshot(self.work / "approved_plan.snapshot.json")
        self.assertEqual(snapshot["snapshot_sha256"], verified["snapshot_sha256"])
        materialize_approved_segments(snapshot, self.draft)
        materialized = json.loads(
            (self.draft / "step4_segments.json").read_text(encoding="utf-8")
        )
        self.assertEqual(["demo-1", "hook-1"], [item["candidate_id"] for item in materialized])

    def test_human_subtitle_text_and_breaks_survive_downstream_materialization(self) -> None:
        snapshot = self.approve({
            "items": [
                {"item_id": "hook-1", "subtitle_text": "钩子改字\n第二句"},
                {"item_id": "demo-1"},
            ]
        })
        self.assertEqual(["钩子改字", "第二句"], snapshot["items"][0]["subtitle_breaks"])
        materialize_approved_segments(snapshot, self.draft)
        segments = json.loads((self.draft / "step4_segments.json").read_text(encoding="utf-8"))
        self.assertEqual("钩子改字\n第二句", segments[0]["subtitle_text"])
        self.assertEqual("钩子改字第二句", segments[0]["confirmed_text"])
        words = [
            {"text": "钩子", "start_ms": 0, "end_ms": 1000},
            {"text": "改字", "start_ms": 1000, "end_ms": 2000},
            {"text": "第二句", "start_ms": 2000, "end_ms": 3500},
        ]
        parts = confirmed_text_subtitle_parts(
            "钩子改字\n第二句", words, 0, 3500, 3500, max_chars=12
        )
        self.assertEqual(["钩子改字", "第二句"], [part[0] for part in parts])

    def test_long_subtitle_is_wrapped_without_changing_the_audio_unit(self) -> None:
        long_text = "前半句，" + "这是一段没有必要挤在同一行里的字幕" * 8
        snapshot = self.approve({
            "items": [
                {"item_id": "hook-1", "subtitle_text": long_text},
                {"item_id": "demo-1"},
            ]
        })
        lines = snapshot["items"][0]["subtitle_breaks"]
        self.assertGreater(len(lines), 1)
        self.assertTrue(all(len(line) <= 80 for line in lines))
        self.assertEqual(
            8000,
            snapshot["items"][0]["src_end_ms"] - snapshot["items"][0]["src_start_ms"],
        )

    def test_long_subtitle_prefers_semantic_connector_boundary(self) -> None:
        long_text = "假设我说这一句话然后字幕断开是按什么标准" + "这是一段补充说明" * 8
        snapshot = self.approve({
            "items": [
                {"item_id": "hook-1", "subtitle_text": long_text},
                {"item_id": "demo-1"},
            ]
        })
        lines = snapshot["items"][0]["subtitle_breaks"]
        self.assertEqual("假设我说这一句话", lines[0])
        self.assertTrue(all(len(line) <= 80 for line in lines))

    def test_eight_second_plan_is_valid_and_shorter_plan_is_rejected(self) -> None:
        payload = {
            "items": [
                {"item_id": "hook-1", "enabled": False},
                {"item_id": "demo-1", "src_end_ms": 17_000},
            ]
        }
        with self.assertRaisesRegex(ValueError, "at least 8 seconds"):
            self.approve(payload)
        payload["accept_short"] = True
        with self.assertRaisesRegex(ValueError, "at least 8 seconds"):
            self.approve(payload)
        payload["items"][1].pop("src_end_ms")
        snapshot = self.approve(payload)
        self.assertEqual(8000, snapshot["total_duration_ms"])
        self.assertFalse(snapshot["accept_short"])

    def test_rejects_unknown_items_boundary_extension_and_missing_product_demo(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown or duplicate"):
            self.approve({"items": [{"item_id": "invented"}], "accept_short": True})
        with self.assertRaisesRegex(ValueError, "only be trimmed"):
            self.approve(
                {
                    "items": [
                        {"item_id": "hook-1", "src_start_ms": -1},
                        {"item_id": "demo-1"},
                    ]
                }
            )
        with self.assertRaisesRegex(ValueError, "product-demo"):
            self.approve(
                {
                    "items": [
                        {"item_id": "hook-1"},
                        {"item_id": "demo-1", "enabled": False},
                    ],
                    "accept_short": True,
                }
            )

    def test_tampered_snapshot_cannot_resume(self) -> None:
        path = self.work / "approved_plan.snapshot.json"
        self.approve({"items": [{"item_id": "hook-1"}, {"item_id": "demo-1"}]})
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["items"][0]["src_start_ms"] = 1234
        path.chmod(0o666)
        path.write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "verification failed"):
            verify_approved_snapshot(path)

    def test_policy_snapshot_is_distinct_from_human_approval(self) -> None:
        route = {
            "effective_route": "AUTO_CONTINUE",
            "automation_confidence": 0.97,
            "feedback_model_version": "feedback-test",
        }
        path = self.work / "plan_decision.snapshot.json"
        snapshot = create_policy_decision_snapshot(self.plan, route, path)
        self.assertEqual(snapshot["decision_source"], "policy")
        self.assertEqual(snapshot["decision"], "AUTO_CONTINUE")
        self.assertNotIn("human_review_approved", snapshot["items"][0]["segment"])
        verified = verify_approved_snapshot(path)
        self.assertEqual(verified["snapshot_sha256"], snapshot["snapshot_sha256"])
        materialize_approved_segments(snapshot, self.draft)
        overrides = json.loads(
            (self.draft / "step6_human_visual_overrides.json").read_text(encoding="utf-8")
        )
        self.assertEqual(overrides["decision_source"], "policy")

    def test_approved_supplement_items_are_locked_like_preserved_items(self) -> None:
        segments = json.loads((self.draft / "step4_segments.json").read_text(encoding="utf-8"))
        segments[0]["review_supplement"] = True
        (self.draft / "step4_segments.json").write_text(
            json.dumps(segments, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        plan = build_review_plan("task-1", self.draft, self.work)
        snapshot = approve_review_plan(
            plan,
            {
                "items": [
                    {"item_id": "hook-1"},
                    {"item_id": "demo-1"},
                ]
            },
            self.work / "approved_plan.snapshot.json",
        )
        self.assertTrue(snapshot["items"][0]["segment"]["review_supplement"])
        self.assertTrue(snapshot["items"][0]["segment"]["human_preserved"])
        self.assertTrue(snapshot["items"][0]["human_preserved"])

    def test_tampered_plan_or_source_evidence_cannot_be_approved(self) -> None:
        self.plan["items"][0]["text"] = "tampered"
        with self.assertRaisesRegex(ValueError, "Review plan verification failed"):
            self.approve({"items": [{"item_id": "hook-1"}, {"item_id": "demo-1"}]})

        self.plan = build_review_plan("task-1", self.draft, self.work)
        (self.draft / "step6_product_match.json").write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "source evidence changed"):
            self.approve({"items": [{"item_id": "hook-1"}, {"item_id": "demo-1"}]})

    def test_step_four_cannot_expand_approved_boundaries(self) -> None:
        snapshot = self.approve(
            {
                "items": [
                    {"item_id": "demo-1", "src_start_ms": 11000, "src_end_ms": 18000},
                    {"item_id": "hook-1", "src_start_ms": 1000, "src_end_ms": 8000},
                ]
            }
        )
        materialize_approved_segments(snapshot, self.draft)
        segments = json.loads(
            (self.draft / "step4_segments.json").read_text(encoding="utf-8")
        )
        segments[0]["src_start_ms"] = 10000
        (self.draft / "step4_segments.json").write_text(
            json.dumps(segments), encoding="utf-8"
        )
        with self.assertRaisesRegex(ValueError, "expanded"):
            validate_materialized_approved_segments(snapshot, self.draft)


if __name__ == "__main__":
    unittest.main()
