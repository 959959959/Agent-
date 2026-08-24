import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import auto_run


MODULE_PATH = Path(__file__).with_name("步骤6-画面匹配.py")
SPEC = importlib.util.spec_from_file_location("step6_product_identity", MODULE_PATH)
STEP6 = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(STEP6)


POLICY = {
    "_visual_policy": {
        "unknown_identity_action": "review",
        "detail_alignment": "ranking_only",
    },
    "_quality_gates": {"unknown_product_action": "review"},
    "_output_modes": {
        "default": "auto",
        "outfit_bundle": {
            "max_items": 3,
            "require_each_item_spoken": True,
            "require_each_item_visible": True,
            "allow_unrelated_items": False,
        },
    },
}


class Step6ProductIdentityTests(unittest.TestCase):
    def test_quality_gate_accepts_open_skirt_range_with_one_missing_frame(self):
        frames = {
            timestamp: "展开全貌#product=裙子|白色|纯色"
            for timestamp in range(0, 4000, 500)
            if timestamp != 2000
        }

        self.assertTrue(STEP6._quality_range_is_compatible(
            frames, 0, 4000, "skirt", 500
        ))
        self.assertFalse(STEP6._quality_range_is_compatible(
            frames, 0, 4000, "top", 500
        ))

    def test_quality_gate_accepts_separate_single_frame_misses_in_selected_range(self):
        frames = {
            timestamp: "展开全貌#product=裙子|白色|纯色"
            for timestamp in range(0, 5000, 500)
            if timestamp not in {1000, 3000}
        }

        self.assertTrue(STEP6._quality_range_is_compatible(
            frames, 0, 5000, "skirt", 500
        ))

        frames[1000] = "展开全貌#product=上衣|白色|纯色"
        frames[1500] = "展开全貌#product=上衣|白色|纯色"
        self.assertFalse(STEP6._quality_range_is_compatible(
            frames, 0, 5000, "skirt", 500
        ))

    def test_active_candidates_bridge_one_missing_same_category_frame(self):
        frames = {
            timestamp: "展开全貌#product=裙子|白色|纯色"
            for timestamp in range(0, 8000, 500)
            if timestamp != 3500
        }
        slot = {
            "target_timerange": {"start": 0, "duration": 4_000_000},
            "meta": {"text": "这个裙子去搭很漂亮", "src_start_ms": 0, "src_end_ms": 8000},
        }

        candidates = STEP6._active_global_candidates(
            slot,
            [(0, 8000)],
            {(0, 8000): "skirt|未知|未知"},
            frames,
            8000,
            False,
        )

        self.assertTrue(candidates)
        self.assertTrue(all(item["requested_product"] == "skirt" for item in candidates))

    def test_exact_same_product_identity_passes(self):
        result = STEP6._product_identity_decision(
            "上衣|黑色|纯色", "上衣|黑色|纯色"
        )
        self.assertEqual(result["decision"], "pass")

    def test_equivalent_color_and_pattern_wording_passes(self):
        result = STEP6._product_identity_decision(
            "裙子|白色|花卉", "裙子|白色底|花朵"
        )
        self.assertEqual(result["decision"], "pass")

    def test_wrong_category_or_known_color_is_blocked(self):
        for observed in ("裙子|黑色|纯色", "上衣|白色|纯色"):
            with self.subTest(observed=observed):
                result = STEP6._product_identity_decision(
                    "上衣|黑色|纯色", observed
                )
                self.assertEqual(result["decision"], "block")

    def test_same_category_without_identity_attributes_requires_review(self):
        result = STEP6._product_identity_decision(
            "上衣", "上衣|黑色|纯色"
        )
        self.assertEqual(result["decision"], "review")

    def test_full_body_same_product_is_kept_with_detail_warning(self):
        slot = {
            "target_timerange": {"start": 0, "duration": 4_000_000},
            "meta": {
                "text": "看清楚这个袖口细节",
                "src_start_ms": 0,
                "src_end_ms": 4000,
                "product_id": "上衣|黑色|纯色",
            },
        }
        frames = {
            timestamp: "展开全貌#product=上衣|黑色|纯色"
            for timestamp in range(0, 4000, 500)
        }
        interval = (0, 4000)

        candidates = STEP6._active_global_candidates(
            slot, [interval], {interval: "top|未知|未知"}, frames, 4000, False
        )

        self.assertTrue(candidates)
        self.assertEqual(candidates[0]["product_identity_decision"], "pass")
        self.assertEqual(candidates[0]["preferred_action"], "detail")
        self.assertEqual(candidates[0]["selected_action"], "full")
        self.assertEqual(candidates[0]["detail_alignment"], "warn")

    def test_step4_identity_uncertainty_falls_back_to_category_warn(self):
        slot = {
            "target_timerange": {"start": 0, "duration": 4_000_000},
            "meta": {
                "text": "展示这个",
                "src_start_ms": 0,
                "src_end_ms": 4000,
                "product_id": "上衣|棕色|织物",
                "product_id_source": "step4_visual_or_metadata",
            },
        }
        frames = {
            timestamp: "展开全貌#product=上衣|白色|纯色"
            for timestamp in range(0, 4000, 500)
        }

        candidates = STEP6._active_global_candidates(
            slot, [(0, 4000)], {(0, 4000): "top|未知|未知"}, frames, 4000, False
        )

        self.assertTrue(candidates)
        self.assertEqual(candidates[0]["product_identity_decision"], "review")

    def test_unknown_identity_uses_continuous_category_display(self):
        # Frame-level identity labels can change across one continuous take;
        # that is a WARN/review case, not a reason to discard the take.
        slot = {
            "target_timerange": {"start": 0, "duration": 8_000_000},
            "meta": {
                "text": "展示这个",
                "src_start_ms": 0,
                "src_end_ms": 8000,
                "visual_events": [
                    {"product_id": "上衣|未知|未知", "start_ms": 0, "end_ms": 8000}
                ],
            },
        }
        frames = {
            **{
                timestamp: "展开全貌#product=上衣|黑色|纯色"
                for timestamp in range(0, 4000, 500)
            },
            **{
                timestamp: "展开全貌#product=上衣|白色|纯色"
                for timestamp in range(4000, 8000, 500)
            },
        }
        candidates = STEP6._active_global_candidates(
            slot, [(0, 8000)], {(0, 8000): "top|未知|未知"}, frames, 8000, False
        )
        self.assertTrue(candidates)
        self.assertEqual(candidates[0]["product_identity_decision"], "review")

    def test_identity_pass_candidate_outranks_unknown_candidate(self):
        slot = {
            "target_timerange": {"start": 0, "duration": 4_000_000},
            "meta": {
                "text": "展示这个",
                "src_start_ms": 0,
                "src_end_ms": 4000,
                "product_id": "上衣|黑色|纯色",
            },
        }
        frames = {
            **{
                timestamp: "展开全貌#product=上衣|未知|未知"
                for timestamp in range(0, 4000, 500)
            },
            **{
                timestamp: "展开全貌#product=上衣|黑色|纯色"
                for timestamp in range(6000, 10000, 500)
            },
        }
        intervals = [(0, 4000), (6000, 10000)]

        candidates = STEP6._active_global_candidates(
            slot,
            intervals,
            {item: "top|未知|未知" for item in intervals},
            frames,
            10000,
            False,
        )
        ranked = sorted(candidates, key=lambda item: float(item["score"]), reverse=True)

        self.assertEqual(ranked[0]["range"], (6000, 10000))
        self.assertEqual(ranked[0]["product_identity_decision"], "pass")

    def test_identity_intervals_never_cross_two_different_products(self):
        frames = {
            **{
                timestamp: "展开全貌#product=上衣|黑色|纯色"
                for timestamp in range(0, 4000, 500)
            },
            **{
                timestamp: "展开全貌#product=上衣|白色|纯色"
                for timestamp in range(4000, 8000, 500)
            },
        }

        intervals = STEP6.identity_compatible_open_garment_intervals(
            frames, 8000, "top", None, 4000
        )

        self.assertEqual(intervals, [(0, 4000), (4000, 8000)])

    def test_visual_slots_do_not_coalesce_two_same_category_products(self):
        slots = [
            {
                "audio_index": 0,
                "target_timerange": {"start": 0, "duration": 4_000_000},
                "meta": {"text": "黑色上衣", "product_id": "上衣|黑色|纯色"},
            },
            {
                "audio_index": 0,
                "target_timerange": {"start": 4_000_000, "duration": 4_000_000},
                "meta": {"text": "白色上衣", "product_id": "上衣|白色|纯色"},
            },
        ]

        result = STEP6._coalesce_compatible_audio_visual_slots(slots)

        self.assertEqual(len(result), 2)

    def test_full_outfit_frame_can_verify_each_spoken_product(self):
        label = (
            "效果展示#product=上衣|黑色|纯色"
            "#visible_products=上衣|黑色|纯色;;裙子|白色|纯色"
        )
        frames = {timestamp: label for timestamp in range(0, 4000, 500)}

        top_ranges = STEP6.identity_compatible_open_garment_intervals(
            frames, 4000, "top", "上衣|黑色|纯色", 4000
        )
        skirt_ranges = STEP6.identity_compatible_open_garment_intervals(
            frames, 4000, "skirt", "裙子|白色|纯色", 4000
        )
        observed, conflict, visible = STEP6._range_product_identity(
            frames, 0, 4000, "裙子|白色|纯色"
        )

        self.assertEqual(top_ranges, [(0, 4000)])
        self.assertEqual(skirt_ranges, [(0, 4000)])
        self.assertEqual(observed, "裙子|白色|纯色")
        self.assertFalse(conflict)
        self.assertEqual(len(visible), 2)

    def test_related_outfit_passes_when_every_product_is_spoken_and_visible(self):
        slots = [
            {"meta": {"product_id": "top-a", "outfit_group_id": "look-1", "outfit_product_ids": ["top-a", "skirt-b"]}},
            {"meta": {"product_id": "skirt-b", "outfit_group_id": "look-1", "outfit_product_ids": ["top-a", "skirt-b"]}},
        ]
        selected = [
            {"requested_product_id": "top-a", "product_identity_decision": "pass", "detail_alignment": "warn"},
            {"requested_product_id": "skirt-b", "product_identity_decision": "pass", "detail_alignment": "pass"},
        ]

        summary = STEP6._product_match_summary(slots, selected, POLICY)

        self.assertEqual(summary["decision"], "pass")
        self.assertEqual(summary["output_mode"], "outfit_bundle")
        self.assertEqual(summary["detail_warning_count"], 1)

    def test_outfit_missing_verified_visual_requires_review(self):
        slots = [
            {"meta": {"product_id": "top-a", "outfit_group_id": "look-1"}},
            {"meta": {"product_id": "skirt-b", "outfit_group_id": "look-1"}},
        ]
        selected = [
            {"requested_product_id": "top-a", "product_identity_decision": "pass"},
            {"requested_product_id": "skirt-b", "product_identity_decision": "review"},
        ]

        summary = STEP6._product_match_summary(slots, selected, POLICY)

        self.assertEqual(summary["decision"], "review")
        self.assertTrue(summary["requires_human_review"])
        self.assertEqual(summary["visible_verified_product_ids"], ["top-a"])

    def test_unknown_identity_auto_continues_when_human_review_is_disabled(self):
        policy = {
            **POLICY,
            "_human_review": {"required": False},
            "_quality_gates": {
                "unknown_product_action": "review",
                "require_human_review": False,
            },
        }
        slots = [{"meta": {"product_id": "top-a"}}]
        selected = [
            {
                "requested_product_id": "top-a",
                "product_identity_decision": "review",
            }
        ]

        summary = STEP6._product_match_summary(slots, selected, policy)

        self.assertEqual(summary["decision"], "pass")
        self.assertFalse(summary["requires_human_review"])
        self.assertTrue(summary["unknown_identity_auto_accepted"])
        self.assertTrue(summary["review_reasons"])

    def test_unrelated_or_more_than_three_products_are_blocked(self):
        unrelated = [
            {"meta": {"product_id": "top-a", "outfit_group_id": "look-1"}},
            {"meta": {"product_id": "skirt-b", "outfit_group_id": "look-2"}},
        ]
        four_items = [
            {"meta": {"product_id": f"item-{index}", "outfit_group_id": "look-1"}}
            for index in range(4)
        ]

        for slots in (unrelated, four_items):
            selected = [
                {"requested_product_id": item["meta"]["product_id"], "product_identity_decision": "pass"}
                for item in slots
            ]
            with self.subTest(count=len(slots)):
                summary = STEP6._product_match_summary(slots, selected, POLICY)
                self.assertEqual(summary["decision"], "block")

    def test_auto_run_pauses_review_and_rejects_block(self):
        with tempfile.TemporaryDirectory() as temp:
            draft = Path(temp)
            report = draft / "step6_product_match.json"
            report.write_text(
                json.dumps({"decision": "review", "review_reasons": ["身份未知"]}),
                encoding="utf-8",
            )
            self.assertEqual(
                auto_run.step6_product_review_state(draft)["decision"], "review"
            )

            report.write_text(
                json.dumps({"decision": "pass"}), encoding="utf-8"
            )
            self.assertIsNone(auto_run.step6_product_review_state(draft))

            report.write_text(
                json.dumps({"decision": "block", "block_reasons": ["错商品"]}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "错商品"):
                auto_run.step6_product_review_state(draft)


if __name__ == "__main__":
    unittest.main()
