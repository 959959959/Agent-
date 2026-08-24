import unittest
from pathlib import Path

from live_clip_agent.auto_review import review_candidates
from live_clip_agent.candidate_generator import (
    _excluded_by_price_policy,
    _matches_discard_policy,
    generate_candidates,
)
from live_clip_agent.candidate_ranker import plan_segments, rank_candidates
from live_clip_agent.contracts import load_skill, load_style_pack
from live_clip_agent.editing_styles import compose_editing_style
from live_clip_agent.agentic_execution import AgentExecutionController
from live_clip_agent.execution_graph import default_execution_graph


ROOT = Path(__file__).resolve().parent.parent


class EditingStyleProfileTests(unittest.TestCase):
    def setUp(self):
        base = load_skill(ROOT / "config/skills/fashion_live_v1.json")
        style = load_style_pack(
            ROOT / "config/style_packs/fashion_human_feedback_replay.json"
        )
        self.skill = compose_editing_style(base, style)

    def test_base_and_bundled_skill_share_production_hard_rules(self):
        base = load_skill(ROOT / "config/skills/fashion_live_v1.json")
        bundled = load_skill(ROOT / "skills/fashion-live-clip/skill.json")
        for skill in (base, bundled):
            self.assertFalse(skill["selection"]["product_demo_only"])
            self.assertTrue(skill["selection"]["enforce_clothing_display_only"])
            self.assertFalse(skill["selection"]["merge_only_same_category"])
            self.assertEqual(skill["selection"]["split_reorderable_topics_min_ms"], 3000)
            self.assertTrue(skill["selection"]["allow_multimodal_approved_below_min_score"])
            self.assertEqual(skill["selection"]["min_display_fragment_ms"], 4000)
            self.assertTrue(skill["selection"]["require_model_visual_matching"])
            self.assertEqual(skill["subtitle_rules"]["max_chars_per_line"], 12)
            self.assertEqual(skill["packaging_rules"]["flash_black_duration_ms"], 500)

    def test_style_switch_composes_a_distinct_workflow(self):
        self.assertEqual(self.skill["skill_id"], "fashion_live_human_feedback_replay")
        self.assertFalse(self.skill["selection"]["product_demo_only"])
        self.assertTrue(self.skill["selection"]["enforce_clothing_display_only"])
        self.assertEqual(self.skill["selection"]["allowed_category_ids"], [])
        self.assertEqual(self.skill["selection"]["min_segment_ms"], 1000)
        self.assertEqual(self.skill["selection"]["min_display_fragment_ms"], 4000)
        self.assertEqual(self.skill["selection"]["active_multi_target_ms"], 8000)
        self.assertEqual(self.skill["selection"]["active_multi_min_ms"], 6000)
        self.assertEqual(self.skill["selection"]["active_multi_max_ms"], 12000)
        self.assertTrue(self.skill["selection"]["require_model_visual_matching"])
        self.assertEqual(self.skill["duration"]["target_seconds"], 35.4)
        self.assertEqual(self.skill["packaging_rules"]["max_flower_texts"], 0)
        self.assertFalse(self.skill["packaging_rules"]["flower_text_enabled"])
        self.assertTrue(self.skill["packaging_rules"]["sound_effects_enabled"])
        self.assertEqual(self.skill["packaging_rules"]["transition_style"], "flash_black")
        self.assertEqual(self.skill["packaging_rules"]["flash_black_duration_ms"], 500)
        self.assertEqual(self.skill["subtitle_rules"]["max_chars_per_line"], 12)
        self.assertEqual(self.skill["packaging_rules"]["max_transitions"], 2)
        self.assertFalse(self.skill["packaging_rules"]["flash_black_on_every_source_change"])
        self.assertTrue(self.skill["packaging_rules"]["flash_black_only_on_product_switch"])
        self.assertTrue(self.skill["packaging_rules"]["mirror_on_source_change"])
        self.assertEqual(
            self.skill["packaging_rules"]["default_bgm_name"],
            "优雅慵懒的爵士酒馆音乐 黑桃玛歌",
        )
        self.assertFalse(self.skill["packaging_rules"]["open_editor_between_steps"])
        self.assertIn("visual_match", self.skill["automation_rules"]["required_tools"])
        self.assertEqual(self.skill["automation_rules"]["parameters"]["bgm_level"], 3)

    def test_current_style_applies_only_bounded_upgrade_to_old_snapshot(self):
        old_snapshot = dict(self.skill)
        old_snapshot["selection"] = {
            **self.skill["selection"],
            "product_demo_only": False,
            "allowed_category_ids": [],
            "min_display_fragment_ms": 1000,
        }
        old_snapshot["subtitle_rules"] = {"max_chars_per_line": 15}
        old_snapshot["packaging_rules"] = {
            **self.skill["packaging_rules"],
            "flash_black_duration_ms": 200,
            "max_transitions": 7,
        }
        old_snapshot["duration"] = {
            **self.skill["duration"],
            "target_seconds": 21.7,
        }
        old_snapshot["ranking"] = {
            "weights": {**self.skill["ranking"]["weights"], "hook": 0.333}
        }
        style = load_style_pack(
            ROOT / "config/style_packs/fashion_human_feedback_replay.json"
        )

        refreshed = compose_editing_style(old_snapshot, style)

        self.assertFalse(refreshed["selection"]["product_demo_only"])
        self.assertTrue(refreshed["selection"]["enforce_clothing_display_only"])
        self.assertEqual(refreshed["selection"]["allowed_category_ids"], [])
        self.assertEqual(refreshed["selection"]["min_segment_ms"], 1000)
        self.assertEqual(refreshed["selection"]["min_display_fragment_ms"], 4000)
        self.assertEqual(refreshed["selection"]["active_multi_target_ms"], 8000)
        self.assertEqual(refreshed["selection"]["active_multi_min_ms"], 6000)
        self.assertEqual(refreshed["selection"]["active_multi_max_ms"], 12000)
        self.assertTrue(refreshed["selection"]["require_model_visual_matching"])
        self.assertEqual(refreshed["subtitle_rules"]["max_chars_per_line"], 12)
        self.assertEqual(refreshed["packaging_rules"]["flash_black_duration_ms"], 500)
        self.assertEqual(refreshed["packaging_rules"]["max_transitions"], 2)
        self.assertFalse(refreshed["packaging_rules"]["flash_black_on_every_source_change"])
        self.assertTrue(refreshed["packaging_rules"]["flash_black_only_on_product_switch"])
        self.assertEqual(refreshed["duration"]["target_seconds"], 21.7)
        self.assertEqual(refreshed["ranking"]["weights"]["hook"], 0.333)
        self.assertEqual(refreshed["editing_style"]["base_skill_id"], "fashion_live_cn")

    def test_manual_discard_and_price_feedback_are_enforced(self):
        self.assertTrue(
            _matches_discard_policy("感谢大家第一次来到我直播间", self.skill)
        )
        self.assertTrue(
            _excluded_by_price_policy("300来块钱一整套", "price_cta", self.skill)
        )
        self.assertFalse(
            _excluded_by_price_policy("今天到手199元", "price_cta", self.skill)
        )
        self.assertFalse(_excluded_by_price_policy("260上车一号链接", "price_cta", self.skill))
        self.assertTrue(_excluded_by_price_policy("360上车", "price_cta", self.skill))

    def test_style_hardens_required_steps_against_agent_changes(self):
        graph = default_execution_graph({"bgm_level": 10})
        for node in graph["nodes"]:
            if node["id"] == "visual_match":
                node["enabled"] = False
                node["status"] = "skipped"
        graph["parameters"]["bgm_level"] = 0
        hardened = AgentExecutionController._enforce_skill_execution_policy(
            graph, self.skill
        )
        visual = next(node for node in hardened["nodes"] if node["id"] == "visual_match")
        watermark = next(node for node in hardened["nodes"] if node["id"] == "watermark")
        self.assertTrue(visual["enabled"])
        self.assertEqual(visual["status"], "pending")
        self.assertFalse(watermark["enabled"])
        self.assertEqual(hardened["parameters"]["bgm_level"], 3)

    def test_document_example_keeps_only_clothing_display_segments(self):
        rows = [
            (2000, 4300, "感谢大家第一次来到我直播间", "discard"),
            (4300, 6500, "其实拍与不拍东西都无所谓", "金句"),
            (6500, 8300, "大家可以看一下可以吗", "discard"),
            (8300, 11300, "看一下也不用一比一的全部这样抱过来", "discard"),
            (11300, 12900, "你们真的好那个傻的", "discard"),
            (12900, 16700, "我给你们看一下这一件这个衣服只有13件库存", "爆点"),
            (16700, 18100, "你看到面料细节吗", "展示衣服"),
            (18100, 19400, "其实一件好不好", "discard"),
            (19400, 20800, "你看下面是这样的", "展示衣服"),
            (20800, 21600, "还13件", "discard"),
            (21600, 25200, "这本来原版是1300清货他们都产也不让了", "痛点"),
            (25200, 27100, "大家也知道现在假货很行", "痛点"),
            (27100, 29300, "正版只有我们直播间", "痛点"),
            (29300, 31800, "300来块钱一整套给他们就行", "价格"),
            (31800, 36700, "这样子一整套大家一定要看清楚我们的里面", "展示衣服"),
            (36700, 41100, "我给你看一下我们里面全部都是真的不是假的", "展示衣服"),
            (41100, 44600, "我搞一下这个看到没有来这样子看到吗", "展示衣服"),
            (44600, 46200, "这里面是一个真吊牌", "展示衣服"),
            (46200, 48000, "然后这里面还是真的", "展示衣服"),
            (48000, 50700, "还一个等于发一拍四件就这么简单", "金句"),
            (50700, 51200, "知道吧", "discard"),
        ]
        sentences = [
            {
                "sentence_id": f"sentence_{index:05d}",
                "start_ms": start,
                "end_ms": end,
                "text": text,
                "confidence": 0.95,
                "words": [],
            }
            for index, (start, end, text, _label) in enumerate(rows, 1)
        ]
        labels = {text: label for _start, _end, text, label in rows}

        def classifier(items, _skill):
            return [(index, labels[item["text"]]) for index, item in enumerate(items)]

        candidates = generate_candidates(sentences, self.skill, classifier=classifier)
        ranked = review_candidates(rank_candidates(candidates, self.skill), self.skill)
        segments = plan_segments(ranked, self.skill)
        self.assertTrue(segments)
        self.assertTrue(
            all(item["category"] in {"爆点", "展示衣服"} for item in segments)
        )
        display_starts = [item["src_start_ms"] for item in segments if item["category"] == "展示衣服"]
        self.assertEqual(display_starts, sorted(display_starts))
        duration_seconds = sum(
            item["src_end_ms"] - item["src_start_ms"] for item in segments
        ) / 1000
        self.assertGreaterEqual(duration_seconds, 8.0)
        self.assertTrue(self.skill["content_policy"]["logic_complete_over_duration"])
        self.assertNotIn("300来块钱", "".join(item["text"] for item in segments))

    def test_adjacent_four_second_topics_remain_distinct_and_source_ordered(self):
        sentences = [
            {"sentence_id": "hook", "start_ms": 0, "end_ms": 4000, "text": "独家库存品质保证", "words": []},
            {"sentence_id": "price", "start_ms": 4000, "end_ms": 8000, "text": "本来批发价格三百多", "words": []},
            {"sentence_id": "demo", "start_ms": 8000, "end_ms": 12000, "text": "亚麻面料整套搭配", "words": []},
        ]
        labels = {"hook": "爆点", "price": "价格", "demo": "展示衣服"}

        candidates = generate_candidates(
            sentences,
            self.skill,
            classifier=lambda items, _skill: [
                (index, labels[item["sentence_id"]]) for index, item in enumerate(items)
            ],
        )

        self.assertEqual(len(candidates), 3)
        ranked = review_candidates(rank_candidates(candidates, self.skill), self.skill)
        segments = plan_segments(ranked, self.skill)
        self.assertEqual(
            [item["category"] for item in segments],
            ["爆点", "价格", "展示衣服"],
        )


if __name__ == "__main__":
    unittest.main()
