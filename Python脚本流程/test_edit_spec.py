import json
import unittest
from pathlib import Path

from live_clip_agent.edit_spec import compile_edit_spec, validate_edit_spec
from live_clip_agent.analysis_pipeline import _normalize_legacy_implicit_must_preserve


ROOT = Path(__file__).resolve().parents[1]
SKILL_PATH = ROOT / "config/skills/fashion_live_v1.json"


class EditSpecTests(unittest.TestCase):
    def test_sales_request_compiles_to_semantic_boundaries(self):
        skill = json.loads(SKILL_PATH.read_text(encoding="utf-8"))
        spec = validate_edit_spec(compile_edit_spec(
            "只保留每个商品的带货卖点、价格和上链接，废话、闲聊以及链接后的内容都不要，输出多个视频",
            skill,
        ))
        self.assertEqual(spec["boundaries"]["start"], "first_product_claim")
        self.assertEqual(spec["boundaries"]["end"], "product_explanation_end")
        self.assertIn("filler", spec["intent"]["exclude"])
        self.assertIn("post_cta", spec["intent"]["exclude"])
        self.assertEqual(spec["intent"]["mode"], "batch")
        self.assertEqual(spec["source_constraints"]["explicit_ranges_ms"], [])

    def test_explicit_source_range_is_preserved_as_task_constraint(self):
        spec = compile_edit_spec(
            "只分析这个素材的20秒到28秒，保留价格和一号链接前的内容",
            SKILL_PATH,
        )
        self.assertEqual(
            spec["source_constraints"]["explicit_ranges_ms"],
            [{"start_ms": 20000, "end_ms": 28000}],
        )
        self.assertIn("price_cta", spec["intent"]["must_preserve"])

    def test_count_and_skill_limits_are_separate(self):
        spec = compile_edit_spec("输出3条不同的视频", SKILL_PATH)
        self.assertEqual(spec["output"]["requested_count"], 3)
        self.assertEqual(spec["output"]["max_count"], 20)

    def test_generic_skill_request_does_not_force_optional_price(self):
        spec = compile_edit_spec("按每个素材选择的 Skill 执行", SKILL_PATH)
        self.assertIn("price_cta", spec["intent"]["include"])
        self.assertNotIn("price_cta", spec["intent"]["must_preserve"])

    def test_explicit_sales_request_keeps_price_as_required(self):
        spec = compile_edit_spec("保留带货卖点和价格上链接", SKILL_PATH)
        self.assertIn("product_demo", spec["intent"]["must_preserve"])
        self.assertIn("price_cta", spec["intent"]["must_preserve"])

    def test_legacy_generic_snapshot_keeps_only_skill_required_content(self):
        skill = json.loads(SKILL_PATH.read_text(encoding="utf-8"))
        legacy = compile_edit_spec("按每个素材选择的 Skill 执行", skill)
        legacy["intent"]["must_preserve"] = ["product_demo", "price_cta"]

        normalized = _normalize_legacy_implicit_must_preserve(legacy, skill)

        self.assertEqual(normalized["intent"]["must_preserve"], ["product_demo"])
        self.assertEqual(legacy["intent"]["must_preserve"], ["product_demo", "price_cta"])

    def test_negated_include_signal_is_not_promoted_to_must_preserve(self):
        spec = compile_edit_spec("只保留展示，不要价格口播和闲聊", SKILL_PATH)
        self.assertNotIn("price_cta", spec["intent"]["must_preserve"])
        self.assertIn("smalltalk", spec["intent"]["must_avoid"])


if __name__ == "__main__":
    unittest.main()
