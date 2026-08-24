from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from live_clip_agent.contracts import ContractError, load_skill


ROOT = Path(__file__).resolve().parents[1]
CONFIG_SKILL = ROOT / "config/skills/fashion_live_v1.json"
PACKAGE_SKILL = ROOT / "skills/fashion-live-clip/skill.json"
GENERIC_SKILL = ROOT / "skills/highlight-60s/skill.json"
SCHEMA = ROOT / "schemas/skill.schema.json"

CONTRACT_KEYS = (
    "contract_profile",
    "version",
    "output",
    "duration",
    "output_modes",
    "content_policy",
    "visual_policy",
    "human_review",
    "review_policy",
    "packaging_rules",
    "quality_gates",
    "failure_policy",
)


class FashionLiveV1ContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_skill(CONFIG_SKILL)
        self.package = load_skill(PACKAGE_SKILL)

    def test_config_and_package_share_the_approved_contract(self):
        for key in CONTRACT_KEYS:
            self.assertEqual(self.config[key], self.package[key], key)

    def test_duration_output_and_outfit_limits_are_locked(self):
        self.assertEqual(self.config["output"]["final_videos_per_task"], 1)
        self.assertEqual(
            self.config["duration"],
            {
                "min_seconds": 8,
                "target_seconds": 12,
                "max_seconds": 86400,
                "target_range_seconds": {"min": 8, "max": 86400},
                "review_below_seconds": 8,
                "allow_short_when_required_content_complete": False,
                "short_min_seconds": 8,
            },
        )
        modes = self.config["output_modes"]
        self.assertEqual(set(modes["allowed"]), {"single_product", "outfit_bundle"})
        self.assertEqual(modes["outfit_bundle"]["max_items"], 3)
        self.assertTrue(modes["outfit_bundle"]["require_each_item_spoken"])
        self.assertTrue(modes["outfit_bundle"]["require_each_item_visible"])
        self.assertFalse(modes["outfit_bundle"]["allow_unrelated_items"])

    def test_audio_first_priority_and_visual_gate_are_locked(self):
        self.assertEqual(
            self.config["content_policy"]["priority"],
            ["product_detail", "quote", "price", "cta"],
        )
        self.assertFalse(self.config["content_policy"]["allow_discarded_content_top_up"])
        visual = self.config["visual_policy"]
        self.assertEqual(visual["unknown_identity_action"], "review")
        self.assertEqual(visual["conflict_identity_action"], "block")
        self.assertEqual(visual["detail_alignment"], "ranking_only")
        self.assertTrue(visual["allow_same_product_visual_reuse"])

    def test_review_and_packaging_policy_are_locked(self):
        self.assertEqual(self.config["human_review"]["stage"], "before_draft_export")
        self.assertTrue(self.config["human_review"]["immutable_snapshot"])
        packaging = self.config["packaging_rules"]
        self.assertEqual(set(packaging["required_features"]), {"subtitle", "bgm", "transition"})
        self.assertFalse(packaging["flower_text_enabled"])
        self.assertEqual(packaging["max_flower_texts"], 0)
        self.assertTrue(packaging["remove_opening_flower_text"])
        self.assertTrue(self.config["quality_gates"]["minimum_viability_only"])
        self.assertFalse(self.config["quality_gates"]["forbid_flower_text"])
        self.assertFalse(self.config["quality_gates"]["require_vertical_video"])
        self.assertFalse(self.config["human_review"]["required"])
        self.assertEqual(self.config["review_policy"]["mode"], "automatic")
        self.assertTrue(self.config["review_policy"]["disable_human_review"])
        self.assertEqual(self.config["review_policy"]["audit_sample_rate"], 0.0)
        self.assertEqual(self.config["review_policy"]["max_auto_share"], 1.0)

    def test_contract_loader_rejects_business_rule_drift(self):
        invalid_cases = []

        too_short = copy.deepcopy(self.config)
        too_short["duration"]["min_seconds"] = 7
        invalid_cases.append((too_short, "8 秒为硬下限"))

        invalid_ceiling = copy.deepcopy(self.config)
        invalid_ceiling["duration"]["max_seconds"] = 7
        invalid_cases.append((invalid_ceiling, "min <= target <= max"))

        short_bypass = copy.deepcopy(self.config)
        short_bypass["duration"]["allow_short_when_required_content_complete"] = True
        invalid_cases.append((short_bypass, "禁止不足 8 秒"))

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for index, (payload, message) in enumerate(invalid_cases):
                path = root / f"invalid_{index}.json"
                path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
                with self.subTest(message=message), self.assertRaisesRegex(ContractError, message):
                    load_skill(path)

    def test_generic_skill_remains_backward_compatible(self):
        self.assertEqual(load_skill(GENERIC_SKILL)["skill_id"], "highlight_60s")

    def test_selective_policy_can_disable_mandatory_human_gate(self):
        selective = copy.deepcopy(self.config)
        selective["review_policy"]["mode"] = "selective"
        selective["human_review"]["required"] = False
        selective["quality_gates"]["require_human_review"] = False
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "selective.json"
            path.write_text(json.dumps(selective, ensure_ascii=False), encoding="utf-8")
            loaded = load_skill(path)
        self.assertEqual(loaded["review_policy"]["mode"], "selective")
        self.assertFalse(loaded["human_review"]["required"])

    def test_schema_exposes_the_v1_contract_sections(self):
        schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
        properties = schema["properties"]
        for key in (
            "contract_profile", "duration", "output_modes", "content_policy",
            "visual_policy", "human_review", "packaging_rules", "quality_gates",
            "review_policy",
        ):
            self.assertIn(key, properties)
        self.assertEqual(
            properties["output_modes"]["properties"]["outfit_bundle"]
            ["properties"]["max_items"]["maximum"],
            3,
        )
        self.assertEqual(
            properties["content_policy"]["properties"]["strategy"]["const"],
            "audio_first_live_refinement",
        )


if __name__ == "__main__":
    unittest.main()
