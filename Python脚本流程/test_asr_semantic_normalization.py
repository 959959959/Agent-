import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from live_clip_agent.asr_pipeline import normalize_asr_result
from live_clip_agent.candidate_generator import generate_candidates
from live_clip_agent.contracts import load_skill
from live_clip_agent.selector import classify_by_skill


class AsrSemanticNormalizationTests(unittest.TestCase):
    def setUp(self):
        self.skill = load_skill(ROOT.parent / "config" / "skills" / "fashion_live_v1.json")

    def test_merges_product_word_split_across_sentence_boundary(self):
        raw = {
            "language": "zh",
            "sentences": [
                {"text": "品质原版", "start": 0, "end": 1200},
                {"text": "这件衣", "start": 1200, "end": 2600},
                {"text": "服大家都穿一穿", "start": 2600, "end": 4600},
                {"text": "二百九十九块钱上车", "start": 4600, "end": 6200},
            ],
        }

        normalized = normalize_asr_result(raw)
        sentences = normalized["sentences"]

        self.assertEqual(len(sentences), 3)
        self.assertEqual(sentences[1]["text"], "这件衣服大家都穿一穿")
        self.assertEqual(sentences[1]["start_ms"], 1200)
        self.assertEqual(sentences[1]["end_ms"], 4600)
        self.assertIn("衣服", sentences[1]["text"])
        self.assertIn("上身", sentences[1]["classification_text"])
        self.assertIn("衣服:sentence_boundary", "".join(sentences[1].get("boundary_normalizations", [])))

    def test_normalized_product_language_is_selected_as_product_demo(self):
        raw = {
            "language": "zh",
            "sentences": [
                {"text": "品质原版", "start": 0, "end": 1200},
                {"text": "这件衣", "start": 1200, "end": 2600},
                {"text": "服大家都穿一穿", "start": 2600, "end": 4600},
            ],
        }
        normalized = normalize_asr_result(raw)

        classifications = classify_by_skill(normalized["sentences"], self.skill)
        labels = {index: label for index, label in classifications}
        self.assertEqual(labels[1], "展示衣服")

        candidates = generate_candidates(normalized["sentences"], self.skill, [], None)
        self.assertTrue(any("product_demo" in item["structure"] for item in candidates))

    def test_step3_price_verdict_survives_normalization_and_step4_classifier(self):
        raw = {
            "language": "zh",
            "sentences": [{
                "text": "现场改价到两百块钱",
                "start": 0,
                "end": 3200,
                "content_type": "价格",
                "step3_recommended": True,
            }],
        }
        normalized = normalize_asr_result(raw)
        self.assertEqual(normalized["sentences"][0]["content_type"], "价格")
        self.assertTrue(normalized["sentences"][0]["step3_recommended"])

        candidates = generate_candidates(
            normalized["sentences"],
            self.skill,
            [],
            lambda sentences, _skill: [(index, "展示衣服") for index, _ in enumerate(sentences)],
        )
        matching = [
            item for item in candidates
            if item["start_ms"] == 0 and item["end_ms"] >= 3200
        ]
        self.assertTrue(matching)
        self.assertTrue(any(item["structure"] == ["price_cta"] for item in matching))


if __name__ == "__main__":
    unittest.main()
