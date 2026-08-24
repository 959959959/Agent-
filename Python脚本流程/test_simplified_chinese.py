import unittest

from live_clip_agent.asr_pipeline import normalize_asr_result


class SimplifiedChineseTests(unittest.TestCase):
    def test_normalization_converts_text_and_preserves_timing(self):
        result = normalize_asr_result(
            {
                "language": "zh",
                "words": [{"text": "這是美麗", "start_ms": 100, "end_ms": 500}],
                "sentences": [{"text": "這是美麗的繁體字幕", "start_ms": 100, "end_ms": 500}],
            }
        )
        self.assertEqual(result["words"][0]["text"], "这是美丽")
        self.assertEqual(result["sentences"][0]["text"], "这是美丽的繁体字幕")
        self.assertEqual((result["sentences"][0]["start_ms"], result["sentences"][0]["end_ms"]), (100, 500))


if __name__ == "__main__":
    unittest.main()
