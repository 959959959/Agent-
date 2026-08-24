import unittest

from live_clip_agent.selection_boundaries import close_selected_boundaries


class SelectionBoundaryTests(unittest.TestCase):
    def test_closes_terms_particles_and_currency_on_real_word_edges(self):
        words = [
            {"text": "蕾", "start": 36880, "end": 37020},
            {"text": "丝", "start": 37020, "end": 37220},
            {"text": "下面", "start": 37220, "end": 37920},
            {"text": "桑", "start": 39840, "end": 40180},
            {"text": "蚕", "start": 40180, "end": 40560},
            {"text": "丝", "start": 40560, "end": 40860},
            {"text": "吗", "start": 68960, "end": 69840},
            {"text": "这个", "start": 69840, "end": 70160},
            {"text": "三百多", "start": 76840, "end": 77280},
            {"text": "块", "start": 77280, "end": 77440},
            {"text": "钱", "start": 77440, "end": 77580},
        ]
        segments = [
            {"source": "asr", "src_start_ms": 37020, "src_end_ms": 40560, "text": "旧文本"},
            {"source": "asr", "src_start_ms": 68960, "src_end_ms": 77440, "text": "旧文本"},
        ]
        result = close_selected_boundaries(segments, words)
        self.assertEqual((result[0]["src_start_ms"], result[0]["src_end_ms"]), (36880, 40860))
        self.assertTrue(result[0]["text"].startswith("蕾丝"))
        self.assertTrue(result[0]["text"].endswith("桑蚕丝"))
        self.assertEqual((result[1]["src_start_ms"], result[1]["src_end_ms"]), (69840, 77580))
        self.assertTrue(result[1]["text"].startswith("这个"))
        self.assertTrue(result[1]["text"].endswith("块钱"))

    def test_includes_trailing_question_particle_without_next_sentence(self):
        words = [
            {"text": "能", "start": 29420, "end": 29720},
            {"text": "看到", "start": 29720, "end": 29920},
            {"text": "吗", "start": 29920, "end": 30100},
            {"text": "什么", "start": 30100, "end": 30580},
        ]
        result = close_selected_boundaries(
            [{"source": "asr", "src_start_ms": 29420, "src_end_ms": 29920, "text": "能看到"}],
            words,
        )
        self.assertEqual(result[0]["src_end_ms"], 30100)
        self.assertEqual(result[0]["text"], "能看到吗")


if __name__ == "__main__":
    unittest.main()
