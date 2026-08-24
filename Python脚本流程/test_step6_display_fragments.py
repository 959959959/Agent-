import importlib.util
import unittest
from pathlib import Path


MODULE_PATH = Path(__file__).with_name("步骤6-画面匹配.py")
SPEC = importlib.util.spec_from_file_location("step6_match", MODULE_PATH)
STEP6 = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(STEP6)


class Step6DisplayFragmentTests(unittest.TestCase):
    def test_event_boundaries_are_kept_as_separate_fragments(self):
        frames = {
            0: "detail_demo#event-a",
            500: "detail_demo#event-a",
            1000: "detail_demo#event-a",
            1500: "detail_demo#event-a",
            2000: "detail_demo#event-a",
            2500: "detail_demo#event-a",
            3000: "detail_demo#event-b",
            3500: "detail_demo#event-b",
            4000: "detail_demo#event-b",
            4500: "detail_demo#event-b",
            5000: "detail_demo#event-b",
            5500: "detail_demo#event-b",
            6000: "detail_demo#event-b",
            6500: "detail_demo#event-b",
            7000: "detail_demo#event-b",
            7500: "detail_demo#event-b",
        }
        frames.update({
            3000: "detail_demo#event-a",
            3500: "detail_demo#event-a",
            4000: "detail_demo#event-b",
            4500: "detail_demo#event-b",
        })
        self.assertEqual(STEP6.display_intervals(frames, 8000), [(0, 4000), (4000, 8000)])

    def test_allocator_never_truncates_a_source_fragment(self):
        intervals = [(0, 4000), (5000, 9500), (11000, 13500)]
        chunks, reused = STEP6._allocate_display(intervals, 7500, [])
        self.assertFalse(reused)
        self.assertEqual([(start, end) for start, end, _ in chunks], [(0, 4000), (5000, 9500)])

    def test_allocator_does_not_repeat_a_fragment_when_voiceover_is_longer(self):
        intervals = [(0, 4000), (5000, 9000)]
        chunks, reused = STEP6._allocate_display(intervals, 10_000, [])
        self.assertFalse(reused)
        self.assertTrue(all((start, end) in intervals for start, end, _ in chunks))
        self.assertEqual([(start, end) for start, end, _ in chunks], intervals)
        self.assertLess(sum(end - start for start, end, _ in chunks), 10_000)

    def test_allocator_skips_intervals_consumed_by_an_earlier_slot(self):
        intervals = [(0, 4000), (5000, 9000)]
        used = [(0, 4000), (5000, 9000)]
        chunks, reused = STEP6._allocate_display(intervals, 4000, used)
        self.assertFalse(reused)
        self.assertEqual(chunks, [])

    def test_display_intervals_reject_fragments_shorter_than_three_seconds(self):
        frames = {
            0: "detail_demo#short",
            500: "detail_demo#short",
            1000: "detail_demo#short",
            1500: "detail_demo#short",
            2000: "detail_demo#short",
            4000: "detail_demo#long",
            4500: "detail_demo#long",
            5000: "detail_demo#long",
            5500: "detail_demo#long",
            6000: "detail_demo#long",
            6500: "detail_demo#long",
            7000: "detail_demo#long",
            7500: "detail_demo#long",
        }
        intervals = STEP6.display_intervals(frames, 8000)
        self.assertNotIn((0, 2500), intervals)
        self.assertIn((4000, 8000), intervals)

    def test_same_skirt_category_survives_changing_colour_labels(self):
        frames = {
            0: "细节展示#product=裙子|白色|花卉",
            500: "细节展示#product=裙子|白色底|花卉",
            1000: "效果展示#product=裙子|多色|印花",
            1500: "效果展示#product=裙子|彩色|花朵",
            2000: "拿着展示#product=裙子|白色|花卉",
            2500: "拿着展示#product=裙子|多色|花卉",
            3000: "细节展示#product=裙子|白色|花卉",
            3500: "效果展示#product=裙子|多色|花卉",
        }
        self.assertEqual(STEP6.display_intervals(frames, 4000), [(0, 4000)])
        self.assertEqual(
            STEP6._interval_product_keys(frames, [(0, 4000)])[(0, 4000)],
            "skirt|未知|未知",
        )

    def test_allocator_accepts_three_to_four_second_display_intervals(self):
        chunks, reused = STEP6._allocate_display(
            [(0, 3500), (4000, 8000)],
            6000,
            [],
        )
        self.assertFalse(reused)
        self.assertEqual(
            [(start, end) for start, end, _ in chunks],
            [(0, 3500), (4000, 8000)],
        )

    def test_configured_minimum_cannot_lower_three_second_floor(self):
        self.assertEqual(
            STEP6.display_intervals(
                {
                    0: "detail_demo#short",
                    500: "detail_demo#short",
                    1000: "detail_demo#short",
                    1500: "detail_demo#short",
                    2000: "detail_demo#short",
                },
                2500,
                min_fragment_ms=1000,
            ),
            [],
        )

    def test_old_fashion_snapshot_remains_strict_during_review_regeneration(self):
        self.assertTrue(STEP6._strict_product_display({
            "_fashion_ecommerce": True,
            "product_demo_only": False,
        }))

    def test_source_aligned_audio_and_text_follow_selected_ranges(self):
        draft = {
            "materials": {"audios": []},
            "tracks": [
                {
                    "type": "audio",
                    "segments": [{
                        "id": "audio-template",
                        "material_id": "voice",
                        "source_timerange": {"start": 0, "duration": 10_000_000},
                        "target_timerange": {"start": 0, "duration": 10_000_000},
                    }],
                },
                {
                    "type": "text",
                    "segments": [{
                        "id": "caption",
                        "material_id": "caption-material",
                        "target_timerange": {"start": 0, "duration": 10_000_000},
                    }],
                },
            ],
        }
        mappings = [
            {"source_start_us": 3_000_000, "source_duration_us": 1_500_000, "target_start_us": 0, "target_duration_us": 1_500_000},
            {"source_start_us": 5_000_000, "source_duration_us": 2_000_000, "target_start_us": 1_500_000, "target_duration_us": 2_000_000},
        ]
        STEP6._remap_audio_and_subtitles(draft, mappings, 3_500_000)
        audio = draft["tracks"][0]["segments"]
        captions = draft["tracks"][1]["segments"]
        self.assertEqual([(item["source_timerange"]["start"], item["target_timerange"]["start"]) for item in audio], [(3_000_000, 0), (5_000_000, 1_500_000)])
        self.assertEqual([(item["target_timerange"]["start"], item["target_timerange"]["duration"]) for item in captions], [(0, 1_500_000), (1_500_000, 2_000_000)])


if __name__ == "__main__":
    unittest.main()
