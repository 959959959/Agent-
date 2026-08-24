import unittest

from live_clip_agent.subtitle_segmentation import (
    _split_semantic_text,
    confirmed_text_subtitle_parts,
    normalize_subtitle_timeline,
    retime_repaired_subtitle_parts,
    semantic_subtitle_parts,
    strip_subtitle_punctuation,
    subtitle_semantic_boundary_issues,
)


class SemanticSubtitleTests(unittest.TestCase):
    def test_corrected_suffix_is_not_repeated_by_next_timed_sentence(self):
        first_words = [
            {"text": "裤长", "start_ms": 0, "end_ms": 500},
            {"text": "是", "start_ms": 500, "end_ms": 700},
            {"text": "101", "start_ms": 700, "end_ms": 1200},
            {"text": "衣长", "start_ms": 1200, "end_ms": 2000},
        ]
        second_words = [
            {"text": "是", "start_ms": 2000, "end_ms": 2150},
            {"text": "66", "start_ms": 2150, "end_ms": 2400},
        ]
        words = first_words + second_words

        result = semantic_subtitle_parts(
            [
                {
                    "text": "裤长是101衣长是66",
                    "start_ms": 0,
                    "end_ms": 2000,
                    "words": first_words,
                },
                {
                    "text": "是66",
                    "start_ms": 2000,
                    "end_ms": 2400,
                    "words": second_words,
                },
            ],
            words,
            0,
            2400,
            2400,
        )

        self.assertEqual("".join(item[0] for item in result), "裤长是101衣长是66")
        self.assertEqual(sum(item[0].count("是66") for item in result), 1)

    def test_dangling_subject_time_phrase_is_rebalanced_with_its_predicate(self):
        chunks = [
            item[0] for item in _split_semantic_text(
                "前面已经讲清楚了我今天吃饭了然后去上班"
            )
        ]

        self.assertNotIn("我今天", chunks)
        self.assertFalse(subtitle_semantic_boundary_issues(chunks))
        self.assertEqual("".join(chunks), "前面已经讲清楚了我今天吃饭了然后去上班")

    def test_semantic_gate_reports_split_fixed_phrase(self):
        issues = subtitle_semantic_boundary_issues(["卖什么的你自", "然就知道"])
        self.assertEqual(len(issues), 1)

    def test_punctuation_free_live_speech_breaks_at_complete_semantic_clauses(self):
        text = (
            "看见了吗细节工艺大家一定要玩明白这是百分之百的亚麻"
            "然后这个位置能看清楚吗这里能看清楚吗这衣长是50的"
        )
        chunks = [item[0] for item in _split_semantic_text(text)]

        self.assertEqual(chunks, [
            "看见了吗",
            "细节工艺大家一定要玩明白",
            "这是百分之百的亚麻",
            "然后这个位置能看清楚吗",
            "这里能看清楚吗",
            "这衣长是50的",
        ])

    def test_quote_chunks_never_split_natural_into_ni_zi_and_ran(self):
        text = (
            "260上车我觉得这世界上真的每一分每一秒都是瞬息变化潮起潮落的"
            "当你看懂了我究竟是做什么的卖什么的你自然就知道"
        )
        chunks = [item[0] for item in _split_semantic_text(text)]

        self.assertNotIn("做什么的卖什么的你自", chunks)
        self.assertIn("卖什么的你自然就知道", chunks)
        self.assertTrue(all(len(chunk) <= 12 for chunk in chunks))

    def test_spoken_link_waits_for_its_own_word_timing(self):
        words = [
            {"text": "260", "start_ms": 0, "end_ms": 680},
            {"text": "上车", "start_ms": 680, "end_ms": 1260},
            {"text": "一号链接", "start_ms": 1260, "end_ms": 1780},
            {"text": "我觉得", "start_ms": 1780, "end_ms": 2300},
        ]
        result = semantic_subtitle_parts(
            [{"text": "260上车一号链接我觉得", "start_ms": 0, "end_ms": 2300, "words": words}],
            words,
            0,
            2300,
            2300,
        )

        self.assertEqual(result, [
            ("260上车", 0, 1260),
            ("一号链接", 1260, 1780),
            ("我觉得", 1780, 2300),
        ])

    def test_live_room_quote_breaks_before_complete_predicate(self):
        chunks = [
            item[0] for item in _split_semantic_text(
                "当你看懂了我直播间是做什么的卖什么的你自然就知道"
            )
        ]

        self.assertEqual(chunks, [
            "当你看懂了",
            "我直播间是做什么的",
            "卖什么的你自然就知道",
        ])
        self.assertFalse(subtitle_semantic_boundary_issues(chunks))

    def test_semantic_cut_can_land_inside_a_multi_character_asr_token(self):
        text = "瞬息变化潮起潮落的当你看懂了我直播间是做什么的卖什么的你自然就知道"
        words = [
            {"text": "瞬息变化潮起潮落的当", "start_ms": 0, "end_ms": 2100},
            {"text": "你看懂了我", "start_ms": 2100, "end_ms": 2900},
            {"text": "直播间是做什么的卖", "start_ms": 2900, "end_ms": 4100},
            {"text": "什么的你自然就知道", "start_ms": 4100, "end_ms": 5400},
        ]
        result = semantic_subtitle_parts(
            [{"text": text, "start_ms": 0, "end_ms": 5400, "words": words}],
            words,
            0,
            5400,
            5400,
        )

        captions = [item[0] for item in result]
        self.assertEqual(captions, [
            "瞬息变化潮起潮落的",
            "当你看懂了",
            "我直播间是做什么的",
            "卖什么的你自然就知道",
        ])
        self.assertFalse(subtitle_semantic_boundary_issues(captions))
        self.assertTrue(all(left[2] <= right[1] for left, right in zip(result, result[1:])))

    def test_copula_is_not_orphaned_from_plural_adverb(self):
        chunks = [
            item[0] for item in _split_semantic_text(
                "每一分每一秒都是瞬息变化潮起潮落的"
            )
        ]

        self.assertEqual(chunks, ["每一分每一秒都是", "瞬息变化潮起潮落的"])
        self.assertFalse(subtitle_semantic_boundary_issues(chunks))

    def test_confirmed_step4_text_is_authoritative_but_keeps_word_timing(self):
        words = [
            {"text": "桑", "start_ms": 1000, "end_ms": 1200},
            {"text": "蚕", "start_ms": 1200, "end_ms": 1400},
            {"text": "丝", "start_ms": 1400, "end_ms": 1600},
        ]
        result = confirmed_text_subtitle_parts(
            "桑蚕丝",
            words,
            1000,
            1600,
            600,
        )
        self.assertEqual(result, [("桑蚕丝", 0, 600)])

    def test_long_chinese_sentence_is_split_into_readable_ranges(self):
        text = (
            "\u4f60\u6ca1\u53d1\u73b0\u5417\u5973\u4eba\u4f53\u9a8c\u7684\u8d8a\u591a\u5c31\u6536\u83b7\u7684\u8d8a\u591a"
            "\u6211\u8ba4\u4e3a\u5462\u5c31\u662f\u4e0d\u7ba1\u662f\u4ec0\u4e48\u8863\u670d\u5927\u5bb6\u90fd\u7a7f\u4e00\u7a7f"
        )
        step = 10000 // len(text)
        words = [
            {"text": char, "start_ms": index * step, "end_ms": (index + 1) * step}
            for index, char in enumerate(text)
        ]
        result = semantic_subtitle_parts(
            [{"text": text, "start_ms": 0, "end_ms": 10000, "words": words}],
            words,
            0,
            10000,
            10000,
        )
        self.assertGreater(len(result), 1)
        self.assertLessEqual(max(len(item[0]) for item in result), 12)

    def test_hard_limit_splits_one_long_latin_token(self):
        text = "SUPERCALIFRAGILISTICEXPIALIDOCIOUS"
        words = [{"text": text, "start_ms": 0, "end_ms": 3000}]
        result = semantic_subtitle_parts(
            [{"text": text, "start_ms": 0, "end_ms": 3000, "words": words}],
            words,
            0,
            3000,
            3000,
        )
        self.assertGreater(len(result), 1)
        self.assertLessEqual(max(len(item[0]) for item in result), 12)
        self.assertEqual("".join(item[0] for item in result), text)

    def test_custom_limit_is_threaded_through_word_timing(self):
        text = "这件衣服面料柔软版型也很好看"
        words = [
            {"text": char, "start_ms": index * 100, "end_ms": (index + 1) * 100}
            for index, char in enumerate(text)
        ]
        result = semantic_subtitle_parts(
            [{"text": text, "start_ms": 0, "end_ms": len(text) * 100, "words": words}],
            words,
            0,
            len(text) * 100,
            len(text) * 100,
            max_chars=8,
        )
        self.assertLessEqual(max(len(item[0]) for item in result), 8)

    def test_sentence_boundary_keeps_price_and_cta_together(self):
        sentence = "\u4e00\u5b9a\u8981\u770b\u6e05\u69504200\u7684\u8fd9\u4e2a\u9001\u51fa\u4e00\u53f7\u94fe\u63a5"
        words = [
            {"text": "\u4e00\u5b9a", "start_ms": 0, "end_ms": 300},
            {"text": "\u8981", "start_ms": 300, "end_ms": 500},
            {"text": "\u770b\u6e05\u6950", "start_ms": 500, "end_ms": 900},
            {"text": "4200", "start_ms": 900, "end_ms": 1200},
            {"text": "\u7684", "start_ms": 1200, "end_ms": 1300},
            {"text": "\u8fd9\u4e2a", "start_ms": 1300, "end_ms": 1500},
            {"text": "\u9001\u51fa\u4e00\u53f7\u94fe\u63a5", "start_ms": 1500, "end_ms": 2300},
        ]
        result = semantic_subtitle_parts(
            [{"text": sentence, "start_ms": 0, "end_ms": 2300, "words": words}],
            words,
            0,
            2300,
            2300,
        )
        self.assertEqual(len(result), 2)
        self.assertIn("4200", result[0][0])
        self.assertEqual(result[1][0], "\u8fd9\u4e2a\u9001\u51fa\u4e00\u53f7\u94fe\u63a5")
        self.assertNotIn("\u9001\u51fa\u4e00", result[0][0])

    def test_crossing_source_boundary_trims_by_word_timestamps(self):
        words = [
            {"text": "before", "start_ms": 0, "end_ms": 500},
            {"text": "keep", "start_ms": 500, "end_ms": 1000},
            {"text": "after", "start_ms": 1000, "end_ms": 1500},
        ]
        result = semantic_subtitle_parts(
            [{"text": "beforekeepafter", "start_ms": 0, "end_ms": 1500, "words": words}],
            words,
            500,
            1000,
            500,
        )
        self.assertEqual(result, [("keep", 0, 500)])

    def test_cta_fragment_is_merged_without_swallowing_following_sentence(self):
        result = semantic_subtitle_parts(
            [
                {"text": "\u9001\u51fa\u4e00", "start_ms": 0, "end_ms": 1000, "words": [
                    {"text": "\u9001\u51fa\u4e00", "start_ms": 0, "end_ms": 1000},
                ]},
                {"text": "\u53f7\u94fe\u63a5\u7136\u540e\u5e9f\u8bdd", "start_ms": 1000, "end_ms": 2500, "words": [
                    {"text": "\u53f7\u94fe\u63a5", "start_ms": 1000, "end_ms": 1300},
                    {"text": "\u7136\u540e\u5e9f\u8bdd", "start_ms": 1300, "end_ms": 2500},
                ]},
            ],
            [],
            0,
            2500,
            2500,
        )
        self.assertEqual(result[0][0], "\u9001\u51fa\u4e00\u53f7\u94fe\u63a5")
        self.assertEqual(result[1][0], "\u7136\u540e\u5e9f\u8bdd")


    def test_length_changed_correction_keeps_word_timing(self):
        words = [
            {"text": "衣服", "start_ms": 0, "end_ms": 400},
            {"text": "不错", "start_ms": 400, "end_ms": 900},
        ]
        result = semantic_subtitle_parts(
            [{"text": "这件衣服不错", "start_ms": 0, "end_ms": 900, "words": words}],
            words,
            0,
            900,
            900,
        )
        self.assertEqual(result, [("这件衣服不错", 0, 900)])

    def test_inserted_prefix_without_asr_timing_does_not_overlap_real_words(self):
        spoken = "我觉得这世界上真的每一分每一秒都是"
        words = [
            {"text": char, "start_ms": index * 120, "end_ms": (index + 1) * 120}
            for index, char in enumerate(spoken)
        ]
        result = confirmed_text_subtitle_parts(
            "一号链接" + spoken,
            words,
            0,
            len(spoken) * 120,
            len(spoken) * 120,
            max_chars=9,
        )
        self.assertNotIn("一号链接", [item[0] for item in result])
        self.assertTrue(any("我觉得" in item[0] for item in result))
        self.assertTrue(all(left[2] <= right[1] for left, right in zip(result, result[1:])))

    def test_timeline_guard_keeps_longer_same_start_caption(self):
        result, repairs = normalize_subtitle_timeline([
            ("一号链接", 16440, 16800),
            ("我觉得这世界上真的", 16440, 18700),
            ("每一分每一秒都是", 18700, 20180),
        ])
        self.assertEqual(result, [
            ("我觉得这世界上真的", 16440, 18700),
            ("每一分每一秒都是", 18700, 20180),
        ])
        self.assertEqual(repairs, 1)

    def test_all_fullwidth_and_ascii_punctuation_is_removed(self):
        self.assertEqual(
            strip_subtitle_punctuation("我都说了,今天。真的？‘好看’！"),
            "我都说了今天真的好看",
        )

    def test_target_duration_scales_source_word_timing(self):
        words = [
            {"text": "前半句", "start_ms": 0, "end_ms": 1000},
            {"text": "后半句", "start_ms": 1000, "end_ms": 2000},
        ]
        result = semantic_subtitle_parts(
            [{"text": "前半句后半句", "start_ms": 0, "end_ms": 2000, "words": words}],
            words,
            0,
            2000,
            1000,
        )
        self.assertEqual(result[-1][2], 1000)
        self.assertEqual(result[0][1], 0)

    def test_corrected_caption_does_not_fall_back_to_stale_word_text(self):
        raw = "那里自己看一眼哇塞是这么漂亮是吗"
        corrected = "那你自己看一眼啊哇塞是真漂亮"
        words = [
            {"text": char, "start_ms": index * 100, "end_ms": (index + 1) * 100}
            for index, char in enumerate(raw)
        ]

        result = semantic_subtitle_parts(
            [{"text": corrected, "start_ms": 0, "end_ms": len(raw) * 100, "words": words}],
            words,
            0,
            len(raw) * 100,
            len(raw) * 100,
        )

        captions = [item[0] for item in result]
        self.assertEqual("".join(captions), corrected)
        self.assertFalse(any(left.endswith("这") and right.startswith("么") for left, right in zip(captions, captions[1:])))

    def test_semantic_repair_preserves_existing_word_timing(self):
        original = [
            ("可以这么一整套去搭呢", 0, 2000),
            ("拿你这样子去拿呢", 2334, 3700),
            ("看到没来这样去搭", 3700, 5700),
            ("是不是很美", 6000, 6600),
        ]
        repaired = [
            "可以这么一整套去搭呢",
            "拿你这样子去拿呢",
            "看到没",
            "来这样去搭是不是很美",
        ]

        result = retime_repaired_subtitle_parts(original, repaired)

        self.assertEqual(result[0], original[0])
        self.assertEqual(result[1], original[1])
        self.assertEqual(result[2][1], 3700)
        self.assertLess(result[2][2], 5700)
        self.assertGreaterEqual(result[3][1], result[2][2])
        self.assertEqual(result[3][2], 6600)


if __name__ == "__main__":
    unittest.main()
