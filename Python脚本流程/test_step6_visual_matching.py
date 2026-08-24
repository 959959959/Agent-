import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("step6_visual_matching", ROOT / "步骤6-画面匹配.py")
STEP6 = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(STEP6)


class Step6VisualMatchingTests(unittest.TestCase):
    def test_human_visual_overrides_are_loaded_from_draft_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            draft_dir = Path(folder)
            (draft_dir / "step6_human_visual_overrides.json").write_text(
                json.dumps({
                    "items": [
                        {
                            "plan_order": 2,
                            "selected_visual": {
                                "source_range_ms": [1000, 5000],
                                "match_status": "warn",
                            },
                        }
                    ]
                }),
                encoding="utf-8",
            )

            overrides = STEP6._load_human_visual_overrides(draft_dir)

        self.assertEqual(overrides[2]["source_range_ms"], [1000, 5000])
        self.assertEqual(overrides[2]["match_status"], "warn")

    def test_approved_visual_sequence_is_repartitioned_after_timing_drift(self):
        slots = [
            {
                "audio_index": 0,
                "target_timerange": {"start": 0, "duration": 5_975_000},
                "meta": {"active_visual_subslot_index": 0},
            },
            {
                "audio_index": 0,
                "target_timerange": {"start": 5_975_000, "duration": 9_255_000},
                "meta": {"active_visual_subslot_index": 1},
            },
        ]
        overrides = {
            0: [
                {"source_range_ms": [27_500, 31_578]},
                {"source_range_ms": [16_000, 20_078]},
                {"source_range_ms": [26_500, 34_145]},
            ]
        }

        aligned = STEP6._align_visual_slots_to_human_overrides(slots, overrides)

        self.assertEqual(3, len(aligned))
        durations = [slot["target_timerange"]["duration"] for slot in aligned]
        self.assertEqual(15_230_000, sum(durations))
        self.assertEqual(
            [0, durations[0], durations[0] + durations[1]],
            [slot["target_timerange"]["start"] for slot in aligned],
        )
        self.assertTrue(all(
            duration <= (visual["source_range_ms"][1] - visual["source_range_ms"][0]) * 1000
            for duration, visual in zip(durations, overrides[0])
        ))

    def test_approved_visual_sequence_rejects_real_total_shortage(self):
        slots = [{
            "audio_index": 0,
            "target_timerange": {"start": 0, "duration": 9_000_000},
            "meta": {},
        }]
        overrides = {0: [
            {"source_range_ms": [0, 4_000]},
            {"source_range_ms": [5_000, 9_000]},
        ]}

        with self.assertRaisesRegex(RuntimeError, "总时长不足"):
            STEP6._align_visual_slots_to_human_overrides(slots, overrides)

    def test_continuous_unfolded_same_category_run_is_preferred(self):
        slots = [
            {
                "audio_index": index,
                "target_timerange": {"start": index * 4_000_000, "duration": 4_000_000},
                "meta": {
                    "text": "这条裙子很漂亮",
                    "src_start_ms": index * 4000,
                    "src_end_ms": index * 4000 + 4000,
                },
            }
            for index in range(3)
        ]
        frames = {
            timestamp: "展开全貌#product=裙子|黄色|纯色"
            for timestamp in range(0, 12_000, 500)
        }
        intervals = [(0, 12_000)]

        plan = STEP6._plan_continuous_active_ranges(
            slots,
            intervals,
            {intervals[0]: "skirt|未知|未知"},
            frames,
            12_000,
            False,
        )

        self.assertEqual([item["range"] for item in plan], [
            (0, 4000), (4000, 8000), (8000, 12000),
        ])
        self.assertTrue(all(
            item["match_mode"] == "active_multi_continuous_open_same_category"
            for item in plan
        ))

    def test_disjoint_display_is_used_only_when_no_continuous_run_can_cover(self):
        slots = [
            {
                "audio_index": index,
                "target_timerange": {"start": index * 4_000_000, "duration": 4_000_000},
                "meta": {"text": "这条裙子很漂亮", "src_start_ms": 0, "src_end_ms": 4000},
            }
            for index in range(2)
        ]
        frames = {
            **{timestamp: "展开全貌#product=裙子|黄色|纯色" for timestamp in range(0, 4000, 500)},
            **{timestamp: "展开全貌#product=裙子|绿色|纯色" for timestamp in range(6000, 10_000, 500)},
        }
        intervals = [(0, 4000), (6000, 10_000)]
        products = {item: "skirt|未知|未知" for item in intervals}

        self.assertIsNone(STEP6._plan_continuous_active_ranges(
            slots, intervals, products, frames, 10_000, False
        ))
        disjoint = STEP6._plan_active_multi_ranges(
            slots, intervals, products, frames, 10_000, False,
            allow_source_reuse=True,
        )
        self.assertEqual(len(disjoint), 2)
        self.assertTrue(all(
            item["match_mode"] == "active_multi_open_same_category"
            for item in disjoint
        ))

    def test_merged_audio_expands_to_independent_visual_semantic_slots(self):
        audio = [{
            "target_timerange": {"start": 0, "duration": 13_340_000},
        }]
        step4 = [{
            "src_start_ms": 520,
            "src_end_ms": 13860,
            "category": "展示衣服",
            "semantic_children": [
                {
                    "candidate_id": "a", "text": "裙子没码", "src_start_ms": 520,
                    "src_end_ms": 3900, "target_start_ms": 0, "target_end_ms": 3380,
                },
                {
                    "candidate_id": "b", "text": "亚麻细节", "src_start_ms": 3900,
                    "src_end_ms": 13860, "target_start_ms": 3380, "target_end_ms": 13340,
                },
            ],
        }]

        slots = STEP6._visual_slots(step4, audio)

        self.assertEqual(len(slots), 2)
        self.assertEqual([item["meta"]["candidate_id"] for item in slots], ["a", "b"])
        self.assertEqual(
            [item["target_timerange"] for item in slots],
            [
                {"start": 0, "duration": 3_380_000},
                {"start": 3_380_000, "duration": 9_960_000},
            ],
        )

    def test_active_multi_creates_balanced_picture_only_subslots(self):
        slots = [
            {
                "audio_index": 0,
                "target_timerange": {"start": 0, "duration": 8_920_000},
                "meta": {
                    "text": "展示上衣细节",
                    "src_start_ms": 520,
                    "src_end_ms": 9440,
                    "product_id": "上衣|棕色|纯色",
                },
            },
            {
                "audio_index": 1,
                "target_timerange": {"start": 8_920_000, "duration": 1_160_000},
                "meta": {
                    "text": "看清楚吗",
                    "src_start_ms": 13880,
                    "src_end_ms": 15040,
                    "product_id": "上衣|棕色|纯色",
                },
            },
        ]

        active = STEP6._active_multi_visual_slots(slots)

        self.assertEqual(len(active), 2)
        self.assertEqual(sum(item["target_timerange"]["duration"] for item in active), 10_080_000)
        self.assertTrue(all(
            item["target_timerange"]["duration"] >= 4_000_000
            for item in active
        ))
        self.assertTrue(active[-1]["meta"].get("active_visual_merged_short_tail"))
        self.assertTrue(all(
            active[index]["target_timerange"]["start"]
            + active[index]["target_timerange"]["duration"]
            == active[index + 1]["target_timerange"]["start"]
            for index in range(len(active) - 1)
        ))

    def test_bounded_fallback_splits_a_nearly_seven_second_hold(self):
        slots = [{
            "audio_index": 0,
            "target_timerange": {"start": 0, "duration": 6_940_000},
            "meta": {"text": "展示上衣", "product_id": "上衣|白色|纯色"},
        }]

        regular = STEP6._active_multi_visual_slots(
            slots, target_ms=4500, min_ms=4000, max_ms=5000
        )
        fallback = STEP6._active_multi_visual_slots(
            slots, target_ms=4000,
            min_ms=STEP6.ACTIVE_MULTI_FALLBACK_MIN_MS,
            max_ms=5000,
        )

        self.assertEqual([item["target_timerange"]["duration"] for item in regular], [6_940_000])
        self.assertEqual(
            [item["target_timerange"]["duration"] for item in fallback],
            [3_470_000, 3_470_000],
        )

    def test_styling_phrase_does_not_require_literal_outfit_category(self):
        self.assertIsNone(STEP6._narrated_product_type({
            "text": "这样子一整套去搭，是不是很漂亮",
        }))

    def test_upper_and_lower_measurements_require_outfit_visual(self):
        meta = {
            "text": "大家都知道是正品货，裤长是101，衣长是66",
            "product_id": "brown vest with floral embroidery",
        }

        self.assertEqual(STEP6._narrated_product_type(meta), "outfit")
        self.assertEqual(STEP6._requested_product_type(meta), "outfit")

    def test_four_second_display_may_cover_slightly_longer_visual_hold(self):
        slot = {
            "target_timerange": {"start": 0, "duration": 5_000_000},
            "meta": {
                "text": "这样搭是不是很漂亮",
                "src_start_ms": 0,
                "src_end_ms": 5000,
                "product_id": "裙子|黄色|纯色",
            },
        }
        frames = {
            timestamp: "展开全貌#product=裙子|黄色|纯色"
            for timestamp in range(0, 4000, 500)
        }
        interval = (0, 4000)
        candidates = STEP6._active_global_candidates(
            slot, [interval], {interval: "skirt|未知|未知"}, frames, 4000, False
        )
        self.assertTrue(candidates)
        self.assertEqual(candidates[0]["range"], interval)
        self.assertEqual(candidates[0]["playback_speed"], 0.8)
        self.assertEqual(
            candidates[0]["match_mode"],
            "active_multi_open_same_category_stretched",
        )

    def test_reference_style_holds_one_picture_across_related_semantic_children(self):
        slots = [
            {
                "audio_index": 0, "child_index": 0,
                "target_timerange": {"start": 0, "duration": 3_000_000},
                "meta": {"text": "这是百分之百的亚麻", "product_id": "上衣|棕色|纯色", "src_start_ms": 7600, "src_end_ms": 10600},
            },
            {
                "audio_index": 0, "child_index": 1,
                "target_timerange": {"start": 3_000_000, "duration": 5_900_000},
                "meta": {"text": "然后这个位置能看清楚吗这衣长是50的", "product_id": "上衣|棕色|纯色", "src_start_ms": 10600, "src_end_ms": 16500},
            },
            {
                "audio_index": 1, "child_index": 0,
                "target_timerange": {"start": 8_900_000, "duration": 10_200_000},
                "meta": {"text": "260上车一号链接我觉得这世界上真的", "product_id": "上衣|棕色|纯色", "src_start_ms": 18780, "src_end_ms": 28980},
            },
        ]
        held = STEP6._coalesce_compatible_audio_visual_slots(slots)
        active = STEP6._active_multi_visual_slots(
            held, target_ms=9000, min_ms=7000, max_ms=12000
        )
        self.assertEqual(len(held), 2)
        self.assertEqual(len(active), 2)
        self.assertEqual([item["target_timerange"]["duration"] for item in active], [8_900_000, 10_200_000])
        self.assertEqual(held[0]["meta"]["coalesced_semantic_child_count"], 2)

    def test_speech_only_audio_cuts_do_not_create_picture_cuts(self):
        slots = [
            {
                "audio_index": 0,
                "target_timerange": {"start": 0, "duration": 3_520_000},
                "meta": {
                    "text": "不要眨眼看清楚了",
                    "src_start_ms": 9550,
                    "src_end_ms": 13070,
                    "speech_only_timeline": True,
                    "speech_only_group_id": "candidate_2@9550-25090",
                },
            },
            {
                "audio_index": 1,
                "target_timerange": {"start": 3_520_000, "duration": 2_120_000},
                "meta": {
                    "text": "贵17万的衣服",
                    "src_start_ms": 14340,
                    "src_end_ms": 16460,
                    "speech_only_timeline": True,
                    "speech_only_group_id": "candidate_2@9550-25090",
                },
            },
        ]

        held = STEP6._coalesce_compatible_audio_visual_slots(slots)

        self.assertEqual(len(held), 1)
        self.assertEqual(
            held[0]["target_timerange"],
            {"start": 0, "duration": 5_640_000},
        )
        self.assertEqual(held[0]["audio_index"], 0)
        self.assertEqual(held[0]["audio_indices"], [0, 1])
        self.assertTrue(held[0]["meta"]["speech_only_visual_hold"])

    def test_speech_only_fragment_metadata_overrides_stale_semantic_child(self):
        audio = [{
            "target_timerange": {"start": 0, "duration": 2_120_000},
        }]
        step4 = [{
            "text": "贵17万的衣服",
            "src_start_ms": 14340,
            "src_end_ms": 16460,
            "speech_only_timeline": True,
            "speech_only_group_id": "candidate_2@9550-25090",
            "semantic_children": [{
                "text": "不要眨眼看清楚了贵17万的衣服",
                "src_start_ms": 9550,
                "src_end_ms": 16460,
                "target_start_ms": 0,
                "target_end_ms": 2120,
            }],
        }]

        slots = STEP6._visual_slots(step4, audio)

        self.assertEqual(len(slots), 1)
        self.assertEqual(slots[0]["meta"]["text"], "贵17万的衣服")
        self.assertEqual(slots[0]["meta"]["src_start_ms"], 14340)
        self.assertEqual(slots[0]["meta"]["src_end_ms"], 16460)

    def test_different_speech_only_groups_remain_independent_visual_units(self):
        slots = [
            {
                "audio_index": 0,
                "target_timerange": {"start": 0, "duration": 3_000_000},
                "meta": {
                    "text": "第一组口播",
                    "speech_only_timeline": True,
                    "speech_only_group_id": "group-a",
                },
            },
            {
                "audio_index": 1,
                "target_timerange": {"start": 3_000_000, "duration": 3_000_000},
                "meta": {
                    "text": "第二组口播",
                    "speech_only_timeline": True,
                    "speech_only_group_id": "group-b",
                },
            },
        ]

        self.assertEqual(
            len(STEP6._coalesce_compatible_audio_visual_slots(slots)),
            2,
        )

    def test_long_hold_merges_adjacent_audio_for_same_product(self):
        slots = [
            {
                "audio_index": 0,
                "target_timerange": {"start": 0, "duration": 3_500_000},
                "meta": {"text": "卖点", "product_id": "top|brown"},
            },
            {
                "audio_index": 1,
                "target_timerange": {"start": 3_500_000, "duration": 4_800_000},
                "meta": {"text": "工艺", "product_id": "top|brown"},
            },
            {
                "audio_index": 2,
                "target_timerange": {"start": 8_300_000, "duration": 2_700_000},
                "meta": {"text": "价格", "product_id": "top|brown"},
            },
        ]

        held = STEP6._coalesce_compatible_audio_visual_slots(
            slots, across_audio_same_product=True
        )

        self.assertEqual(len(held), 1)
        self.assertEqual(held[0]["target_timerange"]["duration"], 11_000_000)
        self.assertEqual(held[0]["audio_indices"], [0, 1, 2])
        self.assertTrue(held[0]["meta"]["long_same_product_visual_hold"])

    def test_generic_quote_between_same_product_audio_keeps_one_long_hold(self):
        slots = [
            {"audio_index": 0, "target_timerange": {"start": 0, "duration": 3_000_000}, "meta": {"text": "细节", "product_id": "top|brown"}},
            {"audio_index": 1, "target_timerange": {"start": 3_000_000, "duration": 3_000_000}, "meta": {"text": "金句"}},
            {"audio_index": 2, "target_timerange": {"start": 6_000_000, "duration": 3_000_000}, "meta": {"text": "价格", "product_id": "top|brown"}},
        ]
        held = STEP6._coalesce_compatible_audio_visual_slots(
            slots, across_audio_same_product=True
        )
        self.assertEqual(len(held), 1)
        self.assertEqual(held[0]["target_timerange"]["duration"], 9_000_000)

    def test_generic_cta_tail_does_not_split_speech_only_visual_group(self):
        slots = [
            {
                "audio_index": 0,
                "target_timerange": {"start": 0, "duration": 4_120_000},
                "meta": {
                    "text": "裤长是101，衣长是66",
                    "product_id": "brown outfit",
                    "speech_only_timeline": True,
                    "speech_only_group_id": "group-a",
                },
            },
            {
                "audio_index": 1,
                "target_timerange": {"start": 4_120_000, "duration": 1_760_000},
                "meta": {
                    "text": "来挂车上链接",
                    "product_id": "brown vest with floral embroidery",
                    "speech_only_timeline": True,
                    "speech_only_group_id": "group-a",
                },
            },
        ]

        held = STEP6._coalesce_compatible_audio_visual_slots(slots)

        self.assertEqual(len(held), 1)
        self.assertEqual(held[0]["target_timerange"]["duration"], 5_880_000)

    def test_coalescing_deduplicates_dictionary_visual_events(self):
        event = {"state": "展开全貌", "start_ms": 7600, "end_ms": 9600}
        slots = [
            {
                "audio_index": 0,
                "target_timerange": {"start": 0, "duration": 4_000_000},
                "meta": {"text": "亚麻", "visual_events": [event]},
            },
            {
                "audio_index": 0,
                "target_timerange": {"start": 4_000_000, "duration": 5_000_000},
                "meta": {"text": "衣长50", "visual_events": [event]},
            },
        ]

        held = STEP6._coalesce_compatible_audio_visual_slots(slots)

        self.assertEqual(len(held), 1)
        self.assertEqual(held[0]["meta"]["visual_events"], [event])

    def test_coalescing_never_hides_an_explicit_product_category_change(self):
        slots = [
            {"audio_index": 0, "target_timerange": {"start": 0, "duration": 5_000_000}, "meta": {"text": "上衣细节", "product_id": "上衣|棕色|纯色"}},
            {"audio_index": 0, "target_timerange": {"start": 5_000_000, "duration": 5_000_000}, "meta": {"text": "裙子细节", "product_id": "裙子|棕色|纯色"}},
        ]
        self.assertEqual(len(STEP6._coalesce_compatible_audio_visual_slots(slots)), 2)

    def test_active_multi_allocator_leaves_source_gap_between_different_takes(self):
        used = []
        first = STEP6._allocate_active_display_range(
            [(5500, 9500), (11500, 29500)],
            {"src_start_ms": 520, "src_end_ms": 9440},
            3500,
            used,
        )
        second = STEP6._allocate_active_display_range(
            [(5500, 9500), (11500, 29500)],
            {"src_start_ms": 9440, "src_end_ms": 13880},
            3500,
            used,
            min_source_start_ms=first[0][1],
            source_gap_ms=500,
        )

        self.assertEqual(sum(end - start for start, end in first), 3500)
        self.assertEqual(sum(end - start for start, end in second), 3500)
        self.assertGreaterEqual(second[0][0] - first[0][1], 500)

    def test_active_multi_rotates_only_product_display_actions(self):
        base = {
            "text": "给大家完整介绍这一件商品",
            "active_visual_subslot_count": 3,
        }
        self.assertEqual(
            [
                STEP6._preferred_visual_action({**base, "active_visual_subslot_index": index})
                for index in range(3)
            ],
            ["full", "detail", "effect"],
        )

    def test_explicit_detail_narration_overrides_generic_action_rotation(self):
        self.assertEqual(
            STEP6._preferred_visual_action({
                "text": "看清楚这里的细节工艺和亚麻面料",
                "active_visual_subslot_index": 1,
                "active_visual_subslot_count": 3,
            }),
            "detail",
        )

    def test_step3_detail_vocabulary_also_requires_open_garment_in_step6(self):
        for text in (
            "这个裙子的色系是金的",
            "裙长是79",
            "它还可以这样打个结",
            "这个是苎麻材质",
        ):
            with self.subTest(text=text):
                self.assertTrue(STEP6._requires_open_garment_display({"text": text}))

    def test_continuity_broll_rejects_unboxing_and_empty_hand(self):
        frames = {
            0: "空手#product=上衣|棕色|纯色",
            500: "开盒#product=上衣|棕色|纯色",
            1000: "开盒#product=上衣|棕色|纯色",
            1500: "拿起展示#product=上衣|棕色|纯色",
        }
        self.assertEqual(
            STEP6.continuity_product_intervals(frames, 2000, "top"),
            [(1500, 2000)],
        )

    def test_action_aware_allocator_anchors_on_unboxing_when_requested(self):
        frames = {
            3500: "开盒#product=上衣|棕色|纯色",
            4000: "开盒#product=上衣|棕色|纯色",
            4500: "开盒#product=上衣|棕色|纯色",
            5000: "拿起展示#product=上衣|棕色|纯色",
            5500: "拿起展示#product=上衣|棕色|纯色",
            6000: "拿起展示#product=上衣|棕色|纯色",
        }
        used = [(0, 3000)]
        selected = STEP6._allocate_active_display_range(
            [(3500, 7000)],
            {"src_start_ms": 0, "src_end_ms": 7000},
            3000,
            used,
            min_source_start_ms=3000,
            source_gap_ms=500,
            frames=frames,
            preferred_action="unbox",
            require_preferred_action=True,
        )
        self.assertEqual(selected, [(3500, 6500)])
        self.assertGreater(
            STEP6._action_overlap_ms(frames, 3500, 6500, "unbox"),
            0,
        )

    def test_action_allocator_keeps_forward_capacity_for_later_slots(self):
        frames = {
            13500: "细节展示#product=上衣|棕色|纯色",
            14000: "细节展示#product=上衣|棕色|纯色",
            26000: "细节展示#product=上衣|棕色|纯色",
            26500: "细节展示#product=上衣|棕色|纯色",
            27000: "细节展示#product=上衣|棕色|纯色",
        }
        used = [(5500, 8473), (8973, 11946)]
        selected = STEP6._allocate_active_display_range(
            [(11500, 29500)],
            {"src_start_ms": 6467, "src_end_ms": 9440},
            2973,
            used,
            min_source_start_ms=11946,
            source_gap_ms=500,
            frames=frames,
            preferred_action="detail",
            require_preferred_action=True,
        )
        self.assertLess(selected[0][1], 20000)

    def test_global_active_plan_reserves_footage_for_all_eight_slots(self):
        durations = [3260, 3260, 3260, 3260, 3300, 3067, 3067, 3066]
        source_ranges = [
            (2200, 5460), (5460, 8720), (8720, 11980), (11980, 15240),
            (16600, 19900), (19900, 22967), (22967, 26034), (26034, 29100),
        ]
        slots = []
        target_cursor = 0
        for index, (duration, source_range) in enumerate(zip(durations, source_ranges)):
            category = "展示衣服" if index < 4 else "价格" if index == 4 else "金句"
            slots.append({
                "audio_index": 0 if index < 4 else 1 if index == 4 else 2,
                "target_timerange": {
                    "start": target_cursor * 1000,
                    "duration": duration * 1000,
                },
                "meta": {
                    "text": "上车一号链接" if index >= 4 else "展示上衣细节",
                    "category": category,
                    "src_start_ms": source_range[0],
                    "src_end_ms": source_range[1],
                    "product_id": "上衣|棕色|纯色",
                    "active_visual_subslot_index": index % 4,
                    "active_visual_subslot_count": 4 if index < 4 else 1,
                },
            })
            target_cursor += duration

        action_by_time = (
            lambda timestamp: "拿起展示" if timestamp < 8000
            else "开盒" if timestamp < 12000
            else "细节展示" if timestamp < 17000
            else "拿衣服" if timestamp < 22000
            else "细节展示"
        )
        frames = {
            timestamp: f"{action_by_time(timestamp)}#product=上衣|棕色|纯色"
            for timestamp in range(2000, 30000, 500)
        }
        intervals = [(2000, 8000), (12000, 17000), (22000, 30000)]
        products = {item: "top|未知|未知" for item in intervals}

        plan = STEP6._plan_active_multi_ranges(
            slots,
            intervals,
            products,
            frames,
            30000,
            allow_continuity_broll=True,
            preferred_gap_ms=500,
            allow_source_reuse=True,
        )

        self.assertEqual(len(plan), 8)
        selected = [item["range"] for item in plan]
        self.assertEqual(
            sum(end - start for start, end in selected),
            sum(durations),
        )
        self.assertTrue(all(
            any(allowed_start <= start and end <= allowed_end for allowed_start, allowed_end in intervals)
            for start, end in selected
        ))
        self.assertTrue(all(
            item["match_mode"].startswith("active_multi_")
            and "broll" not in item["match_mode"]
            for item in plan
        ))

    def test_global_active_plan_can_jump_across_full_source_and_reuse(self):
        slots = [
            {
                "audio_index": index,
                "target_timerange": {"start": index * 3_000_000, "duration": 3_000_000},
                "meta": {
                    "text": "一号链接上车",
                    "category": "价格" if index == 1 else "金句",
                    "src_start_ms": index * 1500,
                    "src_end_ms": index * 1500 + 3000,
                    "product_id": "上衣|棕色|纯色",
                },
            }
            for index in range(3)
        ]
        frames = {
            timestamp: "展开全貌#product=上衣|棕色|纯色"
            for timestamp in range(0, 6000, 500)
        }
        plan = STEP6._plan_active_multi_ranges(
            slots,
            [(0, 6000)],
            {(0, 6000): "top|未知|未知"},
            frames,
            6000,
            allow_continuity_broll=True,
            allow_source_reuse=True,
        )

        self.assertEqual(len(plan), 3)
        self.assertTrue(any(item["reused"] for item in plan))
        self.assertTrue(all(
            item["match_mode"] == "active_multi_open_same_category"
            for item in plan
        ))

    def test_each_audio_gets_nearest_product_display(self):
        intervals = [(1000, 5000), (20000, 26000), (40000, 48000)]
        self.assertEqual(
            STEP6._single_display_for_audio(
                intervals, {"src_start_ms": 21000, "src_end_ms": 24000}, 0, 3000
            ),
            (20500, 24500),
        )

    def test_display_falls_back_deterministically_when_no_overlap(self):
        intervals = [(1000, 5000), (20000, 26000)]
        self.assertEqual(
            STEP6._single_display_for_audio(
                intervals, {"src_start_ms": 8000, "src_end_ms": 9000}, 1, 2000
            ),
            (1000, 5000),
        )

    def test_product_identity_prevents_top_audio_from_using_dress_video(self):
        intervals = [(1000, 5000), (20000, 26000)]
        products = {
            (1000, 5000): "裙子|红色|纯色",
            (20000, 26000): "上衣|白色|纯色",
        }
        self.assertEqual(
            STEP6._single_display_for_audio(
                intervals,
                {"src_start_ms": 1000, "src_end_ms": 4000, "product_id": "上衣|白色|纯色"},
                0,
                3000,
                products,
            ),
            (20000, 24000),
        )

    def test_generic_product_audio_can_use_any_clothing_display(self):
        intervals = [(1000, 5000), (20000, 26000)]
        products = {
            (1000, 5000): "裙子|红色|纯色",
            (20000, 26000): "上衣|白色|纯色",
        }
        self.assertEqual(
            STEP6._single_display_for_audio(
                intervals,
                {"src_start_ms": 8000, "src_end_ms": 12000, "text": "这款是来赛天丝和亚麻面料"},
                0,
                3000,
                products,
            ),
            (1000, 5000),
        )

    def test_spoken_skirt_rejects_top_and_complete_outfit(self):
        intervals = [(1000, 5000), (20000, 26000)]
        products = {
            (1000, 5000): "上衣|白色|纯色",
            (20000, 26000): "套装|多色|花卉",
        }
        self.assertIsNone(
            STEP6._single_display_for_audio(
                intervals,
                {"src_start_ms": 1000, "src_end_ms": 4000, "text": "这条裙子很显瘦"},
                0,
                3000,
                products,
            ),
        )

    def test_unavailable_skirt_phrase_defers_to_dominant_top_picture(self):
        meta = {
            "src_start_ms": 520,
            "src_end_ms": 9440,
            "text": "好漂亮是吧裙子没码就没码了我都说了今天只播这一场",
            "visual_events": [
                {"start_ms": 520, "end_ms": 1020, "product_visible": True, "garment_type": "裙子"},
                {"start_ms": 1020, "end_ms": 9440, "product_visible": True, "garment_type": "上衣"},
            ],
        }
        self.assertIsNone(STEP6._spoken_product_type(meta))
        self.assertEqual(STEP6._requested_product_type(meta), "top")

    def test_visual_evidence_recovers_skirt_when_asr_omits_product_noun(self):
        meta = {
            "src_start_ms": 15800,
            "src_end_ms": 27620,
            "text": "夏天是真亚麻的，这个本来批的价格三百多",
            "visual_events": [
                {"start_ms": 14000, "end_ms": 24000, "product_visible": True, "garment_type": "裙子"},
                {"start_ms": 24000, "end_ms": 28000, "product_visible": True, "garment_type": "上衣"},
            ],
        }
        self.assertEqual(STEP6._requested_product_type(meta), "skirt")

    def test_styling_phrase_does_not_override_dominant_skirt_evidence(self):
        meta = {
            "src_start_ms": 15800,
            "src_end_ms": 27620,
            "text": "它可以这么一整套去搭",
            "visual_events": [
                {"start_ms": 15800, "end_ms": 24000, "product_visible": True, "garment_type": "裙子"},
                {"start_ms": 24000, "end_ms": 27620, "product_visible": True, "garment_type": "上衣"},
            ],
        }
        self.assertEqual(STEP6._requested_product_type(meta), "skirt")

    def test_skirt_hem_word_outranks_ambiguous_waistband_word(self):
        meta = {
            "text": "你看一下这个裙摆都不一样，看到吗，裤头都不一样",
        }
        self.assertEqual(STEP6._narrated_product_type(meta), "skirt")
        self.assertEqual(STEP6._requested_product_type(meta), "skirt")

    def test_subslot_text_does_not_inherit_later_parent_product_noun(self):
        meta = {
            "text": "搭配很美，丝巾一块戴上",
            "confirmed_text": "搭配很美，后面再看这条裙子",
            "product_id": "裙子|米色|纯色",
        }
        self.assertIsNone(STEP6._narrated_product_type(meta))
        self.assertEqual(STEP6._spoken_product_type(meta), "skirt")

    def test_generic_narration_replaces_stale_step4_type_with_real_display_type(self):
        slot = {
            "target_timerange": {"start": 0, "duration": 3_000_000},
            "meta": {
                "text": "有些东西不是这么简单的",
                "src_start_ms": 1000,
                "src_end_ms": 4000,
                "product_id": "上衣|白色|纯色",
            },
        }
        frames = {
            timestamp: "展开全貌#product=裙子|棕色|纯色"
            for timestamp in range(8000, 14000, 500)
        }
        intervals = [(8000, 14000)]
        candidates = STEP6._active_global_candidates(
            slot,
            intervals,
            {intervals[0]: "skirt|未知|未知"},
            frames,
            14000,
            True,
        )
        self.assertTrue(candidates)
        self.assertEqual(candidates[0]["requested_product"], "skirt")
        self.assertEqual(
            candidates[0]["requested_product_source"],
            "full_scan_nearest_available",
        )

    def test_explicit_product_noun_never_falls_back_to_wrong_category(self):
        slot = {
            "target_timerange": {"start": 0, "duration": 3_000_000},
            "meta": {
                "text": "这件上衣的版型很好",
                "src_start_ms": 1000,
                "src_end_ms": 4000,
            },
        }
        frames = {
            timestamp: "拿起展示#product=裙子|棕色|纯色"
            for timestamp in range(8000, 14000, 500)
        }
        intervals = [(8000, 14000)]
        candidates = STEP6._active_global_candidates(
            slot,
            intervals,
            {intervals[0]: "skirt|未知|未知"},
            frames,
            14000,
            True,
        )
        self.assertEqual(candidates, [])

    def test_non_detail_slot_rejects_unboxing_even_with_product_signature(self):
        slot = {
            "target_timerange": {"start": 0, "duration": 3_000_000},
            "meta": {
                "text": "这件上衣只剩三十三件，一号链接上车",
                "category": "价格",
                "src_start_ms": 1000,
                "src_end_ms": 4000,
            },
        }
        frames = {
            timestamp: "开盒#product=裙子|棕色|纯色"
            for timestamp in range(8000, 14000, 500)
        }
        candidates = STEP6._active_global_candidates(
            slot,
            [],
            {},
            frames,
            14000,
            True,
        )
        self.assertEqual(candidates, [])

    def test_detail_slot_rejects_unboxing_even_when_product_matches(self):
        slot = {
            "target_timerange": {"start": 0, "duration": 3_000_000},
            "meta": {
                "text": "这件上衣的面料和领口细节看清楚",
                "src_start_ms": 1000,
                "src_end_ms": 4000,
            },
        }
        frames = {
            timestamp: "开盒#product=上衣|白色|纯色"
            for timestamp in range(8000, 14000, 500)
        }
        candidates = STEP6._active_global_candidates(
            slot,
            [],
            {},
            frames,
            14000,
            True,
        )
        self.assertEqual(candidates, [])

    def test_detail_slot_requires_unfolded_same_category_garment(self):
        slot = {
            "target_timerange": {"start": 0, "duration": 3_000_000},
            "meta": {
                "text": "这件上衣的面料和领口细节看清楚",
                "src_start_ms": 1000,
                "src_end_ms": 4000,
            },
        }
        frames = {
            **{
                timestamp: "展开全貌#product=裙子|棕色|纯色"
                for timestamp in range(0, 4000, 500)
            },
            **{
                timestamp: "拿起展示#product=上衣|白色|纯色"
                for timestamp in range(4000, 8000, 500)
            },
            **{
                timestamp: "细节展示#product=上衣|白色|纯色"
                for timestamp in range(8000, 12000, 500)
            },
        }
        intervals = [(0, 4000), (4000, 8000), (8000, 12000)]
        products = {
            intervals[0]: "skirt|未知|未知",
            intervals[1]: "top|未知|未知",
            intervals[2]: "top|未知|未知",
        }

        candidates = STEP6._active_global_candidates(
            slot, intervals, products, frames, 12000, False
        )

        self.assertTrue(candidates)
        self.assertTrue(all(item["range"][0] >= 8000 for item in candidates))
        self.assertTrue(all(
            item["match_mode"] == "active_multi_open_same_category"
            for item in candidates
        ))

    def test_price_narration_rejects_wrong_category_even_when_it_may_repeat(self):
        slots = [
            {
                "audio_index": index,
                "target_timerange": {
                    "start": index * 4_000_000,
                    "duration": 4_000_000,
                },
                "meta": {
                    "text": "这件上衣只剩三十三件一号链接上车",
                    "category": "价格",
                    "src_start_ms": 0,
                    "src_end_ms": 4000,
                },
            }
            for index in range(3)
        ]
        frames = {
            timestamp: "展开全貌#product=裙子|棕色|纯色"
            for timestamp in range(0, 4000, 500)
        }
        intervals = [(0, 4000)]
        with self.assertRaisesRegex(RuntimeError, "没有同品类候选"):
            STEP6._plan_active_multi_ranges(
                slots,
                intervals,
                {intervals[0]: "skirt|未知|未知"},
                frames,
                4000,
                allow_continuity_broll=False,
                allow_source_reuse=True,
            )

    def test_price_narration_can_reuse_unfolded_same_category_display(self):
        slots = [
            {
                "audio_index": index,
                "target_timerange": {
                    "start": index * 4_000_000,
                    "duration": 4_000_000,
                },
                "meta": {
                    "text": "这件上衣只剩三十三件一号链接上车",
                    "category": "价格",
                    "src_start_ms": 0,
                    "src_end_ms": 4000,
                },
            }
            for index in range(3)
        ]
        frames = {
            timestamp: "展开全貌#product=上衣|棕色|纯色"
            for timestamp in range(0, 4000, 500)
        }
        intervals = [(0, 4000)]
        plan = STEP6._plan_active_multi_ranges(
            slots,
            intervals,
            {intervals[0]: "top|未知|未知"},
            frames,
            4000,
            allow_continuity_broll=False,
            allow_source_reuse=True,
        )

        self.assertEqual([item["range"] for item in plan], [(0, 4000)] * 3)
        self.assertEqual([item["reused"] for item in plan], [False, True, True])
        self.assertTrue(all(
            item["match_mode"] == "active_multi_open_same_category"
            for item in plan
        ))

    def test_step4_range_is_preserved_only_without_cross_category_frames(self):
        frames = {
            0: "开盒#product=上衣|白色|纯色",
            500: "拿起展示#product=上衣|白色|纯色",
            1000: "拿起展示#product=裙子|多色|花卉",
        }
        self.assertTrue(STEP6._step4_range_is_compatible(frames, 0, 1000, "top"))
        self.assertTrue(STEP6._step4_range_is_compatible(frames, 0, 1500, "top"))
        self.assertFalse(
            STEP6._step4_range_is_compatible(frames, 0, 1500, "top", max_mismatch_ms=499)
        )

    def test_final_quality_gate_uses_same_transition_tolerance_as_selection(self):
        frames = {
            500: "拿起展示#product=裙子|白色|纯色",
            **{
                timestamp: "拿起展示#product=上衣|棕色|纯色"
                for timestamp in range(1000, 9500, 500)
            },
        }
        self.assertTrue(
            STEP6._quality_range_is_compatible(frames, 520, 9440, "top", 500)
        )
        self.assertFalse(
            STEP6._quality_range_is_compatible(frames, 520, 9440, "top", 479)
        )

    def test_natural_product_allocator_uses_only_skirt_at_normal_speed(self):
        frames = {
            **{timestamp: "拿起展示#product=裙子|多色|花卉" for timestamp in range(11500, 14500, 500)},
            **{timestamp: "开盒#product=裙子|多色|花卉" for timestamp in range(14500, 17000, 500)},
            **{timestamp: "拿起展示#product=裙子|多色|花卉" for timestamp in range(17000, 22500, 500)},
            **{timestamp: "拿起展示#product=上衣|白色|纯色" for timestamp in range(22500, 28000, 500)},
            **{timestamp: "开盒#product=裙子|多色|花卉" for timestamp in range(28000, 29000, 500)},
        }
        intervals = STEP6.product_type_intervals(frames, 29000, "skirt")
        self.assertEqual(intervals, [(11500, 22500), (28000, 29000)])
        selected = STEP6._allocate_natural_product_ranges(
            intervals,
            {"src_start_ms": 15800, "src_end_ms": 27620},
            11820,
            [],
        )
        self.assertEqual(sum(end - start for start, end in selected), 11820)
        self.assertTrue(all(
            not (start < 28000 and end > 22500)
            for start, end in selected
        ))

    def test_adjacent_slots_may_share_only_a_short_transition_handle(self):
        selected = STEP6._allocate_natural_product_ranges(
            [(11500, 22500), (28000, 29000)],
            {"src_start_ms": 15800, "src_end_ms": 27620},
            11820,
            [(8860, 11920)],
            min_source_start_ms=11920,
            boundary_overlap_ms=500,
        )
        self.assertEqual(sum(end - start for start, end in selected), 11820)
        self.assertGreaterEqual(selected[0][0], 11420)

    def test_used_display_interval_rotates_to_another_product_shot(self):
        intervals = [(1000, 5000), (20000, 26000), (40000, 45000)]
        products = {item: "上衣|未知|未知" for item in intervals}
        used = {(1000, 5000)}
        selected = STEP6._single_display_for_audio(
            intervals,
            {"src_start_ms": 2000, "src_end_ms": 4000, "text": "衣服面料很好"},
            1,
            3000,
            products,
            used,
        )
        self.assertEqual(selected, (20000, 24000))


    def test_source_aligned_fallback_preserves_audio_timeline_and_reports_degradation(self):
        with tempfile.TemporaryDirectory() as folder:
            draft_dir = Path(folder)
            draft_file = draft_dir / "draft_content.json"
            video_track = {"type": "video", "segments": [{
                "id": "template",
                "material_id": "source",
                "source_timerange": {"start": 0, "duration": 20_000_000},
                "target_timerange": {"start": 0, "duration": 20_000_000},
                "clip": {"flip": {"horizontal": False, "vertical": False}},
            }]}
            audio_segments = [
                {"target_timerange": {"start": 0, "duration": 2_000_000}},
                {"target_timerange": {"start": 2_000_000, "duration": 3_000_000}},
            ]
            draft = {
                "duration": 20_000_000,
                "tracks": [video_track, {"type": "audio", "segments": audio_segments}],
            }
            draft_file.write_text(json.dumps(draft), encoding="utf-8")

            result = STEP6._source_aligned_step4_fallback(
                draft_dir, draft_file, draft, video_track,
                STEP6._template_video_segment(video_track), audio_segments,
                [{"src_start_ms": 4000}, {"src_start_ms": 9000}],
                20000, "没有同品类候选",
            )

            self.assertTrue(result)
            rebuilt = json.loads(draft_file.read_text(encoding="utf-8"))
            videos = next(track["segments"] for track in rebuilt["tracks"] if track["type"] == "video")
            self.assertEqual([4_000_000, 9_000_000], [item["source_timerange"]["start"] for item in videos])
            self.assertEqual([0, 2_000_000], [item["target_timerange"]["start"] for item in videos])
            self.assertEqual(5_000_000, rebuilt["duration"])
            report = json.loads((draft_dir / "step6_product_match.json").read_text(encoding="utf-8"))
            self.assertEqual("pass", report["decision"])
            self.assertTrue(report["degraded"])
            self.assertFalse(report["product_match_verified"])


if __name__ == "__main__":
    unittest.main()
