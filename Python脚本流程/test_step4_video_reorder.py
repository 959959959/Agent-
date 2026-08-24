import importlib.util
import array
import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace


SCRIPT = Path(__file__).resolve().parent / "步骤4-切割排序.py"
SPEC = importlib.util.spec_from_file_location("step4_video_reorder", SCRIPT)
STEP4 = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(STEP4)


class Step4VideoReorderTests(unittest.TestCase):
    def test_chinese_spoken_price_is_an_explicit_clean_start_anchor(self):
        self.assertTrue(STEP4.has_explicit_price_cta_anchor("一百九十九"))
        self.assertTrue(STEP4.has_explicit_price_cta_anchor("你给他们几十块"))
        self.assertTrue(STEP4.has_explicit_price_cta_anchor("直接改价"))
        self.assertFalse(STEP4.has_explicit_price_cta_anchor("八十一的密乳棉"))

    def test_full_audio_price_can_use_its_own_confirmed_transaction_anchor(self):
        segment = {
            "source": "asr",
            "category_id": "price_cta",
            "structure": ["price_cta"],
            "src_start_ms": 37660,
            "src_end_ms": 41160,
            "src_dur_ms": 3500,
            "text": "老弟你给我搞个一共十九单你给他们几十块",
            "full_audio_pool_reviewed": True,
        }

        kept, dropped = STEP4.clean_price_cta_starts_from_step3([segment], [])

        self.assertEqual(len(kept), 1)
        self.assertEqual(dropped, [])

    def test_full_audio_pool_retries_only_a_batch_item_the_model_omitted(self):
        sentences = [
            {"start": 1000, "end": 2200, "text": "detail", "words": [
                {"text": "detail", "start": 1000, "end": 2200},
            ]},
            {"start": 3000, "end": 4300, "text": "price", "words": [
                {"text": "price", "start": 3000, "end": 4300},
            ]},
        ]

        def response(items):
            return SimpleNamespace(
                status_code=200,
                output=SimpleNamespace(choices=[SimpleNamespace(
                    message=SimpleNamespace(content=[{"text": json.dumps({"items": items})}])
                )]),
            )

        first = response([{
            "unit_id": "1000_2200", "category_id": "product_demo",
            "valid_speech": True, "information_density": 8,
            "start_complete": True, "end_complete": True,
            "final_word_complete": True, "parts": [],
        }])
        missing_only = response([{
            "unit_id": "mistyped", "category_id": "price_cta",
            "valid_speech": True, "information_density": 8,
            "start_complete": True, "end_complete": True,
            "final_word_complete": True, "parts": [],
        }])

        def render(command, **_kwargs):
            Path(command[-1]).write_bytes(b"audio")
            return SimpleNamespace(returncode=0, stderr="")

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            audio = root / "source.mp3"
            audio.write_bytes(b"source")
            with patch.object(STEP4, "get_secret", return_value="test-key"), patch.object(
                STEP4.subprocess, "run", side_effect=render
            ), patch(
                "dashscope.MultiModalConversation.call",
                side_effect=[first, missing_only],
            ) as call:
                reviewed, payload = STEP4.review_full_audio_sentence_pool(
                    audio, sentences, root, batch_size=6
                )

        self.assertEqual(call.call_count, 2)
        self.assertEqual(
            [item["unit_id"] for item in payload["items"]],
            ["1000_2200", "3000_4300"],
        )
        self.assertEqual(len(reviewed), 2)

    def test_exact_endpoint_listener_result_is_a_final_cut_vote(self):
        segment = {
            "source": "asr",
            "src_start_ms": 42470,
            "src_end_ms": 47750,
            "audio_boundary_review": {
                "clean": True,
                "semantic_complete": True,
                "starts_mid_sentence": False,
                "ends_mid_sentence": False,
                "leading_residue": "",
                "trailing_residue": "",
                "final_word_acoustically_complete": True,
                "next_utterance_started": False,
                "clean_src_start_ms": 42470,
                "clean_src_end_ms": 47750,
            },
        }

        self.assertTrue(STEP4.endpoint_listener_review_matches_segment(segment))
        consensus = STEP4.endpoint_listener_consensus(segment)
        segment["waveform_boundary_review"] = consensus
        self.assertTrue(STEP4.waveform_review_matches_segment(segment))
        segment["src_end_ms"] = 47968
        self.assertFalse(STEP4.endpoint_listener_review_matches_segment(segment))
        self.assertFalse(STEP4.waveform_review_matches_segment(segment))

    def test_waveform_snap_preserves_exact_listener_approved_range(self):
        samples = array.array("h", [6000] * (16000 * 2))
        segment = {
            "source": "asr",
            "src_start_ms": 100,
            "src_end_ms": 1000,
            "src_dur_ms": 900,
            "audio_boundary_review": {
                "clean": True,
                "semantic_complete": True,
                "starts_mid_sentence": False,
                "ends_mid_sentence": False,
                "leading_residue": "",
                "trailing_residue": "",
                "final_word_acoustically_complete": True,
                "next_utterance_started": False,
                "clean_src_start_ms": 100,
                "clean_src_end_ms": 1000,
            },
        }
        completed = STEP4.subprocess.CompletedProcess([], 0, samples.tobytes(), b"")

        with patch.object(STEP4.subprocess, "run", return_value=completed):
            result = STEP4.snap_final_speech_to_low_energy_cut(
                "audio.mp3", [segment]
            )

        self.assertEqual(result[0]["src_start_ms"], 100)
        self.assertEqual(result[0]["src_end_ms"], 1000)

    def test_acoustic_handles_do_not_expand_listener_approved_range(self):
        segment = {
            "source": "asr",
            "speech_only_timeline": True,
            "src_start_ms": 42470,
            "src_end_ms": 47750,
            "src_dur_ms": 5280,
            "audio_boundary_review": {
                "clean": True,
                "semantic_complete": True,
                "starts_mid_sentence": False,
                "ends_mid_sentence": False,
                "leading_residue": "",
                "trailing_residue": "",
                "final_word_acoustically_complete": True,
                "next_utterance_started": False,
                "clean_src_start_ms": 42470,
                "clean_src_end_ms": 47750,
            },
        }

        result = STEP4.add_spoken_fragment_acoustic_handles(
            [segment], [], 50000, lead_ms=40, release_ms=120
        )

        self.assertEqual(result[0]["src_start_ms"], 42470)
        self.assertEqual(result[0]["src_end_ms"], 47750)
        self.assertEqual(
            result[0]["speech_only_acoustic_handle_ms"],
            {"lead": 0, "release": 0},
        )

    def test_waveform_consensus_cache_is_bound_to_the_audio_file(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            audio = root / "source.mp3"
            cache = root / "consensus.json"
            audio.write_bytes(b"first")
            ranges = {"10-20": {"clean": True}}

            STEP4.save_waveform_consensus_cache(cache, audio, ranges)
            self.assertEqual(
                STEP4.load_waveform_consensus_cache(cache, audio), ranges
            )
            audio.write_bytes(b"different source")
            self.assertEqual(
                STEP4.load_waveform_consensus_cache(cache, audio), {}
            )

    def test_clean_endpoint_extension_is_not_undone_by_full_pool_window(self):
        reviewed = [{
            "source": "asr",
            "src_start_ms": 12290,
            "src_end_ms": 21950,
            "src_dur_ms": 9660,
            "full_audio_pool_reviewed": True,
            "full_audio_pool_original_range_ms": [12290, 19470],
            "full_audio_pool_reviews": [{
                "start_complete": True,
                "end_complete": True,
                "final_word_complete": True,
            }],
            "audio_boundary_review": {
                "clean": True,
                "semantic_complete": True,
                "starts_mid_sentence": False,
                "ends_mid_sentence": False,
                "leading_residue": "",
                "trailing_residue": "",
                "final_word_acoustically_complete": True,
                "next_utterance_started": False,
                "clean_src_start_ms": 12290,
                "clean_src_end_ms": 21950,
            },
        }]
        result = STEP4.restore_listened_clean_unit_boundaries(reviewed, 50000)
        self.assertEqual(result[0]["src_end_ms"], 21950)
        self.assertTrue(result[0]["audio_boundary_review"]["clean"])

    def test_full_pool_window_does_not_forge_acoustic_clean_verdict(self):
        pending = [{
            "source": "asr",
            "src_start_ms": 12290,
            "src_end_ms": 21950,
            "src_dur_ms": 9660,
            "full_audio_pool_reviewed": True,
            "full_audio_pool_original_range_ms": [12290, 19470],
            "full_audio_pool_reviews": [{
                "start_complete": True,
                "end_complete": True,
                "final_word_complete": True,
            }],
            "audio_boundary_review": {
                "clean": False,
                "semantic_complete": True,
                "final_word_acoustically_complete": False,
                "clean_src_end_ms": 21950,
            },
        }]
        result = STEP4.restore_listened_clean_unit_boundaries(pending, 50000)
        self.assertEqual(result[0]["src_end_ms"], 19470)
        self.assertFalse(result[0]["audio_boundary_review"]["clean"])
        self.assertTrue(result[0]["audio_boundary_review"]["boundary_needs_review"])

    def test_final_unit_guard_preserves_clean_product_extension(self):
        segments = [{
            "source": "asr",
            "category_id": "product_demo",
            "structure": ["product_demo"],
            "src_start_ms": 42470,
            "src_end_ms": 47968,
            "src_dur_ms": 5498,
            "full_audio_pool_reviewed": True,
            "full_audio_pool_original_range_ms": [42470, 44630],
            "audio_boundary_review": {
                "clean": True,
                "semantic_complete": True,
                "ends_mid_sentence": False,
                "trailing_residue": "",
                "final_word_acoustically_complete": True,
                "next_utterance_started": False,
                "clean_src_end_ms": 47968,
            },
        }]
        result = STEP4.enforce_final_listened_unit_edges(segments, [])
        self.assertEqual(result[0]["src_end_ms"], 47968)
        self.assertGreaterEqual(result[0]["src_dur_ms"], 2500)

    def test_final_cut_rejects_next_utterance_even_when_last_word_is_complete(self):
        review = {
            "valid_transcript": True,
            "semantic_complete": True,
            "final_word_acoustically_complete": True,
            "starts_mid_sentence": False,
            "ends_mid_sentence": False,
            "next_utterance_started": True,
            "leading_residue": "",
            "trailing_residue": "",
        }
        self.assertFalse(STEP4.fixed_cut_is_clean(review))

    def test_post_waveform_search_uses_nearby_word_release_points(self):
        candidates = STEP4.post_waveform_candidate_ranges(
            {"src_start_ms": 1000, "src_end_ms": 3000},
            [
                {"start": 1000, "end": 1800, "text": "商品"},
                {"start": 1900, "end": 2920, "text": "很好"},
            ],
            5000,
        )
        self.assertIn((1000, 3040), candidates)
        self.assertTrue(all((start, end) != (1000, 3000) for start, end in candidates))

    def test_post_waveform_search_tries_exact_earlier_end_before_next_speech(self):
        candidates = STEP4.post_waveform_candidate_ranges(
            {"src_start_ms": 21550, "src_end_ms": 23390},
            [
                {"start": 22550, "end": 23310, "text": "苎麻"},
                {"start": 23390, "end": 23510, "text": "能"},
            ],
            50000,
            max_candidates=6,
        )
        self.assertEqual(candidates[0], (21550, 23310))
        self.assertNotIn((21550, 23470), candidates)

    def test_post_waveform_search_can_close_complete_repeated_sentence(self):
        candidates = STEP4.post_waveform_candidate_ranges(
            {"src_start_ms": 30040, "src_end_ms": 31326},
            [
                {"start": 30090, "end": 30250, "text": "这个"},
                {"start": 30250, "end": 30510, "text": "真的"},
                {"start": 30510, "end": 30810, "text": "漂亮"},
                {"start": 30810, "end": 31230, "text": "这个"},
                {"start": 31230, "end": 31530, "text": "真的"},
                {"start": 31530, "end": 31790, "text": "漂亮"},
                {"start": 31790, "end": 32070, "text": "你看"},
            ],
            50000,
            max_candidates=6,
        )
        self.assertIn((30040, 31790), candidates)

    def test_task_105_cut_stops_before_i_found_next_utterance(self):
        candidates = STEP4.post_waveform_candidate_ranges(
            {"src_start_ms": 32730, "src_end_ms": 33830},
            [
                {"start": 32730, "end": 33010, "text": "搭配"},
                {"start": 33010, "end": 33790, "text": "特别好看"},
                {"start": 33790, "end": 34120, "text": "我发现"},
            ],
            50000,
            max_candidates=6,
        )
        self.assertEqual(candidates[0], (32730, 33790))
        self.assertNotIn((32730, 33870), candidates)

    def test_task_102_mid_sentence_product_cut_repairs_both_edges_first(self):
        candidates = STEP4.post_waveform_candidate_ranges(
            {"src_start_ms": 24440, "src_end_ms": 26653},
            [
                {"start": 23560, "end": 23660, "text": "吗"},
                {"start": 23660, "end": 24120, "text": "这"},
                {"start": 24120, "end": 24380, "text": "衣"},
                {"start": 24380, "end": 24440, "text": "服"},
                {"start": 24440, "end": 24600, "text": "是"},
                {"start": 26180, "end": 26380, "text": "裳"},
                {"start": 26380, "end": 26600, "text": "是"},
                {"start": 26600, "end": 26740, "text": "八"},
            ],
            50000,
            max_candidates=6,
            reviews=[{
                "starts_mid_sentence": True,
                "ends_mid_sentence": True,
                "final_word_acoustically_complete": False,
                "next_utterance_started": False,
            }],
            sentences=[{"start": 26380, "end": 29580}],
        )
        self.assertEqual(candidates[0], (23660, 29580))

    def test_incomplete_final_word_extends_to_next_sentence_boundary(self):
        candidates = STEP4.post_waveform_candidate_ranges(
            {"src_start_ms": 27670, "src_end_ms": 31790},
            [
                {"start": 31530, "end": 31790, "text": "漂亮"},
                {"start": 31790, "end": 32070, "text": "你看"},
                {"start": 32730, "end": 33150, "text": "你看"},
                {"start": 33150, "end": 33790, "text": "腰线"},
            ],
            50000,
            max_candidates=6,
            reviews=[{
                "starts_mid_sentence": False,
                "ends_mid_sentence": True,
                "final_word_acoustically_complete": False,
                "next_utterance_started": False,
            }],
            sentences=[{"start": 31790, "end": 33790}],
        )
        self.assertEqual(candidates[0], (27670, 33790))

    def test_export_gate_rejects_range_changed_after_clean_review(self):
        segment = {
            "source": "asr",
            "src_start_ms": 1000,
            "src_end_ms": 3200,
            "text": "完整讲解",
            "waveform_boundary_review": {
                "reviewer_version": STEP4.FINAL_WAVEFORM_REVIEW_VERSION,
                "clean_votes": 2,
                "required_votes": 2,
                "clean": True,
                "reviewed_range_ms": [1000, 3000],
            },
        }
        self.assertEqual(1, len(STEP4.final_audio_cut_contract_issues([segment])))

    def test_export_gate_accepts_exact_audited_range(self):
        segment = {
            "source": "asr",
            "src_start_ms": 1000,
            "src_end_ms": 3000,
            "text": "完整讲解",
            "waveform_boundary_review": {
                "reviewer_version": STEP4.FINAL_WAVEFORM_REVIEW_VERSION,
                "clean_votes": 2,
                "required_votes": 2,
                "clean": True,
                "reviewed_range_ms": [1000, 3000],
            },
        }
        self.assertEqual([], STEP4.final_audio_cut_contract_issues([segment]))

    def test_price_and_link_units_are_unified_at_absolute_video_end(self):
        segments = [
            {"candidate_id": "price", "category": "展示衣服", "text": "来改价一张上车一号链接"},
            {"candidate_id": "detail", "category": "展示衣服", "text": "这个面料垂顺显瘦"},
            {"candidate_id": "quote", "category": "金句", "text": "穿衣服就是要有质感"},
        ]

        result = STEP4.move_price_cta_to_video_end(segments)

        self.assertEqual([item["candidate_id"] for item in result], ["detail", "quote", "price"])
        self.assertEqual(result[-1]["closing_role"], "price_link_cta")
        self.assertEqual([item["plan_order"] for item in result], [0, 1, 2])

    def test_merged_price_structure_is_still_moved_to_video_end(self):
        segments = [
            {"candidate_id": "bundle", "category": "金句", "structure": ["quote", "price_cta"], "text": "品质要看得见"},
            {"candidate_id": "detail", "category": "展示衣服", "text": "这个面料很舒服"},
        ]

        result = STEP4.move_price_cta_to_video_end(segments)

        self.assertEqual([item["candidate_id"] for item in result], ["detail", "bundle"])

    def test_contiguous_price_and_product_units_never_merge_before_final_sort(self):
        segments = [
            {
                "candidate_id": "price", "source": "asr", "category": "价格",
                "category_id": "price_cta", "audio_content_kind": "price",
                "text": "来改价130上车", "src_start_ms": 33130,
                "src_end_ms": 35970, "src_dur_ms": 2840,
            },
            {
                "candidate_id": "detail", "source": "asr", "category": "展示衣服",
                "category_id": "product_demo", "audio_content_kind": "product_detail",
                "text": "这个裙子一起去搭很漂亮", "src_start_ms": 35970,
                "src_end_ms": 43810, "src_dur_ms": 7840,
            },
        ]

        polished = STEP4.polish_semantic_audio_ranges(segments, [], [], 44512)
        result = STEP4.move_price_cta_to_video_end(polished)

        self.assertEqual(len(polished), 2)
        self.assertEqual([item["candidate_id"] for item in result], ["detail", "price"])
        self.assertTrue(STEP4.assert_price_cta_closes_timeline(result))

    def test_pure_price_handoff_is_after_product_narration_that_mentions_link(self):
        segments = [
            {
                "candidate_id": "price", "category": "价格",
                "category_id": "price_cta", "structure": ["price_cta"],
                "audio_content_kind": "price", "text": "来改价130上车",
            },
            {
                "candidate_id": "mixed", "category": "展示衣服",
                "category_id": "product_demo", "structure": ["product_demo"],
                "audio_content_kind": "product_detail",
                "text": "这个裙子这样搭，放在二号链接",
            },
        ]

        result = STEP4.move_price_cta_to_video_end(segments)

        self.assertEqual([item["candidate_id"] for item in result], ["mixed", "price"])
        self.assertEqual(result[-1]["closing_role"], "price_link_cta")

    def test_final_gate_rejects_normal_content_after_price_cta(self):
        with self.assertRaises(STEP4.ContractError):
            STEP4.assert_price_cta_closes_timeline([
                {"category_id": "price_cta", "text": "上车一号链接"},
                {"category_id": "product_demo", "text": "这个版型很舒服"},
            ])

    def test_short_selected_product_continuation_merges_instead_of_leaving_gap(self):
        sentences = [
            {"start": 22960, "end": 25080, "text": "然后呢这样可以"},
            {"start": 25080, "end": 26000, "text": "这样子一整套"},
            {"start": 26000, "end": 28560, "text": "去搭是不是很漂亮"},
        ]

        merged, merged_count, dropped = STEP4.merge_short_selected_sentences(
            sentences, 1000
        )

        self.assertEqual(merged_count, 1)
        self.assertEqual(dropped, [])
        self.assertEqual(
            [(item["start"], item["end"]) for item in merged],
            [(22960, 26000), (26000, 28560)],
        )
        self.assertIn("这样子一整套", merged[0]["text"])
        self.assertEqual(
            merged[0]["selection_source_ranges"],
            [[22960, 25080], [25080, 26000]],
        )

    def test_isolated_short_selected_sentence_is_still_rejected(self):
        merged, merged_count, dropped = STEP4.merge_short_selected_sentences(
            [{"start": 5000, "end": 5700, "text": "好"}], 1000
        )
        self.assertEqual(merged, [])
        self.assertEqual(merged_count, 0)
        self.assertEqual([item["text"] for item in dropped], ["好"])

    def test_restore_step3_approved_ranges_after_short_boundary_review(self):
        segments = [
            {"candidate_id": "selected", "src_start_ms": 21200, "src_end_ms": 23460,
             "src_dur_ms": 2260, "category": "价格", "category_id": "price_cta",
             "audio_content_kind": "cta"},
        ]
        selected = [
            {"start": 21200, "end": 23460, "text": "跟这一起整套去拍就行了"},
            {"start": 23460, "end": 26440, "text": "非常非常漂亮能看得到吗可以好美呀"},
            {"start": 26440, "end": 29200, "text": "真的你看一下我们家衣服很漂亮真的很"},
            {"start": 29200, "end": 32060, "text": "漂亮是吧对我给你们做"},
        ]
        analysis = [
            {"start": item["start"], "end": item["end"], "skip": False,
             "content_type": "购买引导" if index == 0 else "商品讲解"}
            for index, item in enumerate(selected)
        ]

        result = STEP4.restore_step3_approved_ranges_when_short(
            segments, selected, analysis, minimum_ms=8000, maximum_ms=60000
        )

        self.assertEqual(
            [(item["src_start_ms"], item["src_end_ms"]) for item in result],
            [(21200, 23460), (23460, 26440), (26440, 29200), (29200, 32060)],
        )
        self.assertGreaterEqual(
            sum(item["src_dur_ms"] for item in result), 10_000
        )

    def test_barriers_recognize_original_ranges_inside_a_short_sentence_merge(self):
        selected = [{
            "start": 22960,
            "end": 26000,
            "text": "然后呢这样可以这样子一整套",
            "selection_source_ranges": [[22960, 25080], [25080, 26000]],
        }]
        asr = {"analysis": [
            {"start": 22960, "end": 25080, "skip": False, "skip_reasons": []},
            {"start": 25080, "end": 26000, "skip": False, "skip_reasons": []},
            {"start": 28560, "end": 32320, "skip": True, "skip_reasons": ["地址物流"]},
        ]}
        asr["analysis"][-1]["hard_discard"] = True

        _annotated, hard = STEP4.prepare_selection_barriers(asr, selected)

        self.assertEqual(hard, [(28560, 32320)])

    def test_step3_unclassified_sales_speech_is_not_a_hard_barrier(self):
        sentences = [{
            "start": 22170,
            "end": 27820,
            "text": "喜欢吗要的扣一",
        }]
        asr = {
            "sentences": sentences,
            "analysis": [{
                "start": 22170,
                "end": 27820,
                "text": "喜欢吗要的扣一",
                "skip": True,
                "skip_reasons": ["非商品讲解、商品细节、价格、购买引导或金句"],
                "hard_discard": False,
            }],
        }

        annotated, hard = STEP4.prepare_selection_barriers(asr, sentences)

        self.assertEqual(hard, [])
        self.assertFalse(annotated[0]["selection_forced_discard"])
        self.assertTrue(annotated[0]["step3_soft_recoverable"])

    def test_final_audio_never_snaps_before_complete_last_word(self):
        sample_rate = 16000
        samples = array.array("h", [8000] * round(sample_rate * 1.4))
        segments = [{
            "source": "asr", "src_start_ms": 0, "src_end_ms": 1000,
            "src_dur_ms": 1000, "text": "你自然就知道",
        }]

        completed = STEP4.subprocess.CompletedProcess([], 0, samples.tobytes(), b"")
        with patch.object(STEP4.subprocess, "run", return_value=completed):
            result = STEP4.snap_final_speech_to_low_energy_cut("audio.mp3", segments)

        self.assertEqual(result[0]["src_end_ms"], 1000)
        self.assertEqual(result[0]["text"], "你自然就知道")
        self.assertTrue(result[0]["protected_final_cut"]["backward_trim_forbidden"])

    def test_final_word_fused_with_filtered_filler_gets_bounded_tail_repair(self):
        segments = [{
            "source": "asr", "src_start_ms": 18660, "src_end_ms": 28980,
            "src_dur_ms": 10320, "text": "你自然就知道",
        }]
        words = [
            {"text": "知道", "start": 28760, "end": 28980},
            {"text": "哎", "start": 28980, "end": 29280},
        ]

        result = STEP4.protect_final_word_from_adjacent_filler(
            segments, words, 29582
        )
        repair = result[0]["final_word_tail_repair"]
        self.assertEqual(repair["final_word"], "知道")
        self.assertEqual(repair["repair_end_ms"], 29040)
        self.assertEqual(repair["source_postroll_ms"], 60)
        self.assertEqual(result[0]["src_end_ms"], 28980)
        command = STEP4.exact_audio_cut_command(
            "source.mp3", "clip.mp3", 18660, 28980, 240, repair
        )
        audio_filter = command[command.index("-filter_complex") + 1]
        self.assertIn("atrim=start=28.760000:end=29.040000", audio_filter)
        self.assertIn("atempo=0.700000", audio_filter)
        self.assertIn("apad=pad_dur=0.240", audio_filter)

    def test_final_word_does_not_borrow_tail_from_meaningful_next_speech(self):
        segments = [{
            "source": "asr", "src_start_ms": 1000, "src_end_ms": 5000,
            "src_dur_ms": 4000, "text": "这件衣服很好看",
        }]
        words = [
            {"text": "好看", "start": 4700, "end": 5000},
            {"text": "它", "start": 5000, "end": 5120},
        ]
        result = STEP4.protect_final_word_from_adjacent_filler(
            segments, words, 6000
        )
        self.assertNotIn("final_word_tail_repair", result[0])

    def test_adjacent_quote_conclusion_is_restored_from_step3_analysis(self):
        segments = [{
            "source": "asr", "category": "金句", "category_id": "quote",
            "src_start_ms": 19900, "src_end_ms": 25120, "src_dur_ms": 5220,
            "text": "每一分每一秒都是瞬息变化潮起潮落的",
        }]
        selected = [
            {"text": "每一分每一秒都是瞬息变化潮起潮落的", "start": 19900, "end": 25120},
            {"text": "当你看懂了我究竟是做什么的你自然就知道", "start": 25120, "end": 28980},
        ]
        analysis = [
            {"start": 19900, "end": 25120, "content_type": "金句"},
            {"start": 25120, "end": 28980, "content_type": "金句"},
        ]

        result = STEP4.extend_selected_semantic_continuations(
            segments, selected, analysis
        )

        self.assertEqual(result[0]["src_end_ms"], 28980)
        self.assertIn("自然就知道", result[0]["text"])

    def test_classifier_micro_anchor_restores_full_product_sentence_and_ending(self):
        segments = [{
            "source": "asr",
            "category": "展示衣服",
            "category_id": "product_demo",
            "src_start_ms": 25080,
            "src_end_ms": 26000,
            "src_dur_ms": 920,
            "text": "这样子一整套",
        }]
        selected = [
            {
                "start": 22960,
                "end": 26000,
                "text": "然后呢这样可以这样的可以这样子一整套",
                "selection_source_ranges": [[22960, 25080], [25080, 26000]],
            },
            {
                "start": 26000,
                "end": 28560,
                "text": "去搭可以这样去搭是不是很漂亮",
            },
        ]
        analysis = [
            {"start": 22960, "end": 25080, "content_type": "商品讲解"},
            {"start": 25080, "end": 26000, "content_type": "商品讲解"},
            {"start": 26000, "end": 28560, "content_type": "商品讲解"},
        ]

        result = STEP4.extend_selected_semantic_continuations(
            segments, selected, analysis
        )
        kept, dropped = STEP4.enforce_minimum_effective_audio_duration(result, 4000)

        self.assertEqual(dropped, [])
        self.assertEqual(
            (kept[0]["src_start_ms"], kept[0]["src_end_ms"]),
            (22960, 28560),
        )
        self.assertIn("是不是很漂亮", kept[0]["text"])

    def test_duration_topup_does_not_use_short_approved_sentence_as_padding(self):
        segments = [
            {
                "source": "asr", "category": "展示衣服",
                "src_start_ms": 11680, "src_end_ms": 13880, "src_dur_ms": 2200,
            },
            {
                "source": "asr", "category": "金句",
                "src_start_ms": 19900, "src_end_ms": 29100, "src_dur_ms": 9200,
            },
        ]
        selected = [
            {"text": "好漂亮是吧", "start": 520, "end": 1740},
            {"text": "亚麻然后这个位置能看清楚吗", "start": 11680, "end": 13880},
            {"text": "完整金句", "start": 19900, "end": 29100},
        ]
        analysis = [
            {
                "text": "好漂亮是吧", "start": 520, "end": 1740,
                "skip": False, "content_type": "商品讲解",
            },
            {
                "text": "裙子没码就没码了", "start": 2200, "end": 3660,
                "skip": True, "content_type": None,
            },
        ]

        result = STEP4.top_up_with_step3_valid_sentences(
            segments, selected, analysis, 12000, 4000
        )

        self.assertEqual(len(result), 2)
        self.assertNotIn("没码", "".join(item.get("text", "") for item in result))
        self.assertNotIn("好漂亮", "".join(item.get("text", "") for item in result))
        self.assertLess(sum(item["src_dur_ms"] for item in result), 12000)

    def test_final_audio_floor_drops_micro_clips_instead_of_joining_topics(self):
        segments = [
            {
                "source": "asr", "category": "展示衣服", "text": "好漂亮是吧",
                "src_start_ms": 520, "src_end_ms": 1860,
            },
            {
                "source": "asr", "category": "展示衣服",
                "text": "亚麻然后这个位置能看清楚吗",
                "src_start_ms": 11680, "src_end_ms": 13880,
            },
            {
                "source": "asr", "category": "金句", "text": "完整金句",
                "src_start_ms": 19900, "src_end_ms": 29100,
            },
        ]

        kept, dropped = STEP4.enforce_minimum_effective_audio_duration(segments, 4000)

        self.assertEqual([item["text"] for item in kept], ["完整金句"])
        self.assertEqual(
            [item["text"] for item in dropped],
            ["好漂亮是吧", "亚麻然后这个位置能看清楚吗"],
        )
        self.assertEqual(kept[0]["minimum_effective_audio_ms"], 4000)

    def test_review_supplement_remains_visible_for_next_human_review(self):
        segments = [
            {
                "source": "asr",
                "category": "展示衣服",
                "text": "补选出的完整说明",
                "src_start_ms": 61020,
                "src_end_ms": 64200,
                "review_supplement": True,
            }
        ]

        kept, dropped = STEP4.enforce_minimum_effective_audio_duration(segments, 4000)

        self.assertEqual([], dropped)
        self.assertEqual(1, len(kept))
        self.assertTrue(kept[0]["review_supplement"])

    def test_duration_only_short_tail_is_not_a_hard_filler_barrier(self):
        asr = {
            "sentences": [
                {"text": "反正今天", "start": 8000, "end": 12000},
                {"text": "最后一场了", "start": 12000, "end": 12680},
                {"text": "感谢大家", "start": 12680, "end": 13340},
            ],
            "analysis": [
                {"start": 8000, "end": 12000, "skip": False, "skip_reasons": []},
                {"start": 12000, "end": 12680, "skip": True, "skip_reasons": ["时长<1000ms"]},
                {"start": 12680, "end": 13340, "skip": True, "skip_reasons": ["时长<1000ms", "直播互动或口头填充"]},
            ],
        }
        annotated, hard = STEP4.prepare_selection_barriers(asr, [asr["sentences"][0]])
        self.assertTrue(annotated[1]["selection_soft_completion"])
        self.assertFalse(annotated[1]["selection_forced_discard"])
        self.assertEqual(hard, [(12680, 13340)])

    def test_fine_step3_analysis_keeps_praise_and_blocks_only_stock_tail(self):
        asr = {
            "sentences": [{
                "text": "好漂亮是吧裙子没码就没码了", "start": 520, "end": 3660,
            }],
            "analysis": [
                {
                    "text": "好漂亮是吧", "start": 520, "end": 1740,
                    "skip": False, "skip_reasons": [],
                },
                {
                    "text": "裙子没码就没码了", "start": 2200, "end": 3660,
                    "skip": True, "skip_reasons": ["无有效卖点的缺码缺货信息"],
                },
            ],
        }
        selected = [{"text": "好漂亮是吧", "start": 520, "end": 1740}]

        annotated, hard = STEP4.prepare_selection_barriers(asr, selected)

        self.assertFalse(annotated[0]["selection_forced_discard"])
        self.assertTrue(annotated[1]["selection_forced_discard"])
        self.assertEqual(hard, [(2200, 3660)])

    def test_rejected_speech_is_subtracted_from_selected_range(self):
        segments = [{
            "source": "asr", "src_start_ms": 0, "src_end_ms": 6480,
            "src_dur_ms": 6480, "text": "product thanks",
        }]
        result = STEP4.split_segments_at_excluded_ranges(segments, [(6080, 6740)])
        self.assertEqual([(item["src_start_ms"], item["src_end_ms"]) for item in result], [(0, 6080)])

    def test_verified_final_phoneme_tail_survives_asr_filler_barrier(self):
        segment = {
            "source": "asr", "src_start_ms": 18660, "src_end_ms": 29060,
            "src_dur_ms": 10400, "text": "你自然就知道",
            "audio_boundary_review": {
                "clean": True,
                "match_src_end_ms": 28980,
                "clean_src_end_ms": 29060,
                "acoustic_end_extended": True,
                "final_word_acoustically_complete": True,
                "next_utterance_started": False,
            },
        }

        split = STEP4.split_segments_at_excluded_ranges(
            [segment], [(28980, 29500)]
        )
        self.assertEqual(split[0]["src_end_ms"], 29060)

        guarded = STEP4.enforce_complete_asr_boundaries(
            split,
            [
                {"text": "你自然就知道", "start": 18660, "end": 28980},
                {"text": "哎", "start": 28980, "end": 29280},
            ],
            [
                {"start": 18660, "end": 28980, "selection_forced_discard": False},
                {"start": 28980, "end": 29500, "selection_forced_discard": True},
            ],
            [(28980, 29500)],
            29582,
        )
        self.assertEqual(guarded[0]["src_end_ms"], 29060)
        self.assertEqual(guarded[0]["text"], "你自然就知道")

    def test_audio_cut_reencodes_with_exact_atrim(self):
        command = STEP4.exact_audio_cut_command("source.mp3", "clip.mp3", 0, 6080)
        self.assertNotIn("copy", command)
        self.assertIn("libmp3lame", command)
        self.assertIn("atrim=start=0.000000:end=6.080000,asetpts=PTS-STARTPTS", command)

    def test_final_speech_release_is_silence_not_next_source_sentence(self):
        segments = [
            {
                "source": "asr", "category": "展示衣服",
                "src_start_ms": 22440, "src_end_ms": 27800,
            },
            {
                "source": "asr", "category": "金句",
                "src_start_ms": 27900, "src_end_ms": 30920,
            },
        ]
        padded = STEP4.add_final_speech_release_padding(segments, release_pad_ms=240)
        command = STEP4.exact_audio_cut_command(
            "source.mp3", "clip.mp3", 27900, 30920, padded[-1]["release_pad_ms"]
        )
        audio_filter = command[command.index("-af") + 1]

        self.assertEqual(padded[0]["lead_pad_ms"], 240)
        self.assertEqual(padded[0]["release_pad_ms"], 240)
        self.assertEqual(padded[-1]["release_pad_ms"], 240)
        self.assertEqual(padded[-1]["src_end_ms"], 30920)
        self.assertIn("apad=pad_dur=0.240", audio_filter)
        self.assertIn("atrim=duration=3.260000", audio_filter)
        self.assertIn("承接200ms淡入淡出", padded[-1]["boundary_adjustments"][-1])

    def test_contiguous_product_audio_is_merged_and_final_tail_extended(self):
        segments = [
            {"source": "asr", "category": "展示衣服", "candidate_id": "a", "structure": ["product_demo"], "src_start_ms": 15800, "src_end_ms": 22200},
            {"source": "asr", "category": "展示衣服", "candidate_id": "b", "structure": ["product_demo"], "src_start_ms": 22200, "src_end_ms": 28900},
        ]
        words = [
            {"text": "票", "start": 21940, "end": 22100},
            {"text": "子", "start": 22100, "end": 22200},
            {"text": "衣", "start": 28660, "end": 28840},
            {"text": "服", "start": 28840, "end": 28900},
        ]
        result = STEP4.polish_semantic_audio_ranges(segments, words, [], 29187)
        self.assertEqual(len(result), 1)
        self.assertEqual((result[0]["src_start_ms"], result[0]["src_end_ms"]), (15800, 29187))
        self.assertEqual(result[0]["merged_candidate_ids"], ["a", "b"])

    def test_contiguous_price_and_quote_remain_separate_for_absolute_cta_close(self):
        segments = [
            {
                "source": "asr", "category": "价格", "category_id": "price_cta",
                "candidate_id": "price", "structure": ["price_cta"],
                "src_start_ms": 18780, "src_end_ms": 19900,
            },
            {
                "source": "asr", "category": "金句", "category_id": "quote",
                "candidate_id": "quote", "structure": ["quote"],
                "src_start_ms": 19900, "src_end_ms": 28980,
            },
        ]
        result = STEP4.polish_semantic_audio_ranges(segments, [], [], 29187)
        ordered = STEP4.move_price_cta_to_video_end(result)
        self.assertEqual(len(result), 2)
        self.assertEqual(
            [(item["src_start_ms"], item["src_end_ms"]) for item in ordered],
            [(19900, 29187), (18780, 19900)],
        )
        self.assertTrue(STEP4.segment_covers_category(ordered[0], {"id": "quote", "label": "金句"}))
        self.assertEqual(ordered[-1]["closing_role"], "price_link_cta")

    def test_reference_154_audio_becomes_two_long_blocks_around_address_filler(self):
        segments = [
            {"source": "asr", "category": "展示衣服", "category_id": "product_demo", "candidate_id": "product", "structure": ["product_demo"], "src_start_ms": 7540, "src_end_ms": 16580},
            {"source": "asr", "category": "价格", "category_id": "price_cta", "candidate_id": "price", "structure": ["price_cta"], "src_start_ms": 18780, "src_end_ms": 19900},
            {"source": "asr", "category": "金句", "category_id": "quote", "candidate_id": "quote", "structure": ["quote"], "src_start_ms": 19900, "src_end_ms": 28980},
        ]
        words = [
            {"text": "看见了吗细节容易搭点一定要玩明白这是百分之百的亚麻然后这个位置能看清楚吗这里能看清楚吗这衣长是50的", "start": 7540, "end": 16580},
            {"text": "不讲废话南沙港的中检仓", "start": 16600, "end": 18680},
            {"text": "260上车", "start": 18780, "end": 19900},
            {"text": "我觉得这世界上真的每一分每一秒都是瞬息变化", "start": 19900, "end": 24380},
            {"text": "潮起潮落的当你看懂了我这边是做什么的卖什么的你自然就知道", "start": 24420, "end": 28980},
        ]
        sentences = [
            {"start": 7540, "end": 16580, "selection_forced_discard": False},
            {"start": 16600, "end": 18680, "selection_forced_discard": True},
            {"start": 18780, "end": 19900, "selection_forced_discard": False},
            {"start": 19900, "end": 24380, "selection_forced_discard": False},
            {"start": 24420, "end": 28980, "selection_forced_discard": False},
        ]

        merged = STEP4.polish_semantic_audio_ranges(segments, words, [(16600, 18680)], 29187)
        guarded = STEP4.enforce_complete_asr_boundaries(
            merged, words, sentences, [(16600, 18680)], 29187
        )
        kept, dropped = STEP4.enforce_minimum_effective_audio_duration(guarded, 4000)

        self.assertEqual(dropped, [])
        self.assertEqual(len(kept), 3)
        self.assertEqual(
            [(item["src_start_ms"], item["src_end_ms"]) for item in kept],
            [(7540, 16580), (18780, 19900), (19900, 29187)],
        )
        ordered = STEP4.move_price_cta_to_video_end(kept)
        self.assertEqual(
            [(item["src_start_ms"], item["src_end_ms"]) for item in ordered],
            [(7540, 16580), (19900, 29187), (18780, 19900)],
        )

    def test_unstable_tail_before_hard_filler_falls_back_to_complete_clause(self):
        segments = [{
            "source": "asr", "category": "爆点", "candidate_id": "a",
            "structure": ["hook"], "src_start_ms": 8460, "src_end_ms": 13400,
        }]
        words = [
            {"text": "拆", "start": 11600, "end": 11800},
            {"text": "完", "start": 11800, "end": 11920},
            {"text": "反", "start": 11920, "end": 12380},
            {"text": "正", "start": 12380, "end": 12560},
            {"text": "今天", "start": 12560, "end": 12720},
            {"text": "最后一场了", "start": 12720, "end": 13400},
        ]
        result = STEP4.polish_semantic_audio_ranges(segments, words, [(13400, 14540)], 29187)
        self.assertEqual(result[0]["src_end_ms"], 11920)
        self.assertEqual(result[0]["text"], "拆完")

    def test_final_weak_tail_is_trimmed_at_word_level_semantic_close(self):
        segments = [{
            "source": "asr", "category": "展示衣服", "candidate_id": "product",
            "structure": ["product_demo"], "src_start_ms": 15800, "src_end_ms": 27620,
        }]
        words = [
            {"text": "你", "start": 24700, "end": 25080},
            {"text": "这样", "start": 25080, "end": 25400},
            {"text": "去", "start": 25400, "end": 25540},
            {"text": "搭", "start": 25540, "end": 25740},
            {"text": "看到", "start": 25740, "end": 26020},
            {"text": "吗", "start": 26020, "end": 26160},
            {"text": "我", "start": 26160, "end": 26540},
            {"text": "所有", "start": 26540, "end": 26800},
            {"text": "的", "start": 26800, "end": 26940},
            {"text": "衣", "start": 26940, "end": 27120},
            {"text": "服", "start": 27120, "end": 27180},
            {"text": "我", "start": 27180, "end": 27300},
            {"text": "都", "start": 27300, "end": 27380},
            {"text": "说", "start": 27380, "end": 27520},
            {"text": "了", "start": 27520, "end": 27620},
        ]
        result = STEP4.trim_weak_tail_after_semantic_closure(segments, words)
        self.assertEqual(result[0]["src_end_ms"], 26160)
        self.assertEqual(result[0]["src_dur_ms"], 10360)
        self.assertTrue(result[0]["text"].endswith("看到吗"))
        self.assertTrue(result[0]["semantic_tail_trimmed"])
        self.assertIn("删除语义闭合“看到吗”后的弱尾句", result[0]["boundary_adjustments"])

    def test_product_detail_after_rhetorical_close_is_preserved(self):
        segments = [{
            "source": "asr", "category": "展示衣服", "candidate_id": "product",
            "src_start_ms": 15000, "src_end_ms": 18000,
        }]
        words = [
            {"text": "看到", "start": 16000, "end": 16300},
            {"text": "吗", "start": 16300, "end": 16400},
            {"text": "这个", "start": 16400, "end": 16700},
            {"text": "裙子", "start": 16700, "end": 17000},
            {"text": "内里", "start": 17000, "end": 17400},
            {"text": "是", "start": 17400, "end": 17600},
            {"text": "纯棉", "start": 17600, "end": 18000},
        ]
        result = STEP4.trim_weak_tail_after_semantic_closure(segments, words)
        self.assertEqual(result[0]["src_end_ms"], 18000)
        self.assertNotIn("semantic_tail_trimmed", result[0])

    def test_qwen_acoustic_tail_extension_is_not_trimmed_back_to_word_timestamp(self):
        segments = [{
            "source": "asr", "category": "展示衣服", "candidate_id": "product",
            "src_start_ms": 15800, "src_end_ms": 26360,
            "audio_boundary_review": {
                "clean": True,
                "acoustic_end_extended": True,
                "clean_src_end_ms": 26360,
            },
        }]
        words = [
            {"text": "看到", "start": 25740, "end": 26020},
            {"text": "吗", "start": 26020, "end": 26160},
            {"text": "我", "start": 26160, "end": 26540},
        ]
        result = STEP4.trim_weak_tail_after_semantic_closure(segments, words)
        self.assertEqual(result[0]["src_end_ms"], 26360)
        self.assertIn("保留千问确认的声学尾音:26160-26360ms", result[0]["boundary_adjustments"])

    def test_model_audited_audio_boundary_override_is_reapplied(self):
        segments = [{
            "source": "asr", "category": "爆点", "candidate_id": "a",
            "src_start_ms": 8460, "src_end_ms": 11920,
        }]
        with tempfile.TemporaryDirectory() as temp:
            review = Path(temp) / "review.json"
            review.write_text(json.dumps({
                "model": "qwen3.5-omni-flash",
                "segments": [{
                    "match_src_start_ms": 8460,
                    "clean_src_start_ms": 9540,
                    "clean_src_end_ms": 12120,
                    "confirmed_text": "我这个是20个货柜我全部给你们拆完",
                }],
            }, ensure_ascii=False), encoding="utf-8")
            result = STEP4.apply_audio_boundary_overrides(segments, review, 29187)
        self.assertEqual((result[0]["src_start_ms"], result[0]["src_end_ms"]), (9540, 12120))
        self.assertEqual(result[0]["confirmed_text"], "我这个是20个货柜我全部给你们拆完")

    def test_final_guard_extends_a_trailing_demonstrative_to_step3_sentence_end(self):
        segments = [{
            "source": "asr", "src_start_ms": 8060, "src_end_ms": 15500,
            "src_dur_ms": 7440,
            "text": "细节工艺大家一定要玩明白这衣长是50的",
            "confirmed_text": "细节工艺大家一定要玩明白这衣长是50的",
            "audio_boundary_review": {"clean": True, "ends_mid_sentence": False},
        }]
        words = [
            {"text": "这里", "start": 13880, "end": 14240},
            {"text": "能", "start": 14240, "end": 14400},
            {"text": "看", "start": 14400, "end": 14600},
            {"text": "清楚", "start": 14600, "end": 14800},
            {"text": "吗", "start": 14800, "end": 15040},
            {"text": "这", "start": 15040, "end": 15500},
            {"text": "一", "start": 15500, "end": 15620},
            {"text": "场", "start": 15620, "end": 15880},
            {"text": "是", "start": 15880, "end": 16000},
            {"text": "50", "start": 16000, "end": 16340},
            {"text": "的", "start": 16340, "end": 16580},
        ]
        sentences = [{"start": 8060, "end": 16580, "selection_forced_discard": False}]

        result = STEP4.enforce_complete_asr_boundaries(
            segments, words, sentences, [], 29187
        )

        self.assertEqual(result[0]["src_end_ms"], 16580)
        self.assertTrue(result[0]["text"].endswith("这一场是50的"))
        self.assertTrue(result[0]["audio_boundary_review"]["asr_boundary_guard"])

    def test_final_guard_rejects_mixed_material_and_interaction_even_after_edge_repair(self):
        segments = [{
            "source": "asr", "src_start_ms": 12600, "src_end_ms": 13680,
            "src_dur_ms": 1080, "confirmed_text": "这个位置能看清楚",
        }]
        words = [
            {"text": "亚", "start": 11680, "end": 11860},
            {"text": "麻", "start": 11860, "end": 12000},
            {"text": "然后", "start": 12000, "end": 12600},
            {"text": "这个", "start": 12600, "end": 12840},
            {"text": "位置", "start": 12840, "end": 13100},
            {"text": "能", "start": 13100, "end": 13240},
            {"text": "看", "start": 13240, "end": 13460},
            {"text": "清楚", "start": 13460, "end": 13680},
            {"text": "吗", "start": 13680, "end": 13880},
        ]
        sentences = [{"start": 11680, "end": 13880, "selection_forced_discard": False}]

        result = STEP4.enforce_complete_asr_boundaries(
            segments, words, sentences, [], 29187
        )

        self.assertEqual(result, [])

    def test_final_guard_removes_model_words_that_have_no_asr_timing(self):
        segments = [{
            "source": "asr", "src_start_ms": 19900, "src_end_ms": 24380,
            "src_dur_ms": 4480,
            "confirmed_text": "一号链接我觉得这世界上真的",
        }]
        words = [
            {"text": "我觉得", "start": 19900, "end": 20260},
            {"text": "这", "start": 20260, "end": 21320},
            {"text": "世界", "start": 21320, "end": 21640},
            {"text": "上", "start": 21640, "end": 21840},
            {"text": "真的", "start": 21840, "end": 22160},
            {"text": "变化", "start": 24040, "end": 24380},
        ]
        sentences = [{"start": 19900, "end": 24380, "selection_forced_discard": False}]

        result = STEP4.enforce_complete_asr_boundaries(
            segments, words, sentences, [], 29187
        )

        self.assertNotIn("一号链接", result[0]["confirmed_text"])
        self.assertEqual(result[0]["confirmed_text"], "我觉得这世界上真的变化")

    def test_final_guard_keeps_verified_sentence_with_orphan_boundary_word(self):
        segments = [{
            "source": "asr", "src_start_ms": 50480, "src_end_ms": 57810,
            "src_dur_ms": 7330,
            "text": "大家都知道是正品货。裤长是101，衣长是66。是六十六。来，挂车，上链接。",
            "confirmed_text": "大家都知道是正品货。裤长是101，衣长是66。是六十六。来，挂车，上链接。",
            "audio_boundary_review": {
                "clean": True,
                "semantic_complete": True,
                "starts_mid_sentence": False,
                "ends_mid_sentence": False,
            },
        }]
        words = [
            {"text": "的", "start": 50480, "end": 50580},
            {"text": "大家都", "start": 50580, "end": 51020},
            {"text": "知道", "start": 51020, "end": 51440},
            {"text": "是", "start": 51440, "end": 51560},
            {"text": "正品货", "start": 51560, "end": 52320},
            {"text": "裤长是101衣长是66", "start": 52320, "end": 54320},
            {"text": "是六十六来挂车上链接", "start": 54320, "end": 57810},
        ]
        sentences = [
            {
                "start": 50480, "end": 52320,
                "text": "大家都知道是正品货。",
                "selection_forced_discard": False,
            },
            {
                "start": 52320, "end": 54320,
                "text": "裤长是101，衣长是66。",
                "selection_forced_discard": False,
            },
            {
                "start": 54320, "end": 57810,
                "text": "是六十六。来，挂车，上链接。",
                "selection_forced_discard": False,
            },
        ]

        result = STEP4.enforce_complete_asr_boundaries(
            segments, words, sentences, [], 68120
        )

        self.assertEqual(len(result), 1)
        self.assertEqual((result[0]["src_start_ms"], result[0]["src_end_ms"]), (50480, 57810))
        self.assertTrue(result[0]["confirmed_text"].startswith("大家都知道"))
        self.assertFalse(result[0]["confirmed_text"].startswith("的"))
        self.assertIn("上链接", result[0]["confirmed_text"])
        self.assertIn("忽略ASR句界泄漏词:的", result[0]["boundary_adjustments"])

    def test_final_guard_keeps_audio_reviewed_clean_start_inside_wide_asr_sentence(self):
        segments = [{
            "source": "asr", "src_start_ms": 43450, "src_end_ms": 57810,
            "src_dur_ms": 14360,
            "text": "要啊它是很高级的只有15件大家都知道是正品货来挂车上链接",
            "confirmed_text": "来，挂车，上链接。",
            "audio_boundary_review": {
                "clean": True,
                "semantic_complete": True,
                "starts_mid_sentence": False,
                "ends_mid_sentence": False,
                "leading_residue": "",
                "clean_src_start_ms": 43450,
                "clean_src_end_ms": 57810,
            },
        }]
        words = [
            {"text": "要", "start": 43450, "end": 43930},
            {"text": "啊", "start": 43930, "end": 44130},
            {"text": "它是很高级的", "start": 44590, "end": 46680},
            {"text": "只有15件", "start": 46680, "end": 47700},
            {"text": "大家都知道是正品货", "start": 50580, "end": 52320},
            {"text": "裤长是101衣长是66", "start": 52320, "end": 54700},
            {"text": "来挂车上链接", "start": 56050, "end": 57810},
        ]
        sentences = [
            {
                "start": 34330, "end": 46680,
                "text": "要吗？要啊，它是很高级的。",
                "selection_forced_discard": False,
            },
            {
                "start": 46680, "end": 47700, "text": "只有15件。",
                "selection_forced_discard": False,
            },
            {
                "start": 50480, "end": 52320, "text": "大家都知道是正品货。",
                "selection_forced_discard": False,
            },
            {
                "start": 52320, "end": 54320, "text": "裤长是101，衣长是66。",
                "selection_forced_discard": False,
            },
            {
                "start": 54320, "end": 57810, "text": "是六十六。来，挂车，上链接。",
                "selection_forced_discard": False,
            },
        ]

        result = STEP4.enforce_complete_asr_boundaries(
            segments, words, sentences, [], 68120
        )

        self.assertEqual(len(result), 1)
        self.assertEqual((result[0]["src_start_ms"], result[0]["src_end_ms"]), (43450, 57810))
        self.assertIn("上链接", result[0]["confirmed_text"])
        self.assertIn(
            "保留音频审核确认的干净句首:43450ms",
            result[0]["boundary_adjustments"],
        )

    def test_final_guard_repairs_nearby_sentence_start_even_when_audio_review_says_clean(self):
        segments = [{
            "source": "asr", "src_start_ms": 10230, "src_end_ms": 13070,
            "src_dur_ms": 2840, "text": "眼我跟你说不要眨眼啊对看清楚了",
            "audio_boundary_review": {
                "clean": True,
                "semantic_complete": True,
                "starts_mid_sentence": False,
                "leading_residue": "",
                "clean_src_start_ms": 10230,
            },
        }]
        words = [
            {"text": "不要", "start": 9550, "end": 9990},
            {"text": "眨", "start": 9990, "end": 10230},
            {"text": "眼", "start": 10230, "end": 10410},
            {"text": "我跟你说", "start": 10410, "end": 10790},
            {"text": "不要眨眼啊对看清楚了", "start": 10790, "end": 13070},
        ]
        sentences = [{
            "start": 9550, "end": 13070,
            "text": "不要眨眼，我跟你说。不要眨眼啊。对，看清楚了。",
            "selection_forced_discard": False,
        }]

        result = STEP4.enforce_complete_asr_boundaries(
            segments, words, sentences, [], 68120
        )

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["src_start_ms"], 9550)
        self.assertTrue(result[0]["confirmed_text"].startswith("不要眨眼"))
        self.assertIn("补齐步骤3完整句首:9550ms", result[0]["boundary_adjustments"])

    def test_speech_only_timeline_removes_long_gaps_and_synthetic_padding(self):
        segments = [{
            "candidate_id": "cta",
            "source": "asr",
            "src_start_ms": 50480,
            "src_end_ms": 57810,
            "src_dur_ms": 7330,
            "text": "大家都知道是正品货裤长是101衣长是66来挂车上链接",
            "lead_pad_ms": 240,
            "release_pad_ms": 240,
            "asr_leading_boundary_noise": {
                "text": "的", "start_ms": 50480, "end_ms": 50580,
            },
        }]
        words = [
            {"text": "的", "start": 50480, "end": 50580},
            {"text": "大家都知道是正品货", "start": 50580, "end": 52320},
            {"text": "裤长是101衣长是66", "start": 52320, "end": 54700},
            {"text": "来挂车上链接", "start": 56050, "end": 57810},
        ]

        result = STEP4.compact_segments_to_spoken_ranges(
            segments, words, max_internal_silence_ms=500
        )

        self.assertEqual(
            [(item["src_start_ms"], item["src_end_ms"]) for item in result],
            [(50580, 54700), (56050, 57810)],
        )
        self.assertEqual([item["text"] for item in result], [
            "大家都知道是正品货裤长是101衣长是66",
            "来挂车上链接",
        ])
        self.assertTrue(all(item["speech_only_timeline"] for item in result))
        self.assertTrue(all("lead_pad_ms" not in item for item in result))
        self.assertTrue(all("release_pad_ms" not in item for item in result))
        self.assertTrue(all(item["speech_only_removed_silence_ms"] == 1450 for item in result))

    def test_speech_only_timeline_does_not_export_an_isolated_incomplete_phrase(self):
        segments = [{
            "candidate_id": "price",
            "source": "asr",
            "src_start_ms": 14340,
            "src_end_ms": 18860,
            "src_dur_ms": 4520,
            "text": "贵17万的衣服17万的衣服",
        }]
        words = [
            {"text": "贵", "start": 14340, "end": 14780},
            {"text": "17万的衣服", "start": 15340, "end": 16460},
            {"text": "17万的衣服", "start": 17740, "end": 18860},
        ]

        result = STEP4.compact_segments_to_spoken_ranges(
            segments, words, max_internal_silence_ms=500
        )

        # The 440 ms word "贵" is rejoined with its continuation even under a
        # stricter diagnostic gap threshold; it is never exported alone.
        self.assertEqual(len(result), 2)
        self.assertEqual((result[0]["src_start_ms"], result[0]["src_end_ms"]), (14340, 16460))
        self.assertEqual(result[0]["text"], "贵17万的衣服")
        self.assertEqual(result[1]["text"], "17万的衣服")
        self.assertGreaterEqual(result[0]["src_dur_ms"], 800)

    def test_speech_only_timeline_preserves_pause_inside_one_sentence(self):
        segments = [{
            "candidate_id": "price",
            "source": "asr",
            "src_start_ms": 52320,
            "src_end_ms": 57810,
            "src_dur_ms": 5490,
            "text": "裤长是101衣长是66来挂车上链接",
        }]
        words = [
            {"text": "裤长是101衣长是66", "start": 52320, "end": 54700},
            {"text": "来挂车上链接", "start": 56050, "end": 57810},
        ]
        sentences = [{
            "start": 54320,
            "end": 57810,
            "text": "是66来挂车上链接",
        }]

        result = STEP4.compact_segments_to_spoken_ranges(
            segments,
            words,
            sentences=sentences,
            max_internal_silence_ms=800,
        )

        self.assertEqual(len(result), 1)
        self.assertEqual(
            (result[0]["src_start_ms"], result[0]["src_end_ms"]),
            (52320, 57810),
        )
        self.assertEqual(result[0]["speech_only_removed_silence_ms"], 0)

    def test_speech_only_timeline_never_forces_a_cut_inside_one_sentence(self):
        segments = [{
            "candidate_id": "product",
            "source": "asr",
            "src_start_ms": 10000,
            "src_end_ms": 18000,
            "src_dur_ms": 8000,
            "text": "这个面料穿起来很舒服而且不会显胖",
        }]
        words = [
            {"text": "这个面料穿起来很舒服", "start": 10000, "end": 12000},
            {"text": "而且不会显胖", "start": 16000, "end": 18000},
        ]
        sentences = [{
            "start": 10000,
            "end": 18000,
            "text": "这个面料穿起来很舒服而且不会显胖",
        }]

        result = STEP4.compact_segments_to_spoken_ranges(
            segments,
            words,
            sentences=sentences,
            max_internal_silence_ms=800,
            maximum_sentence_internal_pause_ms=1800,
        )

        # Even a four-second pause is not a legal edit point while both sides
        # remain one Step-3 sentence. Keep the full take instead of creating an
        # abrupt join in the middle of the thought.
        self.assertEqual(len(result), 1)
        self.assertEqual(
            (result[0]["src_start_ms"], result[0]["src_end_ms"]),
            (10000, 18000),
        )
        self.assertEqual(result[0]["speech_only_removed_silence_ms"], 0)

    def test_dangling_tail_is_trimmed_before_discarded_cta(self):
        segments = [{
            "candidate_id": "cta",
            "source": "asr",
            "src_start_ms": 22170,
            "src_end_ms": 25090,
            "src_dur_ms": 2920,
            "text": "喜欢吗喜欢的要吗要要的",
        }]
        words = [
            {"text": "喜欢", "start": 22170, "end": 22610},
            {"text": "吗", "start": 22610, "end": 22890},
            {"text": "喜欢", "start": 22890, "end": 23450},
            {"text": "的", "start": 23450, "end": 23830},
            {"text": "要", "start": 23830, "end": 24050},
            {"text": "吗", "start": 24050, "end": 24230},
            {"text": "要", "start": 24230, "end": 24590},
            {"text": "要", "start": 24590, "end": 24970},
            {"text": "的", "start": 24970, "end": 25090},
            {"text": "扣", "start": 25090, "end": 25270},
            {"text": "1", "start": 25270, "end": 25390},
            {"text": "可以", "start": 25390, "end": 25650},
            {"text": "要的", "start": 26990, "end": 27400},
        ]

        result = STEP4.trim_dangling_tail_before_discarded_cta(segments, words)

        self.assertEqual(result[0]["src_end_ms"], 24230)
        self.assertEqual(result[0]["confirmed_text"], "喜欢吗喜欢的要吗")
        self.assertEqual(result[0]["discarded_dangling_tail"]["text"], "要要的")
        self.assertEqual(
            result[0]["discarded_dangling_tail"]["following_discarded_text"],
            "扣1可以",
        )

    def test_speech_only_acoustic_handles_stop_before_adjacent_words(self):
        segments = [
            {
                "source": "asr", "src_start_ms": 9550, "src_end_ms": 13070,
                "src_dur_ms": 3520, "speech_only_timeline": True,
            },
            {
                "source": "asr", "src_start_ms": 14340, "src_end_ms": 16460,
                "src_dur_ms": 2120, "speech_only_timeline": True,
            },
        ]
        words = [
            {"text": "了", "start": 12830, "end": 13070},
            {"text": "贵", "start": 14340, "end": 14780},
            {"text": "服", "start": 16400, "end": 16460},
            {"text": "17", "start": 16520, "end": 16900},
        ]

        result = STEP4.add_spoken_fragment_acoustic_handles(
            segments, words, 20000, lead_ms=40, release_ms=120
        )

        self.assertEqual((result[0]["src_start_ms"], result[0]["src_end_ms"]), (9510, 13190))
        # The next ASR word begins only 60 ms later, so no part of it leaks in.
        self.assertEqual((result[1]["src_start_ms"], result[1]["src_end_ms"]), (14300, 16520))
        self.assertEqual(result[1]["speech_only_acoustic_handle_ms"]["release"], 60)

    def test_step4_preserves_full_source_video_for_step6(self):
        track = {
            "type": "video",
            "segments": [{
                "id": "template",
                "material_id": "video",
                "source_timerange": {"start": 0, "duration": 30_000_000},
                "target_timerange": {"start": 0, "duration": 30_000_000},
                "speed": 1,
            }],
        }
        preserved = STEP4.preserve_source_video_track(track, 30_000)

        self.assertEqual(len(preserved["segments"]), 1)
        self.assertEqual(preserved["segments"][0]["source_timerange"], {"start": 0, "duration": 30_000_000})
        self.assertEqual(preserved["segments"][0]["target_timerange"], {"start": 0, "duration": 30_000_000})
        self.assertEqual(preserved["segments"][0]["speed"], 1.0)

    def test_merged_audio_keeps_children_for_step6_visual_cuts(self):
        selected = [
            {"source": "asr", "candidate_id": "a", "category": "展示衣服", "text": "裙子没码", "src_start_ms": 520, "src_end_ms": 3900},
            {"source": "asr", "candidate_id": "b", "category": "展示衣服", "text": "亚麻细节", "src_start_ms": 3900, "src_end_ms": 13460},
        ]
        merged = [{
            "source": "asr", "candidate_id": "a", "merged_candidate_ids": ["a", "b"],
            "category": "展示衣服", "text": "裙子没码亚麻细节",
            "src_start_ms": 520, "src_end_ms": 13880,
        }]

        result = STEP4.attach_visual_semantic_children(merged, selected)

        children = result[0]["semantic_children"]
        self.assertEqual([item["candidate_id"] for item in children], ["a", "b"])
        self.assertEqual(
            [(item["src_start_ms"], item["src_end_ms"]) for item in children],
            [(520, 3900), (3900, 13880)],
        )

    def test_acoustic_extension_is_trimmed_at_next_reviewed_audio_start(self):
        segments = [
            {
                "source": "asr", "src_start_ms": 520, "src_end_ms": 14280,
                "src_dur_ms": 13760,
                "audio_boundary_review": {"clean": True, "acoustic_end_extended": True},
            },
            {"source": "asr", "src_start_ms": 13880, "src_end_ms": 15040, "src_dur_ms": 1160},
        ]
        words = [
            {"text": "清楚", "start": 13460, "end": 13680},
            {"text": "吗", "start": 13680, "end": 13880},
            {"text": "这里", "start": 13880, "end": 14240},
        ]

        result = STEP4.remove_adjacent_source_overlaps(segments, words)

        self.assertEqual(result[0]["src_end_ms"], 13880)
        self.assertEqual(result[0]["src_dur_ms"], 13360)
        self.assertIn("消除相邻音频重复:13880-14280ms", result[0]["boundary_adjustments"])
        self.assertFalse(result[0]["audio_boundary_review"]["acoustic_end_extended"])
        self.assertTrue(result[0]["audio_boundary_review"]["overlap_trimmed"])

    def test_overlap_repair_accepts_timeline_order_that_differs_from_source_order(self):
        segments = [
            {"source": "asr", "src_start_ms": 49860, "src_end_ms": 61960, "src_dur_ms": 12100},
            {"source": "asr", "src_start_ms": 31440, "src_end_ms": 36240, "src_dur_ms": 4800},
        ]

        result = STEP4.remove_adjacent_source_overlaps(segments, [])

        self.assertEqual(
            [(item["src_start_ms"], item["src_end_ms"]) for item in result],
            [(49860, 61960), (31440, 36240)],
        )


    def test_final_visual_gate_propagates_reviewed_overlap_and_removes_whole_unit(self):
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder) / "work"
            report_dir = Path(folder) / "draft"
            work.mkdir()
            report_dir.mkdir()
            (work / "ranked_candidates.json").write_text(json.dumps({
                "candidates": [{
                    "candidate_id": "long-window",
                    "start_ms": 4360,
                    "end_ms": 5880,
                    "text": "裤长是多少，刚刚那是个长裤",
                    "multimodal_review": {
                        "status": "reviewed",
                        "confidence": 0.8,
                        "reasons": ["visual_mismatch"],
                    },
                }]
            }, ensure_ascii=False), encoding="utf-8")
            segments = [
                {"candidate_id": "short-window", "src_start_ms": 4360, "src_end_ms": 5920,
                 "src_dur_ms": 1560, "text": "刚刚那是个长裤"},
                {"candidate_id": "valid", "src_start_ms": 10000, "src_end_ms": 20000,
                 "src_dur_ms": 10000, "text": "这件上衣面料很舒服"},
            ]

            result, report = STEP4.final_visual_feasibility_gate(
                segments, work, minimum_total_ms=8000, report_dir=report_dir
            )

            self.assertEqual(["valid"], [item["candidate_id"] for item in result])
            self.assertEqual("remove_whole_semantic_unit", report["removed"][0]["decision"])
            self.assertTrue((report_dir / "step4_visual_feasibility.json").is_file())

    def test_final_visual_gate_never_breaks_minimum_duration(self):
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            (work / "ranked_candidates.json").write_text(json.dumps({
                "candidates": [{
                    "candidate_id": "reviewed",
                    "start_ms": 0,
                    "end_ms": 3000,
                    "multimodal_review": {
                        "status": "reviewed", "confidence": 0.9,
                        "reasons": ["visual_mismatch"],
                    },
                }]
            }), encoding="utf-8")
            segments = [
                {"candidate_id": "conflict", "src_start_ms": 0, "src_end_ms": 3000,
                 "src_dur_ms": 3000, "text": "裤长是多少"},
                {"candidate_id": "valid", "src_start_ms": 5000, "src_end_ms": 11000,
                 "src_dur_ms": 6000, "text": "面料很舒服"},
            ]

            result, report = STEP4.final_visual_feasibility_gate(
                segments, work, minimum_total_ms=8000
            )

            self.assertEqual(2, len(result))
            self.assertTrue(result[0]["visual_conflict_unresolved"])
            self.assertEqual("minimum_duration_guard", report["retained_unresolved"][0]["retained_reason"])


if __name__ == "__main__":
    unittest.main()
