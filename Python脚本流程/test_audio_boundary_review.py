import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from live_clip_agent import audio_boundary_review as REVIEW


class AudioBoundaryReviewTests(unittest.TestCase):
    def test_price_endpoint_without_release_gap_is_rejected_deterministically(self):
        result = REVIEW._enforce_transaction_release_gap(
            {
                "ends_mid_sentence": False, "end_clean": True,
                "final_word_acoustically_complete": True,
            },
            59_820,
            [{"start": 59_820, "end": 60_000, "text": "现"}],
            66_120,
        )

        self.assertEqual(result["post_speech_gap_ms"], 0)
        self.assertTrue(result["ends_mid_sentence"])
        self.assertFalse(result["end_clean"])
        self.assertFalse(result["final_word_acoustically_complete"])

    def test_price_endpoint_requires_two_consistent_clean_reviews(self):
        combined = REVIEW._conservative_endpoint_review(
            {
                "ends_mid_sentence": False, "end_clean": True,
                "semantic_complete": True,
                "final_word_acoustically_complete": True,
                "acoustic_verdict_explicit": True,
                "next_utterance_started": False,
            },
            {
                "ends_mid_sentence": True, "end_clean": False,
                "semantic_complete": True,
                "final_word_acoustically_complete": False,
                "acoustic_verdict_explicit": True,
                "next_utterance_started": False,
                "trailing_residue": "格",
            },
        )

        self.assertTrue(combined["ends_mid_sentence"])
        self.assertFalse(combined["end_clean"])
        self.assertFalse(combined["final_word_acoustically_complete"])
        self.assertEqual(combined["trailing_residue"], "格")

    def test_parser_accepts_literal_control_character_in_model_explanation(self):
        parsed = REVIEW.parse_audio_boundary_review(
            '{"transcript":"这件衣服版型很好","starts_mid_sentence":false,'
            '"ends_mid_sentence":false,"leading_residue":"",'
            '"trailing_residue":"","best_ending_reason":"第一行\n第二行"}'
        )
        self.assertEqual(parsed["transcript"], "这件衣服版型很好")
        self.assertTrue(parsed["start_clean"])

    def test_real_material_semantic_completeness_examples(self):
        complete = {
            "154_5": "我觉得这世界上真的每一分每一秒都是瞬息变化",
            "156": "所以思维决定行动，行动决定结果",
            "157": "有些东西它不是这么简单的",
            "163": "你看一下这个裙摆都不一样，看到吗，裤头都不一样",
            "164": "人家卖一万六千多它也是原因的",
            "168": "是119块钱",
            "169": "92%的进口蓝色天丝加法国雨露麻这波也不要开399了",
            "154_5_product_flow": "这是百分之百的亚麻然后这个位置能看清楚吗",
        }
        for material, transcript in complete.items():
            with self.subTest(material=material):
                self.assertEqual(REVIEW.semantic_completeness_issues(transcript), [])

    def test_real_material_incomplete_or_mixed_examples(self):
        incomplete = {
            "154_5_dangling": ("容易搭点一定要玩明白这是百分之百的", "dangling_ending"),
            "154_5_mixed": ("亚麻然后这个位置能看清楚吗", "orphaned_product_tail"),
            "156": ("我们的每一件衣服", "dangling_ending"),
            "160": ("所以到了秋天的时候", "dangling_ending"),
            "163_mixed": ("看到吗可以要处理非常非常多事情", "mixed_question_topic"),
            "163_dangling": ("又没有了吗老弟你这个", "dangling_ending"),
        }
        for material, (transcript, expected_issue) in incomplete.items():
            with self.subTest(material=material):
                self.assertIn(expected_issue, REVIEW.semantic_completeness_issues(transcript))

    def test_semantic_completeness_is_stable_across_repeated_material_runs(self):
        samples = [
            "这是百分之百的亚麻",
            "亚麻然后这个位置能看清楚吗",
            "有些东西它不是这么简单的",
            "看到吗可以要处理非常非常多事情",
            "所以思维决定行动，行动决定结果",
        ]
        expected = [REVIEW.semantic_completeness_issues(text) for text in samples]
        for run in range(10):
            with self.subTest(run=run + 1):
                self.assertEqual(
                    [REVIEW.semantic_completeness_issues(text) for text in samples],
                    expected,
                )

    def test_parser_rejects_unrelated_topic_mix_even_if_qwen_calls_it_clean(self):
        parsed = REVIEW.parse_audio_boundary_review(json.dumps({
            "transcript": "看到吗可以要处理非常非常多事情",
            "starts_mid_sentence": False,
            "ends_mid_sentence": False,
            "leading_residue": "",
            "trailing_residue": "",
        }, ensure_ascii=False))
        self.assertFalse(parsed["end_clean"])
        self.assertFalse(parsed["semantic_complete"])
        self.assertIn("mixed_question_topic", parsed["semantic_issues"])

    def test_parser_keeps_qwen_selected_best_ending_text(self):
        parsed = REVIEW.parse_audio_boundary_review(json.dumps({
            "transcript": "你这样去搭看到吗我所有的衣服我都说了",
            "starts_mid_sentence": False,
            "ends_mid_sentence": False,
            "leading_residue": "",
            "trailing_residue": "",
            "best_ending_text": "你这样去搭，看到吗？",
            "best_ending_reason": "展示动作已经闭合",
        }, ensure_ascii=False))
        self.assertEqual(parsed["best_ending_text"], "你这样去搭，看到吗？")
        self.assertEqual(parsed["best_ending_reason"], "展示动作已经闭合")

    def test_parser_detects_spoken_residue_even_when_model_flags_are_false(self):
        parsed = REVIEW.parse_audio_boundary_review(json.dumps({
            "transcript": "哇我啊这个是二十个货柜",
            "starts_mid_sentence": False,
            "ends_mid_sentence": False,
            "leading_residue": "",
            "trailing_residue": "",
        }, ensure_ascii=False))
        self.assertFalse(parsed["start_clean"])

    def test_acoustic_mid_sentence_flag_overrides_terminal_looking_text(self):
        parsed = REVIEW.parse_audio_boundary_review(json.dumps({
            "transcript": "老板娘的衣服就是上档次。",
            "starts_mid_sentence": False,
            "ends_mid_sentence": True,
            "leading_residue": "",
            "trailing_residue": "",
        }, ensure_ascii=False))
        self.assertFalse(parsed["end_clean"])

    def test_explicit_incomplete_final_word_overrides_complete_transcript(self):
        parsed = REVIEW.parse_audio_boundary_review(json.dumps({
            "transcript": "你自然就知道",
            "starts_mid_sentence": False,
            "ends_mid_sentence": False,
            "final_word_acoustically_complete": False,
            "next_utterance_started": False,
            "leading_residue": "",
            "trailing_residue": "",
        }, ensure_ascii=False))
        self.assertFalse(parsed["end_clean"])
        self.assertFalse(parsed["final_word_acoustically_complete"])

    def test_normal_opening_text_overrides_contradictory_start_boolean(self):
        parsed = REVIEW.parse_audio_boundary_review(json.dumps({
            "transcript": "都是精准库存",
            "starts_mid_sentence": True,
            "ends_mid_sentence": False,
            "leading_residue": "",
            "trailing_residue": "",
        }, ensure_ascii=False))
        self.assertTrue(parsed["start_clean"])

    def test_incomplete_leading_token_still_fails_start_gate(self):
        parsed = REVIEW.parse_audio_boundary_review(json.dumps({
            "transcript": "子给他去它可以这么搭",
            "starts_mid_sentence": True,
            "ends_mid_sentence": False,
            "leading_residue": "",
            "trailing_residue": "",
        }, ensure_ascii=False))
        self.assertFalse(parsed["start_clean"])

    def test_boundary_search_persists_and_reuses_qwen_audit(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            audio = root / "audio.mp3"
            audio.write_bytes(b"stable-audio-fingerprint")
            review_path = root / "step4_audio_boundary_overrides.json"
            segments = [{
                "source": "asr", "category": "爆点", "candidate_id": "candidate",
                "src_start_ms": 8460, "src_end_ms": 11920,
            }]
            words = [
                {"text": "你们", "start": 8460, "end": 8860},
                {"text": "一", "start": 8860, "end": 9100},
                {"text": "夸", "start": 9100, "end": 9320},
                {"text": "我", "start": 9320, "end": 9540},
                {"text": "这个", "start": 9540, "end": 10080},
                {"text": "完", "start": 11800, "end": 11920},
            ]

            def fake_render(_source, output, _start, _end):
                output.write_bytes(b"trial")

            def fake_review(path):
                _, _, start, end = path.stem.split("_")
                start, end = int(start), int(end)
                return {
                    "transcript": "我这个是二十个货柜我全部给你们拆完",
                    "starts_mid_sentence": start < 9540,
                    "ends_mid_sentence": end < 12120,
                    "leading_residue": "啊" if start < 9540 else "",
                    "trailing_residue": "",
                    "start_clean": start >= 9540,
                    "end_clean": end >= 12120,
                    "valid_transcript": True,
                }

            with patch.object(REVIEW, "_render_trial", side_effect=fake_render), patch.object(
                REVIEW, "_qwen_review", side_effect=fake_review
            ) as qwen:
                result = REVIEW.review_and_refine_audio_boundaries(
                    audio, segments, words, [], [(13400, 14540)], review_path,
                    audio_duration_ms=29187,
                )
            self.assertGreater(qwen.call_count, 1)
            self.assertEqual((result[0]["src_start_ms"], result[0]["src_end_ms"]), (8460, 12120))
            persisted = json.loads(review_path.read_text(encoding="utf-8"))
            self.assertEqual(persisted["generated_by"], "step4_qwen_audio_boundary_review")
            self.assertEqual(persisted["reviewer_version"], 26)

            with patch.object(REVIEW, "_qwen_review", side_effect=AssertionError("cache miss")):
                cached = REVIEW.review_and_refine_audio_boundaries(
                    audio, segments, words, [], [(13400, 14540)], review_path,
                    audio_duration_ms=29187,
                )
            self.assertTrue(cached[0]["audio_boundary_review"]["cached"])
            self.assertEqual((cached[0]["src_start_ms"], cached[0]["src_end_ms"]), (8460, 12120))

    def test_qwen_best_ending_is_aligned_to_word_timestamp(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            audio = root / "audio.mp3"
            audio.write_bytes(b"dynamic-semantic-ending")
            review_path = root / "review.json"
            segments = [{
                "source": "asr", "category": "展示衣服",
                "src_start_ms": 15800, "src_end_ms": 27620,
            }]
            words = [
                {"text": "你", "start": 24700, "end": 25080},
                {"text": "这样", "start": 25080, "end": 25400},
                {"text": "去", "start": 25400, "end": 25540},
                # Simulate the real ASR homophone error: Qwen hears 搭, ASR says 单.
                {"text": "单", "start": 25540, "end": 25740},
                {"text": "看到", "start": 25740, "end": 26020},
                {"text": "吗", "start": 26020, "end": 26160},
                {"text": "我", "start": 26160, "end": 26540},
                {"text": "所有", "start": 26540, "end": 26800},
                {"text": "的", "start": 26800, "end": 26940},
                {"text": "衣服", "start": 26940, "end": 27180},
                {"text": "我都说了", "start": 27180, "end": 27620},
            ]

            def fake_render(_source, output, _start, _end):
                output.write_bytes(b"trial")

            def fake_review(_path):
                return {
                    "transcript": "你这样去搭看到吗我所有的衣服我都说了",
                    "starts_mid_sentence": False,
                    "ends_mid_sentence": False,
                    "leading_residue": "",
                    "trailing_residue": "",
                    "best_ending_text": "你这样去搭看到吗",
                    "best_ending_reason": "展示动作在这里完整结束",
                    "start_clean": True,
                    "end_clean": True,
                    "valid_transcript": True,
                }

            with patch.object(REVIEW, "_render_trial", side_effect=fake_render), patch.object(
                REVIEW, "_qwen_review", side_effect=fake_review
            ):
                result = REVIEW.review_and_refine_audio_boundaries(
                    audio, segments, words, [], [], review_path,
                    audio_duration_ms=29187,
                )
            self.assertEqual(result[0]["src_end_ms"], 26160)
            self.assertTrue(result[0]["audio_boundary_review"]["semantic_end_applied"])
            self.assertEqual(result[0]["confirmed_text"], "你这样去搭看到吗")

    def test_local_guard_rejects_semantic_trim_when_product_detail_continues(self):
        words = [
            {"text": "看到吗", "start": 16000, "end": 16400},
            {"text": "这个", "start": 16400, "end": 16700},
            {"text": "裙子", "start": 16700, "end": 17000},
            {"text": "内里", "start": 17000, "end": 17400},
            {"text": "是纯棉", "start": 17400, "end": 18000},
        ]
        self.assertTrue(REVIEW._has_concrete_product_detail(words, 16400, 18000))

    def test_start_search_covers_six_seconds_both_directions_without_crossing_barrier(self):
        words = [
            {"text": "越界", "start": 3200, "end": 3500},
            {"text": "完整开头", "start": 4200, "end": 4800},
            {"text": "当前", "start": 10000, "end": 10400},
            {"text": "后移", "start": 15500, "end": 16000},
            {"text": "超界", "start": 16100, "end": 16500},
        ]
        candidates = REVIEW._start_candidates(
            words,
            10000,
            17000,
            6000,
            sentences=[{"start": 4200, "end": 9000}],
            floor=4000,
        )
        self.assertIn(4200, candidates)
        self.assertIn(15500, candidates)
        self.assertNotIn(3200, candidates)
        self.assertNotIn(16100, candidates)

    def test_end_search_extends_to_six_seconds_but_stops_at_hard_barrier(self):
        words = [
            {"text": "当前", "start": 14000, "end": 15000},
            {"text": "完整", "start": 19800, "end": 20300},
            {"text": "了", "start": 20300, "end": 20700},
            {"text": "越界", "start": 21100, "end": 21500},
        ]
        candidates = REVIEW._end_candidates(
            words,
            [{"start": 15000, "end": 20700}, {"start": 20700, "end": 21500}],
            10000,
            15000,
            21000,
            6000,
            6000,
        )
        self.assertIn(20700, candidates)
        self.assertNotIn(21500, candidates)
        self.assertLessEqual(max(candidates), 21000)

    def test_end_search_can_backtrack_to_ordinary_word_edge_when_source_ends(self):
        words = [
            {"text": "完整观点", "start": 27000, "end": 30000},
            {"text": "因为", "start": 30000, "end": 30600},
            {"text": "来我家", "start": 30600, "end": 33040},
        ]
        candidates = REVIEW._end_candidates(
            words,
            [],
            26000,
            33040,
            33204,
            6000,
            6000,
        )
        self.assertIn(30000, candidates)
        self.assertIn(30600, candidates)
        self.assertTrue(all(value <= 33204 for value in candidates))

    def test_final_endpoint_review_never_moves_segment_start(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            audio = root / "audio.mp3"
            audio.write_bytes(b"joint-boundary-search")
            review_path = root / "review.json"
            segments = [{
                "source": "asr", "category": "展示衣服",
                "src_start_ms": 10000, "src_end_ms": 15000,
            }]
            words = [
                {"text": "完整开头", "start": 9000, "end": 9600},
                {"text": "当前", "start": 10000, "end": 10400},
                {"text": "完整结尾", "start": 15500, "end": 16000},
            ]

            def fake_render(_source, output, start, end):
                output.write_text(f"{start},{end}", encoding="utf-8")

            def fake_review(path):
                start, end = map(int, path.read_text(encoding="utf-8").split(","))
                clean = start == 9000 and end == 16000
                return {
                    "transcript": "完整开头当前完整结尾",
                    "starts_mid_sentence": not clean,
                    "ends_mid_sentence": not clean,
                    "leading_residue": "" if clean else "残",
                    "trailing_residue": "" if clean else "尾",
                    "start_clean": clean,
                    "end_clean": clean,
                    "valid_transcript": True,
                }

            with patch.object(REVIEW, "_render_trial", side_effect=fake_render), patch.object(
                REVIEW, "_qwen_review", side_effect=fake_review
            ):
                with self.assertRaises(REVIEW.AudioBoundaryReviewError):
                    REVIEW.review_and_refine_audio_boundaries(
                        audio,
                        segments,
                        words,
                        [{"start": 9000, "end": 16000}],
                        [],
                        review_path,
                        audio_duration_ms=22000,
                        max_trials_per_segment=24,
                    )

    def test_every_nonfinal_endpoint_is_audited(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            audio = root / "audio.mp3"
            audio.write_bytes(b"drop-only-unrecoverable-candidate")
            review_path = root / "review.json"
            segments = [
                {"source": "asr", "category": "金句", "src_start_ms": 1000, "src_end_ms": 3000},
                {"source": "asr", "category": "展示衣服", "src_start_ms": 5000, "src_end_ms": 7000},
            ]
            words = [
                {"text": "坏尾句", "start": 1000, "end": 3000},
                {"text": "完整句", "start": 5000, "end": 7000},
            ]

            def fake_render(_source, output, start, end):
                output.write_text(f"{start},{end}", encoding="utf-8")

            audited_starts = []

            def fake_review(path):
                start, _end = map(int, path.read_text(encoding="utf-8").split(","))
                audited_starts.append(start)
                return {
                    "transcript": "完整句",
                    "starts_mid_sentence": False,
                    "ends_mid_sentence": False,
                    "leading_residue": "",
                    "trailing_residue": "",
                    "start_clean": True,
                    "end_clean": True,
                    "valid_transcript": True,
                }

            with patch.object(REVIEW, "_render_trial", side_effect=fake_render), patch.object(
                REVIEW, "_qwen_review", side_effect=fake_review
            ):
                result = REVIEW.review_and_refine_audio_boundaries(
                    audio,
                    segments,
                    words,
                    [],
                    [],
                    review_path,
                    audio_duration_ms=8000,
                    max_trials_per_segment=4,
                    drop_unrecoverable_segments=True,
                    strict=True,
                )

            self.assertEqual(len(result), 2)
            self.assertIn(1000, audited_starts)
            self.assertIn(5000, audited_starts)
            self.assertTrue(all("audio_boundary_review" in item for item in result))
            persisted = json.loads(review_path.read_text(encoding="utf-8"))
            self.assertEqual(len(persisted["segments"]), 2)

    def test_single_unrecoverable_candidate_still_fails_strict_review(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            audio = root / "audio.mp3"
            audio.write_bytes(b"single-bad-candidate")

            def fake_render(_source, output, _start, _end):
                output.write_bytes(b"trial")

            failed = {
                "transcript": "因为",
                "starts_mid_sentence": True,
                "ends_mid_sentence": True,
                "leading_residue": "因",
                "trailing_residue": "因为",
                "start_clean": False,
                "end_clean": False,
                "valid_transcript": True,
            }
            with patch.object(REVIEW, "_render_trial", side_effect=fake_render), patch.object(
                REVIEW, "_qwen_review", return_value=failed
            ):
                with self.assertRaises(REVIEW.AudioBoundaryReviewError):
                    REVIEW.review_and_refine_audio_boundaries(
                        audio,
                        [{"source": "asr", "src_start_ms": 1000, "src_end_ms": 3000}],
                        [{"text": "因为", "start": 1000, "end": 3000}],
                        [],
                        [],
                        root / "review.json",
                        audio_duration_ms=4000,
                        max_trials_per_segment=2,
                        drop_unrecoverable_segments=True,
                        strict=True,
                    )

    def test_incomplete_final_phoneme_can_cross_adjacent_filler_barrier_briefly(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            audio = root / "audio.mp3"
            audio.write_bytes(b"early-asr-word-end")
            segments = [{
                "source": "asr",
                "src_start_ms": 1000,
                "src_end_ms": 6200,
                "text": "你自然就知道",
            }]
            words = [
                {"text": "你自然就知道", "start": 1000, "end": 6200},
                {"text": "哎", "start": 6200, "end": 6500},
            ]
            sentences = [{"text": "你自然就知道", "start": 1000, "end": 6200}]

            def fake_render(_source, output, start, end):
                output.write_text(f"{start},{end}", encoding="utf-8")

            def fake_review(path):
                _start, end = map(int, path.read_text(encoding="utf-8").split(","))
                complete = end >= 6280
                return {
                    "transcript": "你自然就知道",
                    "starts_mid_sentence": False,
                    "ends_mid_sentence": not complete,
                    "leading_residue": "",
                    "trailing_residue": "",
                    "start_clean": True,
                    "end_clean": complete,
                    "final_word_acoustically_complete": complete,
                    "acoustic_verdict_explicit": True,
                    "next_utterance_started": False,
                    "valid_transcript": True,
                }

            with patch.object(REVIEW, "_render_trial", side_effect=fake_render), patch.object(
                REVIEW, "_qwen_review", side_effect=fake_review
            ):
                result = REVIEW.review_and_refine_audio_boundaries(
                    audio,
                    segments,
                    words,
                    sentences,
                    [(6200, 7000)],
                    root / "review.json",
                    audio_duration_ms=8000,
                    max_trials_per_segment=4,
                    strict=True,
                )

            self.assertEqual(result[0]["src_end_ms"], 6280)
            self.assertIn(
                "千问自动音频边界审核通过:1000-6280ms",
                result[0]["boundary_adjustments"],
            )

    def test_unrecoverable_tail_keeps_clean_prefix_with_acoustic_release(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            audio = root / "audio.mp3"
            audio.write_bytes(b"keep-clean-prefix")
            segments = [{
                "source": "asr", "src_start_ms": 1000, "src_end_ms": 6200,
                "text": "完整展示衣长是50的",
            }]
            words = [
                {"text": "完整展示", "start": 1000, "end": 5000},
                {"text": "衣长是50的", "start": 5000, "end": 6200},
            ]
            sentences = [
                {"text": "完整展示", "start": 1000, "end": 5000},
                {"text": "衣长是50的", "start": 5000, "end": 6200},
            ]

            def fake_render(_source, output, start, end):
                output.write_text(f"{start},{end}", encoding="utf-8")

            def fake_review(path):
                _start, end = map(int, path.read_text(encoding="utf-8").split(","))
                clean = end == 5080
                return {
                    "transcript": "完整展示" if clean else "衣长是50的",
                    "starts_mid_sentence": False,
                    "ends_mid_sentence": not clean,
                    "leading_residue": "",
                    "trailing_residue": "",
                    "start_clean": True,
                    "end_clean": clean,
                    "final_word_acoustically_complete": clean,
                    "acoustic_verdict_explicit": True,
                    "next_utterance_started": False,
                    "valid_transcript": True,
                }

            with patch.object(REVIEW, "_render_trial", side_effect=fake_render), patch.object(
                REVIEW, "_qwen_review", side_effect=fake_review
            ):
                result = REVIEW.review_and_refine_audio_boundaries(
                    audio, segments, words, sentences, [], root / "review.json",
                    audio_duration_ms=8000, max_trials_per_segment=8, strict=True,
                )

            self.assertEqual(result[0]["src_end_ms"], 6280)
            self.assertEqual(result[0]["confirmed_text"], "完整展示衣长是50的")

    def test_unstable_qwen_falls_back_to_safe_step3_sentence_boundaries(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            audio = root / "audio.mp3"
            audio.write_bytes(b"complete-step3-sentence")
            failed = {
                "transcript": "因为",
                "starts_mid_sentence": True,
                "ends_mid_sentence": True,
                "leading_residue": "因",
                "trailing_residue": "因为",
                "start_clean": False,
                "end_clean": False,
                "valid_transcript": True,
            }
            segments = [{
                "source": "asr",
                "src_start_ms": 1000,
                "src_end_ms": 6200,
                "text": "这是百分之百的亚麻这里能看清楚吗衣长是50的",
            }]
            words = [
                {"text": "这是百分之百的亚麻", "start": 1000, "end": 3000},
                {"text": "这里能看清楚吗", "start": 3000, "end": 4500},
                {"text": "衣长是50的", "start": 4500, "end": 6200},
            ]
            sentences = [
                {"text": segments[0]["text"], "start": 1000, "end": 6200},
            ]

            def fake_render(_source, output, _start, _end):
                output.write_bytes(b"trial")

            with patch.object(REVIEW, "_render_trial", side_effect=fake_render), patch.object(
                REVIEW, "_qwen_review", return_value=failed
            ):
                result = REVIEW.review_and_refine_audio_boundaries(
                    audio,
                    segments,
                    words,
                    sentences,
                    [(6200, 7000)],
                    root / "review.json",
                    audio_duration_ms=8000,
                    max_trials_per_segment=2,
                    drop_unrecoverable_segments=True,
                    strict=True,
                )

            self.assertEqual(len(result), 1)
            self.assertEqual((result[0]["src_start_ms"], result[0]["src_end_ms"]), (1000, 6200))
            self.assertIn(
                "回退步骤3完整句边界",
                " ".join(result[0].get("boundary_adjustments", [])),
            )


if __name__ == "__main__":
    unittest.main()
