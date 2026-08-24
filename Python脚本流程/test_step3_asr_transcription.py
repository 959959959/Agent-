import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("step3_asr_transcription", ROOT / "步骤3-ASR转写.py")
STEP3 = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(STEP3)

AUTO_SPEC = importlib.util.spec_from_file_location("auto_run_step3_gate", ROOT / "auto_run.py")
AUTO_RUN = importlib.util.module_from_spec(AUTO_SPEC)
assert AUTO_SPEC and AUTO_SPEC.loader
sys.modules[AUTO_SPEC.name] = AUTO_RUN
AUTO_SPEC.loader.exec_module(AUTO_RUN)


class Step3AsrTranscriptionTests(unittest.TestCase):
    def test_live_commerce_context_repairs_zhi_jue_to_live_room(self):
        words = [
            {"text": "我", "confidence": 0.9},
            {"text": "直", "confidence": 0.16},
            {"text": "觉", "confidence": 0.98},
            {"text": "是", "confidence": 0.99},
            {"text": "做什么的", "confidence": 0.99},
            {"text": "卖什么的", "confidence": 0.99},
        ]

        STEP3._repair_common_fashion_homophones(words)

        self.assertEqual("".join(item["text"] for item in words), "我直播间是做什么的卖什么的")

    def test_spoken_link_suffix_parser_requires_numbered_link_phrase(self):
        self.assertEqual(STEP3._spoken_link_suffix("听到的是：一号连接。"), "一号链接")
        self.assertEqual(STEP3._spoken_link_suffix("无"), "")

    def test_live_commerce_context_repairs_glasses_homophone_to_link(self):
        words = [
            {"text": "来", "confidence": 0.93},
            {"text": "挂", "confidence": 0.85},
            {"text": "车", "confidence": 0.99},
            {"text": "双", "confidence": 0.88},
            {"text": "眼", "confidence": 0.43},
            {"text": "镜", "confidence": 0.94},
        ]

        repairs = STEP3._repair_common_fashion_homophones(words)

        self.assertEqual("".join(item["text"] for item in words), "来挂车上链接")
        self.assertEqual(repairs[-1]["action"], "correct_live_commerce_cta_homophone")

    def test_context_backed_fashion_phrase_repairs_low_confidence_homophones(self):
        words = [
            {"text": "细节", "confidence": 0.99},
            {"text": "容易", "confidence": 0.81},
            {"text": "大", "confidence": 0.66},
            {"text": "点", "confidence": 0.80},
            {"text": "一定要", "confidence": 0.99},
            {"text": "玩", "confidence": 0.71},
            {"text": "明白", "confidence": 0.98},
        ]

        repairs = STEP3._repair_common_fashion_homophones(words)

        self.assertEqual("".join(item["text"] for item in words), "细节工艺大家一定要玩明白")
        self.assertEqual(repairs[-1]["action"], "correct_context_backed_fashion_phrase")

    def test_sealed_draft_allows_step3_sidecars_but_not_timeline_writes(self):
        with tempfile.TemporaryDirectory(dir=STEP3.PROJECT_ROOT / ".codex_tmp") as temporary:
            draft = Path(temporary)
            (draft / "draft_content.json").write_text("sealed-content", encoding="ascii")
            (draft / "audio.mp3").write_bytes(b"audio")

            AUTO_RUN.validate_step_draft(draft, 3)
            with self.assertRaisesRegex(RuntimeError, "8.9"):
                AUTO_RUN.validate_step_draft(draft, 4)

            result = {"words": [{"text": "好", "start": 0, "end": 1000}]}
            (draft / "asr_result.json").write_text(json.dumps(result), encoding="utf-8")
            (draft / "asr_result_v2.json").write_text(json.dumps(result), encoding="utf-8")
            (draft / "asr_result.txt").write_text("好", encoding="utf-8")
            AUTO_RUN.validate_step_draft(draft, 3, completed=True)

    def test_semantic_segmentation_defaults_on_and_allows_explicit_off(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ASR_SEMANTIC_SEGMENT", None)
            self.assertTrue(STEP3._env_flag("ASR_SEMANTIC_SEGMENT", default=True))
        with patch.dict(os.environ, {"ASR_SEMANTIC_SEGMENT": "0"}):
            self.assertFalse(STEP3._env_flag("ASR_SEMANTIC_SEGMENT", default=True))

    def test_desktop_default_skill_enables_semantic_segmentation(self):
        from live_clip_agent.adapters.windows import WindowsJianyingAdapter

        env = {}
        skill = ROOT.parent / "skills" / "fashion-live-clip" / "skill.json"
        WindowsJianyingAdapter._apply_skill_environment(env, skill)
        self.assertEqual(env["ASR_SEMANTIC_SEGMENT"], "1")
        self.assertEqual(env["ASR_SEMANTIC_STRICT"], "1")

    def test_hotword_prompt_deduplicates_explicit_terms(self):
        self.assertEqual(
            STEP3._hotword_prompt({"product_names": ["冰丝防晒衣", "冰丝防晒衣"], "terms": ["莱赛尔"]}),
            "服饰直播术语：冰丝防晒衣、莱赛尔",
        )

    def test_single_character_feedback_is_not_used_as_whisper_prompt(self):
        self.assertIsNone(STEP3._hotword_prompt({"terms": ["赛", "丝", "亚", "搭", "次"]}))

    def test_safe_correction_preserves_numbers_and_rejects_rewrite(self):
        self.assertTrue(STEP3._safe_correction("这件面料很好", "这件面料很好呀"))
        self.assertFalse(STEP3._safe_correction("到手价199元", "到手价99元"))
        self.assertFalse(STEP3._safe_correction("这件衣服很好", "完全不同的一段营销文案"))

    def test_whisperx_torch_device_prefers_cuda_and_allows_cpu_override(self):
        import torch

        with patch.dict(os.environ, {"WHISPERX_TORCH_DEVICE": ""}), patch.object(
            torch.cuda, "is_available", return_value=True
        ):
            self.assertEqual(STEP3._whisperx_torch_device(), "cuda")
        with patch.dict(os.environ, {"WHISPERX_TORCH_DEVICE": "cpu"}):
            self.assertEqual(STEP3._whisperx_torch_device(), "cpu")

    def test_qwen37_plus_uses_multimodal_dashscope_endpoint(self):
        import dashscope

        response = SimpleNamespace(
            status_code=200,
            output=SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content='{"corrected":["校正后的句子"]}')
                    )
                ]
            ),
        )
        sentences = [{"text": "校正前的句子", "start": 0, "end": 1200}]
        with patch.dict(os.environ, {"DASHSCOPE_API_KEY": "sk-test"}), patch(
            "live_clip_agent.model_runtime.role_model", return_value="qwen3.7-plus"
        ), patch.object(
            dashscope.MultiModalConversation, "call", return_value=response
        ) as multimodal, patch.object(dashscope.Generation, "call") as generation:
            corrected, changed = STEP3.qwen_correct(sentences)

        self.assertEqual(corrected[0]["text"], "校正后的句子")
        self.assertEqual(changed, 1)
        generation.assert_not_called()
        self.assertEqual(multimodal.call_args.kwargs["model"], "qwen3.7-plus")
        self.assertFalse(multimodal.call_args.kwargs["enable_thinking"])
        self.assertIn(
            "校正前的句子",
            multimodal.call_args.kwargs["messages"][0]["content"][0]["text"],
        )

    def test_word_cache_reuses_matching_audio_and_invalidates_changes(self):
        with tempfile.TemporaryDirectory(dir=STEP3.PROJECT_ROOT / ".codex_tmp") as temporary:
            draft = Path(temporary)
            audio = draft / "audio.mp3"
            audio.write_bytes(b"audio-v1")
            words = [{"text": "好", "start": 0, "end": 1000}]
            STEP3._save_word_cache(draft, audio, words, "zh", "whisperx-test")

            loaded = STEP3._load_word_cache(draft, audio)
            self.assertEqual(loaded, (words, "zh", "whisperx-test"))
            audio.write_bytes(b"audio-v2")
            self.assertIsNone(STEP3._load_word_cache(draft, audio))

    def test_tail_recovery_appends_only_new_absolute_timestamps(self):
        original = [{"text": "前", "start": 0, "end": 12000}]
        recovered = [
            {"text": "重叠", "start": 0, "end": 1000},
            {"text": "莱赛尔", "start": 5000, "end": 6200},
            {"text": "天丝", "start": 6300, "end": 7200},
        ]
        merged = STEP3._merge_recovered_tail_words(original, recovered, 10500)
        self.assertEqual([item["text"] for item in merged], ["前", "莱赛尔", "天丝"])
        self.assertEqual([(item["start"], item["end"]) for item in merged[1:]], [(15500, 16700), (16800, 17700)])

    def test_sentence_boundaries_are_taken_from_words(self):
        words = [
            {"text": "这", "start": 100, "end": 200},
            {"text": "件", "start": 210, "end": 320},
            {"text": "衣", "start": 330, "end": 440},
            {"text": "服", "start": 450, "end": 560},
            {"text": "很", "start": 1200, "end": 1320},
            {"text": "好", "start": 1330, "end": 1450},
        ]
        sentences = STEP3.build_sentences(
            words, min_gap_ms=500, min_sentence_chars=2, max_sentence_chars=3
        )
        self.assertEqual(
            [(item["start"], item["end"]) for item in sentences],
            [(100, 560), (1200, 1450)],
        )
        self.assertTrue(all(item["start"] in {word["start"] for word in words} for item in sentences))
        self.assertTrue(all(item["end"] in {word["end"] for word in words} for item in sentences))

    def test_learned_subtitle_break_anchor_is_applied_after_model_segmentation(self):
        words = [
            {"text": "商品", "start": 0, "end": 200},
            {"text": "细节", "start": 210, "end": 400},
            {"text": "然后", "start": 410, "end": 600},
            {"text": "报价", "start": 610, "end": 800},
        ]
        model_sentence = [{
            "text": "商品细节然后报价", "start": 0, "end": 800,
            "word_start": 0, "word_end": 4,
        }]
        refined = STEP3.refine_semantic_boundaries(
            model_sentence, words, break_before=["然后"], break_after=[]
        )
        self.assertEqual([item["text"] for item in refined], ["商品细节", "然后报价"])

    def test_semantic_breaks_preserve_every_word_and_real_timestamps(self):
        words = [
            {"text": "只有", "start": 100, "end": 300},
            {"text": "13件", "start": 310, "end": 620},
            {"text": "库存", "start": 630, "end": 900},
            {"text": "知道吧", "start": 1200, "end": 1500},
        ]
        sentences = STEP3._sentences_from_breaks(words, [3, 4])
        self.assertEqual([item["text"] for item in sentences], ["只有13件库存", "知道吧"])
        self.assertEqual([(item["start"], item["end"]) for item in sentences], [(100, 900), (1200, 1500)])
        self.assertEqual(sum(len(item["words"]) for item in sentences), len(words))
        self.assertEqual(STEP3._sentences_from_breaks(words, [2, 2, 4]), [])

    def test_semantic_quality_gate_rejects_short_fragments(self):
        valid = [{"text": "完整的服装卖点", "start": 0, "end": 1200}]
        fragmented = [
            {"text": "都是精准库", "start": 0, "end": 660},
            {"text": "存你以为给", "start": 660, "end": 1560},
        ]
        self.assertTrue(STEP3._semantic_sentences_are_valid(valid))
        self.assertFalse(STEP3._semantic_sentences_are_valid(fragmented))

    def test_qwen_short_fragment_repair_keeps_other_semantic_boundaries(self):
        words = [
            {"text": "好", "start": 0, "end": 300},
            {"text": "漂亮", "start": 300, "end": 800},
            {"text": "上衣", "start": 800, "end": 1500},
            {"text": "细节", "start": 2000, "end": 2600},
            {"text": "清楚", "start": 2600, "end": 3300},
        ]
        qwen_sentences = STEP3._sentences_from_breaks(words, [1, 3, 5])
        repaired, repairs = STEP3._repair_short_semantic_sentences(words, qwen_sentences)

        self.assertEqual([item["text"] for item in repaired], ["好漂亮上衣", "细节清楚"])
        self.assertEqual(len(repairs), 1)
        self.assertEqual(sum(len(item["words"]) for item in repaired), len(words))
        self.assertTrue(STEP3._semantic_sentences_are_valid(repaired))

    def test_model_break_normalization_drops_duplicates_and_appends_tail(self):
        words = [
            {"text": str(index), "start": index * 1000, "end": (index + 1) * 1000}
            for index in range(5)
        ]
        self.assertEqual(
            STEP3._normalize_model_word_breaks(words, [2, 2, 7, 3]),
            [2, 3, 5],
        )

    def test_qwen_semantic_segmentation_repairs_short_return_instead_of_fallback(self):
        import dashscope

        words = [
            {"text": "好", "start": 0, "end": 300},
            {"text": "漂亮", "start": 300, "end": 800},
            {"text": "上衣", "start": 800, "end": 1500},
            {"text": "细节", "start": 2000, "end": 2600},
            {"text": "清楚", "start": 2600, "end": 3300},
        ]
        response = SimpleNamespace(
            status_code=200,
            output=SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(
                    content='{"break_word_indexes":[1,3,5]}'
                ))]
            ),
        )
        with patch.object(STEP3, "ASR_SEMANTIC_SEGMENT", True), patch.object(
            STEP3, "ASR_SEMANTIC_STRICT", True
        ), patch.dict(
            os.environ, {"DASHSCOPE_API_KEY": "sk-test"}
        ), patch(
            "live_clip_agent.model_runtime.role_model", return_value="qwen-plus"
        ), patch.object(
            dashscope.Generation, "call", return_value=response
        ):
            sentences = STEP3.qwen_semantic_segment(words)

        self.assertEqual([item["text"] for item in sentences], ["好漂亮上衣", "细节清楚"])

    def test_semantic_segmentation_uses_profile_text_classification_role(self):
        import dashscope

        words = [
            {"text": "完整", "start": 0, "end": 600},
            {"text": "卖点", "start": 600, "end": 1300},
            {"text": "另外", "start": 2000, "end": 2600},
            {"text": "一款", "start": 2600, "end": 3300},
        ]
        response = SimpleNamespace(
            status_code=200,
            output=SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content='{"breaks":[1,2]}'))]
            ),
        )
        with patch.object(STEP3, "ASR_SEMANTIC_SEGMENT", True), patch.dict(
            os.environ, {"DASHSCOPE_API_KEY": "sk-test"}
        ), patch("live_clip_agent.model_runtime.role_model", return_value="qwen-plus") as role, patch.object(
            dashscope.Generation, "call", return_value=response
        ):
            sentences = STEP3.qwen_semantic_segment(words)

        role.assert_called_once_with("segment_classification", "qwen-plus")
        self.assertEqual([item["text"] for item in sentences], ["完整卖点", "另外一款"])

    def test_semantic_segmentation_can_break_inside_legacy_14_char_unit(self):
        import dashscope

        tokens = [
            ("这是", 10220, 10580), ("百", 10580, 10840), ("分", 10840, 11060),
            ("之", 11060, 11240), ("百", 11240, 11540), ("的", 11540, 11680),
            ("亚", 11680, 11860), ("麻", 11860, 12000), ("然后", 12000, 12600),
            ("这个", 12600, 12840), ("位置", 12840, 13100), ("能", 13100, 13240),
            ("看", 13240, 13460), ("清楚", 13460, 13680), ("吗", 13680, 13880),
            ("这里", 13880, 14240), ("能", 14240, 14400), ("看", 14400, 14600),
            ("清楚", 14600, 14800), ("吗", 14800, 15040),
        ]
        words = [
            {"text": text, "start": start, "end": end, "confidence": 0.99}
            for text, start, end in tokens
        ]
        response = SimpleNamespace(
            status_code=200,
            output=SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(
                    content='{"break_word_indexes":[15,20]}'
                ))]
            ),
        )
        with patch.object(STEP3, "ASR_SEMANTIC_SEGMENT", True), patch.dict(
            os.environ, {"DASHSCOPE_API_KEY": "sk-test"}
        ), patch("live_clip_agent.model_runtime.role_model", return_value="qwen-plus"), patch.object(
            dashscope.Generation, "call", return_value=response
        ):
            sentences = STEP3.qwen_semantic_segment(words)

        self.assertEqual(
            [item["text"] for item in sentences],
            ["这是百分之百的亚麻然后这个位置能看清楚吗", "这里能看清楚吗"],
        )
        self.assertEqual(
            [(item["start"], item["end"]) for item in sentences],
            [(10220, 13880), (13880, 15040)],
        )

    def test_material_tail_is_merged_into_one_coherent_product_flow(self):
        tokens = [
            ("这是", 10220, 10580), ("百", 10580, 10840), ("分", 10840, 11060),
            ("之", 11060, 11240), ("百", 11240, 11540), ("的", 11540, 11680),
            ("亚", 11680, 11860), ("麻", 11860, 12000), ("然后", 12000, 12600),
            ("这个", 12600, 12840), ("位置", 12840, 13100), ("能", 13100, 13240),
            ("看", 13240, 13460), ("清楚", 13460, 13680), ("吗", 13680, 13880),
        ]
        words = [
            {"text": text, "start": start, "end": end, "confidence": 0.99}
            for text, start, end in tokens
        ]
        # Reproduce 154_5: the model cut before “亚麻” and then glued the
        # material name to an unrelated visibility question.
        initial = [STEP3._sentence(words, 0, 6), STEP3._sentence(words, 6, 15)]

        repaired, changes = STEP3._repair_product_topic_transitions(words, initial)

        self.assertEqual(
            [item["text"] for item in repaired],
            ["这是百分之百的亚麻然后这个位置能看清楚吗"],
        )
        self.assertEqual(
            [(item["start"], item["end"]) for item in repaired],
            [(10220, 13880)],
        )
        self.assertEqual(changes[0]["action"], "merge_material_with_product_detail")

    def test_real_154_homophones_and_split_cta_are_repaired_before_filtering(self):
        tokens = [
            ("这是", 9820, 10600), ("百", 10600, 10840), ("分", 10840, 11060),
            ("之", 11060, 11240), ("百", 11240, 11540), ("的", 11540, 11680),
            ("哑", 11680, 11860), ("麻", 11860, 12020), ("然后", 12020, 12600),
            ("这个", 12600, 12840), ("位置", 12840, 13100), ("能看清楚吗", 13100, 13880),
            ("南沙港的中景商", 17280, 18660), ("2", 18660, 19040), ("60", 19040, 19340),
            ("上", 19340, 19720), ("车", 19720, 19900), ("我觉得", 19900, 20240),
            ("这世界上真的每一分每一秒都是", 20240, 23640),
            ("顺", 23640, 23900), ("其", 23900, 24040), ("变化潮起潮落的", 24040, 25120),
        ]
        words = [{"text": text, "start": start, "end": end} for text, start, end in tokens]
        repairs = STEP3._repair_common_fashion_homophones(words)
        self.assertIn("亚麻", "".join(word["text"] for word in words))
        self.assertIn("瞬息变化", "".join(word["text"] for word in words))
        self.assertEqual(len(repairs), 2)

        initial = STEP3._sentences_from_breaks(words, [6, 12, 16, len(words)])
        mixed, changes = STEP3._repair_mixed_semantic_sentences(words, initial)
        self.assertTrue(
            any(item["action"] in {"merge_split_cta", "merge_price_with_following_cta"} for item in changes)
        )
        analysis, selected = STEP3.analyze_sentences(mixed)
        self.assertIn("260上车", [item["text"] for item in selected])
        self.assertTrue(any(item["text"].startswith("我觉得") for item in mixed))

    def test_product_measurement_is_split_from_filler_suffix(self):
        words = [
            {"text": "这", "start": 0, "end": 200},
            {"text": "衣", "start": 200, "end": 300},
            {"text": "长", "start": 300, "end": 500},
            {"text": "是", "start": 500, "end": 650},
            {"text": "50", "start": 650, "end": 950},
            {"text": "的", "start": 950, "end": 1150},
            {"text": "不讲废话", "start": 1150, "end": 1900},
        ]
        sentence = STEP3._sentence(words, 0, len(words))
        analysis, selected = STEP3.analyze_sentences([sentence])
        self.assertEqual([item["text"] for item in selected], ["这衣长是50的"])
        self.assertTrue(analysis[1]["skip"])

    def test_short_known_filler_boundary_does_not_invalidate_semantic_result(self):
        sentences = [
            {"text": "这衣长是50的", "start": 0, "end": 1500},
            {"text": "不讲废话", "start": 1500, "end": 2200},
            {"text": "完整商品细节", "start": 2200, "end": 3800},
            {"text": "哎掰掰", "start": 3800, "end": 4260},
        ]
        self.assertTrue(STEP3._semantic_sentences_are_valid(sentences))

    def test_short_quote_completion_merges_before_farewell(self):
        words = [
            {"text": "当你看懂了我究竟是做什么的卖什么的", "start": 0, "end": 2880},
            {"text": "你自然就知道", "start": 2880, "end": 3860},
            {"text": "哎掰掰", "start": 3860, "end": 4320},
        ]
        sentences = STEP3._sentences_from_breaks(words, [1, 3])
        repaired, changes = STEP3._repair_mixed_semantic_sentences(words, sentences)
        self.assertEqual(
            [item["text"] for item in repaired],
            ["当你看懂了我究竟是做什么的卖什么的你自然就知道", "哎掰掰"],
        )
        self.assertTrue(any(item["action"] == "split_before_filler_suffix" for item in changes))

    def test_short_filler_keeps_policy_reason_as_well_as_duration_reason(self):
        analysis, selected = STEP3.analyze_sentences([
            {"text": "不讲废话", "start": 0, "end": 700},
        ])
        self.assertEqual(selected, [])
        self.assertIn("时长<1000ms", analysis[0]["skip_reasons"])
        self.assertIn("非商品讲解、商品细节、价格、购买引导或金句", analysis[0]["skip_reasons"])

    def test_short_experience_rescued_sentence_is_soft_kept(self):
        analysis, selected = STEP3.analyze_sentences(
            [{"text": "是六百多改", "start": 0, "end": 940}],
            experience_policy={
                "audio": {
                    "positive": {"phrases": ["是六百多改"]},
                    "negative": {"terms": {}},
                }
            },
        )
        self.assertEqual([item["text"] for item in selected], ["是六百多改"])
        self.assertFalse(analysis[0]["skip"])
        self.assertTrue(analysis[0]["experience_rescued"])
        self.assertTrue(analysis[0]["short_sentence_soft_keep"])
        self.assertEqual(
            analysis[0]["short_sentence_soft_keep_reason"],
            "experience_rescued",
        )

    def test_address_prefix_is_split_from_price_cta(self):
        words = [
            {"text": "南沙港的中检仓", "start": 0, "end": 1200},
            {"text": "260", "start": 1200, "end": 1800},
            {"text": "上车", "start": 1800, "end": 2400},
        ]
        sentence = STEP3._sentence(words, 0, len(words))
        analysis, selected = STEP3.analyze_sentences([sentence])
        self.assertEqual([item["text"] for item in selected], ["260上车"])
        self.assertIn("地址或物流信息", analysis[0]["skip_reasons"])

    def test_clothing_context_repairs_yichang_measurement_homophone(self):
        words = [
            {"text": "这里", "start": 0, "end": 400},
            {"text": "能", "start": 400, "end": 600},
            {"text": "看清楚", "start": 600, "end": 1000},
            {"text": "吗", "start": 1000, "end": 1200},
            {"text": "这", "start": 1200, "end": 1400},
            {"text": "一", "start": 1400, "end": 1500},
            {"text": "场", "start": 1500, "end": 1700},
            {"text": "是", "start": 1700, "end": 1800},
            {"text": "50", "start": 1800, "end": 2100},
            {"text": "的", "start": 2100, "end": 2300},
        ]
        sentences = STEP3._sentences_from_breaks(words, [4, 10])

        repaired, changes = STEP3._repair_clothing_measurement_homophones(words, sentences)

        self.assertEqual(repaired[1]["text"], "这衣长是50的")
        self.assertEqual([word["text"] for word in words[4:7]], ["这", "衣", "长"])
        self.assertEqual(changes[0]["action"], "correct_clothing_measurement_homophone")

    def test_semantic_unit_breaks_can_merge_without_splitting_units(self):
        words = [
            {"text": "完整", "start": 0, "end": 500},
            {"text": "库存", "start": 500, "end": 1200},
            {"text": "价格", "start": 1800, "end": 2400},
            {"text": "说明", "start": 2400, "end": 3100},
        ]
        units = [STEP3._sentence(words, 0, 2), STEP3._sentence(words, 2, 4)]
        merged = STEP3._sentences_from_unit_breaks(words, units, [2])
        self.assertEqual([item["text"] for item in merged], ["完整库存价格说明"])
        self.assertEqual((merged[0]["start"], merged[0]["end"]), (0, 3100))

    def test_oversized_qwen_merge_is_split_at_real_candidate_boundary(self):
        words = [
            {"text": "库存卖点", "start": 0, "end": 2400},
            {"text": "感谢互动", "start": 2400, "end": 4800},
            {"text": "面料展示", "start": 4800, "end": 7200},
        ]
        units = [STEP3._sentence(words, index, index + 1) for index in range(3)]

        breaks = STEP3._normalize_semantic_unit_breaks(
            units, [3], max_sentence_ms=5000, max_sentence_chars=30
        )
        sentences = STEP3._sentences_from_unit_breaks(words, units, breaks)

        self.assertEqual(breaks, [2, 3])
        self.assertEqual([item["text"] for item in sentences], ["库存卖点感谢互动", "面料展示"])
        self.assertEqual(
            [(item["start"], item["end"]) for item in sentences],
            [(0, 4800), (4800, 7200)],
        )

    def test_qwen_correction_does_not_duplicate_next_sentence_boundary(self):
        sentences = [
            {"text": "就这么简单", "words": [{"text": "就"}, {"text": "这么"}, {"text": "简"}]},
            {"text": "单知道吧", "words": [{"text": "单"}, {"text": "知道"}, {"text": "吧"}]},
        ]
        STEP3.reconcile_corrected_boundaries(sentences)
        self.assertEqual([item["text"] for item in sentences], ["就这么简", "单知道吧"])

    def test_qwen_correction_preserves_fashion_term_split_across_boundary(self):
        sentences = [
            {"text": "这里面是一个真吊牌", "words": [{"text": "这里面是一个真吊"}]},
            {"text": "带然后呢", "words": [{"text": "带然后呢"}]},
        ]
        STEP3.reconcile_corrected_boundaries(sentences)
        self.assertEqual("".join(item["text"] for item in sentences), "这里面是一个真吊带然后呢")

    def test_human_feedback_phrase_boundaries_are_deterministic(self):
        values = ["库存", "能看到", "面料细节", "吗可以", "其实一件", "好不好", "你看下面"]
        words = [
            {"text": value, "start": index * 300, "end": (index + 1) * 300}
            for index, value in enumerate(values)
        ]
        initial = [STEP3._sentence(words, 0, len(words))]
        refined = STEP3.refine_semantic_boundaries(
            initial, words,
            break_before=["吗可以", "好不好你看下面"],
            break_after=["面料细节"],
        )
        self.assertEqual(
            [item["text"] for item in refined],
            ["库存能看到面料细节", "吗可以其实一件", "好不好你看下面"],
        )

    def test_protected_phrase_removes_model_breaks_inside_claim(self):
        values = ["还", "一个", "等于", "发", "一拍", "四件", "就这么", "简单", "知道吧"]
        words = [
            {"text": value, "start": index * 200, "end": (index + 1) * 200}
            for index, value in enumerate(values)
        ]
        initial = [STEP3._sentence(words, 0, 3), STEP3._sentence(words, 3, 6), STEP3._sentence(words, 6, 9)]
        refined = STEP3.refine_semantic_boundaries(
            initial, words,
            protected_phrases=["还一个等于发一拍四件就这么简单"],
        )
        self.assertEqual(
            [item["text"] for item in refined],
            ["还一个等于发一拍四件就这么简单", "知道吧"],
        )

    def test_short_sentence_merge_keeps_all_word_timings(self):
        words = [
            {"text": "好", "start": 0, "end": 200, "confidence": 0.8},
            {"text": "面料", "start": 800, "end": 1200, "confidence": 0.9},
        ]
        sentences = STEP3.build_sentences(words, min_gap_ms=500, min_sentence_chars=2)
        self.assertEqual(sentences[0]["text"], "好面料")
        self.assertEqual(len(sentences[0]["words"]), 2)
        self.assertEqual(sentences[0]["end"], 1200)

    def test_filtering_is_exposed_as_step4_selection(self):
        sentences = [
            {"text": "这件衣服面料非常舒服", "start": 0, "end": 2100},
            {"text": "今天只要99元上链接", "start": 2200, "end": 4300},
            {"text": "好", "start": 4400, "end": 4700},
            {"text": "原价六千多块钱", "start": 4800, "end": 6500},
            {"text": "没什么没什么", "start": 6600, "end": 7800},
        ]
        analysis, selected = STEP3.analyze_sentences(sentences)
        self.assertEqual(
            [item["text"] for item in selected],
            ["这件衣服面料非常舒服", "今天只要99元上链接", "原价六千多块钱"],
        )
        self.assertFalse(analysis[0]["skip"])
        self.assertFalse(analysis[1]["skip"])
        self.assertIn("时长<1000ms", analysis[2]["skip_reasons"])
        self.assertIn("非商品讲解、商品细节、价格、购买引导或金句", analysis[2]["skip_reasons"])
        self.assertIn("直播互动或口头填充", analysis[4]["skip_reasons"])
        self.assertFalse(analysis[3]["skip"])

    def test_strict_whitelist_keeps_only_product_detail_price_and_quote(self):
        texts = [
            "这件上衣版型很显瘦",
            "面料是百分之百亚麻",
            "今天到手只要一百八十九元",
            "真正的经典经得起时间",
            "你们在公屏告诉我好不好",
            "我先喝口水等一下",
            "赶紧上车拍下",
        ]
        sentences = [
            {"text": text, "start": index * 2000, "end": index * 2000 + 1500}
            for index, text in enumerate(texts)
        ]
        analysis, selected = STEP3.analyze_sentences(sentences)

        self.assertEqual([item["text"] for item in selected], texts[:4] + [texts[6]])
        self.assertEqual(
            [item["content_type"] for item in analysis[:4]],
            ["商品细节", "商品细节", "价格", "金句"],
        )
        self.assertIn("非商品讲解、商品细节、价格、购买引导或金句", analysis[4]["skip_reasons"])
        self.assertEqual(analysis[6]["content_type"], "购买引导")

    def test_addresses_warehouses_and_shipping_locations_are_filler(self):
        texts = [
            "我们地址在广州十三行三楼",
            "这个从南沙中检仓发货",
            "导航到白马市场二号档口",
            "我们在南沙港中检仓这里每一件衣服库存都是精准的",
            "产地长绒棉面料非常柔软",
        ]
        sentences = [
            {"text": text, "start": index * 2000, "end": index * 2000 + 1500}
            for index, text in enumerate(texts)
        ]
        analysis, selected = STEP3.analyze_sentences(sentences)

        self.assertEqual([item["text"] for item in selected], [texts[4]])
        self.assertTrue(all("地址或物流信息" in item["skip_reasons"] for item in analysis[:4]))
        self.assertEqual(analysis[4]["content_type"], "商品细节")

    def test_generic_praise_interaction_and_severe_repetition_are_filler(self):
        texts = [
            "我们的衣服你没发现吗",
            "好会搭配是吗",
            "很漂亮真的很漂亮",
            "终于终于终于终于搭配很美",
            "这个裙子一整套去搭很漂亮",
            "本来开一百八十九的",
        ]
        sentences = [
            {"text": text, "start": index * 2000, "end": index * 2000 + 1500}
            for index, text in enumerate(texts)
        ]
        analysis, selected = STEP3.analyze_sentences(sentences)

        self.assertEqual([item["text"] for item in selected], [texts[2], *texts[4:]])
        self.assertTrue(all(analysis[index]["skip"] for index in (0, 1, 3)))
        self.assertEqual(analysis[2]["selection_state"], "context_keep")
        self.assertEqual(
            [item["content_type"] for item in analysis[4:]],
            ["商品细节", "价格"],
        )

    def test_product_demo_continuations_are_kept_only_after_concrete_context(self):
        texts = [
            "这个衣长是68，这个开一百来块钱",
            "好漂亮啊，好漂亮",
            "然后呢，这样可以，这样的可以",
            "这样子一整套",
            "去搭可以这样去搭，是不是很漂亮",
        ]
        starts = [0, 2400, 4600, 6800, 7720]
        ends = [2400, 4600, 6800, 7720, 10400]
        sentences = [
            {"text": text, "start": start, "end": end}
            for text, start, end in zip(texts, starts, ends)
        ]

        analysis, selected = STEP3.analyze_sentences(sentences)

        self.assertEqual([item["text"] for item in selected], texts)
        self.assertFalse(analysis[0]["contextual_product_continuation"])
        self.assertTrue(all(
            item["contextual_product_continuation"] for item in analysis[1:]
        ))
        self.assertEqual(analysis[3]["content_type"], "商品讲解")

    def test_contextual_demo_language_stays_discarded_without_forward_anchor(self):
        texts = [
            "好漂亮啊，好漂亮",
            "然后这样可以",
            "去搭可以这样去搭，是不是很漂亮",
        ]
        sentences = [
            {"text": text, "start": index * 2000, "end": index * 2000 + 1500}
            for index, text in enumerate(texts)
        ]

        analysis, selected = STEP3.analyze_sentences(sentences)

        self.assertEqual(selected, [])
        self.assertTrue(all(item["skip"] for item in analysis))

    def test_contextual_demo_is_rescued_by_nearby_following_product_anchor(self):
        sentences = [
            {"text": "去搭是不是很漂亮", "start": 0, "end": 1400},
            {"text": "这里用的是百分之百亚麻面料", "start": 1600, "end": 3600},
        ]

        analysis, selected = STEP3.analyze_sentences(sentences)

        self.assertEqual([item["text"] for item in selected], [item["text"] for item in sentences])
        self.assertEqual(analysis[0]["selection_state"], "context_keep")
        self.assertEqual(analysis[0]["automatic_decision"], "pending_context_confirmation")
        self.assertEqual(analysis[1]["selection_state"], "keep")
        self.assertTrue(analysis[0]["context_anchor_ids"])

    def test_soft_chatter_does_not_break_product_context_chain(self):
        sentences = [
            {"text": "这件上衣版型很显瘦", "start": 0, "end": 1700},
            {"text": "你看一下", "start": 1800, "end": 2800},
            {"text": "这样子一整套", "start": 2900, "end": 4300},
        ]

        analysis, selected = STEP3.analyze_sentences(sentences)

        self.assertIn("这样子一整套", [item["text"] for item in selected])
        self.assertEqual(analysis[2]["selection_state"], "context_keep")

    def test_address_topic_breaks_product_continuation_chain(self):
        sentences = [
            {"text": "这件上衣版型很显瘦", "start": 0, "end": 1800},
            {"text": "这样穿就很好看", "start": 1800, "end": 3300},
            {"text": "我们地址在广州十三行三楼", "start": 3300, "end": 5100},
            {"text": "然后这样可以", "start": 5100, "end": 6600},
        ]

        analysis, selected = STEP3.analyze_sentences(sentences)

        self.assertEqual(
            [item["text"] for item in selected],
            ["这件上衣版型很显瘦", "这样穿就很好看"],
        )
        self.assertIn("地址或物流信息", analysis[2]["skip_reasons"])
        self.assertTrue(analysis[3]["skip"])

    def test_future_live_schedule_is_split_from_following_product_demo(self):
        words = [
            {"text": "我", "start": 9520, "end": 9640},
            {"text": "下一场", "start": 9640, "end": 10020},
            {"text": "直播", "start": 10020, "end": 10300},
            {"text": "在", "start": 10300, "end": 10440},
            {"text": "八月", "start": 10440, "end": 10880},
            {"text": "中旬", "start": 10880, "end": 11240},
            {"text": "来,", "start": 11240, "end": 11580},
            {"text": "看到", "start": 11640, "end": 12320},
            {"text": "这个位置", "start": 12320, "end": 12700},
            {"text": "了吗?", "start": 12700, "end": 12920},
            {"text": "好美啊", "start": 14720, "end": 15600},
        ]
        sentence = {
            "text": "".join(item["text"] for item in words),
            "start": words[0]["start"],
            "end": words[-1]["end"],
            "word_start": 0,
            "word_end": len(words),
            "words": words,
        }

        analysis, selected = STEP3.analyze_sentences([sentence])

        self.assertEqual(
            [(item["start"], item["end"], item["text"]) for item in selected],
            [(11640, 15600, "看到这个位置了吗?好美啊")],
        )
        self.assertIn("下次直播时间预告", analysis[0]["skip_reasons"])

    def test_future_live_schedule_suffix_is_removed_after_product_sentence(self):
        words = [
            {"text": "这个版型", "start": 0, "end": 900},
            {"text": "很显瘦,", "start": 900, "end": 1700},
            {"text": "下次直播", "start": 1700, "end": 2500},
            {"text": "周三晚上八点", "start": 2500, "end": 3600},
        ]
        sentence = {
            "text": "".join(item["text"] for item in words),
            "start": 0,
            "end": 3600,
            "word_start": 0,
            "word_end": len(words),
            "words": words,
        }

        analysis, selected = STEP3.analyze_sentences([sentence])

        self.assertEqual([item["text"] for item in selected], ["这个版型很显瘦,"])
        self.assertIn("下次直播时间预告", analysis[-1]["skip_reasons"])

    def test_product_prefix_is_split_from_address_suffix_before_filtering(self):
        words = [
            {"text": "去搭", "start": 2200, "end": 2600},
            {"text": "可以这样去搭", "start": 2600, "end": 3600},
            {"text": "是不是很漂亮", "start": 3600, "end": 4700},
            {"text": "所以", "start": 4700, "end": 5100},
            {"text": "在", "start": 5100, "end": 5300},
            {"text": "广州十三行", "start": 5300, "end": 6200},
            {"text": "直播", "start": 6200, "end": 6800},
        ]
        mixed = {
            "text": "".join(item["text"] for item in words),
            "start": words[0]["start"],
            "end": words[-1]["end"],
            "word_start": 0,
            "word_end": len(words),
            "words": words,
        }
        sentences = [
            {"text": "这个衣长是68", "start": 0, "end": 2200},
            mixed,
        ]

        analysis, selected = STEP3.analyze_sentences(sentences)

        self.assertEqual(
            [item["text"] for item in selected],
            ["这个衣长是68", "去搭可以这样去搭是不是很漂亮"],
        )
        self.assertIn("地址或物流信息", analysis[-1]["skip_reasons"])

    def test_dependent_connector_does_not_merge_address_into_product_prefix(self):
        words = [
            {"text": "去搭可以这样去搭", "start": 0, "end": 1500},
            {"text": "是不是很漂亮", "start": 1500, "end": 2700},
            {"text": "所以", "start": 2700, "end": 3100},
            {"text": "在广州十三行直播", "start": 3100, "end": 4700},
        ]
        initial = [STEP3._sentence(words, 0, 2), STEP3._sentence(words, 2, 4)]

        repaired, changes = STEP3._repair_mixed_semantic_sentences(words, initial)

        self.assertEqual(
            [item["text"] for item in repaired],
            ["去搭可以这样去搭是不是很漂亮", "所以在广州十三行直播"],
        )
        self.assertFalse(any(item["action"] == "merge_dependent_clause" for item in changes))

    def test_short_praise_is_kept_but_following_out_of_stock_chatter_is_split_off(self):
        words = [
            {"text": "好", "start": 520, "end": 880},
            {"text": "漂亮", "start": 880, "end": 1240},
            {"text": "是", "start": 1240, "end": 1580},
            {"text": "吧", "start": 1580, "end": 1740},
            {"text": "裙子", "start": 2200, "end": 2760},
            {"text": "没码", "start": 2760, "end": 3080},
            {"text": "就没码了", "start": 3080, "end": 3660},
        ]
        sentence = {
            "text": "好漂亮是吧裙子没码就没码了",
            "start": 520,
            "end": 3660,
            "word_start": 0,
            "word_end": len(words),
            "words": words,
        }
        analysis, selected = STEP3.analyze_sentences([sentence])

        self.assertEqual([item["text"] for item in selected], ["好漂亮是吧"])
        self.assertEqual(analysis[0]["content_type"], "商品讲解")
        self.assertIn("无有效卖点的缺码缺货信息", analysis[1]["skip_reasons"])

    def test_brief_but_clear_product_praise_is_allowed(self):
        sentences = [{"text": "好漂亮", "start": 440, "end": 1240}]
        analysis, selected = STEP3.analyze_sentences(sentences)
        self.assertEqual([item["text"] for item in selected], ["好漂亮"])
        self.assertFalse(analysis[0]["skip"])

    def test_long_live_chatter_is_not_kept_by_one_dangling_detail_word(self):
        sentences = [{
            "text": "我都说了今天直播这一场我要休息大半个月了看见了吗细节",
            "start": 3660,
            "end": 8700,
        }]
        analysis, selected = STEP3.analyze_sentences(sentences)

        self.assertEqual(selected, [])
        self.assertIn("直播闲聊末尾粘连孤立商品词", analysis[0]["skip_reasons"])

    def test_long_filler_prefix_is_cut_before_a_real_product_detail_lead_in(self):
        words = []
        cursor = 3660
        for text, duration in [
            ("我都说了", 900), ("今天直播这一场", 1200), ("我要休息大半个月了", 1780),
            ("看", 120), ("见", 160), ("了", 80), ("吗", 160), ("细", 520), ("节", 120),
        ]:
            words.append({"text": text, "start": cursor, "end": cursor + duration})
            cursor += duration
        sentence = {
            "text": "".join(word["text"] for word in words),
            "start": words[0]["start"], "end": words[-1]["end"],
            "word_start": 0, "word_end": len(words), "words": words,
        }

        analysis, selected = STEP3.analyze_sentences([sentence])

        self.assertEqual([item["text"] for item in selected], ["看见了吗细节"])
        self.assertTrue(analysis[0]["skip"])
        self.assertEqual(selected[0]["start"], 7540)
        self.assertEqual(selected[0]["end"], 8700)

    def test_real_price_and_detail_phrasings_survive_the_strict_gate(self):
        texts = [
            "一个衣服都七千多块钱",
            "你看之前开的1300",
            "对你就190给他们吧",
            "399吗",
            "260上车",
            "流星侧然后裙长是79",
            "它色系是金的",
            "它还可以这样子打个结",
            "然后这个位置能看清楚吗",
            "这里能看清楚吗",
            "所以思维决定行动行动决定结果",
        ]
        sentences = [
            {"text": text, "start": index * 2000, "end": index * 2000 + 1500}
            for index, text in enumerate(texts)
        ]
        analysis, selected = STEP3.analyze_sentences(sentences)

        self.assertEqual([item["text"] for item in selected], texts)
        self.assertEqual(
            [item["content_type"] for item in analysis],
            ["价格", "价格", "价格", "价格", "价格", "商品细节", "商品细节", "商品细节", "商品细节", "商品细节", "金句"],
        )

    def test_sale_counts_and_together_wording_are_not_prices(self):
        texts = [
            "它是配的一个休闲休闲来给我拿一下",
            "你看这种衣服外套卖了三套",
            "卖三十套都不为过",
            "这波给一块戴上前33单",
            "119这个裙子是不是有点狗",
        ]
        sentences = [
            {"text": text, "start": index * 2000, "end": index * 2000 + 1500}
            for index, text in enumerate(texts)
        ]
        analysis, selected = STEP3.analyze_sentences(sentences)

        self.assertEqual([item["text"] for item in selected], [texts[4]])
        self.assertTrue(all(item["content_type"] is None for item in analysis[:4]))
        self.assertEqual(analysis[4]["content_type"], "价格")

    def test_step3_keeps_colloquial_product_proof_and_price_chain(self):
        texts = [
            "塞真的是sobeautiful真的是sobeautiful",
            "一场是五十四到五十六",
            "七百八",
            "多张是纯手工的",
            "扣子不对我不发货扣子不对",
            "来九千五的这个一张上上上上",
            "今天直播辛苦大家了",
        ]
        sentences = [
            {"text": text, "start": index * 2000, "end": index * 2000 + 1500}
            for index, text in enumerate(texts)
        ]
        analysis, selected = STEP3.analyze_sentences(sentences)

        self.assertEqual([item["text"] for item in selected], texts[:-1])
        self.assertEqual(analysis[0]["content_type"], "商品讲解")
        self.assertEqual(analysis[1]["content_type"], "商品细节")
        self.assertEqual(analysis[2]["content_type"], "价格")
        self.assertEqual(analysis[3]["content_type"], "商品讲解")
        self.assertEqual(analysis[4]["content_type"], "商品细节")
        self.assertEqual(analysis[5]["content_type"], "价格")
        self.assertIsNone(analysis[6]["content_type"])

    def test_mixed_address_quality_sentence_keeps_only_quality_suffix(self):
        words = []
        cursor = 0
        for text in "我们呢 是 南沙港的 中简城 唯一正版渠道 上很漂亮".split():
            words.append({"text": text, "start": cursor, "end": cursor + 400})
            cursor += 400
        sentences = [STEP3._sentence(words, 0, len(words))]

        _analysis, selected = STEP3.analyze_sentences(sentences)

        self.assertEqual([item["text"] for item in selected], ["唯一正版渠道上很漂亮"])

    def test_result_keeps_full_transcript_and_filtered_selection(self):
        words = [{"text": "好", "start": 0, "end": 1200}]
        sentences = [
            {"text": "面料很好", "start": 0, "end": 1200},
            {"text": "99元", "start": 1300, "end": 2600},
        ]
        result = STEP3.build_result(words, sentences, "zh", "test")
        self.assertEqual(len(result["sentences"]), 2)
        self.assertEqual(len(result["selection_sentences"]), 2)
        self.assertEqual(
            [item["text"] for item in result["selection_sentences"]],
            ["面料很好", "99元"],
        )

    def test_normalized_asr_source_keeps_soft_filtered_sentences(self):
        result = {
            "sentences": [
                {"text": "product detail", "start": 0, "end": 2000},
                {"text": "soft filtered CTA", "start": 2100, "end": 4200},
            ],
            "selection_sentences": [
                {"text": "product detail", "start": 0, "end": 2000},
            ],
        }

        normalized = STEP3.build_normalized_asr_source(result)

        self.assertEqual(normalized["sentences"], result["sentences"])
        self.assertEqual(
            normalized["selection_sentences"], result["selection_sentences"]
        )

    def test_mixed_cta_is_split_and_dependent_closer_is_merged(self):
        texts = [
            "260", "上车", "我觉得", "世界", "每一秒", "都在", "变化",
            "潮起潮落", "当你", "看懂了", "我这边", "卖什么", "你自然", "知道",
        ]
        words = []
        cursor = 0
        for text in texts:
            words.append({"text": text, "start": cursor, "end": cursor + 500, "confidence": 0.9})
            cursor += 500
        initial = [
            STEP3._sentence(words, 0, 7),
            STEP3._sentence(words, 7, 10),
            STEP3._sentence(words, 10, 14),
        ]
        repaired, changes = STEP3._repair_mixed_semantic_sentences(words, initial)
        self.assertEqual(
            [item["text"] for item in repaired],
            [
                "260上车",
                "我觉得世界每一秒都在变化",
                "潮起潮落当你看懂了我这边卖什么你自然知道",
            ],
        )
        self.assertEqual(
            [item["action"] for item in changes],
            ["split_after_cta", "merge_dependent_clause"],
        )

    def test_commercial_claims_force_audio_verification_even_at_high_confidence(self):
        self.assertTrue(STEP3._needs_claim_audio_verification("这衣长56"))
        self.assertTrue(STEP3._needs_claim_audio_verification("南沙港中检仓"))
        self.assertTrue(STEP3._needs_claim_audio_verification("260上车一号链接"))
        self.assertFalse(STEP3._needs_claim_audio_verification("今天心情不错"))

    def test_paired_experience_recovers_best_occurrence_and_full_phrase_window(self):
        sentences = [
            {"text": "前面废话", "start": 0, "end": 1500},
            {"text": "他的订单能看到吗", "start": 1500, "end": 3200},
            {"text": "中间废话", "start": 3200, "end": 4600},
            {"text": "一件衣服两三万块钱", "start": 4600, "end": 6100},
            {"text": "百分之三十的南京天", "start": 6100, "end": 8100},
            {"text": "改价一张票给出去就行", "start": 8100, "end": 10400},
            # A duplicate of the short phrase must not be rescued twice.
            {"text": "他的订单能看到吗", "start": 10400, "end": 12100},
        ]
        policy = {
            "audio": {
                "positive": {
                    "phrases": [
                        "他的订单能看到吗",
                        "一件衣服两三万块钱百分之三十的南京天改价一张票给出去就行",
                    ]
                },
                "negative": {"terms": {}},
            }
        }

        analysis, selected = STEP3.analyze_sentences(
            sentences, experience_policy=policy
        )

        self.assertEqual(
            [item["text"] for item in selected],
            [
                "他的订单能看到吗",
                "一件衣服两三万块钱",
                "百分之三十的南京天",
                "改价一张票给出去就行",
            ],
        )
        self.assertTrue(analysis[1]["experience_rescued"])
        self.assertTrue(analysis[3]["experience_evidence"]["rescue"])
        # The revised whitelist deterministically recognizes the explicit
        # “改价” action; it no longer needs historical-experience rescue.
        self.assertEqual(analysis[5]["content_type"], "购买引导")
        self.assertTrue(analysis[6]["skip"])


if __name__ == "__main__":
    unittest.main()
