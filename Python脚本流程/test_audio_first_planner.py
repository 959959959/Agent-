import importlib.util
import unittest
from pathlib import Path

from live_clip_agent.candidate_ranker import (
    _audio_plan_state_score,
    audio_selection_block_reason,
    plan_segments_with_report,
    rank_candidates,
    selection_plan_report,
)
from live_clip_agent.auto_review import review_candidates
from live_clip_agent.analysis_pipeline import (
    _automatic_blocked_audio_fallback,
    _can_relax_to_calibration_review,
    _human_review_candidate_pool,
)
from live_clip_agent.contracts import load_skill
from live_clip_agent.analysis_pipeline import (
    attach_full_audio_pool_evidence,
    apply_full_audio_pool_best_of_category,
    apply_full_audio_pool_best_product_claims,
    build_full_audio_unit_candidates,
)
from live_clip_agent.asr_pipeline import normalize_asr_result


ROOT = Path(__file__).resolve().parent.parent
SKILL_PATH = ROOT / "config" / "skills" / "fashion_live_v1.json"
STEP4_PATH = Path(__file__).resolve().parent / "步骤4-切割排序.py"
SPEC = importlib.util.spec_from_file_location("step4_audio_first", STEP4_PATH)
STEP4 = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(STEP4)


class UnboundedDurationPolicyTests(unittest.TestCase):
    def test_complete_logic_has_no_penalty_above_eight_second_floor(self):
        short = _audio_plan_state_score(
            {"duration_ms": 8_000, "covered": set(), "selected": []},
            set(), 8_000, 8_000, 86_400_000, 12_000, None, True,
        )
        long = _audio_plan_state_score(
            {"duration_ms": 40_000, "covered": set(), "selected": []},
            set(), 8_000, 8_000, 86_400_000, 12_000, None, True,
        )
        self.assertEqual(short, long)


def candidate(
    candidate_id, start_ms, end_ms, structure, text, *, roles=None,
    context_complete=True, forced_discard=False, product_id=None,
    outfit_group_id=None, review_decision="approve", review_reasons=None,
):
    return {
        "candidate_id": candidate_id,
        "start_ms": start_ms,
        "end_ms": end_ms,
        "duration_ms": end_ms - start_ms,
        "content_score": 0.9,
        "hook_score": 0.9 if "hook" in structure else 0.25,
        "visual_score": 0.9,
        "structure": structure,
        "roles": roles or [],
        "categories": structure,
        "sentences": [{}],
        "auto_review": {"status": "approved"},
        "multimodal_review": {
            "status": "reviewed",
            "decision": review_decision,
            "confidence": 0.9,
            "reasons": review_reasons or [],
        },
        "context_complete": context_complete,
        "selection_forced_discard": forced_discard,
        "product_id": product_id,
        "outfit_group_id": outfit_group_id,
        "text": text,
    }


class AudioFirstPlannerTests(unittest.TestCase):
    def setUp(self):
        self.skill = load_skill(SKILL_PATH)

    def test_selects_every_required_category_that_exists_in_source(self):
        ranked = [
            candidate("product", 0, 10_000, ["product_demo"], "面料和版型细节"),
            candidate("quote", 20_000, 26_000, ["quote"], "这套穿上特别显精神"),
            candidate("price", 30_000, 34_000, ["price_cta"], "到手199元"),
            candidate("cta", 35_000, 39_000, ["price_cta"], "喜欢就点链接"),
        ]

        segments, report = plan_segments_with_report(ranked, self.skill)

        self.assertEqual([item["candidate_id"] for item in segments], ["product", "quote", "price"])
        self.assertEqual(
            [item["audio_content_kind"] for item in segments],
            ["product_detail", "quote", "price"],
        )
        self.assertEqual(report["actual_duration_ms"], 20_000)
        self.assertEqual(report["duration_decision"], "pass")
        self.assertFalse(report["within_target_range"])

    def test_complete_late_hook_is_moved_only_in_final_timeline(self):
        ranked = [
            candidate("product", 0, 8_000, ["product_demo"], "先讲清楚衣服面料"),
            candidate(
                "late-hook", 20_000, 26_000, ["hook"], "这一套真的特别显瘦",
                roles=["hook"], context_complete=True,
            ),
        ]

        segments, _report = plan_segments_with_report(ranked, self.skill)

        self.assertEqual([item["candidate_id"] for item in segments], ["product", "late-hook"])
        self.assertTrue(segments[1]["move_to_front"])
        ordered = STEP4.apply_audio_first_timeline_order(segments, self.skill)
        self.assertEqual([item["candidate_id"] for item in ordered], ["late-hook", "product"])
        self.assertTrue(ordered[0]["hook_moved_to_front"])

    def test_final_timeline_uses_story_categories_then_source_time(self):
        segments = [
            candidate("price", 1_000, 2_000, ["price_cta"], "到手199元"),
            candidate("quote-late", 8_000, 9_000, ["quote"], "喜欢就是最好的选择"),
            candidate("product-late", 6_000, 7_000, ["product_demo"], "再看袖口走线"),
            candidate("pain", 4_000, 5_000, ["pain"], "普通版型容易显胖"),
            candidate("hook", 10_000, 11_000, ["hook"], "这一套真的特别显瘦", roles=["hook"]),
            candidate("product-early", 2_000, 3_000, ["product_demo"], "先看面料"),
        ]

        ordered = STEP4.apply_audio_first_timeline_order(segments, self.skill)

        self.assertEqual(
            [item["candidate_id"] for item in ordered],
            ["hook", "pain", "quote-late", "product-early", "product-late", "price"],
        )
        self.assertEqual([item["plan_order"] for item in ordered], list(range(6)))

    def test_boundary_expansion_refreshes_stale_category_from_step3(self):
        segments = [{
            "candidate_id": "stale-product",
            "category": "展示衣服",
            "category_id": "product_demo",
            "structure": ["product_demo"],
            "audio_content_kind": "product_detail",
            "source": "asr",
            "src_start_ms": 48_840,
            "src_end_ms": 55_380,
            "src_dur_ms": 6_540,
        }]
        analysis = [
            {"start": 48_840, "end": 50_200, "content_type": ""},
            {"start": 50_200, "end": 52_800, "content_type": "价格"},
            {"start": 52_800, "end": 55_380, "content_type": "价格"},
        ]

        result = STEP4.reclassify_expanded_segments_from_step3(segments, analysis)

        self.assertEqual(result[0]["category_id"], "price_cta")
        self.assertEqual(result[0]["category"], "价格")
        self.assertEqual(result[0]["audio_content_kind"], "price")

    def test_price_without_explicit_sales_anchor_is_removed_globally(self):
        segments = [{
            "category": "价格", "category_id": "price_cta",
            "structure": ["price_cta"], "audio_content_kind": "price",
            "source": "asr", "src_start_ms": 48_840,
            "src_end_ms": 55_380, "src_dur_ms": 6_540,
            "text": "那个没抢完说是给你们开五百多",
        }]
        analysis = [
            {"start": 50_200, "end": 52_800, "content_type": "价格", "text": "那个搞这个我也不开五百多"},
            {"start": 52_800, "end": 55_380, "content_type": "价格", "text": "说是给你们开五百多"},
        ]

        kept, dropped = STEP4.clean_price_cta_starts_from_step3(segments, analysis)

        self.assertEqual(kept, [])
        self.assertEqual(len(dropped), 1)

    def test_price_is_trimmed_to_first_explicit_sales_anchor(self):
        segments = [{
            "category": "价格", "category_id": "price_cta",
            "structure": ["price_cta"], "audio_content_kind": "price",
            "source": "asr", "src_start_ms": 50_200,
            "src_end_ms": 59_820, "src_dur_ms": 9_620,
            "text": "前置残话后开始改价",
        }]
        analysis = [
            {"start": 50_200, "end": 55_380, "content_type": "价格", "text": "那个搞这个说是开五百多"},
            {"start": 55_380, "end": 59_820, "content_type": "价格", "text": "现在改价到两百块钱"},
        ]

        kept, dropped = STEP4.clean_price_cta_starts_from_step3(segments, analysis)

        self.assertEqual(dropped, [])
        self.assertEqual(kept[0]["src_start_ms"], 55_380)
        self.assertEqual(kept[0]["text"], "现在改价到两百块钱")

    def test_product_target_reports_shortfall_without_raw_step3_topup(self):
        segments = [{
            "category": "展示衣服", "category_id": "product_demo",
            "structure": ["product_demo"], "audio_content_kind": "product_detail",
            "source": "asr", "src_start_ms": 31_440,
            "src_end_ms": 36_240, "src_dur_ms": 4_800,
            "text": "这件衣服的面料和工艺",
            "audio_boundary_review": {
                "clean": True, "semantic_complete": True,
                "final_word_acoustically_complete": True,
                "starts_mid_sentence": False, "ends_mid_sentence": False,
            },
        }]

        result, shortfall_ms = STEP4.audit_clean_product_detail_target(
            segments, self.skill
        )

        self.assertEqual(len(result), 1)
        self.assertEqual(shortfall_ms, 3_200)
        self.assertEqual(result[0]["clean_product_detail_ms"], 4_800)
        self.assertEqual(result[0]["product_detail_target_shortfall_ms"], 3_200)

    def test_clearance_language_overrides_product_detail_label(self):
        row = {"content_type": "商品细节", "text": "这批现在就是清货价"}

        self.assertEqual(STEP4._effective_step3_content_type(row), "价格")
        result = STEP4.reclassify_expanded_segments_from_step3([{
            "category": "展示衣服", "category_id": "product_demo",
            "structure": ["product_demo"], "audio_content_kind": "product_detail",
            "source": "asr", "src_start_ms": 42_500,
            "src_end_ms": 44_300, "src_dur_ms": 1_800,
        }], [{**row, "start": 42_500, "end": 44_300}])
        self.assertEqual(result[0]["category_id"], "price_cta")

    def test_all_step3_product_rows_are_added_only_as_review_reserves(self):
        initial = [{
            "candidate_id": "selected", "category_id": "product_demo",
            "structure": ["product_demo"], "audio_content_kind": "product_detail",
            "src_start_ms": 31_440, "src_end_ms": 36_240,
            "src_dur_ms": 4_800, "source": "asr",
        }]
        analysis = [
            {"start": 31_440, "end": 34_760, "skip": False,
             "content_type": "商品细节", "text": "已经覆盖"},
            {"start": 42_500, "end": 44_300, "skip": False,
             "content_type": "商品细节", "text": "现在清货价"},
            {"start": 61_960, "end": 64_200, "skip": False,
             "content_type": "商品细节", "text": "能看到这种质感吗"},
        ]

        result, added = STEP4.add_step3_product_review_reserves(
            initial, analysis, self.skill
        )

        self.assertEqual(len(added), 1)
        self.assertEqual(added[0]["src_start_ms"], 61_960)
        self.assertTrue(added[0]["step3_product_review_reserve"])
        self.assertNotIn("audio_boundary_review", added[0])
        self.assertEqual(len(result), 2)

    def test_full_audio_review_overrides_step3_filter_before_selection(self):
        sentences = [{
            "start": 38_320, "end": 40_780,
            "text": "不要拿我们跟那种几十块的路边摊",
            "content_type": "", "step3_recommended": False,
            "selection_forced_discard": False,
        }]
        reviews = [{
            "unit_id": "38320_40780",
            "transcript": "不要拿我们跟那种几十块的路边摊",
            "category_id": "quote", "valid_speech": True,
            "information_density": 8,
            "start_complete": True, "end_complete": False,
            "final_word_complete": False,
        }]

        result = STEP4.apply_full_audio_pool_reviews(sentences, reviews)

        self.assertEqual(result[0]["content_type"], "金句")
        self.assertTrue(result[0]["step3_recommended"])
        self.assertFalse(result[0]["selection_forced_discard"])
        self.assertTrue(result[0]["audio_pool_boundary_needs_repair"])

    def test_full_audio_story_policy_keeps_quality_conclusion_with_product(self):
        sentences = [
            {"start": 31_440, "end": 34_760, "text": "这件苎麻能看到工艺"},
            {"start": 34_760, "end": 36_240, "text": "这是我们做奢品的品质"},
        ]
        reviews = [
            {"unit_id": "31440_34760", "transcript": "这件苎麻能看到工艺",
             "category_id": "product_demo", "valid_speech": True,
             "information_density": 9},
            {"unit_id": "34760_36240", "transcript": "这是我们做奢品的品质",
             "category_id": "quote", "valid_speech": True,
             "information_density": 8},
        ]

        result = STEP4.apply_full_audio_pool_reviews(sentences, reviews)

        self.assertEqual([item["content_type"] for item in result], ["商品细节", "商品细节"])
        self.assertTrue(
            result[1]["full_audio_pool_review"]["category_normalized_by_story_policy"]
        )

    def test_full_audio_story_policy_forces_monetary_quote_into_price_pool(self):
        result = STEP4.apply_full_audio_pool_reviews(
            [{"start": 64_200, "end": 66_120, "text": "均价都是三千"}],
            [{"unit_id": "64200_66120", "transcript": "均价都是三千",
              "category_id": "quote", "valid_speech": True,
              "information_density": 7}],
        )

        self.assertEqual(result[0]["content_type"], "价格")
        self.assertEqual(result[0]["full_audio_pool_review"]["category_id"], "price_cta")

    def test_comparative_price_phrase_remains_a_quote(self):
        result = STEP4.apply_full_audio_pool_reviews(
            [{"start": 38_320, "end": 40_780,
              "text": "不要拿我们跟几十块的路边摊对比"}],
            [{"unit_id": "38320_40780",
              "transcript": "不要拿我们跟几十块的路边摊对比",
              "category_id": "quote", "valid_speech": True,
              "information_density": 8}],
        )

        self.assertEqual(result[0]["content_type"], "金句")
        self.assertEqual(result[0]["full_audio_pool_review"]["category_id"], "quote")

    def test_full_audio_pool_builds_independent_semantic_unit_candidates(self):
        sentences = [
            {"sentence_id": "a", "start_ms": 36_240, "end_ms": 38_320,
             "text": "均价三千到三万", "full_audio_pool_review": {
                 "approved_for_selection_pool": True, "category_id": "price_cta",
                 "transcript": "均价三千到三万", "information_density": 9}},
            {"sentence_id": "b", "start_ms": 38_320, "end_ms": 40_780,
             "text": "不要跟路边摊对比", "full_audio_pool_review": {
                 "approved_for_selection_pool": True, "category_id": "quote",
                 "transcript": "不要跟路边摊对比", "information_density": 8}},
        ]

        result = build_full_audio_unit_candidates(sentences, self.skill)

        self.assertEqual(len(result), 2)
        self.assertEqual([item["structure"] for item in result], [["price_cta"], ["quote"]])
        self.assertEqual([(item["start_ms"], item["end_ms"]) for item in result], [
            (36_240, 38_320), (38_320, 40_780),
        ])

    def test_cross_category_review_parts_split_on_exact_word_timestamps(self):
        words = [
            {"text": "能看到", "start": 61_960, "end": 62_500},
            {"text": "质感吗", "start": 62_500, "end": 64_200},
            {"text": "均价", "start": 64_200, "end": 64_700},
            {"text": "三千", "start": 64_700, "end": 66_120},
        ]
        sentences = [{
            "start": 61_960, "end": 66_120, "text": "能看到质感吗均价三千",
            "words": words,
        }]
        reviews = [{
            "unit_id": "61960_66120", "valid_speech": True,
            "category_id": "product_demo", "information_density": 8,
            "parts": [
                {"start_word_index": 0, "end_word_index": 1,
                 "transcript": "能看到质感吗", "category_id": "product_demo",
                 "valid_speech": True, "information_density": 8},
                {"start_word_index": 2, "end_word_index": 3,
                 "transcript": "均价三千", "category_id": "price_cta",
                 "valid_speech": True, "information_density": 9},
            ],
        }]

        result = STEP4.apply_full_audio_pool_reviews(sentences, reviews)

        self.assertEqual([(item["start"], item["end"]) for item in result], [
            (61_960, 64_200), (64_200, 66_120),
        ])
        self.assertEqual([item["content_type"] for item in result], ["商品细节", "价格"])
        self.assertTrue(all(item["cross_category_split"] for item in result))

    def test_classification_review_corrects_direct_price_mislabeled_as_hook(self):
        category, evidence = STEP4._classification_review_category(
            "这个是要一千到一千五", "hook"
        )

        self.assertEqual(category, "price_cta")
        self.assertTrue(evidence["corrected"])

    def test_classification_review_recovers_zhuma_asr_homophone_as_product(self):
        category, evidence = STEP4._classification_review_category(
            "像这个是一个订单百分百的住吗", "quote"
        )

        self.assertEqual(category, "product_demo")
        self.assertTrue(evidence["corrected"])

    def test_duplicate_zhuma_claim_keeps_richer_product_explanation(self):
        segments = [
            {"candidate_id": "short", "category_id": "product_demo",
             "structure": ["product_demo"], "text": "百分百的住吗",
             "src_dur_ms": 2500, "audio_pool_information_density": 8,
             "full_audio_pool_reviews": [{"start_complete": True,
                                            "end_complete": True,
                                            "final_word_complete": True}]},
            {"candidate_id": "rich", "category_id": "product_demo",
             "structure": ["product_demo"],
             "text": "这件百分百的注码能看到工艺这是奢品的品质",
             "src_dur_ms": 4800, "audio_pool_information_density": 9,
             "full_audio_pool_reviews": [{"start_complete": True,
                                            "end_complete": True,
                                            "final_word_complete": True}]},
        ]

        kept, removed = STEP4.deduplicate_repeated_product_claims(segments)

        self.assertEqual([item["candidate_id"] for item in kept], ["rich"])
        self.assertEqual([item["candidate_id"] for item in removed], ["short"])

    def test_full_candidate_pool_replaces_selected_weak_zhuma_claim(self):
        selected = [{
            "candidate_id": "short", "category_id": "product_demo",
            "structure": ["product_demo"], "text": "百分百的住吗",
            "src_start_ms": 20_940, "src_end_ms": 23_920,
        }]

        def heard(candidate_id, text, start, end, density):
            return {
                "candidate_id": candidate_id, "category_id": "product_demo",
                "structure": ["product_demo"], "text": text,
                "start_ms": start, "end_ms": end, "duration_ms": end - start,
                "full_audio_pool_reviewed": True,
                "full_audio_pool_category_ids": ["product_demo"],
                "audio_pool_information_density": density,
                "full_audio_pool_reviews": [{"start_complete": True,
                                                "end_complete": True,
                                                "final_word_complete": True}],
            }

        ranked = [
            heard("short", "百分百的住吗", 20_940, 23_920, 8),
            heard("rich", "百分百的注码能看到工艺这是奢品的品质",
                  31_440, 36_240, 9),
        ]

        result = apply_full_audio_pool_best_product_claims(selected, ranked)

        self.assertEqual([item["candidate_id"] for item in result], ["rich"])
        self.assertEqual(result[0]["full_audio_pool_best_product_claim"], "material_zhuma")

    def test_full_audio_pool_prefers_richer_clean_hook_over_short_score_edge(self):
        selected = [{
            "candidate_id": "short", "category_id": "hook",
            "structure": ["hook"], "src_start_ms": 46_700,
            "src_end_ms": 48_840,
        }]

        def heard(candidate_id, text, start, end, content_score):
            return {
                "candidate_id": candidate_id, "category_id": "hook",
                "structure": ["hook"], "text": text,
                "start_ms": start, "end_ms": end, "duration_ms": end - start,
                "content_score": content_score,
                "full_audio_pool_reviewed": True,
                "full_audio_pool_category_ids": ["hook"],
                "audio_pool_information_density": 8,
                "full_audio_pool_reviews": [{"start_complete": True,
                                                "end_complete": True,
                                                "final_word_complete": True}],
            }

        ranked = [
            heard("short", "那个真抢完了", 46_700, 48_840, 0.793),
            heard("rich", "你们看见公屏上说开这么狠都不敢相信了",
                  16_860, 20_940, 0.783),
        ]
        skill = {"categories": [{"id": "hook", "max_count": 1}]}

        result = apply_full_audio_pool_best_of_category(selected, ranked, skill)

        self.assertEqual([item["candidate_id"] for item in result], ["rich"])

    def test_final_listened_edge_removes_repeated_hook_tail_and_next_utterance(self):
        segments = [{
            "candidate_id": "hook", "category_id": "hook",
            "full_audio_pool_reviewed": True,
            "full_audio_pool_original_range_ms": [46_700, 48_840],
            "src_start_ms": 46_700, "src_end_ms": 48_840,
            "src_dur_ms": 2_140,
            "audio_boundary_review": {
                "clean": True, "clean_src_end_ms": 48_500,
                "best_ending_text": "那个真抢完了",
            },
        }]
        words = [
            {"text": "一千", "start_ms": 46_700, "end_ms": 47_140},
            {"text": "那个", "start_ms": 47_140, "end_ms": 47_420},
            {"text": "真", "start_ms": 47_420, "end_ms": 47_680},
            {"text": "抢", "start_ms": 47_680, "end_ms": 47_980},
            {"text": "完了", "start_ms": 47_980, "end_ms": 48_100},
            {"text": "那个", "start_ms": 48_100, "end_ms": 48_500},
            {"text": "抢完了", "start_ms": 48_500, "end_ms": 48_840},
        ]

        result = STEP4.enforce_final_listened_unit_edges(segments, words)

        self.assertEqual(result[0]["src_end_ms"], 48_100)
        self.assertTrue(result[0]["next_utterance_guard_applied"])

    def test_final_listened_edge_removes_price_greeting_residue(self):
        segments = [{
            "category_id": "price_cta", "full_audio_pool_reviewed": True,
            "full_audio_pool_original_range_ms": [55_380, 58_880],
            "src_start_ms": 55_380, "src_end_ms": 58_940,
            "src_dur_ms": 3_560,
        }]
        words = [
            {"text": "姐", "start_ms": 55_380, "end_ms": 55_540},
            {"text": "们", "start_ms": 55_540, "end_ms": 55_600},
            {"text": "这个", "start_ms": 55_600, "end_ms": 55_980},
            {"text": "来", "start_ms": 55_980, "end_ms": 56_120},
            {"text": "改", "start_ms": 56_120, "end_ms": 56_300},
            {"text": "价", "start_ms": 56_300, "end_ms": 56_460},
            {"text": "了", "start_ms": 58_780, "end_ms": 58_880},
            {"text": "再", "start_ms": 58_880, "end_ms": 59_160},
        ]

        result = STEP4.enforce_final_listened_unit_edges(segments, words)

        self.assertEqual((result[0]["src_start_ms"], result[0]["src_end_ms"]),
                         (55_600, 58_880))
        self.assertTrue(result[0]["text"].startswith("这个来改价"))

    def test_final_listened_edge_removes_orphaned_quote_leading_shi(self):
        segments = [{
            "category_id": "quote", "full_audio_pool_reviewed": True,
            "full_audio_pool_original_range_ms": [6_320, 9_920],
            "src_start_ms": 6_320, "src_end_ms": 9_920,
            "src_dur_ms": 3_600,
        }]
        words = [
            {"text": "是", "start_ms": 6_320, "end_ms": 6_520},
            {"text": "当", "start_ms": 6_520, "end_ms": 6_740},
            {"text": "时", "start_ms": 6_740, "end_ms": 6_920},
            {"text": "订单", "start_ms": 9_600, "end_ms": 9_920},
        ]

        result = STEP4.enforce_final_listened_unit_edges(segments, words)

        self.assertEqual(result[0]["src_start_ms"], 6_520)
        self.assertTrue(result[0]["text"].startswith("当时"))

    def test_deterministic_split_separates_price_from_brand_quote(self):
        words = [
            {"text": "我们的", "start": 36_240, "end": 36_600},
            {"text": "均价", "start": 36_600, "end": 37_000},
            {"text": "三千到三万", "start": 37_000, "end": 38_320},
            {"text": "不要拿我们跟", "start": 38_320, "end": 39_000},
            {"text": "几十块的路边摊对比", "start": 39_000, "end": 40_780},
        ]
        sentences = [{"start": 36_240, "end": 40_780,
                      "text": "我们的均价三千到三万不要拿我们跟路边摊对比",
                      "words": words}]
        reviews = [{
            "unit_id": "36240_40780", "category_id": "price_cta",
            "valid_speech": True, "information_density": 9,
            "parts": [{"start_word_index": 0, "end_word_index": 4,
                       "transcript": "我们的均价三千到三万不要拿我们跟路边摊对比",
                       "category_id": "price_cta", "valid_speech": True,
                       "information_density": 9}],
        }]

        result = STEP4.apply_full_audio_pool_reviews(sentences, reviews)

        self.assertEqual([item["content_type"] for item in result], ["价格", "金句"])
        self.assertEqual([(item["start"], item["end"]) for item in result], [
            (36_240, 38_320), (38_320, 40_780),
        ])

    def test_deterministic_split_still_runs_when_model_part_coverage_is_incomplete(self):
        words = [
            {"text": "订单", "start": 20_940, "end": 22_220},
            {"text": "百分百", "start": 22_220, "end": 23_920},
            {"text": "姐们你们信不信", "start": 23_920, "end": 25_280},
            {"text": "信不信", "start": 25_280, "end": 25_880},
        ]
        raw = {"start": 20_940, "end": 25_880, "words": words}
        review = {
            "unit_id": "20940_25880", "category_id": "price_cta",
            "parts": [{"start_word_index": 0, "end_word_index": 2,
                       "category_id": "price_cta"}],
        }

        result = STEP4._review_parts_for_sentence(raw, review)

        self.assertEqual([(item["start_ms"], item["end_ms"]) for item in result], [
            (20_940, 23_920), (23_920, 25_880),
        ])
        self.assertEqual(result[1]["category_id"], "discard")

    def test_deterministic_split_removes_dangling_hook_lead_in(self):
        words = [
            {"text": "一点", "start": 16_160, "end": 16_380},
            {"text": "但", "start": 16_380, "end": 16_860},
            {"text": "你们看见", "start": 16_860, "end": 17_540},
            {"text": "公屏上说开这么狠都不敢相信了",
             "start": 17_540, "end": 20_940},
        ]
        sentences = [{"start": 16_160, "end": 20_940,
                      "text": "一点但你们看见公屏上说开这么狠都不敢相信了",
                      "words": words}]
        reviews = [{
            "unit_id": "16160_20940", "category_id": "hook",
            "valid_speech": True, "information_density": 8,
        }]

        result = STEP4.apply_full_audio_pool_reviews(sentences, reviews)
        approved = [item for item in result if not item.get("selection_forced_discard")]

        self.assertEqual(len(approved), 1)
        self.assertEqual((approved[0]["start"], approved[0]["end"]),
                         (16_860, 20_940))
        self.assertEqual(approved[0]["content_type"], "爆点")

    def test_boundary_reclassification_preserves_full_audio_verified_category(self):
        segments = [{
            "source": "asr", "src_start_ms": 20_940, "src_end_ms": 23_920,
            "category_id": "quote", "structure": ["quote"],
            "full_audio_pool_reviewed": True,
        }]
        analysis = [{
            "start": 20_940, "end": 25_880, "content_type": "商品细节",
        }]

        result = STEP4.reclassify_expanded_segments_from_step3(segments, analysis)

        self.assertEqual(result[0]["category_id"], "quote")
        self.assertNotIn("step3_category_reclassified_after_boundary", result[0])

    def test_price_proposal_without_price_evidence_is_corrected_to_order_quote(self):
        category, evidence = STEP4._classification_review_category(
            "这个是发往米兰的订单", "price_cta"
        )

        self.assertEqual(category, "quote")
        self.assertTrue(evidence["corrected"])

    def test_full_audio_pool_prefers_clean_rich_quote_and_concrete_price(self):
        selected = [
            {"candidate_id": "weak-quote", "category_id": "quote",
             "structure": ["quote"], "src_start_ms": 4_520,
             "src_end_ms": 8_520, "src_dur_ms": 4_000},
            {"candidate_id": "generic-cta", "category_id": "price_cta",
             "structure": ["price_cta"], "src_start_ms": 40_780,
             "src_end_ms": 42_500, "src_dur_ms": 1_720},
        ]

        def heard(candidate_id, category_id, start, end, text, density, clean=True):
            return {
                "candidate_id": candidate_id, "category_id": category_id,
                "structure": [category_id], "start_ms": start, "end_ms": end,
                "duration_ms": end - start, "text": text,
                "full_audio_pool_reviewed": True,
                "full_audio_pool_category_ids": [category_id],
                "audio_pool_information_density": density,
                "full_audio_pool_reviews": [{
                    "start_complete": clean, "end_complete": clean,
                    "final_word_complete": clean,
                }],
            }

        ranked = [
            heard("weak-quote", "quote", 4_520, 8_520, "米兰订单", 6),
            heard("rich-quote", "quote", 38_320, 40_780,
                  "不要拿我们跟几十块路边摊对比", 8),
            heard("generic-cta", "price_cta", 40_780, 42_500,
                  "下链接了", 10),
            heard("concrete-price", "price_cta", 55_380, 59_820,
                  "改价到两百来块钱", 9),
        ]

        result = apply_full_audio_pool_best_of_category(selected, ranked, self.skill)

        self.assertIn("rich-quote", [item["candidate_id"] for item in result])
        self.assertIn("concrete-price", [item["candidate_id"] for item in result])
        self.assertNotIn("weak-quote", [item["candidate_id"] for item in result])
        self.assertNotIn("generic-cta", [item["candidate_id"] for item in result])

    def test_heard_audio_density_is_propagated_to_candidate_ranking(self):
        candidates = [{
            "candidate_id": "quote", "sentences": [{
                "full_audio_pool_review": {
                    "approved_for_selection_pool": True,
                    "information_density": 8,
                    "start_complete": True, "end_complete": True,
                    "final_word_complete": True,
                }
            }],
        }]

        result = attach_full_audio_pool_evidence(candidates)

        self.assertTrue(result[0]["full_audio_pool_reviewed"])
        self.assertEqual(result[0]["audio_pool_information_density"], 8)

    def test_full_audio_pool_rejects_cross_category_candidate_merge(self):
        candidates = [{
            "candidate_id": "legacy-wide-window",
            "sentences": [
                {"full_audio_pool_review": {
                    "approved_for_selection_pool": True,
                    "category_id": "product_demo",
                    "information_density": 9,
                }},
                {"full_audio_pool_review": {
                    "approved_for_selection_pool": True,
                    "category_id": "quote",
                    "information_density": 8,
                }},
            ],
        }]

        result = attach_full_audio_pool_evidence(candidates)

        self.assertTrue(result[0]["hard_reject"])
        self.assertIn("full_audio_cross_category_merge", result[0]["risk_flags"])

    def test_full_audio_pool_category_overrides_legacy_candidate_label(self):
        candidates = [{
            "candidate_id": "heard-product",
            "category_id": "quote",
            "structure": ["quote"],
            "sentences": [{"full_audio_pool_review": {
                "approved_for_selection_pool": True,
                "category_id": "product_demo",
                "information_density": 9,
                "start_complete": True,
                "end_complete": True,
                "final_word_complete": True,
            }}],
        }]

        result = attach_full_audio_pool_evidence(candidates)

        self.assertEqual(result[0]["category_id"], "product_demo")
        self.assertEqual(result[0]["structure"], ["product_demo"])

    def test_asr_normalization_preserves_full_audio_pool_units(self):
        raw = {
            "sentences": [{
                "start": 1_000,
                "end": 2_000,
                "text": "这是面料细节",
                "content_type": "商品细节",
                "full_audio_pool_review": {
                    "approved_for_selection_pool": True,
                    "category_id": "product_demo",
                    "information_density": 9,
                },
                "audio_pool_information_density": 9,
                "step4_full_audio_pool_approved": True,
            }],
            "words": [],
        }

        result = normalize_asr_result(raw)

        sentence = result["sentences"][0]
        self.assertEqual(
            sentence["full_audio_pool_review"]["category_id"], "product_demo"
        )
        self.assertEqual(sentence["audio_pool_information_density"], 9)
        self.assertTrue(sentence["step4_full_audio_pool_approved"])

    def test_step3_address_false_positive_is_not_a_hard_audio_barrier(self):
        self.assertFalse(STEP4._analysis_is_hard_discard({
            "skip_reasons": ["地址或物流信息"],
            "text": "不要拿我们跟几十块的路边摊",
        }))

    def test_semantic_audio_polish_does_not_merge_different_category_pools(self):
        segments = [
            {"candidate_id": "product", "source": "asr",
             "category_id": "product_demo", "structure": ["product_demo"],
             "src_start_ms": 31_440, "src_end_ms": 36_240, "src_dur_ms": 4_800},
            {"candidate_id": "price", "source": "asr",
             "category_id": "price_cta", "structure": ["price_cta"],
             "src_start_ms": 36_240, "src_end_ms": 38_320, "src_dur_ms": 2_080},
        ]

        result = STEP4.polish_semantic_audio_ranges(segments, [], [], 66_177)

        self.assertEqual([item["candidate_id"] for item in result], ["product", "price"])

    def test_listened_clean_unit_boundary_cannot_expand_into_next_category(self):
        segments = [{
            "candidate_id": "quote", "src_start_ms": 38_320,
            "src_end_ms": 42_500, "src_dur_ms": 4_180,
            "full_audio_pool_reviewed": True,
            "full_audio_pool_original_range_ms": [38_320, 40_780],
            "full_audio_pool_reviews": [{
                "start_complete": True, "end_complete": True,
                "final_word_complete": True,
            }],
            "audio_boundary_review": {"clean": True, "clean_src_end_ms": 42_500},
        }]

        result = STEP4.restore_listened_clean_unit_boundaries(segments, 66_177)

        self.assertEqual(result[0]["src_end_ms"], 40_780)
        self.assertTrue(
            result[0]["audio_boundary_review"]["full_audio_unit_boundary_restored"]
        )

    def test_eight_second_or_longer_plan_passes_without_filler(self):
        segments, report = plan_segments_with_report([
            candidate("product", 0, 10_000, ["product_demo"], "只有十秒有效商品讲解"),
            candidate(
                "discarded", 10_000, 16_000, ["quote"], "谢谢大家点点关注",
                forced_discard=True,
            ),
        ], self.skill)

        self.assertEqual([item["candidate_id"] for item in segments], ["product"])
        self.assertEqual(report["actual_duration_ms"], 10_000)
        self.assertEqual(report["duration_decision"], "pass")

    def test_mistranscribed_audio_cannot_be_selected_as_opening(self):
        segments, report = plan_segments_with_report([
            candidate(
                "bad-hook", 0, 8_000, ["product_demo"], "闲聊和错误转写",
                roles=["hook"], review_decision="needs_human_review",
                review_reasons=["subtitle_incorrect"],
            ),
            candidate(
                "valid-detail", 10_000, 18_000, ["product_demo"],
                "这件上衣的肩线和面料很显瘦",
            ),
        ], self.skill)

        self.assertEqual([item["candidate_id"] for item in segments], ["valid-detail"])
        self.assertEqual(report["actual_duration_ms"], 8_000)

    def test_calibration_can_retain_blocked_audio_for_human_review(self):
        review_skill = {**self.skill, "selection": {
            **self.skill["selection"],
            "allow_blocked_audio_for_human_review": True,
        }}
        segments, report = plan_segments_with_report([
            candidate(
                "blocked", 0, 8_000, ["product_demo"], "鍙兘琚鎷掔粷",
                roles=["hook"], review_decision="needs_human_review",
                review_reasons=["asr_incorrect"],
            ),
        ], review_skill)

        self.assertEqual([item["candidate_id"] for item in segments], ["blocked"])
        self.assertEqual(audio_selection_block_reason(segments[0], {}), "asr_incorrect")
        self.assertEqual(report["actual_duration_ms"], 8_000)

    def test_automatic_mode_downgrades_blocked_audio_to_best_effort_plan(self):
        automatic_skill = {
            **self.skill,
            "review_policy": {
                **(self.skill.get("review_policy") or {}),
                "mode": "automatic",
            },
        }
        ranked = review_candidates(
            rank_candidates([
                candidate(
                    "uncertain-subtitle", 0, 8_000, ["product_demo"],
                    "字幕可能不准但仍然是可用商品讲解",
                    review_decision="needs_human_review",
                    review_reasons=["subtitle_incorrect"],
                ),
            ], automatic_skill),
            automatic_skill,
        )
        blocked = [
            (item["candidate_id"], reason)
            for item in ranked
            if (reason := audio_selection_block_reason(item, automatic_skill.get("feedback_calibration")))
        ]

        segments, report, fallback = _automatic_blocked_audio_fallback(
            ranked,
            blocked,
            automatic_skill,
            None,
        )

        self.assertEqual([item["candidate_id"] for item in segments], ["uncertain-subtitle"])
        self.assertEqual(fallback["type"], "blocked_audio_to_automatic_continue")
        self.assertFalse(fallback["automatic_continue_forbidden"])
        self.assertIn("subtitle_incorrect", fallback["reasons"])
        self.assertEqual(report["selection_fallback"], fallback)

    def test_calibration_composes_split_required_units_after_model_uncertainty(self):
        edit_spec = {
            "intent": {
                "must_preserve": ["product_demo", "price_cta"],
                "must_avoid": [],
            },
            "output": {"requested_count": None},
        }
        raw = [
            candidate(
                "product", 0, 9_000, ["product_demo"], "这件衣服的面料和版型细节",
                review_decision="needs_human_review",
                review_reasons=["subtitle_incorrect"],
            ),
            candidate(
                "price", 20_000, 26_000, ["price_cta"], "今天到手二百元，喜欢就上车",
                review_decision="needs_human_review",
                review_reasons=["subtitle_incorrect"],
            ),
        ]
        ranked = review_candidates(
            rank_candidates(raw, self.skill, edit_spec),
            self.skill,
            edit_spec,
        )

        blocked_segments, _ = plan_segments_with_report(ranked, self.skill, edit_spec)
        review_skill = {**self.skill, "selection": {
            **self.skill["selection"],
            "allow_blocked_audio_for_human_review": True,
        }}
        review_segments, report = plan_segments_with_report(ranked, review_skill, edit_spec)

        self.assertEqual(blocked_segments, [])
        self.assertTrue(all(not item["hard_reject"] for item in ranked))
        self.assertEqual(
            [item["candidate_id"] for item in review_segments],
            ["product", "price"],
        )
        self.assertEqual(report["duration_decision"], "pass")

    def test_repeated_human_confirmation_downgrades_model_false_positive(self):
        item = candidate(
            "blocked", 0, 8_000, ["product_demo"], "宸叉湁浜哄伐纭",
            review_decision="needs_human_review", review_reasons=["asr_incorrect"],
        )
        self.assertEqual(
            audio_selection_block_reason(
                item,
                {"model_false_positive_counts": {"asr_incorrect": 3}},
            ),
            None,
        )

    def test_unapproved_hook_is_not_moved_to_front(self):
        segments, _report = plan_segments_with_report([
            candidate("detail", 0, 8_000, ["product_demo"], "先讲清楚面料"),
            candidate(
                "uncertain-hook", 10_000, 16_000, ["quote"], "可能是钩子",
                roles=["hook"], review_decision="needs_human_review",
            ),
        ], self.skill)

        self.assertEqual([item["candidate_id"] for item in segments], ["detail", "uncertain-hook"])
        self.assertFalse(segments[1].get("move_to_front", False))

    def test_unrelated_known_products_cannot_be_composed(self):
        segments, report = plan_segments_with_report([
            candidate(
                "top", 0, 8_000, ["product_demo"], "这件上衣的版型很利落",
                product_id="top-black",
            ),
            candidate(
                "skirt", 20_000, 26_000, ["quote"], "这条裙子穿起来很优雅",
                product_id="skirt-white",
            ),
        ], self.skill)

        self.assertEqual([item["candidate_id"] for item in segments], ["top"])
        self.assertEqual(report["product_ids"], ["top-black"])
        self.assertEqual(report["output_mode"], "single_product")

    def test_related_products_share_one_outfit_plan(self):
        segments, report = plan_segments_with_report([
            candidate(
                "top", 0, 8_000, ["product_demo"], "上衣肩线很显精神",
                product_id="top-black", outfit_group_id="look-1",
            ),
            candidate(
                "skirt", 20_000, 26_000, ["quote"], "搭这条裙子比例特别好",
                product_id="skirt-white", outfit_group_id="look-1",
            ),
        ], self.skill)

        self.assertEqual([item["candidate_id"] for item in segments], ["top", "skirt"])
        self.assertEqual(report["output_mode"], "outfit_bundle")
        self.assertEqual(report["product_ids"], ["skirt-white", "top-black"])

    def test_outfit_plan_never_exceeds_three_known_products(self):
        ranked = [
            candidate(
                f"item-{index}", index * 5_000, index * 5_000 + 4_500,
                ["product_demo"], f"第{index}件商品完整讲解",
                product_id=f"product-{index}", outfit_group_id="look-1",
            )
            for index in range(4)
        ]

        segments, report = plan_segments_with_report(ranked, self.skill)

        self.assertLessEqual(len(report["product_ids"]), 3)
        self.assertEqual(len(segments), 3)

    def test_step4_topup_never_reintroduces_skipped_or_unclassified_audio(self):
        initial = [{
            "candidate_id": "product", "category": "展示衣服", "category_id": "product_demo",
            "text": "有效商品讲解", "src_start_ms": 0, "src_end_ms": 6_000,
            "src_dur_ms": 6_000, "source": "asr",
        }]
        selected = [
            {"start": 11_000, "end": 15_000, "text": "谢谢关注"},
            {"start": 16_000, "end": 20_000, "text": "到手199元"},
        ]
        analysis = [
            {"start": 11_000, "end": 15_000, "content_type": "闲聊", "skip": False},
            {
                "start": 16_000, "end": 20_000, "content_type": "价格",
                "skip": True, "hard_discard": True,
            },
        ]

        result = STEP4.top_up_with_step3_valid_sentences(
            initial, selected, analysis, 8_000, 1_000,
            content_policy=self.skill["content_policy"], maximum_ms=60_000,
        )

        self.assertEqual([item["candidate_id"] for item in result], ["product"])

    def test_step4_topup_recovers_soft_filtered_sales_speech_to_target(self):
        initial = [{
            "candidate_id": "product", "category": "展示衣服",
            "category_id": "product_demo", "audio_content_kind": "product_detail",
            "text": "看清楚这件衣服", "src_start_ms": 0, "src_end_ms": 4_000,
            "src_dur_ms": 4_000, "source": "asr",
        }]
        sentences = [
            {"start": 10_000, "end": 13_500, "text": "很高级只有十五件"},
            {"start": 14_000, "end": 17_000, "text": "喜欢吗要的扣一"},
        ]
        analysis = [
            {
                "start": item["start"], "end": item["end"],
                "content_type": None, "skip": True, "hard_discard": False,
            }
            for item in sentences
        ]

        result = STEP4.top_up_with_step3_valid_sentences(
            initial, sentences, analysis, 10_000, 1_000,
            content_policy=self.skill["content_policy"], maximum_ms=60_000,
        )

        self.assertGreaterEqual(sum(item["src_dur_ms"] for item in result), 10_000)
        recovered = [item for item in result if item.get("step3_soft_sales_recovery")]
        self.assertEqual(len(recovered), 2)

    def test_duration_topup_uses_only_absolute_minimum(self):
        self.assertEqual(
            STEP4.duration_top_up_goal_ms({
                "duration": {
                    "min_seconds": 8,
                    "max_seconds": 60,
                    "target_range_seconds": {"min": 10, "max": 16},
                }
            }),
            8_000,
        )

    def test_overlong_plan_drops_complete_cta_and_price_before_core_content(self):
        segments = [
            {"candidate_id": "product", "category_id": "product_demo", "audio_content_kind": "product_detail", "src_start_ms": 0, "src_end_ms": 30_000, "src_dur_ms": 30_000},
            {"candidate_id": "quote", "category_id": "quote", "audio_content_kind": "quote", "src_start_ms": 30_000, "src_end_ms": 50_000, "src_dur_ms": 20_000},
            {"candidate_id": "price", "category_id": "price_cta", "audio_content_kind": "price", "src_start_ms": 50_000, "src_end_ms": 62_000, "src_dur_ms": 12_000},
            {"candidate_id": "cta", "category_id": "price_cta", "audio_content_kind": "cta", "src_start_ms": 62_000, "src_end_ms": 70_000, "src_dur_ms": 8_000},
        ]

        kept, removed = STEP4.trim_complete_units_to_maximum(segments, self.skill)

        self.assertEqual([item["candidate_id"] for item in kept], ["product", "quote"])
        self.assertEqual([item["candidate_id"] for item in removed], ["cta", "price"])
        self.assertEqual(sum(item["src_dur_ms"] for item in kept), 50_000)

    def test_selection_report_accepts_null_plan_order_from_model(self):
        segments = [
            {
                "candidate_id": "product",
                "plan_order": None,
                "audio_content_kind": "product_detail",
                "src_start_ms": 10_000,
                "src_end_ms": 18_000,
            },
            {
                "candidate_id": "quote",
                "plan_order": 0,
                "audio_content_kind": "quote",
                "src_start_ms": 20_000,
                "src_end_ms": 26_000,
            },
        ]

        report = selection_plan_report(segments, self.skill)

        self.assertEqual(
            [item["candidate_id"] for item in report["segments"]],
            ["quote", "product"],
        )
        self.assertEqual(report["segments"][1]["plan_order"], 1)

    def test_audio_plan_evidence_accepts_null_plan_order_from_model(self):
        segments = [
            {
                "candidate_id": "product",
                "plan_order": None,
                "audio_content_kind": "product_detail",
                "src_start_ms": 10_000,
                "src_end_ms": 18_000,
            }
        ]

        evidence = STEP4.audio_plan_evidence(segments, self.skill)

        self.assertEqual(evidence["content_units"][0]["plan_order"], 0)

    def test_unverified_audio_reject_remains_available_for_human_review(self):
        uncertain = candidate(
            "uncertain", 0, 5_000, ["product_demo"], "闊抽闇€瑕佷汉宸ュ鏍?",
            review_decision="reject", review_reasons=["subtitle_incorrect"],
        )
        uncertain["auto_review"] = {
            "status": "rejected", "reasons": ["subtitle_incorrect"]
        }
        uncertain["multimodal_review"]["audio_evidence_available"] = False
        critical = {
            **candidate("critical", 6_000, 10_000, ["product_demo"], "鏄庣‘纭敊璇?"),
            "hard_reject": True,
        }

        reviewable = _human_review_candidate_pool([uncertain, critical], self.skill)

        self.assertEqual([item["candidate_id"] for item in reviewable], ["uncertain"])

    def test_calibration_never_relaxes_explicit_user_requirements(self):
        implicit = {"evidence": {"matched_include_terms": {}}}
        explicit = {
            "evidence": {"matched_include_terms": {"price_cta": ["浠锋牸"]}},
            "intent": {"must_preserve": ["price_cta"]},
        }

        self.assertTrue(_can_relax_to_calibration_review(implicit))
        self.assertFalse(_can_relax_to_calibration_review(explicit))


if __name__ == "__main__":
    unittest.main()
