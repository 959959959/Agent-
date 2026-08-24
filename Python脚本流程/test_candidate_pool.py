import unittest
import tempfile
from pathlib import Path

from live_clip_agent.auto_review import review_candidate
from live_clip_agent.candidate_generator import generate_candidate_variants, generate_candidates
from live_clip_agent.candidate_ranker import (
    audio_selection_block_reason,
    _looks_like_quote_continuation,
    plan_segments,
    rank_candidates,
    score_candidate,
)
from live_clip_agent.feedback_store import FeedbackStore
from live_clip_agent.asr_pipeline import apply_hotword_corrections
from live_clip_agent.selector import _reference_experience_prompt


SKILL = {
    "duration": {"min_seconds": 1, "target_seconds": 5, "max_seconds": 20},
    "output": {"min_content_score": 0},
    "selection": {
        "min_segment_ms": 100,
        "max_merge_silence_ms": 500,
        "candidate_max_gap_ms": 1000,
        "hard_boundary_on_discard": True,
        "merge_only_adjacent_selected": True,
    },
    "boundary_rules": {
        "start_anchor_phrases": ["product"],
        "end_anchor_phrases": ["buy"],
        "lead_in_ms": 0,
        "tail_after_end_ms": 0,
    },
    "categories": [
        {"id": "hook", "label": "Hook", "required": False},
        {"id": "product_demo", "label": "Product", "required": True},
        {"id": "price_cta", "label": "Price", "required": False},
    ],
}


def edit_spec(**output):
    return {
        "schema_version": 1,
        "source_request": "sales clip",
        "intent": {
            "mode": "single",
            "include": ["product_demo", "price_cta"],
            "exclude": ["filler", "post_cta"],
            "must_preserve": ["product_demo", "price_cta"],
            "must_avoid": ["filler", "post_cta"],
        },
        "structure": {},
        "boundaries": {
            "start": "first_product_claim",
            "end": "product_explanation_end",
            "lead_in_ms": 0,
            "tail_after_end_ms": 0,
            "end_anchor_phrases": ["buy"],
        },
        "visual": {},
        "source_constraints": {"explicit_ranges_ms": []},
        "output": {"requested_count": None, **output},
    }


class CandidatePoolTests(unittest.TestCase):
    def test_quote_like_truncated_sentence_is_not_hard_blocked_as_hook(self):
        candidate = {
            "candidate_id": "quote-1",
            "text": "所以硬气不是一种态度给予的,",
            "structure": ["quote"],
            "roles": [],
            "auto_review": {"status": "needs_review", "reasons": ["hook_invalid"]},
            "multimodal_review": {
                "decision": "needs_human_review",
                "audio_evidence_available": False,
                "reasons": ["hook_invalid"],
            },
        }

        self.assertTrue(_looks_like_quote_continuation(candidate))
        self.assertIsNone(audio_selection_block_reason(candidate))

    def test_supplement_candidate_need_not_be_a_standalone_hook(self):
        candidate = {
            "candidate_id": "continuation-1",
            "start_ms": 6000,
            "end_ms": 11000,
            "duration_ms": 5000,
            "structure": ["product_demo"],
            "roles": [],
            "categories": ["Product"],
            "context_complete": True,
            "content_score": 0.8,
            "text": "the fabric continues with the product detail",
            "visual_events": [],
            "risk_flags": [],
            "auto_review": {
                "status": "needs_review",
                "reasons": ["hook_invalid"],
            },
            "multimodal_review": {
                "decision": "needs_human_review",
                "audio_evidence_available": False,
                "reasons": ["hook_invalid"],
            },
        }

        self.assertEqual(audio_selection_block_reason(candidate), "hook_invalid")
        self.assertIsNone(
            audio_selection_block_reason(
                candidate, allow_non_opening_supplement=True
            )
        )
        selected = plan_segments(
            [candidate],
            {
                **SKILL,
                "content_policy": {"strategy": "audio_first_live_refinement"},
                "categories": [
                    {**item, "max_count": item.get("max_count") or 1}
                    for item in SKILL["categories"]
                ],
                "selection": {
                    **SKILL["selection"],
                    "allow_blocked_audio_for_human_review": True,
                },
            },
            supplement_only=True,
        )
        self.assertEqual([item["candidate_id"] for item in selected], ["continuation-1"])

    def test_local_success_experience_rescues_model_discard_into_reviewable_candidate(self):
        skill = {
            **SKILL,
            "feedback_calibration": {
                "reference_audio_preferences": {
                    "sample_count": 2,
                    "confidence": 0.6,
                    "phrase_examples": ["this fabric is soft and breathable"],
                    "key_term_counts": {"soft and breathable": 2},
                    "structure_counts": {"product_demo": 2},
                    "negative_key_term_counts": {},
                },
            },
        }
        candidates = generate_candidates(
            [{
                "sentence_id": "rescued", "text": "this fabric is soft and breathable",
                "start_ms": 0, "end_ms": 1800,
            }],
            skill,
            classifier=lambda items, _skill: [(0, "discard")],
        )
        selected = [item for item in candidates if not item.get("selection_shadow_only")]
        self.assertEqual(len(selected), 1)
        self.assertTrue(selected[0]["experience_rescued"])
        self.assertIn("model_local_experience_conflict", selected[0]["risk_flags"])
        self.assertEqual(selected[0]["structure"], ["product_demo"])

    def test_fast_export_uses_paired_experience_for_soft_audio_warning(self):
        candidate = {
            "candidate_id": "experience-1", "start_ms": 0, "end_ms": 6000, "duration_ms": 6000,
            "structure": ["product_demo"], "roles": ["hook"], "categories": ["Product"],
            "context_complete": True, "content_score": 0.5, "text": "proven breathable fabric",
            "visual_events": [], "risk_flags": [],
            "local_experience": {"positive_similarity": 0.9}, "reference_audio_fit": 0.9,
            "auto_review": {"status": "needs_review", "reasons": ["subtitle_incorrect"]},
            "multimodal_review": {"decision": "needs_human_review", "reasons": ["subtitle_incorrect"]},
        }
        skill = {
            **SKILL,
            "content_policy": {"strategy": "audio_first_live_refinement"},
            "categories": [
                {**item, "max_count": item.get("max_count") or 1}
                for item in SKILL["categories"]
            ],
            "selection": {**SKILL["selection"], "experience_assisted_export": {"enabled": True, "minimum_reference_similarity": 0.65}},
        }
        selected = plan_segments(rank_candidates([candidate], skill), skill)
        self.assertEqual([item["candidate_id"] for item in selected], ["experience-1"])

    def test_negative_experience_prevents_automatic_rescue_and_keeps_shadow(self):
        skill = {
            **SKILL,
            "feedback_calibration": {
                "reference_audio_preferences": {
                    "sample_count": 2,
                    "confidence": 0.6,
                    "phrase_examples": ["routine greeting without useful content"],
                    "key_term_counts": {"routine greeting without useful content": 1},
                    "negative_key_term_counts": {"routine greeting without useful content": 2},
                    "structure_counts": {"product_demo": 1},
                },
            },
        }
        candidates = generate_candidates(
            [{
                "sentence_id": "negative", "text": "routine greeting without useful content",
                "start_ms": 0, "end_ms": 1800,
            }],
            skill,
            classifier=lambda items, _skill: [(0, "discard")],
        )
        self.assertFalse(candidates)
        self.assertEqual(len(candidates.shadow_pool), 1)

    def test_reference_experience_is_compacted_for_model_prompt(self):
        skill = {
            **SKILL,
            "feedback_calibration": {
                "reference_audio_preferences": {
                    "sample_count": 3,
                    "phrase_examples": ["重点面料话术"],
                    "negative_key_term_counts": {"无关寒暄": 2},
                    "structure_counts": {"product_demo": 3},
                },
            },
        }
        summary = _reference_experience_prompt(skill)
        self.assertIn("重点面料话术", summary)
        self.assertIn("无关寒暄", summary)
        self.assertIn("product_demo", summary)

    def test_short_semantic_tail_completes_preceding_candidate(self):
        sentences = [
            {"sentence_id": "main", "text": "product today", "start_ms": 0, "end_ms": 1500},
            {
                "sentence_id": "tail", "text": "last show", "start_ms": 1500, "end_ms": 1900,
                "selection_soft_completion": True,
            },
        ]
        candidates = generate_candidates(
            sentences,
            SKILL,
            classifier=lambda items, _skill: [
                (0, "Product"), (1, "discard")
            ],
        )
        self.assertTrue(candidates)
        self.assertEqual(candidates[0]["end_ms"], 1900)
        self.assertIn("last show", candidates[0]["text"])

    def test_step3_forced_discard_is_a_hard_candidate_boundary(self):
        skill = {
            **SKILL,
            "selection": {
                **SKILL["selection"],
                "keep_visual_product_demo_audio": True,
                "min_visual_audio_coverage_ratio": 0.5,
            },
        }
        sentences = [
            {"sentence_id": "left", "text": "product detail", "start_ms": 0, "end_ms": 1500},
            {
                "sentence_id": "filler", "text": "thanks", "start_ms": 1500, "end_ms": 1900,
                "selection_forced_discard": True,
            },
            {"sentence_id": "right", "text": "product outfit", "start_ms": 1900, "end_ms": 3400},
        ]
        candidates = generate_candidates(
            sentences,
            skill,
            vision_events=[{
                "start_ms": 0, "end_ms": 3400, "product_visible": True,
                "state": "product_pickup", "visual_quality": 0.9,
            }],
            classifier=lambda items, _skill: [(index, "Product") for index, _ in enumerate(items)],
        )
        self.assertTrue(candidates)
        self.assertFalse(any(item["start_ms"] < 1500 and item["end_ms"] > 1900 for item in candidates))
        self.assertFalse(any("thanks" in item["text"] for item in candidates))

    def test_visual_skirt_candidate_is_kept_and_timeline_stays_in_source_order(self):
        skill = {
            **SKILL,
            "duration": {"min_seconds": 1, "target_seconds": 9, "max_seconds": 20},
            "output": {"min_content_score": 0.7},
            "selection": {
                **SKILL["selection"],
                "enforce_clothing_display_only": True,
                "allow_multimodal_approved_below_min_score": True,
                "min_visual_audio_coverage_ratio": 0.6,
                "timeline_order": "source_time",
            },
            "categories": [
                {"id": "hook", "label": "Hook", "required": False, "max_count": 1},
                {"id": "pain", "label": "Pain", "required": False, "max_count": 1},
                {"id": "product_demo", "label": "Product", "required": True, "max_count": 8},
                {"id": "price_cta", "label": "Price", "required": False, "max_count": 1},
            ],
        }
        ranked = [
            {
                "candidate_id": "later-skirt", "start_ms": 6000, "end_ms": 11000,
                "duration_ms": 5000, "content_score": 0.4,
                "structure": ["pain", "hook"], "roles": ["hook"], "categories": ["Pain"],
                "sentences": [{}], "auto_review": {"status": "needs_review"},
                "multimodal_review": {"decision": "approve"},
                "visual_events": [{
                    "start_ms": 6000, "end_ms": 11000, "product_visible": True,
                    "state": "product_pickup",
                }],
            },
            {
                "candidate_id": "opening", "start_ms": 0, "end_ms": 5000,
                "duration_ms": 5000, "content_score": 0.8,
                "structure": ["hook", "product_demo"], "roles": ["hook"],
                "categories": ["Hook", "Product"], "sentences": [{}],
                "auto_review": {"status": "approved"}, "visual_events": [],
            },
        ]
        segments = plan_segments(ranked, skill)
        self.assertEqual([item["candidate_id"] for item in segments], ["opening", "later-skirt"])
        self.assertTrue(segments[1]["visual_product_demo_promoted"])
        self.assertIn("product_demo", segments[1]["structure"])

    def test_skill_required_content_is_validated_across_composed_timeline(self):
        hook = {
            "candidate_id": "hook-only",
            "structure": ["hook"],
            "roles": [],
            "risk_flags": [],
            "content_score": 0.8,
            "visual_events": [{"state": "product_pickup", "product_visible": True}],
        }
        reviewed = review_candidate(hook, SKILL)
        self.assertEqual(reviewed["status"], "needs_review")
        self.assertIn("missing_required_content", reviewed["reasons"])

    def test_multimodal_approval_can_keep_low_score_reorderable_topic(self):
        skill = {
            **SKILL,
            "selection": {
                **SKILL["selection"],
                "allow_multimodal_approved_below_min_score": True,
            },
            "output": {"min_content_score": 0.7},
            "categories": [
                {**item, "required": item["id"] == "product_demo", "max_count": 2}
                for item in SKILL["categories"]
            ],
        }
        ranked = [
            {
                "candidate_id": "demo", "start_ms": 5000, "end_ms": 9000,
                "duration_ms": 4000, "content_score": 0.8,
                "structure": ["product_demo"], "roles": [], "categories": ["Product"],
                "sentences": [{}], "auto_review": {"status": "approved"},
            },
            {
                "candidate_id": "hook", "start_ms": 0, "end_ms": 4000,
                "duration_ms": 4000, "content_score": 0.3,
                "structure": ["hook"], "roles": [], "categories": ["Hook"],
                "sentences": [{}], "auto_review": {"status": "needs_review"},
                "multimodal_review": {"decision": "approve"},
            },
        ]
        segments = plan_segments(ranked, skill)
        self.assertEqual([item["candidate_id"] for item in segments], ["hook", "demo"])

    def test_product_explanation_audio_survives_classifier_discard_across_sentences(self):
        skill = {
            **SKILL,
            "selection": {
                **SKILL["selection"],
                "keep_product_explanation_audio": True,
                "enforce_clothing_display_only": True,
            },
        }
        sentences = [
            {"sentence_id": "s1", "text": "是不是67的来赛天", "start_ms": 15140, "end_ms": 16920},
            {"sentence_id": "s2", "text": "丝这亚麻的这个本来批的价", "start_ms": 16920, "end_ms": 18960},
            {"sentence_id": "s3", "text": "格是300多我拿命给你们", "start_ms": 18960, "end_ms": 20580},
            {"sentence_id": "s4", "text": "推真的来一张票子给", "start_ms": 20580, "end_ms": 22340},
            {"sentence_id": "s5", "text": "你们它可以这么一整套去搭你这样去搭看到吗", "start_ms": 22340, "end_ms": 26000},
            {"sentence_id": "s6", "text": "我所有的衣服我都说", "start_ms": 26000, "end_ms": 27520},
        ]
        candidates = generate_candidates(
            sentences,
            skill,
            classifier=lambda items, _skill: [(index, "discard") for index, _ in enumerate(items)],
        )
        desired = next(item for item in candidates if item["start_ms"] == 15140)
        self.assertEqual(desired["end_ms"], 26000)
        self.assertIn("67的来赛天丝这亚麻", desired["text"])
        self.assertIn("300多", desired["text"])
        self.assertNotIn("我所有的衣服", desired["text"])

    def test_commercial_evidence_is_recovered_when_classifier_discards_it(self):
        skill = {
            **SKILL,
            "selection": {
                **SKILL["selection"],
                "recover_garment_specifications": True,
                "recover_supply_chain_claims": True,
                "recover_allowed_price_cta": True,
                "price_policy": {"drop_if_above_cny": 300},
                "merge_only_same_category": True,
            },
            "categories": [
                *SKILL["categories"],
                {"id": "quote", "label": "Quote", "required": False},
            ],
        }
        sentences = [
            {"sentence_id": "size", "text": "这衣长56", "start_ms": 0, "end_ms": 1400},
            {"sentence_id": "warehouse", "text": "南沙港中检仓", "start_ms": 1400, "end_ms": 3000},
            {"sentence_id": "price", "text": "260上车一号链接", "start_ms": 3000, "end_ms": 5000},
            {"sentence_id": "expensive", "text": "360上车", "start_ms": 5000, "end_ms": 6400},
        ]
        candidates = generate_candidates(
            sentences,
            skill,
            classifier=lambda items, _skill: [(index, "discard") for index, _ in enumerate(items)],
        )
        self.assertEqual(
            [(item["start_ms"], item["structure"]) for item in candidates],
            [(0, ["product_demo"]), (1400, ["hook"]), (3000, ["price_cta"])],
        )

    def test_four_second_floor_keeps_short_price_and_measurement_for_later_block_merge(self):
        skill = {
            **SKILL,
            "selection": {
                **SKILL["selection"],
                "min_segment_ms": 4000,
                "recover_garment_specifications": True,
                "recover_allowed_price_cta": True,
                "price_policy": {"drop_if_above_cny": 300},
                "merge_only_same_category": True,
            },
        }
        sentences = [
            {"sentence_id": "detail", "text": "这衣长是50的", "start_ms": 0, "end_ms": 1540},
            {"sentence_id": "price", "text": "260上车一号链接", "start_ms": 1600, "end_ms": 2720},
            {"sentence_id": "noise", "text": "老弟你这个", "start_ms": 2800, "end_ms": 3900},
        ]
        candidates = generate_candidates(
            sentences,
            skill,
            classifier=lambda items, _skill: [(index, "discard") for index, _ in enumerate(items)],
        )
        self.assertEqual(
            [(item["start_ms"], item["structure"]) for item in candidates],
            [(0, ["product_demo"]), (1600, ["price_cta"])],
        )

    def test_automatic_review_and_long_term_feedback_are_persisted(self):
        candidate = {
            "candidate_id": "candidate_1",
            "structure": ["product_demo"],
            "risk_flags": ["context_incomplete"],
            "content_score": 0.8,
            "visual_events": [],
        }
        result = review_candidate(candidate, SKILL, edit_spec())
        self.assertEqual(result["status"], "needs_review")
        self.assertIn("missing_required_content", result["reasons"])
        with tempfile.TemporaryDirectory() as temp:
            store = FeedbackStore(Path(temp) / "knowledge.db")
            review_id = store.record_review(
                "session-1", "candidate_1", "rejected", ["post_cta_filler"], 1000, 2500, "上链接后不要废话"
            )
            self.assertGreater(review_id, 0)
            reviews = store.list_reviews("session-1", "candidate_1")
            self.assertEqual(reviews[0]["status"], "rejected")
            self.assertEqual(reviews[0]["correct_end_ms"], 2500)
            self.assertEqual(store.review_summary()["reason_counts"]["post_cta_filler"], 1)

    def test_automatic_review_counts_hook_role_as_required_coverage(self):
        candidate = {
            "candidate_id": "candidate_2",
            "structure": ["product_demo", "price_cta"],
            "roles": ["hook"],
            "content_score": 0.82,
            "visual_events": [{"state": "detail_demo", "product_visible": True, "visual_quality": 0.9}],
        }
        result = review_candidate(candidate, SKILL, edit_spec())
        self.assertNotIn("missing_required_content", result["reasons"])

    def test_plan_composes_separate_must_preserve_units(self):
        planning_skill = {
            **SKILL,
            "categories": [
                {**item, "max_count": 8 if item["id"] == "product_demo" else 1}
                for item in SKILL["categories"]
            ],
        }
        candidates = [
            {
                "candidate_id": "product",
                "start_ms": 0,
                "end_ms": 9000,
                "duration_ms": 9000,
                "structure": ["product_demo"],
                "roles": [],
                "risk_flags": [],
                "context_complete": True,
                "text": "这件衣服的面料和版型细节",
                "visual_events": [
                    {"state": "detail_demo", "product_visible": True, "visual_quality": 0.9}
                ],
                "sentences": [{}],
            },
            {
                "candidate_id": "price",
                "start_ms": 20_000,
                "end_ms": 26_000,
                "duration_ms": 6000,
                "structure": ["price_cta"],
                "roles": [],
                "risk_flags": [],
                "context_complete": True,
                "text": "今天到手二百元，喜欢就上车",
                "visual_events": [
                    {"state": "price_visible", "product_visible": True, "visual_quality": 0.8}
                ],
                "sentences": [{}],
            },
        ]
        ranked = rank_candidates(candidates, planning_skill, edit_spec())
        reviewed = [
            {**item, "auto_review": review_candidate(item, planning_skill, edit_spec())}
            for item in ranked
        ]

        segments = plan_segments(reviewed, planning_skill, edit_spec())

        self.assertTrue(all(not item["hard_reject"] for item in ranked))
        self.assertTrue(all(item["auto_review"]["status"] == "needs_review" for item in reviewed))
        self.assertEqual([item["candidate_id"] for item in segments], ["product", "price"])

    def test_edit_spec_trims_cta_sentence_and_drops_post_cta(self):
        sentences = [
            {"sentence_id": "hook", "text": "hook", "start_ms": 0, "end_ms": 800, "words": []},
            {"sentence_id": "product", "text": "product detail", "start_ms": 800, "end_ms": 1800, "words": []},
            {
                "sentence_id": "cta", "text": "buy trailing waste", "start_ms": 1800, "end_ms": 3000,
                "words": [
                    {"text": "buy", "start_ms": 1800, "end_ms": 1900},
                    {"text": " trailing waste", "start_ms": 1900, "end_ms": 3000},
                ],
            },
            {"sentence_id": "filler", "text": "filler later", "start_ms": 3000, "end_ms": 4500, "words": []},
        ]
        candidates = generate_candidates(
            sentences,
            SKILL,
            classifier=lambda items, _skill: [
                (index, "discard" if item["sentence_id"] == "filler" else ("Hook" if item["sentence_id"] == "hook" else "Product"))
                for index, item in enumerate(items)
            ],
            edit_spec=edit_spec(),
        )
        self.assertEqual(len(candidates), 1)
        self.assertLessEqual(candidates[0]["end_ms"], 1900)
        self.assertNotIn("trailing waste", candidates[0]["text"])
        self.assertNotIn("filler", candidates[0]["text"])

    def test_explicit_source_range_is_a_task_constraint(self):
        sentences = [
            {"sentence_id": "inside", "text": "product", "start_ms": 1000, "end_ms": 2000, "words": []},
            {"sentence_id": "outside", "text": "product", "start_ms": 4000, "end_ms": 5000, "words": []},
        ]
        spec = edit_spec()
        spec["source_constraints"]["explicit_ranges_ms"] = [{"start_ms": 0, "end_ms": 2500}]
        candidates = generate_candidates(
            sentences,
            SKILL,
            classifier=lambda items, _skill: [(index, "Product") for index, _ in enumerate(items)],
            edit_spec=spec,
        )
        self.assertTrue(candidates)
        self.assertTrue(all(item["end_ms"] <= 2500 for item in candidates))
        self.assertNotIn("outside", candidates[0]["boundary_evidence"]["sentence_ids"])

    def test_variants_are_ranked_and_missing_required_content_is_rejected(self):
        sentences = [
            {"sentence_id": "hook", "text": "hook", "start_ms": 0, "end_ms": 800, "words": []},
            {"sentence_id": "product", "text": "product detail", "start_ms": 800, "end_ms": 1800, "words": []},
            {"sentence_id": "cta", "text": "buy", "start_ms": 1800, "end_ms": 2300, "words": []},
        ]
        candidates = generate_candidates(
            sentences,
            SKILL,
            classifier=lambda items, _skill: [
                (index, "Hook" if item["sentence_id"] == "hook" else "Product")
                for index, item in enumerate(items)
            ],
            edit_spec=edit_spec(),
        )
        variants = generate_candidate_variants(candidates, edit_spec(), SKILL)
        self.assertGreaterEqual(len(variants), 2)
        ranked = rank_candidates(variants, SKILL, edit_spec())
        self.assertTrue(ranked)
        self.assertTrue(all("product_demo" in item["structure"] for item in ranked if not item["hard_reject"]))

    def test_feedback_calibration_learns_relative_end_boundary(self):
        with tempfile.TemporaryDirectory() as temp:
            store = FeedbackStore(Path(temp) / "knowledge.db")
            store.save_analysis(
                "session-1", "source.mp4", {"schema_version": 1}, {"events": []},
                [{"candidate_id": "candidate_1", "start_ms": 1000, "end_ms": 4000}],
                skill_id="fashion",
            )
            store.record_review(
                "session-1", "candidate_1", "needs_recut", ["post_cta_filler"],
                correct_start_ms=1000, correct_end_ms=3200, skill_id="fashion",
            )
            learned = store.feedback_calibration("fashion")
            self.assertEqual(learned["end_shift_ms"], -800)
            self.assertTrue(learned["hard_stop_after_cta"])

    def test_subtitle_memory_extracts_token_corrections_after_one_review(self):
        wrong = "\u98ce\u9aa8\u610f"
        right = "\u7f1d\u5de5\u827a"
        with tempfile.TemporaryDirectory() as temp:
            store = FeedbackStore(Path(temp) / "knowledge.db")
            store.record_review(
                "session-once", "candidate-once", "satisfied",
                skill_id="fashion",
                subtitle_corrections=[{
                    "original": f"\u8fd9\u4ef6\u8863\u670d{wrong}\u5f88\u597d",
                    "corrected": f"\u8fd9\u4ef6\u8863\u670d{right}\u5f88\u597d",
                }],
            )
            learned = store.feedback_calibration("fashion")
            self.assertEqual(learned["learned_subtitle_corrections"], [{
                "original": wrong, "corrected": right, "sample_count": 1,
            }])
            hotwords = store.feedback_hotwords("fashion")
            self.assertEqual(hotwords["corrections"][wrong], right)
            self.assertIn(right, hotwords["terms"])

    def test_sentence_review_learns_context_instead_of_global_single_char_rewrites(self):
        original = "是不是67的来夏天是这雅麻"
        corrected = "是不是67的来赛天丝这亚麻"
        with tempfile.TemporaryDirectory() as temp:
            store = FeedbackStore(Path(temp) / "knowledge.db")
            store.record_review(
                "session", "candidate", "satisfied", skill_id="fashion",
                subtitle_corrections=[{"original": original, "corrected": corrected}],
            )
            hotwords = store.feedback_hotwords("fashion")
        self.assertNotIn("夏", hotwords.get("corrections", {}))
        text, applied = apply_hotword_corrections(
            "67的来，夏天是这亚麻的这个，本来批发的价格是300多",
            hotwords,
        )
        self.assertIn("67的来赛天丝这亚麻", text)
        self.assertIn("价格是300多", text)
        self.assertTrue(applied)

    def test_subtitle_memory_learns_once_and_protects_numbers(self):
        with tempfile.TemporaryDirectory() as temp:
            store = FeedbackStore(Path(temp) / "knowledge.db")
            store.record_review(
                "session-once", "candidate-once", "satisfied", skill_id="fashion",
                subtitle_corrections=[{"original": "\u98ce\u9aa8\u610f", "corrected": "\u7f1d\u5de5\u827a"}],
            )
            learned_once = store.feedback_calibration("fashion")["learned_subtitle_corrections"]
            self.assertTrue(any(item["original"] == "\u98ce\u9aa8\u610f" for item in learned_once))
            store.record_review(
                "session-number", "candidate-number", "satisfied",
                skill_id="fashion",
                subtitle_corrections=[{"original": "\u539f\u4ef7100\u5143", "corrected": "\u539f\u4ef7200\u5143"}],
            )
            learned = store.feedback_calibration("fashion")["learned_subtitle_corrections"]
            self.assertFalse(any(item["original"] == "100" for item in learned))

    def test_all_reviews_for_same_candidate_contribute_to_calibration(self):
        with tempfile.TemporaryDirectory() as temp:
            store = FeedbackStore(Path(temp) / "knowledge.db")
            store.save_analysis(
                "session-1", "source.mp4", {"schema_version": 1}, {"events": []},
                [{"candidate_id": "candidate_1", "start_ms": 1000, "end_ms": 4000}],
                skill_id="fashion",
            )
            store.record_review(
                "session-1", "candidate_1", "needs_recut", ["post_cta_filler"],
                correct_start_ms=1000, correct_end_ms=3200, skill_id="fashion",
            )
            store.record_review(
                "session-1", "candidate_1", "needs_recut", ["post_cta_filler"],
                correct_start_ms=1000, correct_end_ms=3500, skill_id="fashion",
            )
            learned = store.feedback_calibration("fashion")
            self.assertEqual(learned["sample_count"], 2)
            self.assertEqual(learned["end_shift_ms"], -650)

    def test_feedback_calibration_stops_post_cta_speech_on_next_run(self):
        skill = {**SKILL, "skill_id": "fashion"}
        with tempfile.TemporaryDirectory() as temp:
            store = FeedbackStore(Path(temp) / "knowledge.db")
            store.save_analysis(
                "session-1", "source.mp4", {"schema_version": 1}, {"events": []},
                [{"candidate_id": "candidate_1", "start_ms": 0, "end_ms": 3000}],
                skill_id="fashion",
            )
            store.record_review(
                "session-1", "candidate_1", "needs_recut", ["post_cta_filler"],
                correct_start_ms=0, correct_end_ms=2200, skill_id="fashion",
            )
            effective = store.apply_feedback_calibration(skill, "fashion")
            sentences = [
                {"sentence_id": "product", "text": "product", "start_ms": 0, "end_ms": 1000},
                {"sentence_id": "cta", "text": "buy", "start_ms": 1000, "end_ms": 3000},
                {"sentence_id": "filler", "text": "filler", "start_ms": 3000, "end_ms": 4000},
            ]
            candidates = generate_candidates(
                sentences,
                effective,
                classifier=lambda items, _skill: [
                    (index, "Price" if item["sentence_id"] == "cta" else ("Product" if item["sentence_id"] == "product" else "discard"))
                    for index, item in enumerate(items)
                ],
            )
            self.assertEqual(len(candidates), 1)
            self.assertEqual(candidates[0]["end_ms"], 2200)
            self.assertNotIn("filler", candidates[0]["text"])

    def test_feedback_hard_stop_handles_cta_split_across_asr_sentences(self):
        skill = {
            **SKILL,
            "feedback_calibration": {
                "hard_stop_after_cta": True,
                "end_shift_ms": -750,
            },
        }
        sentences = [
            {"sentence_id": "product", "text": "product detail", "start_ms": 0, "end_ms": 1000, "words": []},
            {"sentence_id": "cta", "text": "送出一", "start_ms": 1000, "end_ms": 2000, "words": []},
            {"sentence_id": "filler", "text": "号连接之后都是废话", "start_ms": 2000, "end_ms": 3000, "words": []},
        ]
        labels = {"product": "Product", "cta": "Price", "filler": "Hook"}
        candidates = generate_candidates(
            sentences,
            skill,
            classifier=lambda items, _skill: [
                (index, labels[item["sentence_id"]]) for index, item in enumerate(items)
            ],
        )
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0]["end_ms"], 2000)
        self.assertNotIn("号连接", candidates[0]["text"])
    def test_feedback_start_phrase_is_reused_as_word_boundary(self):
        skill = {**SKILL, "skill_id": "fashion"}
        with tempfile.TemporaryDirectory() as temp:
            store = FeedbackStore(Path(temp) / "knowledge.db")
            store.save_analysis(
                "session-1", "source.mp4", {"schema_version": 1}, {"events": []},
                [{"candidate_id": "candidate_1", "start_ms": 0, "end_ms": 3000}],
                skill_id="fashion",
            )
            store.record_review(
                "session-1", "candidate_1", "needs_recut", ["boundary_too_early"],
                correct_start_ms=1200, correct_end_ms=3000,
                correct_start_text="卖点", skill_id="fashion",
            )
            effective = store.apply_feedback_calibration(skill, "fashion")
            candidates = generate_candidates(
                [{
                    "sentence_id": "s1", "text": "废话卖点很好", "start_ms": 0, "end_ms": 3000,
                    "words": [
                        {"text": "废话", "start_ms": 0, "end_ms": 1200},
                        {"text": "卖点", "start_ms": 1200, "end_ms": 1500},
                        {"text": "很好", "start_ms": 1500, "end_ms": 1800},
                    ],
                }],
                effective,
                classifier=lambda items, _skill: [
                    (index, "Product")
                    for index, item in enumerate(items)
                ],
            )
            self.assertTrue(any(item["start_ms"] == 1200 for item in candidates))

    def test_feedback_calibration_learns_visual_boundary_profile(self):
        with tempfile.TemporaryDirectory() as temp:
            store = FeedbackStore(Path(temp) / "knowledge.db")
            events = [
                {
                    "state": "detail_demo", "start_ms": 0, "end_ms": 1000,
                    "product_visible": True, "visual_quality": 0.9, "confidence": 0.95,
                },
                {
                    "state": "price_visible", "start_ms": 1000, "end_ms": 2400,
                    "product_visible": True, "visual_quality": 0.8, "confidence": 0.9,
                },
            ]
            store.record_review(
                "session-1", "candidate-1", "satisfied",
                correct_start_ms=0, correct_end_ms=2000,
                original_start_ms=0, original_end_ms=2400,
                visual_events=events, skill_id="fashion",
            )
            review = store.list_reviews("session-1")[0]
            self.assertEqual(review["visual_profile"]["opening"]["state"], "detail_demo")
            learned = store.feedback_calibration("fashion")
            self.assertEqual(learned["visual_preferences"]["preferred_opening_state"], "detail_demo")
            self.assertEqual(learned["visual_preferences"]["preferred_ending_state"], "price_visible")

    def test_product_visual_mismatch_relearns_display_boundary_repeatedly(self):
        with tempfile.TemporaryDirectory() as temp:
            store = FeedbackStore(Path(temp) / "knowledge.db")
            store.save_analysis(
                "session-1", "source.mp4", {"schema_version": 1}, {"events": []},
                [{
                    "candidate_id": "display", "start_ms": 1000, "end_ms": 4000,
                    "structure": ["product_demo"],
                }], skill_id="fashion",
            )
            for corrected_end in (5000, 6000):
                store.record_review(
                    "session-1", "display", "needs_recut", ["product_visual_mismatch"],
                    correct_start_ms=800, correct_end_ms=corrected_end,
                    original_start_ms=1000, original_end_ms=4000,
                    skill_id="fashion", category_id="product_demo",
                )
            effective = store.apply_feedback_calibration(SKILL, "fashion")
            learned = effective["feedback_calibration"]["product_display_boundary"]
            self.assertEqual(learned["sample_count"], 2)
            self.assertEqual(learned["start_shift_ms"], -200)
            self.assertEqual(learned["end_shift_ms"], 1500)
            candidates = generate_candidates(
                [
                    {"sentence_id": "display", "text": "product", "start_ms": 1000, "end_ms": 4000},
                    {"sentence_id": "tail", "text": "filler", "start_ms": 4000, "end_ms": 7000},
                ],
                effective,
                classifier=lambda items, _skill: [
                    (index, "Product" if item["sentence_id"] == "display" else "discard")
                    for index, item in enumerate(items)
                ],
            )
            self.assertEqual((candidates[0]["start_ms"], candidates[0]["end_ms"]), (800, 5500))
            self.assertTrue(candidates[0]["boundary_evidence"]["product_display_feedback_applied"])

    def test_ranker_prefers_human_visual_boundary_profile(self):
        calibration = {
            "confidence": 1.0,
            "visual_preferences": {
                "opening_states": {"detail_demo": 3},
                "ending_states": {"price_visible": 3},
                "preferred_opening_state": "detail_demo",
                "preferred_ending_state": "price_visible",
                "opening_quality_median": 0.9,
                "ending_quality_median": 0.8,
            },
        }
        skill = {**SKILL, "feedback_calibration": calibration}
        base = {
            "structure": ["product_demo"], "roles": ["hook"], "context_complete": True,
            "text": "product detail", "duration_ms": 2000, "risk_flags": [],
        }
        candidates = [
            {
                **base, "candidate_id": "bad", "start_ms": 0, "end_ms": 2000,
                "text": "product overview",
                "visual_events": [
                    {"state": "product_appears", "start_ms": 0, "end_ms": 1000, "visual_quality": 0.3},
                    {"state": "product_putdown", "start_ms": 1000, "end_ms": 2000, "visual_quality": 0.3},
                ],
            },
            {
                **base, "candidate_id": "good", "start_ms": 2000, "end_ms": 4000,
                "visual_events": [
                    {"state": "detail_demo", "start_ms": 2000, "end_ms": 3000, "visual_quality": 0.9},
                    {"state": "price_visible", "start_ms": 3000, "end_ms": 4000, "visual_quality": 0.8},
                ],
            },
        ]
        ranked = rank_candidates(candidates, skill)
        self.assertEqual(ranked[0]["candidate_id"], "good")
        self.assertTrue(ranked[0]["feedback_calibration_applied"])
        self.assertGreater(ranked[0]["human_visual_fit"], ranked[1]["human_visual_fit"])

    def test_ranker_labels_human_visual_fit_when_it_is_a_top_reason(self):
        calibration = {
            "confidence": 1.0,
            "visual_preferences": {
                "opening_states": {"detail_demo": 1},
                "ending_states": {"price_visible": 1},
                "opening_quality_median": 0.9,
                "ending_quality_median": 0.8,
            },
        }
        candidate = {
            "candidate_id": "visual-only",
            "structure": [],
            "roles": [],
            "context_complete": False,
            "text": "",
            "duration_ms": 2000,
            "start_ms": 0,
            "end_ms": 2000,
            "risk_flags": [],
            "visual_events": [
                {"state": "detail_demo", "start_ms": 0, "end_ms": 1000, "visual_quality": 0.9},
                {"state": "price_visible", "start_ms": 1000, "end_ms": 2000, "visual_quality": 0.8},
            ],
        }
        scored = score_candidate(candidate, feedback_calibration=calibration)
        self.assertIn("人工视觉偏好", scored["selection_reason"])


    def test_paired_reference_builds_role_specific_full_flow_policy(self):
        with tempfile.TemporaryDirectory() as temp:
            store = FeedbackStore(Path(temp) / "knowledge.db")
            store.upsert_reference_sample(
                "pair-1",
                "finished.mp4",
                skill_id="fashion",
                status="completed",
                data={
                    "visual_profile": {
                        "opening": {"state": "detail_demo", "visual_quality": 0.9},
                        "ending": {"state": "price_visible", "visual_quality": 0.8},
                    },
                    "display_coverage_ratio": 0.92,
                    "display_run_count": 2,
                    "visual_state_changes": 3,
                    "audio_profile": {
                        "segment_count": 2,
                        "structure_counts": {"product_demo": 1, "price_cta": 1},
                        "content_kind_counts": {"selling_point": 2},
                        "phrase_examples": ["这个面料很舒服"],
                    },
                    "flow_profile": {
                        "smoothness_score": 0.88,
                        "pacing_fit": 0.9,
                        "transition_fit": 0.85,
                    },
                },
            )
            effective = store.apply_feedback_calibration(
                {**SKILL, "skill_id": "fashion"}, "fashion"
            )
            policy = effective["experience_policy"]
            self.assertIn("这个面料很舒服", policy["asr"]["preferred_terms"])
            self.assertEqual(policy["visual"]["preferred_opening_state"], "detail_demo")
            self.assertEqual(policy["flow"]["smoothness_score_median"], 0.88)
            self.assertIn("positive", policy["audio"])


if __name__ == "__main__":
    unittest.main()
