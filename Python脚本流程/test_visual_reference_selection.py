import json
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from live_clip_agent.analysis_pipeline import analyze_for_selection
from live_clip_agent.candidate_generator import generate_visual_candidates
from live_clip_agent.auto_review import review_candidate
from live_clip_agent.edit_spec import compile_edit_spec
from live_clip_agent.feedback_store import FeedbackStore
from live_clip_agent.reference_library import (
    analyze_reference_video,
    apply_paired_reference_review,
    build_audio_success_profile,
    build_flow_profile,
    align_audio_sentences,
)
from live_clip_agent.candidate_ranker import score_candidate
from live_clip_agent.contracts import ContractError


ROOT = Path(__file__).resolve().parent.parent
SKILL = json.loads((ROOT / "config/skills/fashion_live_v1.json").read_text(encoding="utf-8"))


class VisualReferenceSelectionTests(unittest.TestCase):
    def test_reference_without_visual_candidate_degrades_to_unknown(self):
        with tempfile.TemporaryDirectory() as temp:
            video = Path(temp) / "finished.mp4"
            video.write_bytes(b"test")
            with (
                patch("live_clip_agent.reference_library._probe_duration_ms", return_value=8_000),
                patch(
                    "live_clip_agent.reference_library.analyze_candidate_windows",
                    return_value={
                        "status": "unavailable",
                        "events": [{
                            "state": "unknown",
                            "start_ms": 0,
                            "end_ms": 8_000,
                            "product_visible": False,
                            "risk_flags": ["vision_unavailable"],
                        }],
                    },
                ),
            ):
                profile = analyze_reference_video(video, SKILL)

        self.assertEqual(profile["product_candidate_count"], 0)
        self.assertEqual(profile["visual_profile"]["opening"], {"state": "unknown"})
        self.assertEqual(profile["visual_profile"]["ending"], {"state": "unknown"})
        self.assertEqual(profile["vision_status"], "unavailable")

    def test_visual_candidates_do_not_require_product_words(self):
        sentences = [{
            "sentence_id": "generic",
            "text": "请不吝点赞订阅转发",
            "start_ms": 0,
            "end_ms": 9000,
            "confidence": 0.9,
            "words": [],
        }]
        events = [
            {"event_id": "v1", "state": "product_appears", "start_ms": 1000, "end_ms": 3000, "product_visible": True, "visual_quality": 0.8},
            {"event_id": "v2", "state": "detail_demo", "start_ms": 3000, "end_ms": 7000, "product_visible": True, "visual_quality": 0.95},
        ]
        candidates = generate_visual_candidates(sentences, SKILL, events)
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0]["structure"], ["product_demo"])
        self.assertEqual((candidates[0]["start_ms"], candidates[0]["end_ms"]), (1000, 7000))
        self.assertIn("请不吝", candidates[0]["text"])

    def test_pipeline_does_not_replace_bad_asr_with_one_visual_take(self):
        raw_asr = {
            "schema_version": 1,
            "sentences": [{
                "sentence_id": "generic",
                "text": "请不吝点赞订阅转发打赏支持",
                "start": 0,
                "end": 9000,
                "confidence": 0.9,
                "words": [],
            }],
        }
        vision = {"schema_version": 1, "events": [
            {"event_id": "v1", "state": "product_appears", "start_ms": 0, "end_ms": 4000, "product_visible": True, "visual_quality": 0.8},
            {"event_id": "v2", "state": "detail_demo", "start_ms": 4000, "end_ms": 9000, "product_visible": True, "visual_quality": 0.9},
        ]}
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ContractError):
                analyze_for_selection(raw_asr, SKILL, temp, vision=vision)

    def test_clothing_gate_keeps_multiple_semantic_candidates(self):
        skill = copy.deepcopy(SKILL)
        skill["output"]["min_content_score"] = 0
        skill["duration"]["target_seconds"] = 20
        skill["categories"] = [
            {**item, "required": False}
            for item in skill["categories"]
        ]
        raw_asr = {"sentences": [
            {"sentence_id": "a", "text": "这件面料是莱赛尔天丝", "start": 1000, "end": 5000, "confidence": 0.95, "words": []},
            {"sentence_id": "b", "text": "这个版型可以这样搭配", "start": 9000, "end": 13000, "confidence": 0.95, "words": []},
        ]}
        vision = {"events": [
            {"event_id": "v1", "state": "detail_demo", "start_ms": 0, "end_ms": 7000, "product_visible": True, "visual_quality": 0.9},
            {"event_id": "v2", "state": "effect_demo", "start_ms": 8000, "end_ms": 15000, "product_visible": True, "visual_quality": 0.9},
        ]}
        label = next(item["label"] for item in skill["categories"] if item["id"] == "product_demo")
        with tempfile.TemporaryDirectory() as temp:
            segments, _ = analyze_for_selection(
                raw_asr, skill, temp, vision=vision,
                classifier=lambda items, _skill: [(index, label) for index, _ in enumerate(items)],
            )
        self.assertEqual(len(segments), 2)
        self.assertLess(segments[0]["src_end_ms"], segments[1]["src_start_ms"])
        self.assertTrue(segments[0]["text"].startswith("这件面料"))
        self.assertTrue(segments[1]["text"].startswith("这个版型"))

    def test_visual_take_is_not_rejected_for_missing_asr_price_cta(self):
        candidate = {
            "visual_only": True,
            "structure": ["product_demo"],
            "roles": [],
            "visual_events": [{"state": "detail_demo", "product_visible": True}],
            "content_score": 0.58,
        }
        edit_spec = {"intent": {"must_preserve": ["product_demo", "price_cta"]}}
        review = review_candidate(candidate, SKILL, edit_spec)
        self.assertIn("missing_required_content", review["reasons"])
        self.assertEqual(review["status"], "needs_review")

    def test_visual_pipeline_accepts_edit_spec_with_price_requirement(self):
        raw_asr = {
            "sentences": [{
                "sentence_id": "generic",
                "text": "璇蜂笉鍚濈偣璧炶闃呰浆鍙戞墦璧忔敮鎸?",
                "start": 0,
                "end": 9000,
                "confidence": 0.9,
                "words": [],
            }],
        }
        vision = {"schema_version": 1, "events": [
            {"event_id": "v1", "state": "product_appears", "start_ms": 0, "end_ms": 4000, "product_visible": True, "visual_quality": 0.8},
            {"event_id": "v2", "state": "detail_demo", "start_ms": 4000, "end_ms": 9000, "product_visible": True, "visual_quality": 0.9},
        ]}
        edit_spec = compile_edit_spec("展示衣服价格", SKILL)
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ContractError):
                analyze_for_selection(raw_asr, SKILL, temp, vision=vision, edit_spec=edit_spec)

    def test_reference_samples_feed_visual_calibration(self):
        with tempfile.TemporaryDirectory() as temp:
            store = FeedbackStore(Path(temp) / "knowledge.db")
            store.upsert_reference_sample(
                "ref-1", "reference.mp4", skill_id="fashion_live_cn", status="completed",
                data={
                    "visual_profile": {
                        "opening": {"state": "detail_demo", "visual_quality": 0.9},
                        "ending": {"state": "product_appears", "visual_quality": 0.8},
                    },
                    "product_durations_ms": [5000],
                },
            )
            calibration = store.feedback_calibration("fashion_live_cn")
        self.assertEqual(calibration["reference_visual_preferences"]["sample_count"], 1)
        self.assertEqual(calibration["reference_visual_preferences"]["preferred_opening_state"], "detail_demo")
        self.assertEqual(calibration["reference_visual_preferences"]["preferred_ending_state"], "product_appears")

    def test_success_sample_learns_audio_structure_and_duration(self):
        segments = [
            {
                "structure": ["hook", "product_demo"],
                "category_id": "product_demo",
                "text": "这件衣服面料很舒服",
                "src_start_ms": 1000,
                "src_end_ms": 7000,
                "context_complete": True,
            },
            {
                "structure": ["price_cta"],
                "category_id": "price_cta",
                "text": "今天只要九十九元",
                "src_start_ms": 9000,
                "src_end_ms": 12000,
                "context_complete": True,
            },
        ]
        profile = build_audio_success_profile(segments)
        self.assertEqual(profile["segment_count"], 2)
        self.assertEqual(profile["duration_median_by_structure_ms"]["price_cta"], 3000)
        flow = build_flow_profile(profile, {
            "duration_ms": 12000,
            "display_coverage_ratio": 0.9,
            "visual_state_changes": 3,
        })
        self.assertGreater(flow["smoothness_score"], 0.7)
        self.assertEqual(flow["structure_transitions"]["product_demo->price_cta"], 1)
        with tempfile.TemporaryDirectory() as temp:
            store = FeedbackStore(Path(temp) / "knowledge.db")
            store.upsert_reference_sample(
                "audio-ref", "finished.mp4", skill_id="fashion_live_cn",
                status="completed", data={"audio_profile": profile, "flow_profile": flow},
            )
            calibration = store.feedback_calibration("fashion_live_cn")
        audio = calibration["reference_audio_preferences"]
        self.assertEqual(audio["sample_count"], 1)
        self.assertEqual(audio["preferred_opening_structure"], "hook")
        self.assertEqual(audio["duration_median_by_structure_ms"]["price_cta"], 3000)
        self.assertEqual(audio["flow_sample_count"], 1)
        self.assertEqual(audio["structure_transitions"]["product_demo->price_cta"], 1)
        candidate = score_candidate(
            {
                "candidate_id": "candidate-good",
                "structure": ["price_cta"],
                "category_id": "price_cta",
                "text": "今天只要九十九元",
                "duration_ms": 3000,
                "context_complete": True,
                "visual_events": [],
            },
            feedback_calibration=calibration,
        )
        self.assertTrue(candidate["reference_audio_evidence"]["used"])
        self.assertEqual(candidate["reference_audio_evidence"]["target_duration_ms"], 3000)

    def test_paired_alignment_keeps_unmatched_source_as_negative_evidence(self):
        original = [
            {"text": "fabric soft", "start_ms": 0, "end_ms": 3000},
            {"text": "filler greeting", "start_ms": 3000, "end_ms": 5000},
            {"text": "only 99", "start_ms": 5000, "end_ms": 7000},
        ]
        finished = [
            {"text": "fabric soft", "start_ms": 0, "end_ms": 3000},
            {"text": "only 99", "start_ms": 3000, "end_ms": 5000},
        ]
        aligned = align_audio_sentences(original, finished)
        self.assertEqual([item["original_index"] for item in aligned], [0, 2])
        self.assertTrue(all(item["confidence"] >= 0.75 for item in aligned))
        negative = [original[1]]
        profile = build_audio_success_profile(negative)
        self.assertIn("filler", profile["key_term_counts"])
        with tempfile.TemporaryDirectory() as temp:
            store = FeedbackStore(Path(temp) / "knowledge.db")
            store.upsert_reference_sample(
                "pair-ref", "finished.mp4", skill_id="fashion_live_cn",
                status="completed", data={
                    "audio_profile": build_audio_success_profile([original[0], original[2]]),
                    "negative_audio_profile": profile,
                },
            )
            calibration = store.feedback_calibration("fashion_live_cn")
        self.assertEqual(calibration["reference_audio_preferences"]["negative_sample_count"], 1)
        rejected = score_candidate(
            {
                "candidate_id": "filler",
                "structure": ["unknown"],
                "text": "filler greeting",
                "duration_ms": 2000,
                "context_complete": True,
                "visual_events": [],
            },
            feedback_calibration=calibration,
        )
        self.assertGreater(rejected["reference_audio_evidence"]["negative_term_overlap"], 0)

    def test_paired_review_requires_only_uncertain_rows_and_learns_explicit_delete(self):
        original = [
            {"text": "保留的重点话术", "start_ms": 0, "end_ms": 2500},
            {"text": "不确定的废话", "start_ms": 2500, "end_ms": 4500},
        ]
        profile = {
            "alignment": [
                {"original_index": 0, "confidence": 0.62, "original_text": original[0]["text"]},
                {"original_index": 1, "confidence": 0.41, "original_text": original[1]["text"]},
            ],
            "alignment_summary": {"review_required": True, "negative_learning_deferred": True},
            "learning_summary": {},
        }
        reviewed = apply_paired_reference_review(
            profile, [{"alignment_index": 1, "decision": "delete"}], original
        )
        self.assertTrue(reviewed["alignment_summary"]["review_required"])
        self.assertTrue(reviewed["alignment_summary"]["negative_learning_deferred"])
        self.assertEqual(reviewed["negative_audio_profile"]["segment_count"], 1)
        self.assertEqual(reviewed["learning_summary"]["negative_audio_segments_learned"], 1)
        reviewed = apply_paired_reference_review(
            reviewed, [{"alignment_index": 0, "decision": "keep"}], original
        )
        self.assertFalse(reviewed["alignment_summary"]["review_required"])
        self.assertFalse(reviewed["alignment_summary"]["negative_learning_deferred"])
        self.assertEqual(reviewed["review_decisions"], {"1": "delete", "0": "keep"})
        reviewed = apply_paired_reference_review(
            reviewed, [{"alignment_index": 1, "decision": "keep"}], original
        )
        self.assertEqual(reviewed["negative_audio_profile"]["segment_count"], 0)


if __name__ == "__main__":
    unittest.main()
