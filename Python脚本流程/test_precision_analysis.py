import json
import os
import tempfile
import types
import unittest
from contextlib import closing
from pathlib import Path
from unittest import mock

from live_clip_agent.analysis_pipeline import (
    _supplement_candidates_from_remaining_asr,
    analyze_for_selection,
)
from live_clip_agent.asr_pipeline import normalize_asr_result, speech_chunks
from live_clip_agent.candidate_ranker import rank_candidates, selection_plan_report
from live_clip_agent.candidate_generator import generate_candidates
from live_clip_agent.feedback_store import FeedbackStore
from live_clip_agent.quality import run_quality_gates
from live_clip_agent.timeline import build_timeline
from live_clip_agent.scene_detection import detect_scene_boundaries
from live_clip_agent.vision_analysis import (
    _dashscope_sequence_analyzer,
    aggregate_scene_observations,
    aggregate_observations,
    analyze_candidate_windows,
    normalize_observation,
)


ROOT = Path(__file__).resolve().parent.parent
SKILL = json.loads((ROOT / "config/skills/fashion_live_v1.json").read_text(encoding="utf-8"))


def sample_asr():
    sentences = [
        {"text": "这个品牌做了十几年品质有保证", "start": 0, "end": 4500, "confidence": 0.98},
        {"text": "这件冰丝防晒一面料透气版型显瘦", "start": 4700, "end": 10500, "confidence": 0.96},
        {"text": "今天到手价一百九十九元赶紧上车", "start": 10800, "end": 15500, "confidence": 0.97, "verified_terms": ["一百九十九元"]},
    ]
    words = [
        {"text": item["text"], "start": item["start"], "end": item["end"], "probability": item["confidence"]}
        for item in sentences
    ]
    return {"language": "zh", "words": words, "sentences": sentences}


class PrecisionAnalysisTests(unittest.TestCase):
    def test_supplement_recovers_remaining_reviewable_asr_outside_locked_ranges(self):
        sentences = [
            {
                "sentence_id": "locked", "text": "这件衣服的面料和版型很好",
                "start_ms": 0, "end_ms": 4000, "cut_start_ms": 0,
                "cut_end_ms": 4000, "confidence": 0.95,
            },
            {
                "sentence_id": "remaining", "text": "这件衣服的做工细节很漂亮",
                "start_ms": 5000, "end_ms": 9000, "cut_start_ms": 5000,
                "cut_end_ms": 9000, "confidence": 0.92,
            },
            {
                "sentence_id": "hard-discard", "text": "这件衣服上身很好看",
                "start_ms": 10000, "end_ms": 14000, "cut_start_ms": 10000,
                "cut_end_ms": 14000, "confidence": 0.95,
                "selection_forced_discard": True,
            },
        ]
        candidates = _supplement_candidates_from_remaining_asr(
            sentences, [], [(0, 4000)], SKILL, [],
        )

        self.assertEqual([item["candidate_id"] for item in candidates], ["supplement_asr_00001"])
        self.assertEqual(candidates[0]["structure"], ["product_demo"])
        self.assertTrue(candidates[0]["review_only_candidate"])
        self.assertIn("requires_human_review", candidates[0]["risk_flags"])

    def test_candidate_generation_does_not_bridge_unselected_speech(self):
        labels = {item["id"]: item["label"] for item in SKILL["categories"]}
        sentences = [
            {
                "sentence_id": "s0", "text": "hook", "start_ms": 0, "end_ms": 1000,
                "confidence": 0.95, "words": [
                    {"text": "hook", "start_ms": 100, "end_ms": 900}
                ],
            },
            {
                "sentence_id": "s1", "text": "filler", "start_ms": 1100, "end_ms": 2500,
                "confidence": 0.95, "words": [
                    {"text": "filler", "start_ms": 1200, "end_ms": 2400}
                ],
            },
            {
                "sentence_id": "s2", "text": "product detail", "start_ms": 2600, "end_ms": 4000,
                "confidence": 0.95, "words": [
                    {"text": "product", "start_ms": 2700, "end_ms": 3900}
                ],
            },
        ]
        result = generate_candidates(
            sentences,
            SKILL,
            classifier=lambda _sentences, _skill: [
                (0, labels["hook"]),
                (1, "discard"),
                (2, labels["product_demo"]),
            ],
        )
        self.assertEqual(len(result), 2)
        self.assertEqual((result[0]["start_ms"], result[0]["end_ms"]), (0, 1000))
        self.assertEqual((result[1]["start_ms"], result[1]["end_ms"]), (2600, 4000))
        self.assertNotIn("s1", result[0]["boundary_evidence"]["sentence_ids"])
        self.assertNotIn("s1", result[1]["boundary_evidence"]["sentence_ids"])

    def test_candidate_generation_only_merges_short_silence_between_selected_sentences(self):
        labels = {item["id"]: item["label"] for item in SKILL["categories"]}
        sentences = [
            {"sentence_id": "s0", "text": "hook", "start_ms": 0, "end_ms": 1000, "words": []},
            {"sentence_id": "s1", "text": "detail", "start_ms": 1300, "end_ms": 2500, "words": []},
        ]
        result = generate_candidates(
            sentences,
            SKILL,
            classifier=lambda _sentences, _skill: [(0, labels["hook"]), (1, labels["product_demo"])],
        )
        self.assertEqual(len(result), 1)
        self.assertEqual((result[0]["start_ms"], result[0]["end_ms"]), (0, 2500))

    def test_semantic_boundaries_keep_non_contiguous_sales_take(self):
        """Keep a short product anchor, skip unrelated speech, then join the demo."""
        labels = {item["id"]: item["label"] for item in SKILL["categories"]}
        sentences = [
            {"sentence_id": "anchor", "text": "\u8fd9\u4e2a\u505a\u7684\u662f", "start_ms": 28080, "end_ms": 29000, "words": []},
            {"sentence_id": "filler_1", "text": "\u7ed9\u4f60\u4eec\u6765\u4e2a\u793c\u7269", "start_ms": 30320, "end_ms": 31420, "words": []},
            {"sentence_id": "filler_2", "text": "\u6599\u5b50\u5f88\u597d", "start_ms": 32740, "end_ms": 34360, "words": []},
            {"sentence_id": "filler_3", "text": "\u56e0\u4e3a\u4f60\u611f\u53d7\u4e00\u4e0b", "start_ms": 35240, "end_ms": 36180, "words": []},
            {"sentence_id": "filler_4", "text": "\u6211\u4eec\u505a\u7684\u662f", "start_ms": 37660, "end_ms": 38760, "words": []},
            {"sentence_id": "demo_1", "text": "\u5962\u54c1\u4ee3\u52a0\u5de5", "start_ms": 38760, "end_ms": 40560, "words": []},
            {"sentence_id": "demo_2", "text": "\u4e9a\u9ebb\u548c\u8d28\u611f", "start_ms": 40560, "end_ms": 43800, "words": []},
            {"sentence_id": "demo_3", "text": "\u624b\u5de5\u7a7f\u7684\u73e0\u5b50\u548c\u6210\u672c", "start_ms": 50600, "end_ms": 55000, "words": []},
        ]
        result = generate_candidates(
            sentences,
            SKILL,
            classifier=lambda items, _skill: [
                (index, "discard" if item["sentence_id"].startswith("filler_") else labels["product_demo"])
                for index, item in enumerate(items)
            ],
        )
        ranges = [(item["start_ms"], item["end_ms"]) for item in result]
        self.assertEqual(ranges, [(28080, 29000), (38760, 43800), (50600, 55000)])
        self.assertNotIn("filler_1", result[0]["boundary_evidence"]["sentence_ids"])
        self.assertNotIn("filler_4", result[1]["boundary_evidence"]["sentence_ids"])
        self.assertTrue(all(end <= 29000 or start >= 38760 for start, end in ranges))

    def test_cta_anchor_cuts_trailing_words_inside_one_asr_sentence(self):
        labels = {item["id"]: item["label"] for item in SKILL["categories"]}
        sentence = {
            "sentence_id": "cta_sentence",
            "text": "这件面料很好一号链接后面这些话不要保留",
            "start_ms": 10000,
            "end_ms": 14000,
            "words": [
                {"text": "这件", "start_ms": 10000, "end_ms": 10100},
                {"text": "面料", "start_ms": 10100, "end_ms": 10300},
                {"text": "很好", "start_ms": 10300, "end_ms": 10500},
                {"text": "一号链接", "start_ms": 10500, "end_ms": 10800},
                {"text": "后面这些话不要保留", "start_ms": 10800, "end_ms": 14000},
            ],
        }
        result = generate_candidates(
            [sentence],
            SKILL,
            classifier=lambda _items, _skill: [(0, labels["product_demo"])],
        )
        self.assertEqual(len(result), 1)
        self.assertEqual((result[0]["start_ms"], result[0]["end_ms"]), (10000, 14000))
        self.assertEqual(result[0]["text"], "这件面料很好一号链接后面这些话不要保留")
        # A CTA phrase inside a product-demo sentence is evidence, not a
        # terminal boundary; the full sentence remains part of the take.
        self.assertNotIn("price_cta", result[0]["structure"])
        self.assertFalse(result[0]["has_end_anchor"])

    def test_intermediate_cta_does_not_end_product_explanation(self):
        labels = {item["id"]: item["label"] for item in SKILL["categories"]}
        sentences = [
            {"sentence_id": "hook", "text": "商品品质很稳定", "start_ms": 0, "end_ms": 3000, "words": []},
            {"sentence_id": "cta_1", "text": "先给大家上链接看一下", "start_ms": 3000, "end_ms": 6000, "words": []},
            {"sentence_id": "detail", "text": "这个袖口和腰线继续讲清楚", "start_ms": 6000, "end_ms": 9000, "words": []},
            {"sentence_id": "cta_2", "text": "喜欢的直接上车下单", "start_ms": 9000, "end_ms": 12000, "words": []},
        ]
        result = generate_candidates(
            sentences,
            SKILL,
            classifier=lambda items, _skill: [
                (index, labels["product_demo"]) for index, _item in enumerate(items)
            ],
        )
        self.assertEqual(len(result), 1)
        self.assertEqual((result[0]["start_ms"], result[0]["end_ms"]), (0, 12000))
        self.assertEqual(
            result[0]["boundary_evidence"]["semantic_end_sentence_ids"],
            ["cta_1", "cta_2"],
        )
        self.assertEqual(
            result[0]["boundary_evidence"]["sentence_ids"],
            ["hook", "cta_1", "detail", "cta_2"],
        )

    def test_asr_v2_applies_explicit_hotwords_and_preserves_confidence(self):
        result = normalize_asr_result(
            sample_asr(),
            {"product_names": ["冰丝防晒衣"], "corrections": {"冰丝防晒一": "冰丝防晒衣"}},
        )
        self.assertEqual(result["schema_version"], 2)
        self.assertIn("冰丝防晒衣", result["sentences"][1]["text"])
        self.assertEqual(result["sentences"][0]["confidence"], 0.98)
        self.assertLessEqual(result["sentences"][0]["cut_end_ms"], result["sentences"][1]["start_ms"])

    def test_single_character_hotwords_do_not_rewrite_the_transcript(self):
        result = normalize_asr_result(
            {"words": [{"text": "价格是300多一套去搭", "start": 0, "end": 2000}]},
            {"corrections": {"是": "丝", "单": "搭", "子": "次"}},
        )
        self.assertEqual(result["words"][0]["text"], "价格是300多一套去搭")

    def test_long_audio_is_planned_as_bounded_overlapping_chunks(self):
        chunks = speech_chunks(300_000)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(30_000 <= item["end_ms"] - item["start_ms"] <= 90_000 for item in chunks[:-1]))
        self.assertLess(chunks[1]["start_ms"], chunks[0]["end_ms"])

    def test_vision_failure_is_unknown_and_events_are_merged(self):
        failed = normalize_observation({}, 0)
        self.assertEqual(failed["state"], "unknown")
        self.assertIn("vision_unavailable", failed["risk_flags"])
        result = aggregate_observations([
            {"timestamp_ms": 0, "state": "detail_demo", "visual_quality": 0.8, "confidence": 0.9},
            {"timestamp_ms": 2000, "state": "detail_demo", "visual_quality": 1.0, "confidence": 0.9},
        ])
        self.assertEqual(len(result["events"]), 1)
        self.assertEqual(result["events"][0]["start_ms"], 0)
        self.assertEqual(result["events"][0]["end_ms"], 4000)

    def test_vision_score_labels_are_normalized(self):
        observation = normalize_observation({
            "state": "detail_demo",
            "motion_score": "low",
            "visual_quality": "medium",
            "confidence": "high",
        }, 0)
        self.assertEqual(observation["motion_score"], 0.25)
        self.assertEqual(observation["visual_quality"], 0.5)
        self.assertEqual(observation["confidence"], 0.75)

    def test_vision_product_signature_separates_different_garments(self):
        result = aggregate_observations([
            {"timestamp_ms": 0, "state": "detail_demo", "garment_type": "上衣", "garment_color": "白色", "garment_pattern": "纯色"},
            {"timestamp_ms": 2000, "state": "detail_demo", "garment_type": "裙子", "garment_color": "红色", "garment_pattern": "纯色"},
        ])
        self.assertEqual(len(result["events"]), 2)
        self.assertEqual(result["events"][0]["product_id"], "上衣|白色|纯色")
        self.assertEqual(result["events"][1]["product_id"], "裙子|红色|纯色")

    def test_scene_detection_preserves_candidate_context_and_exact_boundaries(self):
        windows = [
            {"candidate_id": "a", "start_ms": 1000, "end_ms": 5000, "text": "白色上衣"},
            {"candidate_id": "b", "start_ms": 4800, "end_ms": 9000, "text": "版型显瘦"},
        ]

        def detector(_source, start_ms, end_ms):
            self.assertEqual((start_ms, end_ms), (1000, 9000))
            return [(1000, 4200), (4200, 9000)]

        result = detect_scene_boundaries("video.mp4", windows, detector=detector)
        self.assertEqual(result["status"], "detected")
        self.assertEqual(
            [(item["start_ms"], item["end_ms"]) for item in result["scenes"]],
            [(1000, 4200), (4200, 9000)],
        )
        self.assertEqual(result["scenes"][0]["window_ids"], ["a"])
        self.assertEqual(result["scenes"][1]["window_ids"], ["a", "b"])

    def test_scene_observations_keep_display_and_identity_evidence(self):
        result = aggregate_scene_observations([{
            "scene_id": "scene_1",
            "start_ms": 1200,
            "end_ms": 4600,
            "boundary_source": "pyscenedetect",
            "state": "detail_demo",
            "product_visible": True,
            "garment_type": "上衣",
            "garment_color": "白色",
            "garment_pattern": "纯色",
            "product_identity": "matched",
            "display_validity": "valid",
            "detail_alignment_score": 0.86,
            "confidence": 0.92,
        }])
        event = result["events"][0]
        self.assertEqual((event["start_ms"], event["end_ms"]), (1200, 4600))
        self.assertEqual(event["product_identity"], "matched")
        self.assertEqual(event["display_validity"], "valid")
        self.assertEqual(event["scene_ids"], ["scene_1"])

    def test_qwen3_sequence_request_sends_ordered_frames_as_video(self):
        response = types.SimpleNamespace(
            status_code=200,
            output=types.SimpleNamespace(choices=[types.SimpleNamespace(
                message=types.SimpleNamespace(content=[{
                    "text": '{"state":"detail_demo","product_visible":true,'
                    '"product_identity":"matched","display_validity":"valid"}'
                }])
            )]),
        )
        with tempfile.TemporaryDirectory() as temp:
            frames = [Path(temp) / f"{index}.jpg" for index in range(4)]
            for frame in frames:
                frame.write_bytes(b"jpeg")
            with mock.patch(
                "dashscope.MultiModalConversation.call", return_value=response
            ) as call, mock.patch(
                "live_clip_agent.model_runtime.role_model", return_value="qwen3-vl-flash"
            ):
                result = _dashscope_sequence_analyzer(frames, {
                    "start_ms": 1000,
                    "end_ms": 5000,
                    "context_texts": ["白色上衣面料柔软"],
                })
        self.assertEqual(result["product_identity"], "matched")
        self.assertEqual(call.call_args.kwargs["model"], "qwen3-vl-flash")
        content = call.call_args.kwargs["messages"][0]["content"]
        self.assertEqual(len(content[0]["video"]), 4)
        self.assertTrue(all(item.startswith("data:image/jpeg;base64,") for item in content[0]["video"]))

    def test_candidate_scene_analysis_uses_one_sequence_call_per_scene(self):
        def fake_extract(command, **_kwargs):
            Path(command[-1]).write_bytes(b"frame")
            return types.SimpleNamespace(returncode=0)

        def detector(_source, _start, _end):
            return [(0, 4000), (4000, 8000)]

        analyzed: list[tuple[int, int, int]] = []

        def sequence_analyzer(frames, scene):
            analyzed.append((scene["start_ms"], scene["end_ms"], len(frames)))
            return {
                "state": "detail_demo",
                "product_visible": True,
                "display_validity": "valid",
                "visual_quality": 0.9,
                "confidence": 0.9,
            }

        with mock.patch(
            "live_clip_agent.vision_analysis.subprocess.run", side_effect=fake_extract
        ):
            result = analyze_candidate_windows(
                "video.mp4",
                [{"candidate_id": "a", "start_ms": 0, "end_ms": 8000, "text": "面料柔软"}],
                sequence_analyzer=sequence_analyzer,
                scene_detector=detector,
            )
        self.assertEqual(analyzed, [(0, 4000, 4), (4000, 8000, 4)])
        self.assertEqual(result["analysis_mode"], "scene_sequence")
        self.assertEqual(result["analysis_scope"], "candidate_scenes")
        self.assertEqual(result["sampled_frame_count"], 8)
        self.assertEqual(result["events"][0]["end_ms"], 8000)

    def test_scene_identity_conflict_is_a_hard_candidate_gate(self):
        ranked = rank_candidates([{
            "candidate_id": "conflict",
            "start_ms": 0,
            "end_ms": 4000,
            "duration_ms": 4000,
            "text": "这件白色上衣面料柔软",
            "structure": ["product_demo"],
            "context_complete": True,
            "risk_flags": ["product_identity_conflict"],
            "visual_events": [{
                "state": "detail_demo",
                "product_visible": True,
                "visual_quality": 0.9,
            }],
        }], SKILL)
        self.assertTrue(ranked[0]["hard_reject"])
        self.assertEqual(ranked[0]["penalties"]["product_identity_conflict"], 1.0)

    def test_selection_plan_exposes_scene_identity_and_display_status(self):
        report = selection_plan_report([{
            "candidate_id": "approved",
            "src_start_ms": 0,
            "src_end_ms": 4000,
            "product_id": "上衣|白色|纯色",
            "visual_events": [{
                "analysis_mode": "scene_sequence",
                "product_identity": "matched",
                "display_validity": "valid",
            }],
        }], SKILL)
        self.assertEqual(report["product_identity_status"], "known")
        self.assertEqual(report["display_validity_status"], "valid")

    def test_candidate_vision_analysis_caps_cloud_frames(self):
        def fake_extract(command, **_kwargs):
            Path(command[-1]).write_bytes(b"frame")
            return types.SimpleNamespace(returncode=0)

        windows = [{"start_ms": 0, "end_ms": 20_000}]
        with mock.patch.dict(os.environ, {"LIVE_CLIP_VISION_MAX_FRAMES": "3"}), mock.patch(
            "live_clip_agent.vision_analysis.subprocess.run", side_effect=fake_extract
        ) as extract:
            result = analyze_candidate_windows(
                "video.mp4",
                windows,
                analyzer=lambda _frame: {"state": "detail_demo", "visual_quality": "medium"},
            )
        self.assertEqual(extract.call_count, 3)
        self.assertEqual(result["analysis_scope"], "candidate_windows")

    def test_candidate_vision_analysis_is_unlimited_by_default(self):
        def fake_extract(command, **_kwargs):
            Path(command[-1]).write_bytes(b"frame")
            return types.SimpleNamespace(returncode=0)

        windows = [{"start_ms": 0, "end_ms": 10_000}]
        with mock.patch.dict(os.environ, {
            "LIVE_CLIP_VISION_MAX_FRAMES": "",
            "LIVE_CLIP_VISION_BUDGET_SECONDS": "",
        }), mock.patch(
            "live_clip_agent.vision_analysis.subprocess.run", side_effect=fake_extract
        ) as extract:
            analyze_candidate_windows(
                "video.mp4",
                windows,
                analyzer=lambda _frame: {"state": "detail_demo", "visual_quality": "high"},
            )
        self.assertEqual(extract.call_count, 5)

    def test_pipeline_writes_selection_plan_and_timeline_evidence(self):
        vision = aggregate_observations([
            {"timestamp_ms": 0, "state": "product_appears", "product_visible": True, "visual_quality": 0.9, "confidence": 0.9},
            {"timestamp_ms": 6000, "state": "detail_demo", "product_visible": True, "visual_quality": 0.95, "confidence": 0.95},
            {"timestamp_ms": 12000, "state": "price_visible", "price_visible": True, "ocr_text": ["直播价199"], "visual_quality": 0.9, "confidence": 0.9},
        ], sample_interval_ms=4000)
        with tempfile.TemporaryDirectory() as temp:
            segments, artifacts = analyze_for_selection(
                sample_asr(), SKILL, temp, vision=vision,
                hotwords={"corrections": {"冰丝防晒一": "冰丝防晒衣"}},
            )
            self.assertEqual(
            set(artifacts), {"asr", "vision", "candidates", "ranked", "plan", "review_route"}
            )
            self.assertTrue(all(path.is_file() for path in artifacts.values()))
            plan = json.loads(artifacts["plan"].read_text(encoding="utf-8"))
            self.assertIn(plan["duration_decision"], {"pass", "review"})
            timeline = build_timeline("session-1", segments)
            self.assertGreater(timeline["clips"][0]["content_score"], 0)
            self.assertTrue(timeline["clips"][0]["evidence"]["visual_events"])
            self.assertIn("selection_reason", timeline["clips"][0])

    def test_ranker_deduplicates_similar_candidates(self):
        base = {
            "start_ms": 0, "end_ms": 5000, "duration_ms": 5000,
            "structure": ["hook"], "categories": ["爆点"], "context_complete": True,
            "text": "这件衣服品质真的特别好", "visual_events": [], "risk_flags": [],
        }
        ranked = rank_candidates([
            {**base, "candidate_id": "candidate_1"},
            {**base, "candidate_id": "candidate_2", "start_ms": 6000, "end_ms": 11000},
        ], SKILL)
        self.assertEqual(len(ranked), 1)

    def test_new_quality_gates_can_block_unverified_price(self):
        skill = json.loads(json.dumps(SKILL))
        skill["quality_gates"]["require_verified_numbers"] = True
        timeline = build_timeline("source", [{
            "category": "爆点", "structure": ["hook", "product_demo"],
            "text": "到手一百元", "src_start_ms": 0, "src_end_ms": 13000,
            "risk_flags": ["unverified_number_or_price"],
        }])
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "result.mp4"
            output.write_bytes(b"x")
            report = run_quality_gates(output, timeline, skill, probe=lambda _: {
                "format": {"duration": "13"},
                "streams": [{"codec_type": "video"}, {"codec_type": "audio"}],
            })
        gate = next(item for item in report["gates"] if item["gate"] == "subtitle_numbers")
        self.assertFalse(gate["passed"])

    def test_feedback_store_persists_analysis_and_edits(self):
        asr = normalize_asr_result(sample_asr())
        vision = {"schema_version": 1, "events": []}
        candidate = {"candidate_id": "candidate_1", "content_score": 0.8}
        with tempfile.TemporaryDirectory() as temp:
            store = FeedbackStore(Path(temp) / "feedback.db")
            store.save_analysis("session-1", "live.mp4", asr, vision, [candidate])
            edit_id = store.record_edit("session-1", "candidate_1", "keep", candidate, candidate)
            with closing(store.connect()) as connection:
                count = connection.execute("SELECT COUNT(*) FROM clip_candidates").fetchone()[0]
            self.assertEqual(count, 1)
            self.assertGreater(edit_id, 0)


if __name__ == "__main__":
    unittest.main()
