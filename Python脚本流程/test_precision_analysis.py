import json
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from live_clip_agent.analysis_pipeline import analyze_for_selection
from live_clip_agent.asr_pipeline import normalize_asr_result, speech_chunks
from live_clip_agent.candidate_ranker import rank_candidates
from live_clip_agent.feedback_store import FeedbackStore
from live_clip_agent.quality import run_quality_gates
from live_clip_agent.timeline import build_timeline
from live_clip_agent.vision_analysis import aggregate_observations, normalize_observation


ROOT = Path(__file__).resolve().parent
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
    def test_asr_v2_applies_explicit_hotwords_and_preserves_confidence(self):
        result = normalize_asr_result(
            sample_asr(),
            {"product_names": ["冰丝防晒衣"], "corrections": {"冰丝防晒一": "冰丝防晒衣"}},
        )
        self.assertEqual(result["schema_version"], 2)
        self.assertIn("冰丝防晒衣", result["sentences"][1]["text"])
        self.assertEqual(result["sentences"][0]["confidence"], 0.98)
        self.assertLessEqual(result["sentences"][0]["cut_end_ms"], result["sentences"][1]["start_ms"])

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

    def test_pipeline_writes_four_artifacts_and_timeline_evidence(self):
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
            self.assertEqual(set(artifacts), {"asr", "vision", "candidates", "ranked"})
            self.assertTrue(all(path.is_file() for path in artifacts.values()))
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
