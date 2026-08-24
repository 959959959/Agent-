import json
import tempfile
import unittest
from pathlib import Path

from live_clip_agent.candidate_generator import generate_candidates
from live_clip_agent.candidate_ranker import candidate_to_segment
from live_clip_agent.edit_spec import compile_edit_spec
from live_clip_agent.quality import run_quality_gates
from live_clip_agent.timeline import build_timeline


ROOT = Path(__file__).resolve().parents[1]
SKILL_PATH = ROOT / "config/skills/fashion_live_v1.json"


class HumanReviewConstraintTests(unittest.TestCase):
    def setUp(self):
        self.skill = json.loads(SKILL_PATH.read_text(encoding="utf-8"))
        self.spec = compile_edit_spec(
            "开始话术优先从“这件衣服”开始，结束话术截止到“一号链接”",
            self.skill,
        )
        self.sentences = [
            {
                "sentence_id": "opening",
                "start_ms": 0,
                "end_ms": 3780,
                "text": "大家好这是开场",
                "words": [
                    {"text": "大家好", "start_ms": 0, "end_ms": 1000},
                    {"text": "这是开场", "start_ms": 1000, "end_ms": 3780},
                ],
            },
            {
                "sentence_id": "product",
                "start_ms": 3780,
                "end_ms": 7000,
                "text": "这件衣服百分百好看一号链接",
                "words": [
                    {"text": "这件衣服", "start_ms": 4460, "end_ms": 5000},
                    {"text": "百分百好看", "start_ms": 5000, "end_ms": 6000},
                    {"text": "一号链接", "start_ms": 6000, "end_ms": 6500},
                ],
            },
        ]

    def test_review_phrase_trims_existing_group_to_word_timestamps(self):
        candidates = generate_candidates(self.sentences, self.skill, edit_spec=self.spec)
        self.assertTrue(candidates)
        self.assertEqual(candidates[0]["start_ms"], 4460)
        self.assertEqual(candidates[0]["end_ms"], 6500)
        self.assertEqual(self.spec["human_review_constraints"]["resolved_start_ms"], 4460)

    def test_boundary_gate_rejects_timeline_that_starts_at_zero(self):
        timeline = {
            "schema_version": 1,
            "source_id": "task",
            "duration_ms": 2040,
            "clips": [{
                "clip_id": "clip_000",
                "source_id": "task",
                "source_start_ms": 0,
                "source_end_ms": 2040,
                "timeline_start_ms": 0,
                "timeline_end_ms": 2040,
                "category": "product_demo",
            }],
            "packaging": [],
        }
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "render.mp4"
            output.write_bytes(b"render")
            report = run_quality_gates(
                output,
                timeline,
                self.skill,
                probe=lambda _: {
                    "format": {"duration": "2.04"},
                    "streams": [
                        {"codec_type": "video"},
                        {"codec_type": "audio"},
                    ],
                },
                edit_spec=self.spec,
            )
        gate = next(item for item in report["gates"] if item["gate"] == "human_review_boundary")
        self.assertFalse(gate["passed"])

    def test_boundary_gate_reads_resolved_bounds_from_timeline_evidence(self):
        candidates = generate_candidates(self.sentences, self.skill, edit_spec=self.spec)
        self.assertTrue(candidates)
        timeline = build_timeline("task", [candidate_to_segment(candidates[0])])
        unresolved_spec = json.loads(json.dumps(self.spec))
        unresolved_spec["human_review_constraints"].pop("resolved_start_ms", None)
        unresolved_spec["human_review_constraints"].pop("resolved_end_ms", None)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "render.mp4"
            output.write_bytes(b"render")
            report = run_quality_gates(
                output,
                timeline,
                self.skill,
                probe=lambda _: {
                    "format": {"duration": "2.04"},
                    "streams": [{"codec_type": "video"}, {"codec_type": "audio"}],
                },
                edit_spec=unresolved_spec,
            )
        gate = next(item for item in report["gates"] if item["gate"] == "human_review_boundary")
        self.assertTrue(gate["passed"], gate)


if __name__ == "__main__":
    unittest.main()
