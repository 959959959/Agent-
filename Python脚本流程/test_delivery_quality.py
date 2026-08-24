from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

from live_clip_agent.delivery_evidence import (
    DraftExportReadinessError,
    collect_delivery_evidence,
    require_draft_export_readiness,
)
from live_clip_agent.quality import run_quality_gates
from live_clip_agent.review_plan import approve_review_plan, build_review_plan
from live_clip_agent.timeline import build_timeline


def _probe(*, duration: float = 16.0, width: int = 1080, height: int = 1920):
    return {
        "format": {"duration": str(duration)},
        "streams": [
            {"index": 0, "codec_type": "video", "codec_name": "h264", "width": width, "height": height},
            {"index": 1, "codec_type": "audio", "codec_name": "aac"},
        ],
    }


def _skill() -> dict:
    return {
        "duration": {
            "min_seconds": 8,
            "target_seconds": 12,
            "max_seconds": 60,
            "allow_short_when_required_content_complete": False,
            "short_min_seconds": 8,
        },
        "categories": [
            {"id": "product_demo", "label": "product", "required": True}
        ],
        "quality_gates": {
            "duration_tolerance_seconds": 0.6,
            "duration_tolerance_seconds_10_30": 0.8,
            "require_vertical_video": True,
            "require_human_review": True,
            "require_product_identity": True,
            "require_valid_product_display": True,
            "required_packaging_evidence": ["subtitle", "bgm", "transition"],
            "forbid_flower_text": True,
        },
    }


class DeliveryQualityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.draft = self.root / "draft"
        self.work = self.root / "work"
        self.draft.mkdir()
        self.work.mkdir()
        self.output = self.root / "render.mp4"
        self.output.write_bytes(b"media")
        self.segments = [
            {
                "candidate_id": "demo-1",
                "category": "product",
                "category_id": "product_demo",
                "src_start_ms": 0,
                "src_end_ms": 8000,
                "src_dur_ms": 8000,
                "text": "product one",
            },
            {
                "candidate_id": "demo-2",
                "category": "product",
                "category_id": "product_demo",
                "src_start_ms": 10000,
                "src_end_ms": 18000,
                "src_dur_ms": 8000,
                "text": "product two",
            },
        ]
        (self.draft / "step4_segments.json").write_text(
            json.dumps(self.segments), encoding="utf-8"
        )
        product = {
            "decision": "pass",
            "expected_product_ids": ["sku-1"],
            "visible_verified_product_ids": ["sku-1"],
            "selected_display_ranges": [
                {"audio_index": 0, "source_range_ms": [20000, 28000]},
                {"audio_index": 1, "source_range_ms": [30000, 38000]},
            ],
        }
        (self.draft / "step6_product_match.json").write_text(
            json.dumps(product), encoding="utf-8"
        )
        (self.draft / "step6_visual_quality.json").write_text(
            json.dumps({"passed": True}), encoding="utf-8"
        )
        plan = build_review_plan("task-1", self.draft, self.work)
        approve_review_plan(
            plan,
            {"items": [{"item_id": "demo-1"}, {"item_id": "demo-2"}]},
            self.work / "approved_plan.snapshot.json",
        )
        self.timeline = build_timeline("task-1", self.segments)

        music = self.draft / "music.mp3"
        music.write_bytes(b"bgm")
        music_md5 = hashlib.md5(b"bgm").hexdigest()
        draft_content = {
            "materials": {
                "audios": [{"id": "audio-1", "music_id": "music-1", "path": str(music)}],
                "texts": [{"id": "text-1", "content": "subtitle"}],
                "transitions": [{"id": "transition-1", "name": "flash"}],
            },
            "tracks": [
                {"type": "text", "name": "subtitle", "segments": [{"material_id": "text-1"}]},
                {"type": "audio", "name": "__liveclip_bgm__", "segments": [{"material_id": "audio-1"}]},
                {
                    "type": "video",
                    "segments": [
                        {"extra_material_refs": ["transition-1"]},
                        {"extra_material_refs": []},
                    ],
                },
            ],
            "liveclip_evidence": {
                "bgm": {"material_id": "music-1", "content_md5": music_md5}
            },
        }
        (self.draft / "draft_content.json").write_text(
            json.dumps(draft_content), encoding="utf-8"
        )
        (self.draft / "subtitle_quality.json").write_text(
            json.dumps({"passed": True, "subtitle_count": 2}), encoding="utf-8"
        )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_collects_complete_delivery_evidence_and_quality_passes(self) -> None:
        evidence = collect_delivery_evidence(self.draft, self.work, self.timeline)
        self.assertTrue(evidence["passed"])
        report = run_quality_gates(
            self.output, self.timeline, _skill(),
            probe=lambda _path: _probe(), delivery_evidence=evidence,
        )
        self.assertTrue(report["passed"])
        self.assertTrue((self.work / "delivery_evidence.json").is_file())

    def test_missing_bgm_and_flower_text_block_official_delivery(self) -> None:
        evidence = collect_delivery_evidence(self.draft, self.work, self.timeline)
        evidence["bgm"]["passed"] = False
        evidence["flower_text"] = {"passed": False, "flower_track_count": 1}
        report = run_quality_gates(
            self.output, self.timeline, _skill(),
            probe=lambda _path: _probe(), delivery_evidence=evidence,
        )
        gates = {gate["gate"]: gate for gate in report["gates"]}
        self.assertFalse(report["passed"])
        self.assertFalse(gates["required_packaging"]["passed"])
        self.assertFalse(gates["flower_text_disabled"]["passed"])

    def test_reads_readable_mirror_after_primary_draft_is_sealed(self) -> None:
        """Exported Jianying 8.9 drafts seal the primary JSON file."""
        plaintext = (self.draft / "draft_content.json").read_text(encoding="utf-8")
        (self.draft / "draft_info.json").write_text(plaintext, encoding="utf-8")
        (self.draft / "draft_content.json").write_text(
            "sealed-base64-draft-content", encoding="ascii"
        )

        evidence = collect_delivery_evidence(self.draft, self.work, self.timeline)

        self.assertTrue(evidence["subtitle"]["passed"])
        self.assertTrue(evidence["bgm"]["passed"])
        self.assertTrue(evidence["transition"]["passed"])
        self.assertTrue(evidence["passed"])

    def test_prefers_richer_mirror_when_primary_is_valid_but_incomplete(self) -> None:
        """Do not let a post-export partial mirror hide the actual BGM track."""
        complete = json.loads((self.draft / "draft_content.json").read_text(encoding="utf-8"))
        (self.draft / "draft_info.json").write_text(
            json.dumps(complete), encoding="utf-8"
        )
        primary = json.loads(json.dumps(complete))
        primary["tracks"] = [track for track in primary["tracks"] if track["type"] == "video"]
        primary.pop("liveclip_evidence", None)
        (self.draft / "draft_content.json").write_text(
            json.dumps(primary), encoding="utf-8"
        )
        evidence = collect_delivery_evidence(self.draft, self.work, self.timeline)
        self.assertTrue(evidence["bgm"]["passed"])
        self.assertIn("draft_info.json", evidence["draft_source"])

    def test_export_readiness_blocks_video_audio_only_draft_before_export(self) -> None:
        draft = json.loads((self.draft / "draft_content.json").read_text(encoding="utf-8"))
        # Simulate a previous complete export mirror. Pre-export validation
        # must not use it to hide the current partial working draft.
        (self.draft / "draft_info.json").write_text(
            json.dumps(draft), encoding="utf-8"
        )
        os.utime(self.draft / "draft_info.json", (1, 1))
        draft["tracks"] = [
            track for track in draft["tracks"] if track.get("type") != "text"
        ]
        (self.draft / "draft_content.json").write_text(
            json.dumps(draft), encoding="utf-8"
        )

        with self.assertRaisesRegex(
            DraftExportReadinessError, "已阻止半成品导出"
        ):
            require_draft_export_readiness(
                self.draft, self.work, self.timeline, _skill()
            )

        readiness = json.loads(
            (self.work / "export_readiness.json").read_text(encoding="utf-8")
        )
        self.assertFalse(readiness["passed"])
        self.assertIn("subtitle", [item["feature"] for item in readiness["failures"]])
        self.assertTrue(readiness["draft_source"].endswith("draft_content.json"))

    def test_export_readiness_accepts_explicit_same_product_transition_waiver(self) -> None:
        draft = json.loads((self.draft / "draft_content.json").read_text(encoding="utf-8"))
        draft["materials"]["transitions"] = []
        for track in draft["tracks"]:
            if track.get("type") == "video":
                for segment in track.get("segments") or []:
                    segment["extra_material_refs"] = []
        draft["liveclip_transition_plan"] = {
            "required_transition_count": 0,
            "required_indices": [],
        }
        (self.draft / "draft_content.json").write_text(
            json.dumps(draft), encoding="utf-8"
        )

        evidence = require_draft_export_readiness(
            self.draft, self.work, self.timeline, _skill()
        )

        self.assertTrue(evidence["transition"]["passed"])
        self.assertTrue(
            json.loads((self.work / "export_readiness.json").read_text(encoding="utf-8"))[
                "passed"
            ]
        )

    def test_relaxed_duration_tolerance_applies_only_to_10_to_30_seconds(self) -> None:
        evidence = {
            "subtitle": {"passed": True},
            "bgm": {"passed": True},
            "transition": {"passed": True},
            "flower_text": {"passed": True},
            "human_review": {"passed": True},
            "product_display": {"passed": True},
        }
        relaxed = run_quality_gates(
            self.output, self.timeline, _skill(),
            probe=lambda _path: _probe(duration=16.75), delivery_evidence=evidence,
        )
        technical = next(gate for gate in relaxed["gates"] if gate["gate"] == "technical_media")
        self.assertTrue(technical["passed"])
        self.assertEqual(technical["details"]["tolerance_seconds"], 0.8)

        strict_skill = _skill()
        strict_skill["quality_gates"] = dict(strict_skill["quality_gates"])
        strict_skill["quality_gates"].pop("duration_tolerance_seconds_10_30")
        strict = run_quality_gates(
            self.output, self.timeline, strict_skill,
            probe=lambda _path: _probe(duration=16.75), delivery_evidence=evidence,
        )
        strict_technical = next(gate for gate in strict["gates"] if gate["gate"] == "technical_media")
        self.assertEqual(strict_technical["details"]["tolerance_seconds"], 0.6)

    def test_human_approval_cannot_bypass_eight_second_minimum(self) -> None:
        too_short = dict(self.segments[0], src_end_ms=7_000, src_dur_ms=7_000)
        short_timeline = build_timeline("task-1", [too_short])
        evidence = {
            "subtitle": {"passed": True},
            "bgm": {"passed": True},
            "transition": {"passed": True},
            "flower_text": {"passed": True},
            "human_review": {"passed": True, "accept_short": True},
            "product_display": {"passed": True},
        }
        report = run_quality_gates(
            self.output, short_timeline, _skill(),
            probe=lambda _path: _probe(duration=7, width=1920, height=1080),
            delivery_evidence=evidence,
        )
        gates = {gate["gate"]: gate for gate in report["gates"]}
        self.assertFalse(gates["content_duration"]["passed"])
        self.assertFalse(gates["technical_media"]["passed"])
        self.assertIn("video_not_vertical", gates["technical_media"]["details"]["failure_reasons"])

    def test_minimum_viability_mode_only_requires_nonempty_audio_video_and_eight_seconds(self) -> None:
        skill = _skill()
        skill["duration"] = dict(skill["duration"])
        skill["duration"]["min_seconds"] = 8
        skill["quality_gates"] = {"minimum_viability_only": True}
        short_timeline = build_timeline("task-1", [self.segments[0]])
        report = run_quality_gates(
            self.output, short_timeline, skill,
            probe=lambda _path: _probe(duration=8, width=1920, height=1080),
            delivery_evidence={},
        )
        gates = {gate["gate"]: gate for gate in report["gates"]}
        self.assertTrue(report["passed"])
        self.assertEqual(set(gates), {"content_duration", "technical_media"})
        self.assertTrue(gates["technical_media"]["passed"])

    def test_minimum_viability_delivers_short_verified_product_as_degraded(self) -> None:
        skill = _skill()
        skill["duration"] = dict(skill["duration"])
        skill["duration"]["min_seconds"] = 8
        skill["quality_gates"] = {"minimum_viability_only": True}
        product_clip = dict(
            self.segments[0],
            category="展示衣服",
            category_id="product_demo",
            src_end_ms=4_000,
            src_dur_ms=4_000,
        )
        short_timeline = build_timeline("task-short", [product_clip])
        report = run_quality_gates(
            self.output, short_timeline, skill,
            probe=lambda _path: _probe(duration=4, width=1920, height=1080),
            delivery_evidence={},
        )

        self.assertTrue(report["passed"])
        self.assertEqual(report["status"], "passed_degraded")
        self.assertIn("source_material_duration_insufficient", report["warnings"])

    def test_full_quality_does_not_require_review_snapshot_when_gate_is_disabled(self) -> None:
        skill = _skill()
        skill["quality_gates"] = dict(skill["quality_gates"])
        skill["quality_gates"]["require_human_review"] = False
        evidence = {
            "subtitle": {"passed": True},
            "bgm": {"passed": True},
            "transition": {"passed": True},
            "flower_text": {"passed": True},
            "product_display": {"passed": True},
        }
        report = run_quality_gates(
            self.output, self.timeline, skill,
            probe=lambda _path: _probe(duration=12, width=1080, height=1920),
            delivery_evidence=evidence,
        )
        review_gate = next(
            gate for gate in report["gates"] if gate["gate"] == "human_review_snapshot"
        )
        self.assertTrue(review_gate["passed"])


if __name__ == "__main__":
    unittest.main()
