import unittest

from live_clip_agent.quality import run_quality_gates
from live_clip_agent.timeline import build_timeline


def _skill(allow_short=True):
    return {
        "duration": {
            "min_seconds": 12,
            "target_seconds": 24,
            "max_seconds": 60,
            "allow_short_when_required_content_complete": allow_short,
            "short_min_seconds": 1,
        },
        "categories": [{"id": "product_demo", "label": "product_demo", "required": True}],
        "quality_gates": {},
    }


def _probe(_path):
    return {
        "format": {"duration": "9.66"},
        "streams": [{"codec_type": "video"}, {"codec_type": "audio"}],
    }


class DurationPolicyTests(unittest.TestCase):
    def test_short_complete_product_is_allowed(self):
        timeline = build_timeline("source", [{
            "category": "product_demo", "text": "product", "src_start_ms": 0, "src_end_ms": 9660,
        }])
        report = run_quality_gates("render.mp4", timeline, _skill(), probe=_probe)
        duration_gate = next(item for item in report["gates"] if item["gate"] == "content_duration")
        self.assertTrue(duration_gate["passed"])
        self.assertTrue(duration_gate["details"]["flexible_short_ok"])

    def test_short_incomplete_product_is_rejected(self):
        timeline = build_timeline("source", [{
            "category": "other", "text": "filler", "src_start_ms": 0, "src_end_ms": 9660,
        }])
        report = run_quality_gates("render.mp4", timeline, _skill(), probe=_probe)
        duration_gate = next(item for item in report["gates"] if item["gate"] == "content_duration")
        self.assertFalse(duration_gate["passed"])
        self.assertFalse(duration_gate["details"]["required_content_complete"])


if __name__ == "__main__":
    unittest.main()
