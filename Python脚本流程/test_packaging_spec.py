from __future__ import annotations

import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent


class PackagingSpecTests(unittest.TestCase):
    def test_dynamic_step_dependencies_collect_complete_agent_package(self):
        spec = (ROOT / "packaging/live_clip_agent.spec").read_text(encoding="utf-8")

        self.assertIn("sys.path.insert(0, str(flow_root))", spec)
        self.assertIn('collect_submodules("live_clip_agent")', spec)
        self.assertIn('"live_clip_agent.selection_boundaries"', spec)
        self.assertIn('"步骤4-切割排序.py"', spec)
        self.assertIn('module_collection_mode={"librosa": "py"}', spec)


if __name__ == "__main__":
    unittest.main()
