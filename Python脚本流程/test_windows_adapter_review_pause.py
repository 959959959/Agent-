import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from live_clip_agent.adapters.windows import WindowsJianyingAdapter, _is_human_review_pause


class WindowsAdapterReviewPauseTests(unittest.TestCase):
    def test_step6_needs_review_is_a_successful_human_handoff(self):
        payload = {
            "success": False,
            "status": "needs_review",
            "draft": "C:/draft",
            "failures": [],
        }

        self.assertTrue(_is_human_review_pause(6, 3, payload))

    def test_other_failures_remain_failures(self):
        self.assertFalse(_is_human_review_pause(6, 1, {
            "status": "needs_review", "draft": "C:/draft", "failures": []
        }))
        self.assertFalse(_is_human_review_pause(4, 3, {
            "status": "needs_review", "draft": "C:/draft", "failures": []
        }))
        self.assertFalse(_is_human_review_pause(6, 3, {
            "status": "needs_review", "draft": "C:/draft", "failures": ["bad"]
        }))

    def test_failed_recut_preserves_complete_original_draft(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            draft = root / "draft"
            work = root / "task" / "work"
            draft.mkdir()
            work.mkdir(parents=True)
            (draft / "draft_content.json").write_text("original", encoding="utf-8")
            skill = root / "skill.json"
            skill.write_text("{}", encoding="utf-8")
            result_json = work / "recut_1_result.json"
            adapter = WindowsJianyingAdapter(root)

            def fail_after_mutating_candidate(command, **_kwargs):
                candidate = Path(command[command.index("--draft") + 1])
                self.assertNotEqual(candidate.resolve(), draft.resolve())
                (candidate / "draft_content.json").write_text("partial", encoding="utf-8")
                return SimpleNamespace(returncode=1)

            with mock.patch(
                "live_clip_agent.adapters.windows.subprocess.run",
                side_effect=fail_after_mutating_candidate,
            ):
                with self.assertRaisesRegex(RuntimeError, "自动重剪失败"):
                    adapter.recut(
                        draft, skill, ["change_style_or_reselect_segments"], result_json
                    )

            self.assertEqual(
                (draft / "draft_content.json").read_text(encoding="utf-8"), "original"
            )
            self.assertFalse(any(draft.parent.glob(".draft.liveclip-recut-*")))
            transaction = json.loads(result_json.read_text(encoding="utf-8"))[
                "recut_transaction"
            ]
            self.assertEqual(transaction["state"], "failed_rolled_back")
            self.assertTrue(transaction["original_draft_preserved"])

    def test_successful_recut_can_be_rolled_back_after_downstream_gate_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            draft = root / "draft"
            work = root / "task" / "work"
            draft.mkdir()
            work.mkdir(parents=True)
            (draft / "draft_content.json").write_text("complete-before", encoding="utf-8")
            skill = root / "skill.json"
            skill.write_text("{}", encoding="utf-8")
            result_json = work / "recut_1_result.json"
            adapter = WindowsJianyingAdapter(root)

            def complete_candidate(command, **_kwargs):
                candidate = Path(command[command.index("--draft") + 1])
                (candidate / "draft_content.json").write_text("complete-after", encoding="utf-8")
                return SimpleNamespace(returncode=0)

            with mock.patch(
                "live_clip_agent.adapters.windows.subprocess.run",
                side_effect=complete_candidate,
            ):
                committed = adapter.recut(
                    draft, skill, ["change_style_or_reselect_segments"], result_json
                )

            self.assertEqual(committed, draft)
            self.assertEqual(
                (draft / "draft_content.json").read_text(encoding="utf-8"), "complete-after"
            )
            transaction = json.loads(result_json.read_text(encoding="utf-8"))[
                "recut_transaction"
            ]
            backup = Path(transaction["previous_draft_backup"])
            self.assertTrue(backup.is_dir())
            self.assertEqual(
                (backup / "draft_content.json").read_text(encoding="utf-8"),
                "complete-before",
            )

            self.assertTrue(
                adapter.rollback_recut(draft, result_json, reason="export_readiness_failed")
            )
            self.assertEqual(
                (draft / "draft_content.json").read_text(encoding="utf-8"),
                "complete-before",
            )
            rolled_back = json.loads(result_json.read_text(encoding="utf-8"))[
                "recut_transaction"
            ]
            self.assertEqual(rolled_back["state"], "rolled_back")


if __name__ == "__main__":
    unittest.main()
