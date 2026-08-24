from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from desktop_client.runtime import JobRuntime
from desktop_client.store import ClientStore, now_iso
from live_clip_agent.execution_graph import default_execution_graph
from live_clip_agent.review_plan import build_review_plan, verify_approved_snapshot
from live_clip_agent.task import TaskWorkspace


class ReviewRuntimeTests(unittest.TestCase):
    def test_exit_three_becomes_review_and_approval_resumes_from_step_four(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            data = Path(temporary)
            store = ClientStore(data / "client.sqlite3")
            runtime = JobRuntime(data, data / "client", store)
            job_id = "review-job"
            task = TaskWorkspace(runtime.tasks_dir, task_id=job_id)
            draft = data / "draft"
            draft.mkdir()
            (draft / "draft_content.json").write_text("{}", encoding="utf-8")
            segments = [
                {
                    "candidate_id": "demo",
                    "category_id": "product_demo",
                    "src_start_ms": 0,
                    "src_end_ms": 8000,
                    "src_dur_ms": 8000,
                    "text": "product",
                },
                {
                    "candidate_id": "quote",
                    "category_id": "quote",
                    "src_start_ms": 10000,
                    "src_end_ms": 18000,
                    "src_dur_ms": 8000,
                    "text": "quote",
                },
            ]
            (draft / "step4_segments.json").write_text(
                json.dumps(segments), encoding="utf-8"
            )
            (draft / "step6_product_match.json").write_text(
                json.dumps(
                    {
                        "decision": "PASS",
                        "selected_display_ranges": [
                            {"audio_index": 0, "source_range_ms": [20000, 28000]},
                            {"audio_index": 1, "source_range_ms": [30000, 38000]},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            graph = default_execution_graph()
            for node in graph["nodes"]:
                if int(node["step"]) <= 6:
                    node["status"] = "completed"
            task.write_state(
                {
                    "schema_version": 1,
                    "task_id": job_id,
                    "status": "awaiting_review",
                    "draft": str(draft),
                    "events": [],
                    "execution_graph": graph,
                    "checkpoint": {
                        "current_step": 6,
                        "last_completed_step": 6,
                        "next_action": "await_plan_review",
                        "draft_path": str(draft),
                        "execution_graph": graph,
                    },
                }
            )
            build_review_plan(job_id, draft, task.work_dir)
            created = now_iso()
            store.add_job(
                {
                    "id": job_id,
                    "created_at": created,
                    "updated_at": created,
                    "status": "running",
                    "video_path": str(data / "source.mp4"),
                    "platform": "windows",
                    "mode": "production",
                    "skill_path": str(data / "skill.json"),
                    "style_path": str(data / "style.json"),
                    "manifest_path": str(data / "manifest.json"),
                    "command": [],
                    "log_path": str(data / "job.log"),
                    "task_path": str(task.root),
                }
            )
            try:
                runtime._finish_job(store.get_job(job_id), 3)
                self.assertEqual("awaiting_review", store.get_job(job_id)["status"])
                self.assertIsNone(store.get_job(job_id)["error"])
                self.assertEqual(job_id, runtime.review_plan(job_id)["plan"]["task_id"])

                result = runtime.approve_review_plan(
                    job_id,
                    {
                        "items": [
                            {"item_id": "quote", "src_start_ms": 11000, "src_end_ms": 18000},
                            {"item_id": "demo", "src_start_ms": 1000, "src_end_ms": 8000},
                        ]
                    },
                )
                self.assertEqual("queued", result["job"]["status"])
                self.assertEqual("rerun_approved_plan", result["job"]["next_action"])
                self.assertEqual(job_id, runtime.pending.get_nowait())
                verify_approved_snapshot(task.work_dir / "approved_plan.snapshot.json")
                materialized = json.loads(
                    (draft / "step4_segments.json").read_text(encoding="utf-8")
                )
                self.assertEqual(["quote", "demo"], [item["candidate_id"] for item in materialized])
                resumed = task.load_state()
                self.assertEqual(3, resumed["checkpoint"]["last_completed_step"])
                for node in resumed["execution_graph"]["nodes"]:
                    expected = "completed" if int(node["step"]) < 4 else (
                        "pending" if node["enabled"] else "skipped"
                    )
                    self.assertEqual(expected, node["status"])
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
