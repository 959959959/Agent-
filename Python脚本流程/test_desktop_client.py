from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from live_clip_agent.contracts import load_model_profile, load_skill
from live_clip_agent.feedback_store import FeedbackStore
from desktop_client.runtime import JobRuntime
from desktop_client.runtime_lock import RuntimeOwnershipError
from desktop_client.server import ApplicationServer, DesktopApplication, RequestHandler, decode_log_bytes
from desktop_client.store import ClientStore, now_iso


FLOW_ROOT = Path(__file__).resolve().parent
ROOT = FLOW_ROOT.parent
SAMPLE = ROOT / ".codex_tmp/report_test/sample.mp4"
SKILL = ROOT / "config/skills/fashion_live_v1.json"
STYLE = ROOT / "config/style_packs/fashion_clean_red.json"
HUMAN_FEEDBACK_STYLE = ROOT / "config/style_packs/fashion_human_feedback_replay.json"
MANIFEST = ROOT / "config/manifests/local_v1.json"


class DesktopClientTests(unittest.TestCase):
    def test_stale_skill_retry_resolves_to_current_bundled_skill(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            data = Path(temporary)
            stale_root = data / "old-client" / "skills" / "fashion-live-clip"
            stale_root.mkdir(parents=True)
            stale = stale_root / "skill.json"
            payload = json.loads(
                (ROOT / "skills/fashion-live-clip/skill.json").read_text(encoding="utf-8")
            )
            payload["version"] = "1.9.4"
            stale.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            store = ClientStore(data / "client.sqlite3")
            runtime = JobRuntime(ROOT, data, store)
            try:
                resolved = runtime.current_skill_path(stale)
                self.assertEqual(
                    resolved,
                    (ROOT / "skills/fashion-live-clip/skill.json").resolve(),
                )
                self.assertEqual(load_skill(resolved)["version"], "1.9.9")
            finally:
                store.close()

    def test_enqueue_snapshots_paired_experience_for_legacy_child_steps(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            data = Path(temporary)
            store = ClientStore(data / "client.sqlite3")
            runtime = JobRuntime(ROOT, data, store)
            feedback = FeedbackStore(runtime.tasks_dir / "knowledge.db")
            feedback.upsert_reference_sample(
                "paired-success", "finished.mp4", skill_id="fashion_live_cn",
                status="completed", data={
                    "audio_profile": {
                        "segment_count": 1,
                        "phrase_examples": ["这件衣服两三万块钱"],
                        "structure_counts": {"product_demo": 1},
                        "content_kind_counts": {"product_demo": 1},
                    },
                },
            )
            try:
                job = runtime.enqueue(SAMPLE, "windows", "prepare", SKILL, STYLE, MANIFEST)
                snapshot = json.loads(Path(job["skill_snapshot_path"]).read_text(encoding="utf-8"))
                self.assertIn("experience_policy", snapshot)
                self.assertIn(
                    "这件衣服两三万块钱",
                    snapshot["experience_policy"]["asr"]["preferred_terms"],
                )
            finally:
                store.close()

    def test_frozen_runtime_prefers_user_model_profile_override_over_bundled_name(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            data = Path(temporary)
            store = ClientStore(data / "client.sqlite3")
            runtime = JobRuntime(ROOT, data, store)
            override_root = data / "model_profiles"
            override_root.mkdir(parents=True)
            override = override_root / "deepseek_supervisor_qwen_media.json"
            profile = json.loads(
                (ROOT / "config/model_profiles/deepseek_supervisor_qwen_media.json").read_text(encoding="utf-8")
            )
            profile["steps"]["segment_classification"] = {
                "provider": "dashscope", "model": "qwen-plus", "endpoint": "text"
            }
            override.write_text(json.dumps(profile, ensure_ascii=False), encoding="utf-8")
            stale_bundled = ROOT / "config/model_profiles/deepseek_supervisor_qwen_media.json"
            try:
                with mock.patch.object(sys, "frozen", True, create=True):
                    resolved = runtime._resolve_config(stale_bundled, "model_profiles")
                self.assertEqual(resolved, override.resolve())
            finally:
                store.close()

    def test_frozen_enqueue_snapshots_current_user_model_profile(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            data = Path(temporary)
            store = ClientStore(data / "client.sqlite3")
            runtime = JobRuntime(ROOT, data, store)
            override_root = data / "model_profiles"
            override_root.mkdir(parents=True)
            override = override_root / "deepseek_supervisor_qwen_media.json"
            profile = json.loads(
                (ROOT / "config/model_profiles/deepseek_supervisor_qwen_media.json").read_text(encoding="utf-8")
            )
            profile["steps"]["segment_classification"] = {
                "provider": "dashscope", "model": "qwen-plus", "endpoint": "text"
            }
            override.write_text(json.dumps(profile, ensure_ascii=False), encoding="utf-8")
            try:
                with mock.patch.object(sys, "frozen", True, create=True):
                    job = runtime.enqueue(
                        SAMPLE, "windows", "prepare", SKILL, STYLE, MANIFEST,
                        ROOT / "config/model_profiles/deepseek_supervisor_qwen_media.json",
                    )
                snapshot = load_model_profile(job["model_profile_path"])
                self.assertEqual(snapshot["steps"]["segment_classification"]["model"], "qwen-plus")
                self.assertEqual(snapshot["steps"]["segment_classification"]["endpoint"], "text")
            finally:
                store.close()

    def test_mixed_utf8_and_gb18030_log_is_readable(self):
        content = (
            "[2026-07-23] start LiveClipAgent\n".encode("utf-8")
            + "复制视频...\n草稿创建完成！\n".encode("gb18030")
            + "RuntimeError: missing CUDA DLL\n".encode("utf-8")
        )
        decoded = decode_log_bytes(content)
        self.assertIn("复制视频", decoded)
        self.assertIn("草稿创建完成", decoded)
        self.assertIn("missing CUDA DLL", decoded)

    def test_combined_entrypoint_exposes_desktop_and_agent_modes(self):
        desktop = subprocess.run(
            [sys.executable, str(FLOW_ROOT / "run_desktop_client.py"), "--help"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=10,
        )
        agent = subprocess.run(
            [sys.executable, str(FLOW_ROOT / "run_desktop_client.py"), "--agent", "--help"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=10,
        )
        self.assertEqual(desktop.returncode, 0)
        self.assertIn("--data-dir", desktop.stdout)
        self.assertEqual(agent.returncode, 0)
        self.assertIn("--prepare-only", agent.stdout)

    def test_combined_entrypoint_bundles_dialog_helper(self):
        result = subprocess.run(
            [sys.executable, str(FLOW_ROOT / "run_desktop_client.py"), "--dialog-helper", "--help"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=10,
        )
        self.assertEqual(result.returncode, 0)
        self.assertIn("{video,folder}", result.stdout)

    def test_static_web_resources_are_served(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            app, server, thread, base = self._start_server(Path(temporary))
            try:
                expected = {
                    "/": ("text/html", "Live Clip Agent"),
                    "/styles.css": ("text/css", ".app-shell"),
                    "/modal.css": ("text/css", ".modal-backdrop"),
                    "/agent.css": ("text/css", ".agent-layout"),
                    "/app.js": ("javascript", "/api/bootstrap"),
                    "/vendor/lucide.min.js": ("javascript", "lucide"),
                }
                for path, (content_type, marker) in expected.items():
                    response = urllib.request.urlopen(base + path)
                    body = response.read().decode("utf-8")
                    self.assertIn(content_type, response.headers["Content-Type"])
                    self.assertIn(marker, body)
                index = urllib.request.urlopen(base + "/").read().decode("utf-8")
                self.assertIn("manual-video-path", index)
                self.assertIn("manual-watch-path", index)
                self.assertIn("path-modal", index)
                self.assertIn("modal-choose-folder-btn", index)
                self.assertIn("配置预演（不剪辑）", index)
                self.assertIn("agent-model-profile", index)
                self.assertIn("Skills", index)
                self.assertIn("metric-queued-help", index)
                self.assertIn("agent-choose-folder-btn", index)
                self.assertIn("clear-recent-btn", index)
                app_js = urllib.request.urlopen(base + "/app.js").read().decode("utf-8")
                self.assertIn("队列暂停中", app_js)
                self.assertIn("处理中 · 完成后暂停", app_js)
                self.assertIn("refresh({hydrateForms:false})", app_js)
                self.assertIn("保存内置 Profile 修改", app_js)
                self.assertIn("hydrateProfileIdentity", app_js)
                self.assertIn("video_paths:state.agentVideos", app_js)
                self.assertIn("/api/queue/clear-recent", app_js)
            finally:
                self._stop_server(app, server, thread)

    def test_authenticated_api_creates_prepare_job(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            app, server, thread, base = self._start_server(Path(temporary))
            try:
                bootstrap = json.loads(urllib.request.urlopen(base + "/api/bootstrap").read())
                payload = json.dumps({
                    "video_path": str(SAMPLE),
                    "platform": "macos",
                    "mode": "prepare",
                    "skill_path": str(SKILL),
                    "style_path": str(STYLE),
                    "manifest_path": str(MANIFEST),
                }).encode("utf-8")
                request = urllib.request.Request(
                    base + "/api/jobs",
                    data=payload,
                    headers={
                        "Content-Type": "application/json",
                        "X-Live-Clip-Token": bootstrap["token"],
                    },
                    method="POST",
                )
                job = json.loads(urllib.request.urlopen(request).read())["job"]
                deadline = time.time() + 20
                while time.time() < deadline:
                    current = json.loads(
                        urllib.request.urlopen(base + f"/api/jobs/{job['id']}").read()
                    )["job"]
                    if current["status"] in {"completed", "failed", "cancelled"}:
                        break
                    time.sleep(0.1)
                self.assertEqual(current["status"], "completed")
                self.assertEqual(current["platform"], "macos")
                self.assertTrue((Path(current["task_path"]) / "task.json").is_file())
            finally:
                self._stop_server(app, server, thread)

    def test_authenticated_api_enqueues_supported_videos_from_folder(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            data_dir = Path(temporary)
            source_dir = data_dir / "incoming"
            source_dir.mkdir()
            (source_dir / "one.mp4").write_bytes(SAMPLE.read_bytes())
            (source_dir / "two.mov").write_bytes(SAMPLE.read_bytes())
            (source_dir / "ignore.txt").write_text("not a video", encoding="utf-8")
            app, server, thread, base = self._start_server(data_dir / "client")
            try:
                bootstrap = json.loads(urllib.request.urlopen(base + "/api/bootstrap").read())
                payload = json.dumps({
                    "video_path": str(source_dir),
                    "platform": "windows",
                    "mode": "prepare",
                    "skill_path": bootstrap["settings"]["default_skill"],
                    "style_path": bootstrap["settings"]["default_style"],
                    "manifest_path": bootstrap["settings"]["default_manifest"],
                }).encode("utf-8")
                request = urllib.request.Request(
                    base + "/api/jobs",
                    data=payload,
                    headers={
                        "Content-Type": "application/json",
                        "X-Live-Clip-Token": bootstrap["token"],
                    },
                    method="POST",
                )
                created = json.loads(urllib.request.urlopen(request).read())
                self.assertEqual(created["count"], 2)
                self.assertEqual(len(created["jobs"]), 2)
            finally:
                self._stop_server(app, server, thread)

    def test_runtime_expands_multiple_files_and_folder_without_duplicates(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            source = Path(temporary) / "incoming"
            source.mkdir()
            one = source / "one.mp4"
            two = source / "two.mov"
            one.write_bytes(SAMPLE.read_bytes())
            two.write_bytes(SAMPLE.read_bytes())
            expanded = JobRuntime.expand_video_sources([one, source, one])
            self.assertEqual([path.name for path in expanded], ["one.mp4", "two.mov"])

    def test_authenticated_api_browses_local_video_and_folder_paths(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            data_dir = Path(temporary)
            source = data_dir / "incoming"
            source.mkdir()
            (source / "nested").mkdir()
            (source / "clip.mp4").write_bytes(SAMPLE.read_bytes())
            (source / "ignore.txt").write_text("ignore", encoding="utf-8")
            app, server, thread, base = self._start_server(data_dir / "client")
            try:
                bootstrap = json.loads(urllib.request.urlopen(base + "/api/bootstrap").read())
                request = urllib.request.Request(
                    base + "/api/browse",
                    data=json.dumps({"path": str(source), "mode": "video"}).encode("utf-8"),
                    headers={
                        "Content-Type": "application/json",
                        "X-Live-Clip-Token": bootstrap["token"],
                    },
                    method="POST",
                )
                result = json.loads(urllib.request.urlopen(request).read())
                self.assertEqual(result["current"], str(source.resolve()))
                self.assertEqual({item["name"] for item in result["entries"]}, {"nested", "clip.mp4"})
            finally:
                self._stop_server(app, server, thread)

    def test_prepare_job_persists_and_links_task_workspace(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            data = Path(temporary)
            store = ClientStore(data / "client.sqlite3")
            runtime = JobRuntime(ROOT, data, store)
            runtime.start()
            job = runtime.enqueue(SAMPLE, "windows", "prepare", SKILL, STYLE, MANIFEST)
            deadline = time.time() + 20
            current = job
            while time.time() < deadline:
                current = store.get_job(job["id"])
                if current["status"] in {"completed", "failed", "cancelled"}:
                    break
                time.sleep(0.1)
            runtime.stop()
            store.close()
            self.assertEqual(current["status"], "completed")
            self.assertEqual(Path(current["task_path"]).name, job["id"])
            self.assertTrue((Path(current["task_path"]) / "task.json").is_file())

    def test_http_api_requires_token_for_writes(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            app, server, thread, base = self._start_server(Path(temporary))
            try:
                bootstrap = json.loads(urllib.request.urlopen(base + "/api/bootstrap").read())
                self.assertTrue(bootstrap["skills"])
                self.assertTrue(bootstrap["model_profiles"])
                self.assertTrue(all(provider.get("name") for provider in bootstrap["providers"]))
                request = urllib.request.Request(
                    base + "/api/settings",
                    data=b"{}",
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as context:
                    urllib.request.urlopen(request)
                self.assertEqual(context.exception.code, 403)
                context.exception.close()
            finally:
                self._stop_server(app, server, thread)

    def test_custom_model_profile_default_persists_and_delete_syncs_backend(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            data_dir = Path(temporary)
            source = json.loads((ROOT / "config/model_profiles/qwen_default.json").read_text(encoding="utf-8"))
            source["profile_id"] = "persistent_custom"
            source["name"] = "持久化测试 Profile"
            app = DesktopApplication(data_dir)
            try:
                saved = app.save_model_profile({"profile": source})
                app.set_default_model_profile(saved["path"])
                self.assertEqual(app.bootstrap()["settings"]["default_model_profile"], saved["path"])
            finally:
                app.close()

            app = DesktopApplication(data_dir)
            try:
                bootstrap = app.bootstrap()
                self.assertEqual(bootstrap["settings"]["default_model_profile"], saved["path"])
                self.assertTrue(any(item["id"] == "persistent_custom" for item in bootstrap["model_profiles"]))
                result = app.delete_model_profile({"path": saved["path"]})
                self.assertFalse(Path(saved["path"]).exists())
                self.assertNotEqual(result["settings"]["default_model_profile"], saved["path"])
                self.assertEqual(
                    Path(result["settings"]["default_model_profile"]).resolve(),
                    (ROOT / "config/model_profiles/qwen_default.json").resolve(),
                )
                with app.store._lock:
                    count = app.store._connection.execute(
                        "SELECT COUNT(*) FROM model_profiles WHERE id = ?", ("persistent_custom",)
                    ).fetchone()[0]
                self.assertEqual(count, 0)
            finally:
                app.close()

    def test_builtin_model_profile_cannot_be_deleted_or_used_as_external_default(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            app = DesktopApplication(Path(temporary))
            try:
                builtin = next(item for item in app.bootstrap()["model_profiles"] if item["builtin"])
                with self.assertRaisesRegex(ValueError, "内置模型 Profile 不能删除"):
                    app.delete_model_profile({"path": builtin["path"]})
                with self.assertRaisesRegex(ValueError, "不属于当前客户端"):
                    app.set_default_model_profile(str(Path(temporary) / "external.json"))
            finally:
                app.close()

    def test_builtin_model_profile_can_be_edited_in_place_and_synced_to_store(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            test_root = Path(temporary) / "project"
            shutil.copytree(ROOT / "config", test_root / "config")
            with mock.patch("desktop_client.server.ROOT", test_root):
                app = DesktopApplication(Path(temporary) / "data")
                try:
                    builtin = next(
                        item for item in app.bootstrap()["model_profiles"]
                        if item["id"] == "qwen_default" and item["builtin"]
                    )
                    source_path = Path(builtin["path"])
                    profile = json.loads(source_path.read_text(encoding="utf-8"))
                    profile["supervisor"]["model"] = "qwen-plus-direct-edit"

                    saved = app.save_model_profile({"profile": profile, "path": builtin["path"]})
                    self.assertTrue(saved["editable"])
                    self.assertTrue(saved["builtin"])
                    self.assertFalse(saved["deletable"])
                    self.assertEqual(Path(saved["path"]).resolve(), source_path.resolve())
                    persisted = json.loads(source_path.read_text(encoding="utf-8"))
                    self.assertEqual(persisted["supervisor"]["model"], "qwen-plus-direct-edit")
                    with app.store._lock:
                        row = app.store._connection.execute(
                            "SELECT profile_json FROM model_profiles WHERE id = ?", ("qwen_default",)
                        ).fetchone()
                    self.assertEqual(
                        json.loads(row["profile_json"])["supervisor"]["model"],
                        "qwen-plus-direct-edit",
                    )
                    app.set_default_model_profile(saved["path"])
                    self.assertEqual(app.bootstrap()["settings"]["default_model_profile"], saved["path"])
                finally:
                    app.close()

    def test_model_profile_panel_exposes_default_and_delete_actions(self):
        script = (FLOW_ROOT / "desktop_client/web/app.js").read_text(encoding="utf-8")
        self.assertIn("profile-save-default-btn", script)
        self.assertIn("profile-default-btn", script)
        self.assertIn("profile-delete-btn", script)
        self.assertIn("/api/model-profiles/delete", script)
        self.assertIn("保存内置 Profile 修改", script)
        self.assertNotIn("const root=`${profile.id}_custom`", script)

    def test_agent_prepare_session_locks_skill_and_model_profile(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            app, server, thread, base = self._start_server(Path(temporary))
            try:
                bootstrap = json.loads(urllib.request.urlopen(base + "/api/bootstrap").read())
                payload = json.dumps({
                    "message": "/fashion-live-clip 剪成高光短片",
                    "video_path": str(SAMPLE),
                    "skill_path": bootstrap["settings"]["default_skill"],
                    "model_profile_path": bootstrap["settings"]["default_model_profile"],
                    "style_path": bootstrap["settings"]["default_style"],
                    "manifest_path": bootstrap["settings"]["default_manifest"],
                    "platform": "windows",
                    "mode": "prepare",
                }).encode("utf-8")
                request = urllib.request.Request(
                    base + "/api/agent/submit",
                    data=payload,
                    headers={"Content-Type": "application/json", "X-Live-Clip-Token": bootstrap["token"]},
                    method="POST",
                )
                session = json.loads(urllib.request.urlopen(request).read())["session"]
                self.assertEqual(session["status"], "executing")
                self.assertTrue(session["messages"])
                self.assertEqual(session["runtime_id"], "model_api")
                self.assertEqual(session["intervention_mode"], "supervise")
                self.assertTrue(session["runtime_snapshot"]["enabled"])
                job = app.store.get_job(session["job_id"])
                self.assertTrue(job["model_profile_path"].endswith("model_profile.json"))
                self.assertTrue(Path(job["model_profile_path"]).is_file())
                self.assertEqual(job["model_profile_id"], "qwen_default")
                self.assertEqual(job["skill_id"], "fashion_live_cn")
                self.assertTrue(app.store.list_checkpoints(job["id"]))
            finally:
                self._stop_server(app, server, thread)

    def test_agent_submit_accepts_skill_without_description(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            app, server, thread, base = self._start_server(Path(temporary))
            try:
                bootstrap = json.loads(urllib.request.urlopen(base + "/api/bootstrap").read())
                payload = json.dumps({
                    "message": "",
                    "video_path": str(SAMPLE),
                    "skill_path": bootstrap["settings"]["default_skill"],
                    "model_profile_path": bootstrap["settings"]["default_model_profile"],
                    "style_path": bootstrap["settings"]["default_style"],
                    "manifest_path": bootstrap["settings"]["default_manifest"],
                    "platform": "windows",
                    "mode": "prepare",
                }).encode("utf-8")
                request = urllib.request.Request(
                    base + "/api/agent/submit", data=payload,
                    headers={"Content-Type": "application/json", "X-Live-Clip-Token": bootstrap["token"]},
                    method="POST",
                )
                session = json.loads(urllib.request.urlopen(request).read())["session"]
                self.assertEqual(session["status"], "executing")
                self.assertTrue(session["messages"][0]["content"].startswith("/"))
                job = app.store.get_job(session["job_id"])
                self.assertEqual(job["skill_id"], "fashion_live_cn")
            finally:
                self._stop_server(app, server, thread)

    def test_human_feedback_style_uses_verified_skill_only_execution_path(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            app, server, thread, base = self._start_server(Path(temporary))
            try:
                bootstrap = json.loads(urllib.request.urlopen(base + "/api/bootstrap").read())
                payload = json.dumps({
                    "message": "按每个素材选择的 Skill 执行",
                    "video_path": str(SAMPLE),
                    "skill_path": bootstrap["settings"]["default_skill"],
                    "model_profile_path": bootstrap["settings"]["default_model_profile"],
                    "style_path": str(HUMAN_FEEDBACK_STYLE),
                    "manifest_path": bootstrap["settings"]["default_manifest"],
                    "platform": "windows",
                    "mode": "prepare",
                }).encode("utf-8")
                request = urllib.request.Request(
                    base + "/api/agent/submit", data=payload,
                    headers={"Content-Type": "application/json", "X-Live-Clip-Token": bootstrap["token"]},
                    method="POST",
                )
                session = json.loads(urllib.request.urlopen(request).read())["session"]
                job = app.store.get_job(session["job_id"])
                plan = session["messages"][1]["metadata"]["plan"]

                self.assertEqual(job["skill_id"], "fashion_live_human_feedback_replay")
                self.assertIsNone(job["edit_spec_path"])
                self.assertNotIn("--edit-spec", job["command"])
                self.assertIsNone(plan["edit_spec"])
            finally:
                self._stop_server(app, server, thread)

    def test_runtime_cleanup_clears_terminal_pid_without_deleting_job(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            app = DesktopApplication(Path(temporary))
            try:
                job = app.runtime.enqueue(
                    SAMPLE, "windows", "prepare", SKILL, STYLE, MANIFEST
                )
                app.store.update_job(job["id"], status="failed", pid=987654, exit_code=1)
                app.runtime._cleanup_runtime_state()
                cleaned = app.store.get_job(job["id"])
                self.assertIsNotNone(cleaned)
                self.assertEqual(cleaned["status"], "failed")
                self.assertIsNone(cleaned["pid"])
            finally:
                app.store.close()

    def test_retry_refreshes_old_workflow_and_preserves_human_review_inputs(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            app = DesktopApplication(Path(temporary))
            try:
                app.runtime.pause_queue()
                review_spec = {
                    "schema_version": 1,
                    "human_review_constraints": {
                        "requested_start_ms": 15160,
                        "requested_end_ms": 17640,
                    },
                }
                hotwords = {"corrections": {"夏天是这雅麻": "赛天丝这亚麻"}}
                original = app.runtime.enqueue(
                    SAMPLE, "windows", "prepare",
                    Path(app.store.get_setting("default_skill")),
                    HUMAN_FEEDBACK_STYLE,
                    Path(app.store.get_setting("default_manifest")),
                    Path(app.store.get_setting("default_model_profile")),
                    edit_spec=review_spec,
                    hotwords=hotwords,
                )
                old_skill_path = Path(original["skill_path"])
                old_skill = json.loads(old_skill_path.read_text(encoding="utf-8"))
                old_skill["selection"]["product_demo_only"] = False
                old_skill["selection"]["allowed_category_ids"] = []
                old_skill["selection"]["min_display_fragment_ms"] = 1000
                old_skill["subtitle_rules"]["max_chars_per_line"] = 15
                old_skill["packaging_rules"]["flash_black_duration_ms"] = 200
                old_skill["packaging_rules"]["max_transitions"] = 7
                old_skill["duration"]["target_seconds"] = 21.7
                old_skill["ranking"]["weights"]["hook"] = 0.333
                old_skill_path.write_text(
                    json.dumps(old_skill, ensure_ascii=False, indent=2), encoding="utf-8"
                )

                retried = app.runtime.retry(original["id"])
                retried_skill = json.loads(Path(retried["skill_path"]).read_text(encoding="utf-8"))
                retried_spec = json.loads(Path(retried["edit_spec_path"]).read_text(encoding="utf-8"))
                retried_hotwords = json.loads(Path(retried["hotwords_path"]).read_text(encoding="utf-8"))

                self.assertFalse(retried_skill["selection"]["product_demo_only"])
                self.assertTrue(retried_skill["selection"]["enforce_clothing_display_only"])
                self.assertEqual(retried_skill["selection"]["allowed_category_ids"], [])
                self.assertEqual(retried_skill["selection"]["min_display_fragment_ms"], 4000)
                self.assertEqual(retried_skill["selection"]["active_multi_target_ms"], 8000)
                self.assertEqual(retried_skill["selection"]["active_multi_min_ms"], 6000)
                self.assertEqual(retried_skill["selection"]["active_multi_max_ms"], 12000)
                self.assertTrue(retried_skill["selection"]["require_model_visual_matching"])
                self.assertEqual(retried_skill["subtitle_rules"]["max_chars_per_line"], 12)
                self.assertEqual(retried_skill["packaging_rules"]["flash_black_duration_ms"], 500)
                self.assertEqual(retried_skill["packaging_rules"]["max_transitions"], 2)
                self.assertEqual(retried_skill["duration"]["target_seconds"], 21.7)
                self.assertEqual(retried_skill["ranking"]["weights"]["hook"], 0.333)
                self.assertEqual(retried_spec, review_spec)
                self.assertEqual(retried_hotwords, hotwords)
                self.assertIn("--edit-spec", retried["command"])
                self.assertIn("--hotwords-json", retried["command"])
            finally:
                app.close()

    def test_candidate_failure_takes_priority_over_asr_coverage_warning(self):
        from desktop_client.agent import classify_failure

        details = {
            "reason": "步骤 04 返回退出码 1",
            "log_tail": (
                "ASR 覆盖率不足 (41.3% < 70%)，已保留结果\n"
                "Skill 选片失败：未生成满足最短时长与语义连续性的候选片段"
            ),
        }
        self.assertEqual(classify_failure(1, details), "skill_material_mismatch")

    def test_audio_boundary_failure_enters_recovery_class(self):
        from desktop_client.agent import classify_failure

        self.assertEqual(
            classify_failure(
                1,
                {"reason": "最终音频切口复听未达成一致；未通过区间：30260-44730ms"},
            ),
            "audio_boundary_failed",
        )

    def test_runtime_cleanup_terminates_tracked_process_for_terminal_job(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            app = DesktopApplication(Path(temporary))
            try:
                job = app.runtime.enqueue(
                    SAMPLE, "windows", "prepare", SKILL, STYLE, MANIFEST
                )
                app.store.update_job(job["id"], status="paused", pid=1234)
                process = mock.Mock()
                process.poll.return_value = None
                app.runtime.processes[job["id"]] = process

                app.runtime._cleanup_runtime_state()

                process.terminate.assert_called_once()
                self.assertNotIn(job["id"], app.runtime.processes)
                self.assertIsNone(app.store.get_job(job["id"])["pid"])
            finally:
                app.runtime.processes.clear()
                app.store.close()

    def test_runtime_cleanup_and_worker_registration_share_process_lock(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            store = ClientStore(Path(temporary) / "client.sqlite3")
            runtime = JobRuntime(ROOT, Path(temporary), store)
            acquired = threading.Event()
            release = threading.Event()

            def hold_process_map() -> None:
                with runtime._processes_lock:
                    acquired.set()
                    release.wait(2)

            thread = threading.Thread(target=hold_process_map)
            thread.start()
            try:
                self.assertTrue(acquired.wait(1))
                cleanup_done = threading.Event()
                cleanup = threading.Thread(
                    target=lambda: (runtime._cleanup_runtime_state(), cleanup_done.set())
                )
                cleanup.start()
                self.assertFalse(cleanup_done.wait(0.05))
                release.set()
                cleanup.join(2)
                self.assertTrue(cleanup_done.is_set())
            finally:
                release.set()
                thread.join(2)
                store.close()

    def test_only_one_runtime_can_own_the_same_persistent_queue(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            data = Path(temporary)
            first_store = ClientStore(data / "client.sqlite3")
            second_store = ClientStore(data / "client.sqlite3")
            first = JobRuntime(ROOT, data, first_store)
            second = JobRuntime(ROOT, data, second_store)
            first.start()
            try:
                with self.assertRaisesRegex(RuntimeOwnershipError, "同一任务数据目录"):
                    second.start()
                self.assertFalse(second.worker.is_alive())
                self.assertFalse(second.maintenance.is_alive())
            finally:
                second.stop()
                first.stop()
                second_store.close()
                first_store.close()

    def test_runtime_ownership_is_released_on_stop(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            data = Path(temporary)
            first_store = ClientStore(data / "client.sqlite3")
            first = JobRuntime(ROOT, data, first_store)
            first.start()
            first.stop()
            first_store.close()

            second_store = ClientStore(data / "client.sqlite3")
            second = JobRuntime(ROOT, data, second_store)
            try:
                second.start()
                self.assertTrue(second.worker.is_alive())
            finally:
                second.stop()
                second_store.close()

    def test_separate_data_directories_have_separate_runtime_owners(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            root = Path(temporary)
            first_data = root / "first"
            second_data = root / "second"
            first_store = ClientStore(first_data / "client.sqlite3")
            second_store = ClientStore(second_data / "client.sqlite3")
            first = JobRuntime(ROOT, first_data, first_store)
            second = JobRuntime(ROOT, second_data, second_store)
            first.start()
            second.start()
            try:
                self.assertTrue(first.worker.is_alive())
                self.assertTrue(second.worker.is_alive())
            finally:
                second.stop()
                first.stop()
                second_store.close()
                first_store.close()

    def test_provider_config_never_persists_plaintext_api_key(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            app = DesktopApplication(Path(temporary))
            try:
                app.store.save_provider(
                    "openai_compatible",
                    {"base_url": "https://example.invalid/v1", "api_key": "top-secret", "credential_ref": "ref"},
                )
                configs = app.store.provider_configs()
                self.assertNotIn("api_key", configs["openai_compatible"])
                self.assertNotIn("top-secret", (Path(temporary) / "client.sqlite3").read_bytes().decode("latin1"))
            finally:
                app.close()

    def test_deepseek_provider_is_available_with_safe_defaults(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            app = DesktopApplication(Path(temporary))
            try:
                provider = next(item for item in app.providers() if item["id"] == "deepseek")
                self.assertEqual(provider["name"], "DeepSeek")
                self.assertEqual(provider["base_url"], "https://api.deepseek.com")
                self.assertEqual(provider["default_model"], "deepseek-v4-flash")
                self.assertIsInstance(provider["credential_configured"], bool)

                client = app.provider_client({"provider": "deepseek", "api_key": "sk-test"})
                self.assertEqual(client.base_url, "https://api.deepseek.com")
                self.assertEqual(client.api_key, "sk-test")
            finally:
                app.close()

    def test_provider_model_and_default_provider_persist_across_restart(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            data_dir = Path(temporary)
            app = DesktopApplication(data_dir)
            try:
                app.configure_provider({
                    "provider": "deepseek", "model_id": "custom-deepseek-model", "api_key": "",
                })
            finally:
                app.close()

            app = DesktopApplication(data_dir)
            try:
                provider = next(item for item in app.providers() if item["id"] == "deepseek")
                self.assertEqual(provider["default_model"], "custom-deepseek-model")
                self.assertEqual(app.bootstrap()["settings"]["default_provider"], "deepseek")
            finally:
                app.close()

    def test_stale_bundle_default_profile_is_restored_from_persisted_record(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            data_dir = Path(temporary)
            profile = json.loads(
                (ROOT / "config/model_profiles/qwen_default.json").read_text(encoding="utf-8")
            )
            app = DesktopApplication(data_dir)
            try:
                app.store.save_model_profile_record(profile["profile_id"], profile, "saved-from-old-bundle")
                app.store.set_setting(
                    "default_model_profile",
                    str(Path(temporary) / "old-bundle" / "config" / "model_profiles" / "qwen_default.json"),
                )
            finally:
                app.close()

            app = DesktopApplication(data_dir)
            try:
                default_path = Path(app.bootstrap()["settings"]["default_model_profile"])
                self.assertEqual(default_path.parent, (data_dir / "model_profiles").resolve())
                self.assertEqual(load_model_profile(default_path)["profile_id"], "qwen_default")
            finally:
                app.close()

    def test_global_agent_applies_persisted_compatible_base_url_to_model_router(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            app = DesktopApplication(Path(temporary))
            try:
                app.store.save_provider("openai_compatible", {
                    "base_url": "https://api.example.test/v1/",
                    "credential_ref": "credential-ref",
                })
                profile = {
                    "supervisor": {"provider": "openai_compatible", "model": "test-model"},
                    "steps": {
                        "asr_refine": {
                            "mode": "follow_supervisor",
                            "fallback": {"provider": "openai_compatible", "model": "fallback-model"},
                        },
                    },
                }
                configured = app.agent._configured_model_profile(profile)
                self.assertEqual(
                    configured["supervisor"]["base_url"],
                    "https://api.example.test/v1",
                )
                self.assertEqual(
                    configured["steps"]["asr_refine"]["fallback"]["base_url"],
                    "https://api.example.test/v1",
                )
                self.assertNotIn("base_url", profile["supervisor"])
            finally:
                app.close()

    def test_provider_rejects_example_url_and_requires_compatible_base_url(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            app = DesktopApplication(Path(temporary))
            try:
                with self.assertRaisesRegex(ValueError, "api.openai.com"):
                    app.configure_provider({
                        "provider": "openai", "base_url": "https://api.example.com/v1",
                        "api_key": "",
                    })
                with self.assertRaisesRegex(ValueError, "兼容接口"):
                    app.configure_provider({
                        "provider": "openai_compatible", "base_url": "", "api_key": "",
                    })
                with self.assertRaisesRegex(ValueError, "sk-teamo"):
                    app.provider_client({
                        "provider": "openai_compatible",
                        "base_url": "https://api.teamorouter.com/v1",
                        "api_key": "sk-openai-example",
                    })
            finally:
                app.close()

    def test_recovery_requeues_same_job_without_creating_duplicate(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            app = DesktopApplication(Path(temporary))
            try:
                bootstrap = app.bootstrap()
                job = app.runtime.enqueue(
                    SAMPLE, "windows", "prepare", Path(bootstrap["settings"]["default_skill"]),
                    Path(bootstrap["settings"]["default_style"]), Path(bootstrap["settings"]["default_manifest"]),
                    Path(bootstrap["settings"]["default_model_profile"]),
                )
                app.store.update_job(
                    job["id"], status="recovery_pending", next_action="recover_editor",
                    media_export_status="completed", editor_cleanup_status="failed",
                )
                before = len(app.store.list_jobs())
                recovered = app.runtime.recover(job["id"])
                self.assertEqual(recovered["id"], job["id"])
                self.assertEqual(recovered["status"], "queued")
                self.assertEqual(len(app.store.list_jobs()), before)
            finally:
                app.close()

    def test_agent_decisions_reject_unregistered_actions_and_classify_cleanup(self):
        from desktop_client.agent import classify_failure, validate_agent_decision

        with self.assertRaises(ValueError):
            validate_agent_decision({"action": "shell", "reason": "越权", "confidence": 1})
        decision = validate_agent_decision(
            {"action": "retry_step", "reason": "结构化输出无效", "confidence": 0.8}
        )
        self.assertEqual(decision["action"], "retry_step")
        self.assertEqual(classify_failure(12, {"checkpoint": {}}), "editor_cleanup_failed")
        self.assertEqual(
            classify_failure(1, {"log_tail": "RuntimeError: openai 未配置 API Key"}),
            "provider_unavailable",
        )

    def test_process_start_resource_failure_is_classified(self):
        from desktop_client.agent import classify_failure

        self.assertEqual(
            classify_failure(-1, {"reason": "[WinError 8] 内存资源不足，无法处理此命令。"}),
            "system_resource_exhausted",
        )

    def test_export_open_timeout_is_not_automatically_retried(self):
        from desktop_client.agent import classify_failure

        self.assertEqual(
            classify_failure(
                1,
                {"reason": "剪映子 Agent 导出失败：export_open_timeout"},
            ),
            "export_open_timeout",
        )
        self.assertEqual(
            classify_failure(
                1,
                {"log_tail": "subprocess.TimeoutExpired: open_draft.py timed out after 90 seconds"},
            ),
            "export_open_timeout",
        )

    def test_export_open_timeout_uses_structured_recover_verify_escalate_plan(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            app = DesktopApplication(Path(temporary))
            try:
                app.runtime.pause_queue()
                app.store.set_setting("global_agent_intervention", "planning")
                bootstrap = app.bootstrap()
                job = app.runtime.enqueue(
                    SAMPLE, "windows", "prepare",
                    Path(bootstrap["settings"]["default_skill"]),
                    Path(bootstrap["settings"]["default_style"]),
                    Path(bootstrap["settings"]["default_manifest"]),
                    Path(bootstrap["settings"]["default_model_profile"]),
                )
                app.store.update_job(
                    job["id"], status="failed", exit_code=1, current_step=13,
                    last_completed_step=12, next_action="open_export_dialog",
                    error="export_open_timeout: 剪映首页未完成草稿打开",
                    task_path=str(Path(temporary) / "tasks" / job["id"]),
                )
                current = app.store.get_job(job["id"])
                decision = app.agent.review_job_result(
                    current,
                    {
                        "reason": "export_open_timeout: 剪映首页未完成草稿打开",
                        "checkpoint": {"current_step": 13, "last_completed_step": 12},
                    },
                    1,
                    "failed",
                )
                self.assertEqual(decision["failure_code"], "export_open_timeout")
                self.assertEqual(decision["action"], "recover_editor")
                self.assertEqual(decision["recovery_phase"], "recover")
                self.assertEqual(
                    decision["recovery_plan"]["verify"], "editor_identity_and_export"
                )
                self.assertEqual(app.store.get_job(job["id"])["status"], "queued")
                plan_path = Path(app.store.get_job(job["id"])["task_path"]) / "work" / "recovery_plan.json"
                self.assertTrue(plan_path.is_file())
                events = app.store._connection.execute(
                    "SELECT event_type FROM task_events WHERE job_id = ?", (job["id"],)
                ).fetchall()
                self.assertTrue(
                    any(event["event_type"] == "agent_recovery_started" for event in events)
                )
            finally:
                app.close()
    def test_agent_pauses_export_interaction_failure_without_checkpoint_retry(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            app = DesktopApplication(Path(temporary))
            try:
                app.store.set_setting("global_agent_intervention", "planning")
                bootstrap = app.bootstrap()
                job = app.runtime.enqueue(
                    SAMPLE, "windows", "prepare",
                    Path(bootstrap["settings"]["default_skill"]),
                    Path(bootstrap["settings"]["default_style"]),
                    Path(bootstrap["settings"]["default_manifest"]),
                    Path(bootstrap["settings"]["default_model_profile"]),
                )
                app.store.update_job(
                    job["id"], status="failed", exit_code=1, current_step=13,
                    last_completed_step=12, next_action="open_export_dialog",
                    error="主控 Agent 剪映导出失败，最后退出码 4",
                )
                current = app.store.get_job(job["id"])
                decision = app.agent.review_job_result(
                    current,
                    {
                        "reason": "主控 Agent 剪映导出失败，最后退出码 4",
                        "checkpoint": {"current_step": 13, "last_completed_step": 12},
                    },
                    1,
                    "failed",
                )
                self.assertEqual(decision["failure_code"], "export_media_failed")
                self.assertEqual(decision["action"], "pause_task")
                self.assertEqual(app.store.get_job(job["id"])["status"], "failed")
                events = app.store._connection.execute(
                    "SELECT event_type FROM task_events WHERE job_id = ?", (job["id"],)
                ).fetchall()
                self.assertFalse(
                    any(event["event_type"] == "agent_checkpoint_retry_queued" for event in events)
                )
                self.assertTrue(app.runtime.queue_status()["enabled"])
            finally:
                app.close()

    def test_process_start_resource_failure_is_added_to_agent_experience(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            app = DesktopApplication(Path(temporary))
            app.runtime.PROCESS_START_RETRY_SECONDS = (0, 0)
            app.runtime.start()
            try:
                bootstrap = app.bootstrap()
                with mock.patch(
                    "desktop_client.runtime.subprocess.Popen",
                    side_effect=OSError(8, "insufficient memory"),
                ):
                    job = app.runtime.enqueue(
                        SAMPLE, "windows", "prepare",
                        Path(bootstrap["settings"]["default_skill"]),
                        Path(bootstrap["settings"]["default_style"]),
                        Path(bootstrap["settings"]["default_manifest"]),
                        Path(bootstrap["settings"]["default_model_profile"]),
                    )
                    deadline = time.time() + 5
                    while time.time() < deadline:
                        current = app.store.get_job(job["id"])
                        summary = app.store.agent_experience_summary()
                        if current["status"] == "interrupted" and summary["total"]:
                            break
                        time.sleep(0.05)
                self.assertEqual(current["status"], "interrupted")
                experience = app.store.agent_experience_summary()["recent"][0]
                self.assertEqual(experience["failure_code"], "system_resource_exhausted")
                self.assertEqual(experience["outcome"], "paused")
                self.assertEqual(experience["evidence"]["failure_phase"], "process_start")
                self.assertEqual(experience["evidence"]["process_start_attempts"], 3)
                self.assertEqual(experience["evidence"]["runtime_evidence"]["video_name"], "sample.mp4")
            finally:
                app.close()

    def test_global_agent_automatically_supervises_queue_imports(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            app = DesktopApplication(Path(temporary))
            try:
                app.runtime.pause_queue()
                bootstrap = app.bootstrap()
                job = app.runtime.enqueue(
                    SAMPLE, "windows", "prepare", Path(bootstrap["settings"]["default_skill"]),
                    Path(bootstrap["settings"]["default_style"]),
                    Path(bootstrap["settings"]["default_manifest"]),
                    Path(bootstrap["settings"]["default_model_profile"]),
                )
                self.assertTrue(job["agent_session_id"])
                session = app.store.get_agent_session(job["agent_session_id"])
                self.assertEqual(session["status"], "executing")
                self.assertTrue(session["messages"])
                self.assertIn("自动接管", session["messages"][0]["content"])
            finally:
                app.close()

    def test_agent_pauses_provider_failure_and_records_experience(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            app = DesktopApplication(Path(temporary))
            try:
                app.runtime.pause_queue()
                bootstrap = app.bootstrap()
                job = app.runtime.enqueue(
                    SAMPLE, "windows", "prepare", Path(bootstrap["settings"]["default_skill"]),
                    Path(bootstrap["settings"]["default_style"]),
                    Path(bootstrap["settings"]["default_manifest"]),
                    Path(bootstrap["settings"]["default_model_profile"]),
                )
                app.store.update_job(job["id"], status="failed", exit_code=1, error="openai 未配置 API Key")
                current = app.store.get_job(job["id"])
                decision = app.agent.review_job_result(
                    current, {"reason": "openai 未配置 API Key", "log_tail": "RuntimeError: openai 未配置 API Key"},
                    1, "failed",
                )
                self.assertEqual(decision["action"], "pause_task")
                self.assertEqual(decision["failure_code"], "provider_unavailable")
                experience = app.store.agent_experience_summary()
                self.assertEqual(experience["total"], 1)
                self.assertEqual(experience["recent"][0]["failure_code"], "provider_unavailable")
                session = app.store.get_agent_session(job["agent_session_id"])
                self.assertEqual(session["status"], "failed")
                self.assertIn("暂停", session["messages"][-1]["content"])
            finally:
                app.close()

    def test_agent_retries_recoverable_failure_from_same_checkpoint(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            app = DesktopApplication(Path(temporary))
            try:
                app.runtime.pause_queue()
                app.store.set_setting("global_agent_intervention", "planning")
                bootstrap = app.bootstrap()
                job = app.runtime.enqueue(
                    SAMPLE, "windows", "prepare", Path(bootstrap["settings"]["default_skill"]),
                    Path(bootstrap["settings"]["default_style"]),
                    Path(bootstrap["settings"]["default_manifest"]),
                    Path(bootstrap["settings"]["default_model_profile"]),
                )
                app.store.update_job(
                    job["id"], status="failed", exit_code=1, current_step=4,
                    last_completed_step=3, next_action="classify_segments", error="模型结构化输出无效",
                )
                current = app.store.get_job(job["id"])
                decision = app.agent.review_job_result(
                    current, {"reason": "模型结构化输出无效", "checkpoint": {
                        "current_step": 4, "last_completed_step": 3,
                        "next_action": "classify_segments",
                    }}, 1, "failed",
                )
                self.assertEqual(decision["action"], "retry_step")
                retried = app.store.get_job(job["id"])
                self.assertEqual(retried["status"], "queued")
                self.assertEqual(retried["current_step"], 4)
                self.assertEqual(len(app.store.list_jobs()), 1)
            finally:
                app.close()

    def test_desktop_agent_does_not_nest_retry_after_child_suppression(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            app = DesktopApplication(Path(temporary))
            try:
                app.runtime.pause_queue()
                app.store.set_setting("global_agent_intervention", "planning")
                bootstrap = app.bootstrap()
                job = app.runtime.enqueue(
                    SAMPLE, "windows", "prepare", Path(bootstrap["settings"]["default_skill"]),
                    Path(bootstrap["settings"]["default_style"]),
                    Path(bootstrap["settings"]["default_manifest"]),
                    Path(bootstrap["settings"]["default_model_profile"]),
                )
                app.store.update_job(
                    job["id"], status="failed", exit_code=1, current_step=3,
                    last_completed_step=2, next_action="agent_decide_step_3",
                    error="步骤3重复产生相同错误",
                )
                current = app.store.get_job(job["id"])
                decision = app.agent.review_job_result(
                    current,
                    {
                        "reason": "步骤3重复产生相同错误",
                        "checkpoint": {"current_step": 3, "last_completed_step": 2},
                        "agent_decisions": [{"decision": {
                            "action": "pause_task",
                            "failure_signature": "same-signature",
                            "retry_suppressed": True,
                        }}],
                    },
                    1,
                    "failed",
                )
                self.assertEqual(decision["action"], "pause_task")
                self.assertEqual(app.store.get_job(job["id"])["status"], "failed")
                events = app.store._connection.execute(
                    "SELECT event_type FROM task_events WHERE job_id = ?", (job["id"],)
                ).fetchall()
                self.assertFalse(
                    any(event["event_type"] == "agent_checkpoint_retry_queued" for event in events)
                )
            finally:
                app.close()

    def test_agent_does_not_retry_draft_failure_before_first_step(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            app = DesktopApplication(Path(temporary))
            try:
                app.runtime.pause_queue()
                app.store.set_setting("global_agent_intervention", "planning")
                bootstrap = app.bootstrap()
                job = app.runtime.enqueue(
                    SAMPLE, "windows", "prepare", Path(bootstrap["settings"]["default_skill"]),
                    Path(bootstrap["settings"]["default_style"]),
                    Path(bootstrap["settings"]["default_manifest"]),
                    Path(bootstrap["settings"]["default_model_profile"]),
                )
                app.store.update_job(
                    job["id"], status="failed", exit_code=2, current_step=None,
                    error="缺少模板草稿：draft_content.json",
                )
                current = app.store.get_job(job["id"])
                decision = app.agent.review_job_result(
                    current,
                    {"reason": "缺少模板草稿：draft_content.json", "checkpoint": {}},
                    2,
                    "failed",
                )
                self.assertEqual(decision["action"], "pause_task")
                self.assertFalse(app.store.get_job(job["id"])["current_step"])
                events = app.store._connection.execute(
                    "SELECT event_type FROM task_events WHERE job_id = ?", (job["id"],)
                ).fetchall()
                self.assertFalse(any(event["event_type"] == "agent_checkpoint_retry_queued" for event in events))
            finally:
                app.close()

    def test_runtime_rejects_checkpoint_retry_before_first_step(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            app = DesktopApplication(Path(temporary))
            try:
                app.runtime.pause_queue()
                bootstrap = app.bootstrap()
                job = app.runtime.enqueue(
                    SAMPLE, "windows", "prepare", Path(bootstrap["settings"]["default_skill"]),
                    Path(bootstrap["settings"]["default_style"]),
                    Path(bootstrap["settings"]["default_manifest"]),
                    Path(bootstrap["settings"]["default_model_profile"]),
                )
                app.store.update_job(job["id"], status="failed", current_step=None)
                with self.assertRaisesRegex(ValueError, "没有可恢复的检查点"):
                    app.runtime.retry_from_checkpoint(job["id"])
            finally:
                app.close()

    def test_agent_marks_queued_recovery_as_success_after_completion(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            app = DesktopApplication(Path(temporary))
            try:
                app.runtime.pause_queue()
                app.store.set_setting("global_agent_intervention", "planning")
                bootstrap = app.bootstrap()
                job = app.runtime.enqueue(
                    SAMPLE, "windows", "prepare", Path(bootstrap["settings"]["default_skill"]),
                    Path(bootstrap["settings"]["default_style"]),
                    Path(bootstrap["settings"]["default_manifest"]),
                    Path(bootstrap["settings"]["default_model_profile"]),
                )
                app.store.update_job(job["id"], status="failed", exit_code=1, current_step=4)
                failed = app.store.get_job(job["id"])
                app.agent.review_job_result(
                    failed, {"reason": "模型结构化输出无效", "checkpoint": {"current_step": 4}},
                    1, "failed",
                )
                app.store.update_job(job["id"], status="completed", exit_code=0)
                completed = app.store.get_job(job["id"])
                app.agent.review_job_result(completed, {"checkpoint": {"current_step": 13}}, 0, "completed")
                summary = app.store.agent_experience_summary()
                self.assertGreaterEqual(summary["successes"], 2)
                history = app.store.similar_agent_experiences("model_invalid_output", job["skill_id"])
                self.assertEqual(history[0]["outcome"], "succeeded")
            finally:
                app.close()

    def test_existing_job_outcomes_are_backfilled_as_factual_experience(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            data = Path(temporary)
            app = DesktopApplication(data)
            app.runtime.pause_queue()
            bootstrap = app.bootstrap()
            job = app.runtime.enqueue(
                SAMPLE, "windows", "prepare", Path(bootstrap["settings"]["default_skill"]),
                Path(bootstrap["settings"]["default_style"]),
                Path(bootstrap["settings"]["default_manifest"]),
                Path(bootstrap["settings"]["default_model_profile"]),
            )
            app.store.update_job(job["id"], status="failed", exit_code=1, error="openai 未配置 API Key")
            app.store.set_setting("agent_experience_backfilled", 0)
            app.close()

            reopened = DesktopApplication(data)
            try:
                summary = reopened.store.agent_experience_summary()
                self.assertEqual(summary["total"], 1)
                self.assertEqual(summary["recent"][0]["failure_code"], "provider_unavailable")
                self.assertTrue(summary["recent"][0]["evidence"]["historical_backfill"])
            finally:
                reopened.close()

    def test_runtime_start_pauses_incomplete_jobs_by_default(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            app = DesktopApplication(Path(temporary))
            bootstrap = app.bootstrap()
            job = app.runtime.enqueue(
                SAMPLE, "windows", "prepare", Path(bootstrap["settings"]["default_skill"]),
                Path(bootstrap["settings"]["default_style"]), Path(bootstrap["settings"]["default_manifest"]),
                Path(bootstrap["settings"]["default_model_profile"]),
            )
            # Simulate a client shutdown before the queued job starts.
            app.runtime.pending.get_nowait()
            app.runtime.pending.task_done()
            app.close()

            reopened = DesktopApplication(Path(temporary))
            try:
                reopened.runtime.start()
                paused = reopened.store.get_job(job["id"])
                self.assertEqual(paused["status"], "paused")
                self.assertTrue(reopened.runtime.pending.empty())
            finally:
                reopened.close()

    def test_global_queue_pause_holds_new_job_until_started(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            data = Path(temporary)
            store = ClientStore(data / "client.sqlite3")
            store.set_setting("queue_enabled", False)
            runtime = JobRuntime(ROOT, data, store)
            runtime.start()
            try:
                job = runtime.enqueue(SAMPLE, "windows", "prepare", SKILL, STYLE, MANIFEST)
                time.sleep(0.8)
                self.assertEqual(store.get_job(job["id"])["status"], "queued")
                self.assertTrue(runtime.queue_status()["paused"])

                runtime.start_queue()
                deadline = time.time() + 20
                while time.time() < deadline:
                    current = store.get_job(job["id"])
                    if current["status"] in {"completed", "failed", "cancelled"}:
                        break
                    time.sleep(0.1)
                self.assertEqual(current["status"], "completed")
            finally:
                runtime.stop()
                store.close()

    def test_global_queue_pause_does_not_terminate_active_process(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            data = Path(temporary)
            store = ClientStore(data / "client.sqlite3")
            runtime = JobRuntime(ROOT, data, store)
            process = mock.Mock()
            runtime.processes["active-job"] = process
            try:
                state = runtime.pause_queue()
                self.assertTrue(state["paused"])
                self.assertIs(runtime.processes["active-job"], process)
                process.terminate.assert_not_called()
            finally:
                runtime.processes.clear()
                store.close()

    def test_maintenance_does_not_interrupt_child_awaiting_finish_commit(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            data = Path(temporary)
            store = ClientStore(data / "client.sqlite3")
            runtime = JobRuntime(ROOT, data, store)
            try:
                created = now_iso()
                job = {
                    "id": "finishing-job",
                    "created_at": created,
                    "updated_at": created,
                    "status": "running",
                    "video_path": str(SAMPLE),
                    "platform": "windows",
                    "mode": "prepare",
                    "skill_path": str(SKILL),
                    "style_path": str(STYLE),
                    "manifest_path": str(MANIFEST),
                    "model_profile_path": str(ROOT / "config/model_profiles/qwen_default.json"),
                    "command": [sys.executable, "-V"],
                    "log_path": str(data / "finishing.log"),
                    "current_step": 1,
                    "last_completed_step": 0,
                    "next_action": "inspect_source",
                    "media_export_status": "pending",
                    "editor_cleanup_status": "pending",
                }
                store.add_job(job)
                process = mock.Mock()
                process.poll.return_value = 0
                runtime.processes[job["id"]] = process

                runtime._cleanup_runtime_state()

                self.assertIn(job["id"], runtime.processes)
                self.assertEqual(store.get_job(job["id"])["status"], "running")
            finally:
                runtime.processes.clear()
                store.close()

    def test_maintenance_keeps_running_job_when_recorded_pid_is_alive(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            data = Path(temporary)
            store = ClientStore(data / "client.sqlite3")
            runtime = JobRuntime(ROOT, data, store)
            try:
                created = now_iso()
                job = {
                    "id": "live-untracked-job",
                    "created_at": created,
                    "updated_at": created,
                    "status": "running",
                    "video_path": str(SAMPLE),
                    "platform": "windows",
                    "mode": "prepare",
                    "skill_path": str(SKILL),
                    "style_path": str(STYLE),
                    "manifest_path": str(MANIFEST),
                    "model_profile_path": str(ROOT / "config/model_profiles/qwen_default.json"),
                    "command": [sys.executable, "-V"],
                    "log_path": str(data / "live.log"),
                    "current_step": 13,
                    "last_completed_step": 12,
                    "next_action": "export_video",
                    "media_export_status": "pending",
                    "editor_cleanup_status": "pending",
                }
                store.add_job(job)
                store.update_job(job["id"], pid=1234)
                with mock.patch.object(runtime, "_pid_is_running", return_value=True):
                    runtime._cleanup_runtime_state()
                self.assertEqual(store.get_job(job["id"])["status"], "running")
            finally:
                store.close()

    def test_retry_checkpoint_endpoint_uses_existing_job(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            app = DesktopApplication(Path(temporary))
            server = ApplicationServer(("127.0.0.1", 0), app)
            try:
                app.runtime.pause_queue()
                bootstrap = app.bootstrap()
                job = app.runtime.enqueue(
                    SAMPLE, "windows", "prepare",
                    Path(bootstrap["settings"]["default_skill"]),
                    Path(bootstrap["settings"]["default_style"]),
                    Path(bootstrap["settings"]["default_manifest"]),
                    Path(bootstrap["settings"]["default_model_profile"]),
                )
                app.store.update_job(job["id"], status="failed", current_step=13)
                before = len(app.store.list_jobs())
                with mock.patch("desktop_client.runtime.sys.frozen", True, create=True), mock.patch(
                    "desktop_client.runtime.sys.executable", "new-runtime.exe"
                ):
                    recovered = app.runtime.retry_from_checkpoint(job["id"])
                self.assertEqual(recovered["id"], job["id"])
                self.assertEqual(recovered["status"], "queued")
                self.assertEqual(len(app.store.list_jobs()), before)
                self.assertEqual(recovered["command"][0], "new-runtime.exe")
                events = app.store._connection.execute(
                    "SELECT event_type FROM task_events WHERE job_id = ?", (job["id"],)
                ).fetchall()
                self.assertTrue(
                    any(event["event_type"] == "agent_checkpoint_command_refreshed" for event in events)
                )
            finally:
                server.server_close()
                app.close()

    def test_review_resume_refreshes_stale_frozen_executable(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            app = DesktopApplication(Path(temporary))
            try:
                app.runtime.pause_queue()
                bootstrap = app.bootstrap()
                job = app.runtime.enqueue(
                    SAMPLE, "windows", "prepare",
                    Path(bootstrap["settings"]["default_skill"]),
                    Path(bootstrap["settings"]["default_style"]),
                    Path(bootstrap["settings"]["default_manifest"]),
                    Path(bootstrap["settings"]["default_model_profile"]),
                )
                with mock.patch("desktop_client.runtime.sys.frozen", True, create=True), mock.patch(
                    "desktop_client.runtime.sys.executable", "fixed4-runtime.exe"
                ):
                    app.runtime._refresh_frozen_job_command(
                        job["id"], app.store.get_job(job["id"]),
                        "whole_plan_reselection_command_refreshed",
                    )
                refreshed = app.store.get_job(job["id"])
                self.assertEqual("fixed4-runtime.exe", refreshed["command"][0])
                events = app.store._connection.execute(
                    "SELECT event_type FROM task_events WHERE job_id = ?", (job["id"],)
                ).fetchall()
                self.assertTrue(any(
                    event["event_type"] == "whole_plan_reselection_command_refreshed"
                    for event in events
                ))
            finally:
                app.close()

    def test_worker_survives_process_start_failure_and_marks_job_interrupted(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            data = Path(temporary)
            store = ClientStore(data / "client.sqlite3")
            runtime = JobRuntime(ROOT, data, store)
            runtime.PROCESS_START_RETRY_SECONDS = (0, 0)
            runtime.start()
            try:
                with mock.patch(
                    "desktop_client.runtime.subprocess.Popen",
                    side_effect=OSError(8, "insufficient memory"),
                ) as popen:
                    job = runtime.enqueue(SAMPLE, "windows", "prepare", SKILL, STYLE, MANIFEST)
                    deadline = time.time() + 5
                    while time.time() < deadline:
                        current = store.get_job(job["id"])
                        if current["status"] == "interrupted":
                            break
                        time.sleep(0.05)
                self.assertEqual(current["status"], "interrupted")
                self.assertIn("insufficient memory", current["error"])
                self.assertEqual(popen.call_count, runtime.PROCESS_START_ATTEMPTS)
                self.assertTrue(runtime.worker.is_alive())
                self.assertIn("子进程启动失败", Path(current["log_path"]).read_text(encoding="utf-8"))
            finally:
                runtime.stop()
                store.close()

    def test_process_start_resource_retry_switches_to_simple_windows_handle_path(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            data = Path(temporary)
            store = ClientStore(data / "client.sqlite3")
            runtime = JobRuntime(ROOT, data, store)
            runtime.PROCESS_START_RETRY_SECONDS = (0, 0)
            process = mock.Mock()
            try:
                with mock.patch("desktop_client.runtime.os.name", "nt"), mock.patch(
                    "desktop_client.runtime.subprocess.Popen",
                    side_effect=[OSError(8, "insufficient memory"), process],
                ) as popen, mock.patch.object(runtime, "_cleanup_runtime_state") as cleanup:
                    result = runtime._start_process({"command": [sys.executable, "-V"]}, mock.Mock())
                self.assertIs(result, process)
                self.assertTrue(popen.call_args_list[0].kwargs["close_fds"])
                self.assertFalse(popen.call_args_list[1].kwargs["close_fds"])
                cleanup.assert_called_once()
            finally:
                store.close()

    def test_process_start_injects_saved_provider_base_url(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            data = Path(temporary)
            store = ClientStore(data / "client.sqlite3")
            store.save_provider("openai_compatible", {
                "base_url": "https://api.example.test/v1/",
                "credential_ref": "credential-ref",
            })
            runtime = JobRuntime(ROOT, data, store)
            process = mock.Mock()
            try:
                with mock.patch("desktop_client.runtime.subprocess.Popen", return_value=process) as popen:
                    result = runtime._start_process({"command": [sys.executable, "-V"]}, mock.Mock())
                self.assertIs(result, process)
                self.assertEqual(
                    popen.call_args.kwargs["env"]["OPENAI_COMPATIBLE_BASE_URL"],
                    "https://api.example.test/v1",
                )
            finally:
                store.close()

    def test_process_start_injects_saved_deepseek_base_url(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            data = Path(temporary)
            store = ClientStore(data / "client.sqlite3")
            store.save_provider("deepseek", {
                "base_url": "https://deepseek-gateway.example/v1/",
                "credential_ref": "credential-ref",
            })
            runtime = JobRuntime(ROOT, data, store)
            process = mock.Mock()
            try:
                with mock.patch("desktop_client.runtime.subprocess.Popen", return_value=process) as popen:
                    result = runtime._start_process({"command": [sys.executable, "-V"]}, mock.Mock())
                self.assertIs(result, process)
                self.assertEqual(
                    popen.call_args.kwargs["env"]["DEEPSEEK_BASE_URL"],
                    "https://deepseek-gateway.example/v1",
                )
            finally:
                store.close()

    def test_global_queue_pause_persists_across_client_restart(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            data = Path(temporary)
            app = DesktopApplication(data)
            app.runtime.pause_queue()
            app.close()

            reopened = DesktopApplication(data)
            try:
                self.assertTrue(reopened.bootstrap()["queue"]["paused"])
                self.assertFalse(reopened.bootstrap()["settings"]["queue_enabled"])
            finally:
                reopened.close()

    def test_authenticated_api_controls_global_queue(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            app, server, thread, base = self._start_server(Path(temporary))
            try:
                bootstrap = json.loads(urllib.request.urlopen(base + "/api/bootstrap").read())
                for action, paused in (("pause", True), ("start", False)):
                    request = urllib.request.Request(
                        base + f"/api/queue/{action}",
                        data=b"{}",
                        headers={"Content-Type": "application/json", "X-Live-Clip-Token": bootstrap["token"]},
                        method="POST",
                    )
                    result = json.loads(urllib.request.urlopen(request).read())
                    self.assertEqual(result["queue"]["paused"], paused)
                self.assertTrue(app.store.get_setting("queue_enabled"))
            finally:
                self._stop_server(app, server, thread)

    def test_clear_recent_jobs_keeps_active_rows_and_removes_relations(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            data = Path(temporary)
            store = ClientStore(data / "client.sqlite3")
            runtime = JobRuntime(ROOT, data, store)
            terminal = runtime.enqueue(SAMPLE, "windows", "prepare", SKILL, STYLE, MANIFEST)
            active = runtime.enqueue(SAMPLE, "windows", "prepare", SKILL, STYLE, MANIFEST)
            store.update_job(terminal["id"], status="completed")
            store.update_job(active["id"], status="queued")
            store.add_task_event(terminal["id"], "test_event", {})
            result = runtime.clear_recent_jobs()
            self.assertEqual(result["cleared_count"], 1)
            self.assertIsNone(store.get_job(terminal["id"]))
            self.assertEqual(store.get_job(active["id"])["status"], "queued")
            with store._lock:
                count = store._connection.execute(
                    "SELECT COUNT(*) FROM task_events WHERE job_id = ?", (terminal["id"],)
                ).fetchone()[0]
            self.assertEqual(count, 0)
            store.close()

    def test_authenticated_clear_recent_api_returns_persisted_queue_snapshot(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            app, server, thread, base = self._start_server(Path(temporary))
            try:
                bootstrap = json.loads(urllib.request.urlopen(base + "/api/bootstrap").read())
                terminal = app.runtime.enqueue(SAMPLE, "windows", "prepare", SKILL, STYLE, MANIFEST)
                active = app.runtime.enqueue(SAMPLE, "windows", "prepare", SKILL, STYLE, MANIFEST)
                app.store.update_job(terminal["id"], status="failed")
                app.store.update_job(active["id"], status="queued")
                request = urllib.request.Request(
                    base + "/api/queue/clear-recent", data=b"{}",
                    headers={"Content-Type": "application/json", "X-Live-Clip-Token": bootstrap["token"]},
                    method="POST",
                )
                result = json.loads(urllib.request.urlopen(request).read())
                persisted = json.loads(urllib.request.urlopen(base + "/api/jobs").read())["jobs"]
                self.assertEqual(result["cleared_count"], 1)
                self.assertEqual([job["id"] for job in result["jobs"]], [job["id"] for job in persisted])
                self.assertIn(active["id"], {job["id"] for job in persisted})
                self.assertNotIn(terminal["id"], {job["id"] for job in persisted})
            finally:
                self._stop_server(app, server, thread)

    @staticmethod
    def _start_server(data_dir: Path):
        import threading

        app = DesktopApplication(data_dir)
        app.runtime.start()
        server = ApplicationServer(("127.0.0.1", 0), app)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_address[1]}"
        return app, server, thread, base

    @staticmethod
    def _stop_server(app, server, thread):
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)
        app.close()


if __name__ == "__main__":
    unittest.main()
