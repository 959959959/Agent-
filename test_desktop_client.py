from __future__ import annotations

import json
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

from desktop_client.runtime import JobRuntime
from desktop_client.runtime_lock import RuntimeOwnershipError
from desktop_client.server import ApplicationServer, DesktopApplication, RequestHandler, decode_log_bytes
from desktop_client.store import ClientStore, now_iso


ROOT = Path(__file__).resolve().parent
SAMPLE = ROOT / ".codex_tmp/report_test/sample.mp4"
SKILL = ROOT / "config/skills/fashion_live_v1.json"
STYLE = ROOT / "config/style_packs/fashion_clean_red.json"
MANIFEST = ROOT / "config/manifests/local_v1.json"


class DesktopClientTests(unittest.TestCase):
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
            [sys.executable, str(ROOT / "run_desktop_client.py"), "--help"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=10,
        )
        agent = subprocess.run(
            [sys.executable, str(ROOT / "run_desktop_client.py"), "--agent", "--help"],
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
            [sys.executable, str(ROOT / "run_desktop_client.py"), "--dialog-helper", "--help"],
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
                self.assertIn("provider-apply-btn", index)
                self.assertIn("provider-model-options", index)
                app_js = urllib.request.urlopen(base + "/app.js").read().decode("utf-8")
                self.assertIn("队列暂停中", app_js)
                self.assertIn("处理中 · 完成后暂停", app_js)
                self.assertIn("refresh({hydrateForms:false})", app_js)
                self.assertIn("另存为自定义 Profile", app_js)
                self.assertIn("hydrateProfileIdentity", app_js)
                self.assertIn("video_paths:state.agentVideos", app_js)
                self.assertIn("/api/queue/clear-recent", app_js)
                self.assertIn("default_model_profile:data.profile.path", app_js)
                self.assertIn("baseProfile?.execution_mode||'cloud_light'", app_js)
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

    def test_provider_model_is_persisted_and_real_test_uses_selected_model(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            app = DesktopApplication(Path(temporary))
            try:
                configured = app.configure_provider({
                    "provider": "dashscope", "base_url": "", "api_key": "",
                    "model_id": "qwen3.7-plus",
                })
                self.assertEqual(configured["model_id"], "qwen3.7-plus")
                provider = mock.Mock()
                provider.text.return_value = "OK"
                with mock.patch(
                    "desktop_client.server.default_registry.create", return_value=provider
                ), mock.patch("desktop_client.server.get_secret", return_value="secret"):
                    result = app.test_provider({
                        "provider": "dashscope", "base_url": "", "api_key": "",
                        "model_id": "qwen3.7-plus",
                    })
                self.assertTrue(result["ok"])
                self.assertEqual(provider.text.call_args.args[0].model, "qwen3.7-plus")
                with self.assertRaisesRegex(ValueError, "英文句点"):
                    app.configure_provider({
                        "provider": "dashscope", "base_url": "", "api_key": "",
                        "model_id": "qwen3,7-plus",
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
                recovered = app.runtime.retry_from_checkpoint(job["id"])
                self.assertEqual(recovered["id"], job["id"])
                self.assertEqual(recovered["status"], "queued")
                self.assertEqual(len(app.store.list_jobs()), before)
            finally:
                server.server_close()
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
