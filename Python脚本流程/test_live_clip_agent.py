from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from live_clip_agent.agentic_execution import AgentExecutionController
from live_clip_agent.contracts import ContractError, load_model_profile, load_skill, resolved_model_versions
from live_clip_agent.model_runtime import resolve_role, validate_profile_capabilities
from live_clip_agent.skill_packages import discover_skill_packages
from live_clip_agent.quality import promote_output, run_quality_gates
from live_clip_agent.recut import run_recut_loop
from live_clip_agent.selector import select_segments
from live_clip_agent.style import choose_style_pack
from live_clip_agent.timeline import build_timeline, validate_timeline
from live_clip_agent.gpu_runtime import configure_cuda_runtime, cuda_bin_dirs
from auto_run import validate_draft
from jianying_compat import (
    DraftWriteCompatibilityError,
    draft_health,
    draft_identity,
    draft_storage_format,
    load_legacy_writable_draft,
    load_profiles,
    profile_points,
    read_draft_content,
    relative_point,
    select_profile,
    sync_draft_index,
    version_tuple,
)
from live_clip_agent.jianying_subagent import (
    EXPORT_OPEN_TIMEOUT_EXIT_CODE,
    JianyingStrategyMemory,
    JianyingSubAgent,
    Strategy,
    run_strategies,
)


ROOT = Path(__file__).resolve().parent
SKILL_PATH = ROOT / "config/skills/fashion_live_v1.json"
STYLE_DIR = ROOT / "config/style_packs"


class LiveClipAgentTests(unittest.TestCase):
    def test_bgm_zero_is_accepted_as_disabled(self):
        import auto_run

        with patch.object(auto_run.sys, "argv", ["auto_run.py", "--bgm", "0"]):
            self.assertEqual(auto_run.parse_args().bgm, 0)

    def test_bgm_zero_skips_bgm_step(self):
        import auto_run

        with patch.object(auto_run.subprocess, "run") as run:
            auto_run.run_step(auto_run.Step(10, "BGM", "步骤10-添加BGM.py"), None, None, 0)
        run.assert_not_called()

    def test_windows_preflight_creates_writable_draft_root_without_template(self):
        import auto_run

        with tempfile.TemporaryDirectory(dir=ROOT / ".codex_tmp") as temporary:
            draft_root = Path(temporary) / "new-draft-root"
            with patch.object(auto_run, "DRAFT_ROOT", draft_root):
                self.assertIsNone(auto_run.validate_draft_root())
            self.assertTrue(draft_root.is_dir())

    def test_external_runtime_permission_error_falls_back_to_profile_supervisor(self):
        controller = AgentExecutionController(
            {"supervisor": {"provider": "dashscope", "model": "qwen-plus"}, "steps": {}},
            SimpleNamespace(),
        )
        controller.context = {"runtime": {"runtime_id": "codex"}}
        with patch.object(
            controller, "_ask_external", side_effect=PermissionError(13, "拒绝访问")
        ), patch("live_clip_agent.agentic_execution.ModelRouter") as router:
            router.return_value.structured_text.return_value = (
                '{"action":"continue","reason":"模型回退成功","confidence":0.9}'
            )
            result = controller._ask_agent("prompt", {"action": "pause_task", "reason": "fallback"})
        self.assertEqual(result["action"], "continue")
        self.assertEqual(result["agent_runtime"], "model_api_fallback:codex")

    def test_teamorouter_api_keys_use_x_api_key_header(self):
        from live_clip_agent.models.openai_compatible_provider import OpenAICompatibleProvider

        provider = OpenAICompatibleProvider(
            base_url="https://api.teamorouter.com/v1", api_key="sk-teamo-example"
        )
        headers = provider._auth_headers()
        self.assertEqual(headers["x-api-key"], "sk-teamo-example")
        self.assertIn("Authorization", headers)

    def test_model_http_errors_redact_api_keys(self):
        from live_clip_agent.models.http import redact_secrets

        message = "Incorrect API key provided: sk-exampleSecret123456789"
        redacted = redact_secrets(message)
        self.assertNotIn("exampleSecret", redacted)
        self.assertIn("sk-***REDACTED***", redacted)

    def test_provider_registry_declares_required_provider_capabilities(self):
        from live_clip_agent.models import default_registry

        providers = {item["id"]: item["capabilities"] for item in default_registry.describe()}
        self.assertEqual(
            set(providers), {"anthropic", "dashscope", "local", "openai", "openai_compatible"}
        )
        self.assertTrue(providers["dashscope"]["audio"])
        self.assertTrue(providers["openai"]["structured_output"])

    def test_follow_supervisor_uses_declared_fallback_when_capability_is_missing(self):
        from live_clip_agent.model_runtime import resolve_role, validate_profile_capabilities

        profile = {
            "supervisor": {"provider": "local", "model": "text-only"},
            "steps": {
                "asr_refine": {
                    "mode": "follow_supervisor",
                    "fallback": {"provider": "dashscope", "model": "qwen3.5-omni-flash"},
                },
                "vision_match": {"provider": "dashscope", "model": "qwen-vl-plus"},
                "subtitle_refine": {"provider": "dashscope", "model": "qwen3.5-omni-flash"},
                "segment_classification": {"mode": "follow_supervisor"},
                "quality_review": {"mode": "follow_supervisor"},
            },
        }
        self.assertEqual(resolve_role(profile, "asr_refine")["model"], "qwen3.5-omni-flash")
        self.assertEqual(validate_profile_capabilities(profile), [])
    def test_model_profiles_resolve_supervisor_and_specialist_roles(self):
        profile = load_model_profile(ROOT / "config/model_profiles/qwen_default.json")
        self.assertEqual(resolve_role(profile, "segment_classification")["model"], "qwen-plus")
        self.assertEqual(resolve_role(profile, "vision_match")["model"], "qwen-vl-plus")
        self.assertFalse(validate_profile_capabilities(profile))
        self.assertIn("supervisor", resolved_model_versions(profile))

    def test_skill_packages_include_markdown_commands(self):
        skills = discover_skill_packages(ROOT / "skills", ROOT / "config/skills")
        commands = {item["command"] for item in skills}
        self.assertIn("/fashion-live-clip", commands)
        self.assertIn("/highlight-60s", commands)

    def test_jianying_subagent_returns_real_default_export_path(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            draft = root / "draft-demo"
            draft.mkdir()
            requested = root / "task-workspace" / "temporary.mp4"
            actual = root / "default-export" / "draft-demo.mp4"
            actual.parent.mkdir()
            actual.write_bytes(b"verified-mp4")

            with (
                patch("auto_exporter.default_export_path", return_value=actual),
                patch("auto_exporter.run_export", return_value=0) as run,
                patch("live_clip_agent.jianying_subagent.discover_jianying", return_value=None),
            ):
                result = JianyingSubAgent(ROOT).export(draft, requested)

            self.assertEqual(result, actual)
            self.assertEqual(run.call_args.args[:2], (draft, requested))

    def test_jianying_export_runs_in_the_supervisor_agent_process(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            draft = root / "draft-demo"
            draft.mkdir()
            output = root / "temporary.mp4"
            actual = root / "default-export" / "draft-demo.mp4"
            actual.parent.mkdir()
            actual.write_bytes(b"verified-mp4")
            with (
                patch("auto_exporter.default_export_path", return_value=actual),
                patch("auto_exporter.run_export", return_value=0) as run_export,
                patch("live_clip_agent.jianying_subagent.subprocess.run") as subprocess_run,
                patch("live_clip_agent.jianying_subagent.discover_jianying", return_value=None),
            ):
                JianyingSubAgent(ROOT).export(draft, output)
            run_export.assert_called_once()
            subprocess_run.assert_not_called()

    def test_jianying_export_returns_numbered_output_reported_by_exporter(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            draft = root / "draft-demo"
            draft.mkdir()
            requested = root / "temporary.mp4"
            expected = root / "default-export" / "draft-demo.mp4"
            numbered = expected.with_name("draft-demo(1).mp4")
            numbered.parent.mkdir()
            numbered.write_bytes(b"new-verified-mp4")
            with (
                patch("auto_exporter.default_export_path", return_value=expected),
                patch("auto_exporter.run_export", return_value=0),
                patch(
                    "auto_exporter.read_export_status",
                    return_value={"output": str(numbered)},
                ),
                patch("live_clip_agent.jianying_subagent.discover_jianying", return_value=None),
            ):
                result = JianyingSubAgent(ROOT).export(draft, requested)
            self.assertEqual(result, numbered.resolve())

    def test_export_open_timeout_retries_without_global_editor_restart(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            draft = root / "draft-demo"
            draft.mkdir()
            requested = root / "task-workspace" / "temporary.mp4"
            with (
                patch("auto_exporter.default_export_path", return_value=requested),
                patch(
                    "auto_exporter.run_export",
                    side_effect=[EXPORT_OPEN_TIMEOUT_EXIT_CODE, EXPORT_OPEN_TIMEOUT_EXIT_CODE],
                ) as run,
                patch("live_clip_agent.jianying_subagent.discover_jianying", return_value=None),
            ):
                with self.assertRaisesRegex(RuntimeError, "export_open_timeout"):
                    JianyingSubAgent(ROOT).export(draft, requested, retries=2)
            self.assertEqual(run.call_count, 2)
            self.assertFalse(run.call_args_list[0].kwargs["rerender"])
            self.assertTrue(run.call_args_list[1].kwargs["rerender"])

    def test_recoverable_export_error_retries_without_global_editor_restart(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            draft = root / "draft-demo"
            draft.mkdir()
            requested = root / "task-workspace" / "temporary.mp4"
            actual = root / "default-export" / "draft-demo.mp4"
            actual.parent.mkdir()
            actual.write_bytes(b"verified-mp4")
            with (
                patch("auto_exporter.default_export_path", return_value=actual),
                patch("auto_exporter.run_export", side_effect=[4, 0]) as run,
                patch("live_clip_agent.jianying_subagent.discover_jianying", return_value=None),
            ):
                result = JianyingSubAgent(ROOT).export(draft, requested, retries=2)
            self.assertEqual(result, actual)
            self.assertEqual(run.call_count, 2)
            self.assertFalse(run.call_args_list[0].kwargs["rerender"])
            self.assertTrue(run.call_args_list[1].kwargs["rerender"])

    def test_nonrecoverable_export_error_is_not_repeated(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            draft = root / "draft-demo"
            draft.mkdir()
            requested = root / "temporary.mp4"
            with (
                patch("auto_exporter.default_export_path", return_value=requested),
                patch("auto_exporter.run_export", return_value=7) as run,
                patch("live_clip_agent.jianying_subagent.discover_jianying", return_value=None),
            ):
                with self.assertRaisesRegex(RuntimeError, "7"):
                    JianyingSubAgent(ROOT).export(draft, requested, retries=2)
            self.assertEqual(run.call_count, 1)

    def test_exporter_enforces_daily_default_output_folder(self):
        from auto_exporter import default_export_path, enforce_default_export_path, normal_export_button_visible

        draft = Path(r"C:\drafts\demo")
        root = Path(r"D:\视频成品")
        expected, matching = enforce_default_export_path(
            draft,
            root / "2026-07-24" / "demo.mp4",
            date(2026, 7, 24),
            root,
        )
        self.assertEqual(expected, (root / "2026-07-24" / "demo.mp4").resolve())
        self.assertEqual(default_export_path(draft, date(2026, 7, 24), root), expected)
        self.assertEqual(expected.parent, (root / "2026-07-24").resolve())
        self.assertTrue(matching["output_was_default"])
        self.assertFalse(matching["output_corrected"])

        corrected, policy = enforce_default_export_path(
            draft,
            Path(r"D:\wrong\name.mp4"),
            date(2026, 7, 24),
            root,
        )
        self.assertEqual(corrected, expected)
        self.assertTrue(policy["output_corrected"])
        self.assertEqual(policy["final_output"], str(expected))
        self.assertTrue(normal_export_button_visible("会员权益：5 项\n导出\n取消"))
        self.assertFalse(normal_export_button_visible("会员权益：1 项\n开通会员并导出"))

    def test_exporter_reuses_only_verified_target_editor(self):
        from auto_exporter import editor_is_verified_for_draft

        class Info:
            class_name = "QQuickWindow"
            control_type = "Window"

        class Control:
            element_info = Info()

            @staticmethod
            def window_text():
                return "JianyingPro"

        class Editor:
            @staticmethod
            def process_id():
                return 100

            @staticmethod
            def descendants():
                return [Control()]

        with tempfile.TemporaryDirectory() as temp:
            self.assertFalse(editor_is_verified_for_draft(Editor(), Path(temp)))

    def test_exporter_reuses_editor_only_for_locked_target_draft(self):
        from auto_exporter import editor_is_verified_for_draft

        class Info:
            class_name = "QQuickWindow"
            control_type = "Window"

        class Control:
            element_info = Info()

            @staticmethod
            def window_text():
                return "JianyingPro"

        class Editor:
            @staticmethod
            def process_id():
                return 100

            @staticmethod
            def descendants():
                return [Control()]

        with tempfile.TemporaryDirectory() as temp:
            draft = Path(temp) / "demo"
            draft.mkdir()
            (draft / "draft_content.json").write_text("{}", encoding="utf-8")
            state = Path(temp) / "editor-state.json"
            state.write_text(json.dumps({
                "pid": 100,
                "draft": str(draft.resolve()),
                "draft_content_sha256": __import__("auto_exporter").draft_content_fingerprint(draft),
            }), encoding="utf-8")
            with patch("auto_exporter.draft_identity", return_value={"index_consistent": True}):
                self.assertTrue(editor_is_verified_for_draft(Editor(), draft, state))

    def test_exporter_accepts_verified_qt_main_editor_without_child_surfaces(self):
        from auto_exporter import editor_is_verified_for_draft

        rect = SimpleNamespace(width=lambda: 1040, height=lambda: 838)
        info = SimpleNamespace(class_name="Qt622QWindowIcon", control_type="Window")
        editor = SimpleNamespace(
            descendants=lambda: [], process_id=lambda: 100, element_info=info,
            window_text=lambda: "JianyingPro", rectangle=lambda: rect,
        )
        with tempfile.TemporaryDirectory() as temp:
            draft = Path(temp) / "qt-target"
            draft.mkdir()
            (draft / "draft_content.json").write_text("{}", encoding="utf-8")
            state = Path(temp) / "qt-editor-state.json"
            state.write_text(json.dumps({
                "pid": 100,
                "draft": str(draft.resolve()),
                "draft_content_sha256": __import__("auto_exporter").draft_content_fingerprint(draft),
            }), encoding="utf-8")
            with patch("auto_exporter.draft_identity", return_value={"index_consistent": True}):
                self.assertTrue(editor_is_verified_for_draft(editor, draft, state))

    def test_exporter_reloads_editor_when_draft_changed_on_disk(self):
        from auto_exporter import draft_content_fingerprint, editor_is_verified_for_draft

        info = SimpleNamespace(class_name="QQuickWindow", control_type="Window")
        control = SimpleNamespace(element_info=info, window_text=lambda: "JianyingPro")
        editor = SimpleNamespace(descendants=lambda: [control], process_id=lambda: 100)
        with tempfile.TemporaryDirectory() as temp:
            draft = Path(temp) / "target"
            draft.mkdir()
            content = draft / "draft_content.json"
            content.write_text('{"duration": 1000}', encoding="utf-8")
            state = Path(temp) / "editor-state.json"
            state.write_text(json.dumps({
                "pid": 100,
                "draft": str(draft.resolve()),
                "draft_content_sha256": draft_content_fingerprint(draft),
            }), encoding="utf-8")
            content.write_text('{"duration": 2000}', encoding="utf-8")
            with patch("auto_exporter.draft_identity", return_value={"index_consistent": True}):
                self.assertFalse(editor_is_verified_for_draft(editor, draft, state))

    def test_open_draft_treats_jianying_89_ve_browser_as_host_only(self):
        from open_draft import editor_surface_evidence

        rect = SimpleNamespace(width=lambda: 1040, height=lambda: 838)
        info = SimpleNamespace(class_name="VEBrowserWidget", control_type="Window")
        editor = SimpleNamespace(
            descendants=lambda: [], element_info=info,
            window_text=lambda: "JianyingPro", rectangle=lambda: rect,
        )
        evidence = editor_surface_evidence(editor)
        self.assertEqual(evidence["editor_surface_count"], 0)
        self.assertEqual(evidence["host_surface_count"], 1)
        self.assertFalse(evidence["editor_ui_verified"])

    def test_open_draft_rejects_white_host_without_draft_lock(self):
        import open_draft

        rect = SimpleNamespace(width=lambda: 1040, height=lambda: 838)
        info = SimpleNamespace(class_name="VEBrowserWidget", control_type="Window")
        editor = SimpleNamespace(
            descendants=lambda: [], element_info=info,
            window_text=lambda: "JianyingPro", rectangle=lambda: rect,
        )
        with (
            patch.object(open_draft, "find_jianying_window", return_value=editor),
            patch.object(open_draft, "wait_for_draft_open", return_value=False),
            patch.object(open_draft, "draft_identity", return_value={"index_consistent": True}),
            patch("auto_exporter.ocr_window_text", return_value=""),
            patch.object(open_draft.time, "sleep"),
            patch.object(open_draft.time, "monotonic", side_effect=[0, 0, 2]),
        ):
            evidence = open_draft.wait_for_editor(Path("draft"), 1, 0)
        self.assertFalse(evidence["verified"])

    def test_open_draft_requires_target_activity_without_lock(self):
        import open_draft

        rect = SimpleNamespace(width=lambda: 1040, height=lambda: 838)
        info = SimpleNamespace(class_name="QQuickWindow", control_type="Window")
        editor = SimpleNamespace(
            descendants=lambda: [], element_info=info,
            window_text=lambda: "剪映专业版", rectangle=lambda: rect,
        )
        with tempfile.TemporaryDirectory() as temp:
            draft = Path(temp)
            (draft / "draft_content.json").write_text("{}", encoding="utf-8")
            with (
                patch.object(open_draft, "find_jianying_window", return_value=editor),
                patch.object(open_draft, "wait_for_draft_open", return_value=False),
                patch.object(open_draft, "draft_identity", return_value={"index_consistent": True}),
                patch.object(open_draft.time, "sleep"),
                patch.object(open_draft.time, "monotonic", side_effect=[0, 0, 2]),
            ):
                evidence = open_draft.wait_for_editor(draft, 1, time.time() + 60)
        self.assertFalse(evidence["verified"])
        self.assertFalse(evidence["draft_activity_verified"])

    def test_jianying_89_launches_through_installed_dispatcher(self):
        from jianying_compat import jianying_launch_command

        with tempfile.TemporaryDirectory() as temp:
            apps = Path(temp) / "Apps"
            version = apps / "8.9.0.13361"
            version.mkdir(parents=True)
            launcher = apps / "JianyingPro.exe"
            executable = version / "JianyingPro.exe"
            launcher.touch()
            executable.touch()
            command = jianying_launch_command(executable, "--draft_path=C:/draft")
            self.assertEqual(command[:2], [str(launcher), "--src3"])
            self.assertEqual(command[2], "--draft_path=C:/draft")
            self.assertNotIn("--disable-gpu", command)

    def test_jianying_89_bootstrap_preserves_timeline_gpu_renderer(self):
        from jianying_compat import jianying_bootstrap_command

        with tempfile.TemporaryDirectory() as temp:
            apps = Path(temp) / "Apps"
            version = apps / "8.9.0.13361"
            version.mkdir(parents=True)
            launcher = apps / "JianyingPro.exe"
            executable = version / "JianyingPro.exe"
            launcher.touch()
            executable.touch()
            command = jianying_bootstrap_command(executable)
            self.assertEqual(command[:2], [str(launcher), "--src3"])
            self.assertNotIn("--disable-gpu", command)

    def test_jianying_89_stops_before_pinning_and_bootstrapping_home(self):
        import open_draft

        executable = Path("C:/Apps/8.9.0.13361/JianyingPro.exe")
        draft = Path("C:/draft")
        calls = []
        memory = SimpleNamespace(
            learned_strategies=lambda action: [],
            score=lambda action, name: 0,
            record=lambda *args, **kwargs: None,
        )
        with (
            patch.object(open_draft, "sync_draft_index", return_value={}),
            patch.object(open_draft, "draft_health", return_value={}),
            patch.object(open_draft, "JianyingStrategyMemory", return_value=memory),
            patch.object(open_draft, "_restart_jianying", side_effect=lambda: calls.append("stop")),
            patch.object(open_draft, "pin_draft_on_home", side_effect=lambda path: calls.append("pin") or {"files": {}}),
            patch.object(open_draft, "restore_home_pin"),
            patch.object(open_draft, "find_jianying_window", return_value=SimpleNamespace(set_focus=lambda: None)),
            patch.object(open_draft, "click_first_draft", return_value=True),
            patch.object(open_draft, "wait_for_editor", return_value={"verified": True}),
            patch.object(open_draft.subprocess, "Popen", side_effect=lambda *args, **kwargs: calls.append("launch")),
        ):
            selected, evidence = open_draft.open_draft("draft", draft, executable, 30)
        self.assertEqual(selected, "pinned_home_card_0")
        self.assertTrue(evidence["verified"])
        self.assertEqual(calls[:3], ["stop", "pin", "launch"])

    def test_jianying_89_sealed_draft_is_never_treated_as_plaintext_writable(self):
        with tempfile.TemporaryDirectory() as temp:
            draft = Path(temp)
            (draft / "draft_content.json").write_text("base64-encrypted-content", encoding="ascii")
            (draft / "draft_info.json").write_text(
                json.dumps({"new_version": "110.0.0", "tracks": []}), encoding="utf-8"
            )
            (draft / "draft_meta_info.json").write_text(
                json.dumps({"draft_new_version": "139.0.0"}), encoding="utf-8"
            )
            status = draft_storage_format(draft)
            self.assertTrue(status["sealed_primary"])
            self.assertFalse(status["legacy_plaintext_writable"])
            with self.assertRaisesRegex(DraftWriteCompatibilityError, "8.9"):
                load_legacy_writable_draft(draft)

    def test_exporter_returns_busy_when_cross_process_lock_times_out(self):
        import auto_exporter

        with (
            patch.object(auto_exporter, "JianyingProcessLock") as process_lock,
            patch.object(auto_exporter.sys, "argv", ["auto_exporter.py"]),
        ):
            process_lock.return_value.__enter__.side_effect = auto_exporter.JianyingLockTimeout(
                "owned"
            )
            self.assertEqual(auto_exporter.main(), auto_exporter.EXIT_JIANYING_BUSY)

    def test_exporter_rejects_editor_state_for_another_draft(self):
        from auto_exporter import editor_is_verified_for_draft

        class Info:
            class_name = "QQuickWindow"
            control_type = "Window"

        control = SimpleNamespace(element_info=Info(), window_text=lambda: "JianyingPro")
        editor = SimpleNamespace(descendants=lambda: [control], process_id=lambda: 100)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            target = root / "target"
            other = root / "other"
            target.mkdir()
            other.mkdir()
            state = root / "editor-state.json"
            state.write_text(json.dumps({"pid": 100, "draft": str(other.resolve())}), encoding="utf-8")
            with patch("auto_exporter.draft_identity", return_value={"index_consistent": True}):
                self.assertFalse(editor_is_verified_for_draft(editor, target, state))

    def test_exporter_rejects_recycled_editor_pid(self):
        from auto_exporter import editor_is_verified_for_draft

        class Info:
            class_name = "QQuickWindow"
            control_type = "Window"

        control = SimpleNamespace(element_info=Info(), window_text=lambda: "JianyingPro")
        editor = SimpleNamespace(descendants=lambda: [control], process_id=lambda: 100)
        with tempfile.TemporaryDirectory() as temp:
            draft = Path(temp) / "target"
            draft.mkdir()
            state = Path(temp) / "editor-state.json"
            state.write_text(
                json.dumps({
                    "pid": 100,
                    "process_created_at": 1000.0,
                    "draft": str(draft.resolve()),
                }),
                encoding="utf-8",
            )
            with (
                patch("auto_exporter.draft_identity", return_value={"index_consistent": True}),
                patch("auto_exporter.process_created_at", return_value=2000.0),
            ):
                self.assertFalse(editor_is_verified_for_draft(editor, draft, state))

    def test_open_draft_ignores_hidden_host_and_selects_visible_product_window(self):
        import open_draft

        rect = SimpleNamespace(width=lambda: 1040, height=lambda: 838)
        hidden = SimpleNamespace(
            window_text=lambda: "JianyingPro",
            rectangle=lambda: rect,
            is_visible=lambda: False,
            restore=unittest.mock.Mock(),
            handle=123,
        )
        visible = SimpleNamespace(
            window_text=lambda: "剪映专业版",
            rectangle=lambda: rect,
            is_visible=lambda: True,
            handle=456,
        )
        attached = SimpleNamespace(rectangle=lambda: rect)
        uia = SimpleNamespace(window=lambda handle: attached)
        win32 = SimpleNamespace(windows=lambda visible_only: [visible] if visible_only else [hidden, visible])

        with patch("pywinauto.Desktop", side_effect=[win32, uia]):
            result = open_draft.find_jianying_window(1)

        self.assertIs(result, attached)
        hidden.restore.assert_not_called()

    def test_export_completion_surface_requires_publish_share_evidence(self):
        from auto_exporter import _is_export_completion_surface

        class Rect:
            @staticmethod
            def width():
                return 640

            @staticmethod
            def height():
                return 534

        class Surface:
            element_info = SimpleNamespace(control_type="Window")

            def __init__(self, text):
                self.text = text

            def window_text(self):
                return self.text

            @staticmethod
            def descendants():
                return []

            @staticmethod
            def rectangle():
                return Rect()

        with patch("auto_exporter.ocr_window_text", return_value=""):
            self.assertTrue(_is_export_completion_surface(Surface("发布视频\n分享链接\n关闭")))
            self.assertFalse(_is_export_completion_surface(Surface("导出设置\n开始导出")))

    def test_export_completion_cleanup_is_required_before_success(self):
        from auto_exporter import close_export_completion

        completion = SimpleNamespace(descendants=lambda: [])
        editor = object()
        with (
            patch(
                "auto_exporter.find_export_completion_dialog",
                side_effect=[completion, None],
            ),
            patch("auto_exporter._is_export_completion_surface", return_value=True),
            patch("auto_exporter.click_text", return_value=True),
            patch(
                "auto_exporter.controls_by_text",
                return_value=[
                    SimpleNamespace(
                        rectangle=lambda: SimpleNamespace(width=lambda: 10, height=lambda: 10),
                        click_input=lambda: None,
                    )
                ],
            ),
            patch("auto_exporter._editor_ready_after_export", return_value=True),
        ):
            ready, method = close_export_completion(editor, Path("draft"), timeout=1)
        self.assertTrue(ready)
        self.assertIn("UIA", method)

    def test_export_completion_cleanup_falls_back_when_click_only_focuses_button(self):
        from auto_exporter import close_export_completion

        control = SimpleNamespace(
            rectangle=lambda: SimpleNamespace(width=lambda: 73, height=lambda: 23),
            invoke=lambda: None,
            click=lambda: None,
            click_input=lambda: None,
        )
        surface = SimpleNamespace(
            descendants=lambda: [],
            rectangle=lambda: SimpleNamespace(width=lambda: 640, height=lambda: 570),
        )
        editor = SimpleNamespace(set_focus=lambda: None)
        with (
            patch("auto_exporter.find_export_completion_dialog", return_value=surface),
            patch("auto_exporter._is_export_completion_surface", return_value=True),
            patch("auto_exporter.controls_by_text", return_value=[control]),
            patch("auto_exporter._editor_ready_after_export", side_effect=lambda *args: relative.called),
            patch("auto_exporter.click_relative", return_value=True) as relative,
            patch("auto_exporter.time.sleep"),
        ):
            ready, method = close_export_completion(editor, Path("draft"), timeout=1)
        self.assertTrue(ready)
        self.assertTrue(relative.called)
        self.assertIn("完成弹窗右下角", method)

    def test_exporter_finds_and_normalizes_numbered_conflict_output(self):
        from auto_exporter import normalize_export_output, numbered_export_candidates

        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            expected = folder / "demo.mp4"
            older = folder / "demo(1).mp4"
            latest = folder / "demo(2).mp4"
            older.write_bytes(b"old")
            latest.write_bytes(b"new-result")
            self.assertEqual(numbered_export_candidates(expected)[0], latest)
            result = normalize_export_output(latest, expected)
            self.assertEqual(result, expected)
            self.assertEqual(expected.read_bytes(), b"new-result")
            self.assertFalse(latest.exists())

    def test_exporter_accepts_new_numbered_output_with_preserved_old_timestamp(self):
        from auto_exporter import wait_for_output_path

        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            expected = folder / "demo.mp4"

            def create_numbered(_):
                numbered = folder / "demo(1).mp4"
                numbered.write_bytes(b"finished")
                old = time.time() - 3600
                numbered.touch()
                import os
                os.utime(numbered, (old, old))
                return None

            with patch("auto_exporter.time.sleep", side_effect=create_numbered):
                actual = wait_for_output_path(expected, timeout=1, since=time.time())
            self.assertEqual(actual, folder / "demo(1).mp4")

    def test_exporter_accepts_numbered_output_created_during_pre_dialog_setup(self):
        from auto_exporter import wait_for_output_path

        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            expected = folder / "demo.mp4"
            expected.write_bytes(b"old")
            old = time.time() - 3600
            os.utime(expected, (old, old))
            numbered = folder / "demo(1).mp4"
            numbered.write_bytes(b"new-finished")
            started = time.time() + 1
            numbered.touch()
            with patch("auto_exporter.time.sleep"):
                actual = wait_for_output_path(
                    expected, timeout=1, since=started, baseline_numbered=set()
                )
            self.assertEqual(actual, numbered)

    def test_protected_export_requires_the_same_draft_revision(self):
        from auto_exporter import draft_content_fingerprint, protected_export

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            draft = root / "draft"
            draft.mkdir()
            content = draft / "draft_content.json"
            content.write_text('{"duration": 1000}', encoding="utf-8")
            output = root / "result.mp4"
            output.write_bytes(b"verified")
            status = root / "result.export-status.json"
            status.write_text(json.dumps({
                "media_export_status": "completed",
                "output_verified": True,
                "output": str(output),
                "draft": str(draft),
                "draft_content_sha256": draft_content_fingerprint(draft),
            }), encoding="utf-8")
            with patch("auto_exporter.probe_exported_media", return_value={"duration_seconds": 1}):
                self.assertTrue(protected_export(status, output, draft))
                content.write_text('{"duration": 2000}', encoding="utf-8")
                self.assertFalse(protected_export(status, output, draft))

    def test_exporter_accepts_new_exact_output_with_preserved_old_timestamp(self):
        from auto_exporter import wait_for_output_path

        with tempfile.TemporaryDirectory() as temp:
            expected = Path(temp) / "demo.mp4"

            def create_exact(_):
                expected.write_bytes(b"finished")
                import os
                old = time.time() - 3600
                os.utime(expected, (old, old))
                return None

            with patch("auto_exporter.time.sleep", side_effect=create_exact):
                actual = wait_for_output_path(expected, timeout=1, since=time.time())
            self.assertEqual(actual, expected)

    def test_membership_export_gate_detects_count_and_paid_button(self):
        from auto_exporter import account_membership_state, membership_block, membership_export_gate

        counted = membership_block("会员权益：1 项\n开通会员并导出")
        self.assertEqual(counted["reason"], "membership_asset")
        self.assertEqual(counted["count"], 1)
        self.assertEqual(counted["policy"], "block")
        self.assertIsNone(membership_block("开始导出"))

        button_only = membership_block("开通会员并导出")
        self.assertTrue(button_only["blocked"])
        self.assertEqual(button_only["count"], 1)

        active = "会员有效期至 2027-07-24\n会员权益：1 项\n开始导出"
        self.assertEqual(account_membership_state(active), "active")
        self.assertIsNone(membership_export_gate(active))
        self.assertEqual(account_membership_state("开通会员并导出"), "not_active")
        self.assertEqual(account_membership_state("会员权益：1 项\n开始导出"), "active")
        self.assertEqual(
            membership_export_gate("会员权益：1 项\n开通会员并导出")["account_membership"],
            "not_active",
        )
        unknown = membership_export_gate("会员权益：1 项")
        self.assertEqual(unknown["reason"], "membership_status_unknown")
        self.assertEqual(unknown["account_membership"], "unknown")

    def test_jianying_index_sync_repairs_stale_draft_id(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            draft = root / "demo"
            draft.mkdir()
            (draft / "draft_content.json").write_text(
                json.dumps({"id": "NEW", "config": {"draft_id": "NEW"}}), encoding="utf-8"
            )
            (draft / "draft_meta_info.json").write_text(
                json.dumps({"draft_id": "META", "draft_name": "demo", "tm_duration": 10}),
                encoding="utf-8",
            )
            (root / "root_meta_info.json").write_text(
                json.dumps({"all_draft_store": [{"draft_fold_path": draft.as_posix(), "draft_id": "OLD"}]}),
                encoding="utf-8",
            )
            self.assertFalse(draft_identity(draft)["index_consistent"])
            result = sync_draft_index(draft)
            self.assertTrue(result["changed"])
            self.assertTrue(result["index_consistent"])
            self.assertTrue(draft_health(draft)["duration_consistent"])

    def test_pipeline_validation_syncs_meta_duration_and_id(self):
        with tempfile.TemporaryDirectory() as temp:
            draft = Path(temp)
            content = {"id": "NEW", "config": {"draft_id": "NEW"}, "name": "demo", "duration": 99}
            for name in ("draft_content.json", "draft_info.json", "template-2.tmp"):
                (draft / name).write_text(json.dumps(content), encoding="utf-8")
            (draft / "draft_meta_info.json").write_text(
                json.dumps({"draft_id": "OLD", "tm_duration": 1}), encoding="utf-8"
            )
            validate_draft(draft)
            meta = json.loads((draft / "draft_meta_info.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["draft_id"], "OLD")
            self.assertEqual(meta["tm_duration"], 99)

    def test_jianying_subagent_learns_only_verified_strategy(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            executable = root / "8.9.0.1" / "JianyingPro.exe"
            executable.parent.mkdir()
            executable.write_bytes(b"exe")
            memory = JianyingStrategyMemory(executable, root / "memory")
            bad = Strategy("bad", "test", {}, "builtin", 10)
            good = Strategy("good", "test", {}, "builtin", 0)
            selected, _ = run_strategies(
                "open_draft",
                [bad, good],
                memory,
                lambda strategy: {"verified": strategy.name == "good"},
            )
            self.assertEqual(selected.name, "good")
            self.assertGreater(memory.score("open_draft", "good"), memory.score("open_draft", "bad"))
            reloaded = JianyingStrategyMemory(executable, root / "memory")
            self.assertEqual(reloaded.learned_strategies("open_draft")[0].name, "good")

    def test_jianying_version_profiles_cover_legacy_and_modern(self):
        profiles = load_profiles(ROOT / "config/jianying_ui_profiles")
        self.assertTrue(any(item.min_major <= 5 <= item.max_major for item in profiles))
        self.assertTrue(any(item.min_major == item.max_major == 8 for item in profiles))
        self.assertTrue(any(item.min_major <= 11 <= item.max_major for item in profiles))
        self.assertTrue(any(item.min_major <= 20 <= item.max_major for item in profiles))

    def test_jianying_89_uses_measured_export_coordinates(self):
        profile = select_profile(
            Path("C:/Apps/8.9.0.13361/JianyingPro.exe"),
            ROOT / "config/jianying_ui_profiles",
        )
        self.assertEqual(profile.name, "Jianying 8.x")
        self.assertEqual(profile.editor_export, (0.916, 0.013))
        self.assertIn((0.945, 0.045), profile_points(profile, "editor_export"))

    def test_jianying_9_keeps_modern_profile(self):
        profile = select_profile(
            Path("C:/Apps/9.0.0.1/JianyingPro.exe"),
            ROOT / "config/jianying_ui_profiles",
        )
        self.assertEqual(profile.name, "Jianying 9.x-11.x")

    def test_future_jianying_uses_multi_point_fallback_profile(self):
        profile = select_profile(
            Path("C:/Apps/20.1.0.1/JianyingPro.exe"),
            ROOT / "config/jianying_ui_profiles",
        )
        self.assertGreaterEqual(profile.min_major, 12)
        self.assertGreater(len(profile_points(profile, "home_latest_draft")), 1)
        self.assertGreater(len(profile_points(profile, "editor_export")), 1)

    def test_encrypted_draft_content_uses_verified_plaintext_backup(self):
        with tempfile.TemporaryDirectory() as temp:
            draft = Path(temp)
            (draft / "draft_content.json").write_bytes(b"encrypted-content")
            expected = {"id": "DRAFT", "duration": 123, "tracks": []}
            (draft / "draft_info.json").write_text(json.dumps(expected), encoding="utf-8")
            self.assertEqual(read_draft_content(draft), expected)

    def test_fully_sealed_89_draft_uses_root_identity_without_plaintext_content(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            draft = root / "sealed"
            draft.mkdir()
            (draft / "draft_content.json").write_text("sealed-content", encoding="ascii")
            (draft / "draft_meta_info.json").write_text("sealed-meta", encoding="ascii")
            (root / "root_meta_info.json").write_text(json.dumps({
                "all_draft_store": [{
                    "draft_fold_path": draft.as_posix(),
                    "draft_id": "SEALED-ID",
                    "draft_name": "sealed",
                    "draft_new_version": "139.0.0",
                }]
            }), encoding="utf-8")
            identity = draft_identity(draft)
            self.assertEqual(identity["draft_id"], "SEALED-ID")
            self.assertTrue(identity["index_consistent"])
            self.assertEqual(draft_health(draft)["track_count"], 0)

    def test_jianying_version_and_relative_coordinates(self):
        self.assertEqual(version_tuple(Path("C:/Apps/8.9.0.13361/JianyingPro.exe")), (8, 9, 0, 13361))

        class Rect:
            left = 100
            top = 200

            @staticmethod
            def width():
                return 1000

            @staticmethod
            def height():
                return 500

        self.assertEqual(relative_point(Rect(), (0.5, 0.5)), (600, 450))

    def test_cuda_runtime_packages_are_discoverable(self):
        names = {path.parent.name for path in cuda_bin_dirs()}
        self.assertTrue({"cublas", "cuda_runtime", "cudnn"}.issubset(names))

    def test_cuda_runtime_path_configuration_is_idempotent(self):
        original = os.environ.get("PATH", "")
        try:
            configure_cuda_runtime()
            first = os.environ["PATH"]
            for _ in range(100):
                configure_cuda_runtime()
            self.assertEqual(os.environ["PATH"], first)
            normalized = [os.path.normcase(os.path.normpath(item)) for item in first.split(os.pathsep)]
            self.assertEqual(len(normalized), len(set(normalized)))
        finally:
            os.environ["PATH"] = original
    def setUp(self):
        self.skill = load_skill(SKILL_PATH)

    def test_skill_forbids_random_fallback(self):
        self.assertFalse(self.skill["failure_policy"]["allow_random_fallback"])
        self.assertLessEqual(self.skill["failure_policy"]["max_recut_rounds"], 3)

    def test_select_segments_is_skill_driven_and_ordered(self):
        sentences = [
            {"text": "我们做了十几年品质有保证", "start": 0, "end": 2500},
            {"text": "这个版型和面料非常透气", "start": 3000, "end": 6000},
            {"text": "今天上车只要一百元", "start": 7000, "end": 9000},
        ]
        result = select_segments(sentences, self.skill)
        self.assertEqual([item["category"] for item in result], ["爆点", "展示衣服", "价格"])

    def test_missing_required_content_fails_without_fallback(self):
        sentences = [{"text": "今天聊点别的", "start": 0, "end": 2000}]
        with self.assertRaises(ContractError):
            select_segments(sentences, self.skill)

    def test_timeline_rejects_source_overlap(self):
        timeline = build_timeline(
            "source",
            [
                {"category": "爆点", "text": "a", "src_start_ms": 0, "src_end_ms": 2000},
                {"category": "展示衣服", "text": "b", "src_start_ms": 3000, "src_end_ms": 5000},
            ],
        )
        timeline["clips"][1]["source_start_ms"] = 1000
        timeline["clips"][1]["source_end_ms"] = 3000
        with self.assertRaises(ContractError):
            validate_timeline(timeline)

    def test_failed_quality_never_enters_official_directory(self):
        timeline = build_timeline(
            "source",
            [
                {"category": "爆点", "text": "a", "src_start_ms": 0, "src_end_ms": 6000},
                {"category": "展示衣服", "text": "b", "src_start_ms": 6000, "src_end_ms": 13000},
            ],
        )
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            output = root / "result.mp4"
            output.write_bytes(b"not-empty")
            report = run_quality_gates(
                output,
                timeline,
                self.skill,
                probe=lambda _: {"format": {"duration": "13"}, "streams": [{"codec_type": "video"}]},
            )
            destination = promote_output(output, report, root / "official", root / "failed")
            self.assertFalse(report["passed"])
            self.assertEqual(destination.parent, root / "failed")
            self.assertFalse((root / "official" / output.name).exists())

    def test_style_selection_avoids_consecutive_pack(self):
        candidates = sorted(STYLE_DIR.glob("*.json"))
        previous = json.loads(candidates[0].read_text(encoding="utf-8"))["style_pack_id"]
        _, selected = choose_style_pack(
            candidates,
            "fixed-task",
            [{"style_pack_id": previous}],
            max_consecutive_same_pack=1,
        )
        self.assertNotEqual(selected["style_pack_id"], previous)

    def test_recut_loop_stops_after_success_and_never_exceeds_three(self):
        calls = []

        def repair(round_number, actions, report):
            calls.append((round_number, actions))
            return {"passed": round_number == 2, "gates": report["gates"]}

        report, attempts = run_recut_loop(
            {"passed": False, "gates": [{"gate": "technical_media", "passed": False}]},
            10,
            repair,
        )
        self.assertTrue(report["passed"])
        self.assertEqual(len(attempts), 2)
        self.assertEqual(calls[0][1], ["restart_adapter_and_export"])


if __name__ == "__main__":
    unittest.main()
