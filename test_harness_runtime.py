import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from live_clip_agent.harness_runtime import (
    DeepSeekHarnessRuntime,
    HarnessRuntimeError,
    HarnessStatus,
    _provider_config,
    _supported_node,
    deepseek_harness_status,
    extract_json_object,
)


class DeepSeekHarnessRuntimeTests(unittest.TestCase):
    def test_node_version_gate_matches_official_requirement(self):
        self.assertFalse(_supported_node((22, 18, 9)))
        self.assertTrue(_supported_node((22, 19, 0)))
        self.assertTrue(_supported_node((24, 0, 0)))

    @patch("live_clip_agent.harness_runtime._node_version", return_value=(24, 19, 0))
    @patch("live_clip_agent.harness_runtime.shutil.which", return_value="C:/old-node/node.exe")
    def test_status_prefers_isolated_project_node(self, _which, _version):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            portable = root / ".runtime/deepseek-harness/node-v24.19.0-win-x64/node.exe"
            portable.parent.mkdir(parents=True)
            portable.touch()
            patch_path = root / "integrations/deepseek-harness/cordis.patch.yml"
            patch_path.parent.mkdir(parents=True)
            patch_path.touch()
            cli = root / "integrations/deepseek-harness/node_modules/@deepseek-ai/dsh/lib/bin.js"
            cli.parent.mkdir(parents=True)
            cli.touch()
            status = deepseek_harness_status(root)

        self.assertTrue(status.available)
        self.assertEqual(Path(status.node_path), portable.resolve())

    def test_extract_json_object_accepts_plain_or_fenced_json(self):
        expected = {"summary": "ok", "steps": ["one"], "risks": []}
        self.assertEqual(extract_json_object('{"summary":"ok","steps":["one"],"risks":[]}'), expected)
        self.assertEqual(
            extract_json_object('```json\n{"summary":"ok","steps":["one"],"risks":[]}\n```'),
            expected,
        )
        with self.assertRaises(HarnessRuntimeError):
            extract_json_object("not json")

    @patch("live_clip_agent.harness_runtime.get_secret", return_value="secret")
    def test_dashscope_uses_openai_compatible_endpoint(self, _secret):
        config = _provider_config({"supervisor": {"provider": "dashscope", "model": "qwen-plus"}})
        self.assertEqual(config["api"], "openai-completions")
        self.assertEqual(config["base_url"], "https://dashscope.aliyuncs.com/compatible-mode/v1")
        self.assertEqual(config["model"], "qwen-plus")

    @patch("live_clip_agent.harness_runtime.subprocess.run")
    @patch("live_clip_agent.harness_runtime._provider_config")
    @patch("live_clip_agent.harness_runtime.deepseek_harness_status")
    def test_plan_keeps_secret_in_environment_and_mutations_disabled(
        self, status_mock, provider_mock, run_mock,
    ):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            plugin = root / "integrations" / "deepseek-harness" / "src" / "plugin.js"
            plugin.parent.mkdir(parents=True)
            plugin.write_text("export function apply() {}", encoding="utf-8")
            patch_path = root / "integrations" / "deepseek-harness" / "cordis.patch.yml"
            patch_path.write_text("- insert:\n  - id: tools\n    name: '__LIVE_CLIP_DSH_PLUGIN__'\n", encoding="utf-8")
            status_mock.return_value = HarnessStatus(
                True, "ready", "C:/node.exe", "C:/dsh/bin.js", str(patch_path)
            )
            provider_mock.return_value = {
                "provider": "dashscope", "model": "qwen-plus",
                "api": "openai-completions", "base_url": "https://example.invalid/v1",
                "api_key": "top-secret",
            }
            run_mock.return_value = subprocess.CompletedProcess(
                [], 0, '{"summary":"ok","steps":["one"],"risks":[]}', ""
            )
            result = DeepSeekHarnessRuntime(root, data_root=root).plan("plan", {"supervisor": {}})

        self.assertEqual(result["steps"], ["one"])
        command = run_mock.call_args.args[0]
        environment = run_mock.call_args.kwargs["env"]
        self.assertNotIn("top-secret", command)
        self.assertEqual(environment["LIVE_CLIP_DSH_API_KEY"], "top-secret")
        self.assertEqual(environment["LIVE_CLIP_DSH_ALLOW_MUTATIONS"], "0")
        self.assertEqual(environment["DSH_PERMISSION_MODE"], "read-only")


if __name__ == "__main__":
    unittest.main()
