from __future__ import annotations

import json
import os
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from live_clip_agent.model_usage import install_call_usage_hook
from live_clip_agent.models.base import ProviderRequest
from live_clip_agent.models.deepseek_provider import DeepSeekProvider


class ModelUsageTests(unittest.TestCase):
    def test_records_tokens_without_prompt_or_response_content(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            log = Path(temporary) / "usage.jsonl"

            class FakeGeneration:
                @classmethod
                def call(cls, **kwargs):
                    return types.SimpleNamespace(
                        status_code=200,
                        request_id="request-1",
                        usage={
                            "input_tokens": 120,
                            "output_tokens": 30,
                            "total_tokens": 150,
                            "cost_cny": 0.012,
                        },
                    )

            install_call_usage_hook(FakeGeneration, endpoint="text")
            with mock.patch.dict(
                os.environ, {"LIVE_CLIP_MODEL_USAGE_LOG": str(log)}, clear=False
            ):
                FakeGeneration.call(
                    model="qwen-plus", messages=[{"content": "private prompt"}]
                )
            record = json.loads(log.read_text(encoding="utf-8"))
            self.assertEqual(120, record["input_tokens"])
            self.assertEqual(30, record["output_tokens"])
            self.assertEqual(0.012, record["cost_cny"])
            self.assertNotIn("messages", record)
            self.assertNotIn("private prompt", log.read_text(encoding="utf-8"))

    def test_failed_call_records_only_error_type(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            log = Path(temporary) / "usage.jsonl"

            class FakeMultimodal:
                @classmethod
                def call(cls, **kwargs):
                    raise RuntimeError("secret service body")

            install_call_usage_hook(FakeMultimodal, endpoint="multimodal")
            with mock.patch.dict(
                os.environ, {"LIVE_CLIP_MODEL_USAGE_LOG": str(log)}, clear=False
            ):
                with self.assertRaises(RuntimeError):
                    FakeMultimodal.call(model="qwen-vl-plus")
            text = log.read_text(encoding="utf-8")
            record = json.loads(text)
            self.assertFalse(record["success"])
            self.assertEqual("RuntimeError", record["error_type"])
            self.assertNotIn("secret service body", text)

    def test_openai_compatible_provider_records_deepseek_usage(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            log = Path(temporary) / "usage.jsonl"
            response = {
                "id": "deepseek-request",
                "choices": [{"message": {"content": "ok"}}],
                "usage": {
                    "prompt_tokens": 80,
                    "completion_tokens": 20,
                    "total_tokens": 100,
                },
            }
            provider = DeepSeekProvider(api_key="secret")
            with mock.patch.dict(
                os.environ, {"LIVE_CLIP_MODEL_USAGE_LOG": str(log)}, clear=False
            ), mock.patch(
                "live_clip_agent.models.openai_compatible_provider.json_request",
                return_value=response,
            ):
                self.assertEqual(
                    "ok", provider.text(ProviderRequest(model="deepseek-v4-flash", prompt="private"))
                )
            record = json.loads(log.read_text(encoding="utf-8"))
            self.assertEqual("deepseek", record["provider"])
            self.assertEqual(100, record["total_tokens"])
            self.assertNotIn("private", log.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
