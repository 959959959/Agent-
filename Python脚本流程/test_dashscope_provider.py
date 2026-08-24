from __future__ import annotations

import os
import sys
import types
import unittest
from unittest import mock

from live_clip_agent.models.base import ProviderRequest
from live_clip_agent.models.dashscope_provider import DashScopeProvider
from live_clip_agent.dashscope_runtime import configure_dashscope_network
from live_clip_agent.model_runtime import ModelRouter


class DashScopeProviderTests(unittest.TestCase):
    def test_router_preserves_configured_model_and_endpoint(self):
        profile = {
            "supervisor": {"provider": "dashscope", "model": "qwen-plus"},
            "steps": {
                "segment_classification": {
                    "provider": "dashscope",
                    "model": "qwen3.7-plus",
                    "endpoint": "multimodal",
                }
            },
        }
        provider = mock.Mock()
        provider.structured.return_value = "[]"
        with mock.patch("live_clip_agent.model_runtime.default_registry.create", return_value=provider), mock.patch(
            "live_clip_agent.model_runtime.get_secret", return_value="secret"
        ):
            ModelRouter(profile).structured_text("segment_classification", "classify")
        request = provider.structured.call_args.args[0]
        self.assertEqual(request.model, "qwen3.7-plus")
        self.assertEqual(request.endpoint, "multimodal")

    def test_vl_model_uses_multimodal_conversation(self):
        response = types.SimpleNamespace(
            status_code=200,
            output=types.SimpleNamespace(
                choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=[{"text": "ok"}]))]
            ),
        )
        multimodal = mock.Mock()
        multimodal.call.return_value = response
        generation = mock.Mock()
        module = types.SimpleNamespace(MultiModalConversation=multimodal, Generation=generation)
        with mock.patch.dict(sys.modules, {"dashscope": module}):
            result = DashScopeProvider(api_key="secret").text(
                ProviderRequest(model="qwen-vl-plus", prompt="classify")
            )
        self.assertEqual(result, "ok")
        multimodal.call.assert_called_once()
        generation.call.assert_not_called()
        self.assertEqual(multimodal.call.call_args.kwargs["request_timeout"], 60)

    def test_qwen37_uses_multimodal_conversation(self):
        response = types.SimpleNamespace(
            status_code=200,
            output=types.SimpleNamespace(
                choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=[{"text": "ok"}]))]
            ),
        )
        multimodal = mock.Mock()
        multimodal.call.return_value = response
        generation = mock.Mock()
        module = types.SimpleNamespace(MultiModalConversation=multimodal, Generation=generation)
        with mock.patch.dict(sys.modules, {"dashscope": module}):
            result = DashScopeProvider(api_key="secret").text(
                ProviderRequest(model="qwen3.7-plus", prompt="classify")
            )
        self.assertEqual(result, "ok")
        multimodal.call.assert_called_once()
        generation.call.assert_not_called()

    def test_unknown_future_model_recovers_from_endpoint_mismatch(self):
        mismatch = types.SimpleNamespace(
            status_code=400,
            code="InvalidParameter",
            message="url error, please check url!",
        )
        success = types.SimpleNamespace(
            status_code=200,
            output=types.SimpleNamespace(
                choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=[{"text": "ok"}]))]
            ),
        )
        generation = mock.Mock()
        generation.call.return_value = mismatch
        multimodal = mock.Mock()
        multimodal.call.return_value = success
        module = types.SimpleNamespace(MultiModalConversation=multimodal, Generation=generation)
        with mock.patch.dict(sys.modules, {"dashscope": module}):
            result = DashScopeProvider(api_key="secret").text(
                ProviderRequest(model="qwen-future-plus", prompt="classify")
            )
        self.assertEqual(result, "ok")
        generation.call.assert_called_once()
        multimodal.call.assert_called_once()

    def test_dashscope_hosts_bypass_system_proxy_by_default(self):
        with mock.patch.dict(os.environ, {"NO_PROXY": "localhost"}, clear=True):
            configure_dashscope_network()
            no_proxy = os.environ["NO_PROXY"].split(",")
            self.assertIn("dashscope.aliyuncs.com", no_proxy)
            self.assertIn(".aliyuncs.com", no_proxy)
            self.assertEqual(os.environ["NO_PROXY"], os.environ["no_proxy"])

    def test_dashscope_error_includes_service_details(self):
        response = types.SimpleNamespace(
            status_code=400, code="InvalidParameter", message="model not supported"
        )
        generation = mock.Mock()
        generation.call.return_value = response
        module = types.SimpleNamespace(Generation=generation)
        with mock.patch.dict(sys.modules, {"dashscope": module}):
            with self.assertRaisesRegex(RuntimeError, "InvalidParameter.*model not supported"):
                DashScopeProvider(api_key="secret").text(
                    ProviderRequest(model="qwen-plus", prompt="classify")
                )


if __name__ == "__main__":
    unittest.main()
