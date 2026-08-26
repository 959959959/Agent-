from __future__ import annotations

import sys
import types
import unittest
from unittest import mock

from live_clip_agent.models.base import ProviderRequest
from live_clip_agent.models.dashscope_provider import DashScopeProvider
from live_clip_agent.model_runtime import ModelRouter


class DashScopeProviderTests(unittest.TestCase):
    def test_model_catalog_offers_current_qwen37_alias(self):
        models = DashScopeProvider(api_key="secret").list_models()
        self.assertEqual(models[0], "qwen3.7-plus")
        self.assertIn("qwen3.5-omni-flash", models)
        self.assertIn("qwen-vl-plus", models)

    def test_text_role_routes_dashscope_vl_model_to_qwen_plus(self):
        profile = {
            "supervisor": {"provider": "dashscope", "model": "qwen-plus"},
            "steps": {"segment_classification": {"provider": "dashscope", "model": "qwen-vl-plus"}},
        }
        provider = mock.Mock()
        provider.structured.return_value = "[]"
        with mock.patch("live_clip_agent.model_runtime.default_registry.create", return_value=provider), mock.patch(
            "live_clip_agent.model_runtime.get_secret", return_value="secret"
        ):
            ModelRouter(profile).structured_text("segment_classification", "classify")
        request = provider.structured.call_args.args[0]
        self.assertEqual(request.model, "qwen-plus")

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

    def test_qwen37_native_multimodal_model_uses_multimodal_conversation(self):
        response = types.SimpleNamespace(
            status_code=200,
            output=types.SimpleNamespace(
                choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=[{"text": "OK"}]))]
            ),
        )
        multimodal = mock.Mock()
        multimodal.call.return_value = response
        generation = mock.Mock()
        module = types.SimpleNamespace(MultiModalConversation=multimodal, Generation=generation)
        with mock.patch.dict(sys.modules, {"dashscope": module}):
            result = DashScopeProvider(api_key="secret").text(
                ProviderRequest(model="qwen3.7-plus", prompt="connectivity test")
            )
        self.assertEqual(result, "OK")
        multimodal.call.assert_called_once()
        generation.call.assert_not_called()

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
