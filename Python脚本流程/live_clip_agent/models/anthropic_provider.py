"""Anthropic Messages API provider."""

from __future__ import annotations

import time

from .base import ModelProvider, ProviderCapabilities, ProviderRequest
from .http import json_request
from ..model_usage import record_model_usage


class AnthropicProvider(ModelProvider):
    provider_id = "anthropic"
    capabilities = ProviderCapabilities(vision=True, tool_calling=True)

    def __init__(self, *, base_url: str = "https://api.anthropic.com/v1", api_key: str = ""):
        super().__init__(base_url=base_url or "https://api.anthropic.com/v1", api_key=api_key)

    @property
    def _headers(self):
        if not self.api_key:
            raise RuntimeError("anthropic 未配置 API Key")
        return {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"}

    def text(self, request: ProviderRequest) -> str:
        payload = {
            "model": request.model, "max_tokens": request.max_tokens,
            "temperature": request.temperature,
            "messages": [{"role": "user", "content": request.prompt}],
        }
        if request.system:
            payload["system"] = request.system
        started = time.perf_counter()
        try:
            data = json_request(
                self.base_url + "/messages", headers=self._headers,
                payload=payload, timeout=90,
            )
        except Exception as exc:
            record_model_usage(
                None, provider=self.provider_id, model=request.model,
                endpoint="messages",
                duration_ms=round((time.perf_counter() - started) * 1000),
                error_type=type(exc).__name__,
            )
            raise
        record_model_usage(
            data, provider=self.provider_id, model=request.model,
            endpoint="messages",
            duration_ms=round((time.perf_counter() - started) * 1000),
        )
        return "".join(str(item.get("text", "")) for item in data.get("content", []) if item.get("type") == "text")

    def list_models(self) -> list[str]:
        data = json_request(self.base_url + "/models", headers=self._headers)
        return sorted(str(item["id"]) for item in data.get("data", []) if isinstance(item, dict) and item.get("id"))
