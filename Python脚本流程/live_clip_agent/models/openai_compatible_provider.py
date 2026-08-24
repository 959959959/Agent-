"""OpenAI-compatible provider."""

from __future__ import annotations

import time

from .base import ModelProvider, ProviderCapabilities, ProviderRequest
from .http import json_request
from ..model_usage import record_model_usage


class OpenAICompatibleProvider(ModelProvider):
    provider_id = "openai_compatible"
    capabilities = ProviderCapabilities(vision=True, tool_calling=True)

    def _auth_headers(self) -> dict[str, str]:
        headers = {"Authorization": f"Bearer {self.api_key}"}
        if "teamorouter.com" in self.base_url.lower() and self.api_key.startswith("sk-teamo-"):
            headers["x-api-key"] = self.api_key
        return headers

    def text(self, request: ProviderRequest) -> str:
        if not self.base_url:
            raise RuntimeError(f"{self.provider_id} 未配置 API 地址")
        if not self.api_key:
            raise RuntimeError(f"{self.provider_id} 未配置 API Key")
        messages = []
        if request.system:
            messages.append({"role": "system", "content": request.system})
        messages.append({"role": "user", "content": request.prompt})
        started = time.perf_counter()
        try:
            data = json_request(
                self.base_url + "/chat/completions",
                headers=self._auth_headers(),
                payload={
                    "model": request.model, "messages": messages,
                    "temperature": request.temperature, "max_tokens": request.max_tokens,
                },
                timeout=90,
            )
        except Exception as exc:
            record_model_usage(
                None, provider=self.provider_id, model=request.model,
                endpoint="chat_completions",
                duration_ms=round((time.perf_counter() - started) * 1000),
                error_type=type(exc).__name__,
            )
            raise
        record_model_usage(
            data, provider=self.provider_id, model=request.model,
            endpoint="chat_completions",
            duration_ms=round((time.perf_counter() - started) * 1000),
        )
        return str(data["choices"][0]["message"]["content"])

    def health_check(self):
        models = self.list_models()
        return {"ok": True, "provider": self.provider_id, "models": len(models), "capabilities": self.capabilities.to_dict()}

    def list_models(self) -> list[str]:
        if not self.base_url or not self.api_key:
            raise RuntimeError(f"{self.provider_id} 缺少 API 地址或凭据")
        data = json_request(
            self.base_url + "/models", headers=self._auth_headers()
        )
        return sorted(str(item["id"]) for item in data.get("data", []) if isinstance(item, dict) and item.get("id"))
