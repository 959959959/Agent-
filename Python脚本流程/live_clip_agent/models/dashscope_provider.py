"""DashScope provider."""

from __future__ import annotations

from typing import Any

from ..dashscope_runtime import dashscope_request_options
from .base import ModelProvider, ProviderCapabilities, ProviderRequest


class DashScopeProvider(ModelProvider):
    provider_id = "dashscope"
    capabilities = ProviderCapabilities(vision=True, audio=True, tool_calling=True)

    _VALID_ENDPOINTS = {"auto", "text", "multimodal"}
    _KNOWN_MULTIMODAL_PREFIXES = (
        "qwen-vl",
        "qwen2-vl",
        "qwen2.5-vl",
        "qwen3-vl",
        "qwen3.5-",
        "qwen3.7-",
    )

    def text(self, request: ProviderRequest) -> str:
        if not self.api_key:
            raise RuntimeError("dashscope 未配置 API Key")
        endpoint = self._preferred_endpoint(request)
        response = self._call_endpoint(endpoint, request)
        attempted = [endpoint]
        if self._is_endpoint_mismatch(response):
            endpoint = "text" if endpoint == "multimodal" else "multimodal"
            response = self._call_endpoint(endpoint, request)
            attempted.append(endpoint)
        if response.status_code != 200:
            detail = self._error_detail(response)
            suffix = f"；已尝试端点：{' -> '.join(attempted)}" if len(attempted) > 1 else ""
            raise RuntimeError(f"DashScope 请求失败：{detail}{suffix}")
        content = response.output.choices[0].message.content
        if isinstance(content, list):
            return "".join(
                str(item.get("text", "")) if isinstance(item, dict) else str(item)
                for item in content
            )
        return str(content)

    def _preferred_endpoint(self, request: ProviderRequest) -> str:
        endpoint = str(request.endpoint or "auto").strip().lower()
        if endpoint not in self._VALID_ENDPOINTS:
            raise ValueError(
                f"DashScope endpoint 必须是 auto、text 或 multimodal，当前为：{request.endpoint}"
            )
        if endpoint != "auto":
            return endpoint
        model = request.model.strip().lower()
        if request.media or "-vl" in model or "omni" in model:
            return "multimodal"
        if model.startswith(self._KNOWN_MULTIMODAL_PREFIXES):
            return "multimodal"
        return "text"

    def _call_endpoint(self, endpoint: str, request: ProviderRequest) -> Any:
        if endpoint == "multimodal":
            from dashscope import MultiModalConversation

            return MultiModalConversation.call(
                api_key=self.api_key,
                model=request.model,
                messages=[{"role": "user", "content": [{"text": request.prompt}]}],
                result_format="message",
                **dashscope_request_options(),
            )
        from dashscope import Generation

        return Generation.call(
            api_key=self.api_key,
            model=request.model,
            messages=[{"role": "user", "content": request.prompt}],
            result_format="message",
            **dashscope_request_options(),
        )

    @staticmethod
    def _error_detail(response: Any) -> str:
        status = getattr(response, "status_code", "unknown")
        code = getattr(response, "code", "") or "unknown"
        message = getattr(response, "message", "") or "未返回错误详情"
        return f"HTTP {status}，{code}：{message}"

    @staticmethod
    def _is_endpoint_mismatch(response: Any) -> bool:
        if getattr(response, "status_code", None) == 200:
            return False
        code = str(getattr(response, "code", "") or "").lower()
        message = str(getattr(response, "message", "") or "").lower()
        return code == "invalidparameter" and (
            "url error" in message
            or "check url" in message
            or ("endpoint" in message and "model" in message)
        )

    def list_models(self) -> list[str]:
        # DashScope SDK does not expose a stable account model-list API.
        return [
            "qwen3.7-plus", "qwen-plus", "qwen3.5-omni-flash",
            "qwen3-vl-flash", "qwen-vl-plus",
        ]
