"""DashScope provider."""

from __future__ import annotations

from .base import ModelProvider, ProviderCapabilities, ProviderRequest


class DashScopeProvider(ModelProvider):
    provider_id = "dashscope"
    capabilities = ProviderCapabilities(vision=True, audio=True, tool_calling=True)

    def text(self, request: ProviderRequest) -> str:
        if not self.api_key:
            raise RuntimeError("dashscope 未配置 API Key")
        if "-vl" in request.model.lower() or "omni" in request.model.lower():
            from dashscope import MultiModalConversation

            response = MultiModalConversation.call(
                api_key=self.api_key,
                model=request.model,
                messages=[{"role": "user", "content": [{"text": request.prompt}]}],
                result_format="message",
            )
        else:
            from dashscope import Generation

            response = Generation.call(
                api_key=self.api_key,
                model=request.model,
                messages=[{"role": "user", "content": request.prompt}],
                result_format="message",
            )
        if response.status_code != 200:
            code = getattr(response, "code", "") or "unknown"
            message = getattr(response, "message", "") or "未返回错误详情"
            raise RuntimeError(
                f"DashScope 请求失败：HTTP {response.status_code}，{code}：{message}"
            )
        content = response.output.choices[0].message.content
        if isinstance(content, list):
            return "".join(
                str(item.get("text", "")) if isinstance(item, dict) else str(item)
                for item in content
            )
        return str(content)

    def list_models(self) -> list[str]:
        # DashScope SDK does not expose a stable account model-list API.
        return ["qwen-plus", "qwen3.5-omni-flash", "qwen-vl-plus"]
