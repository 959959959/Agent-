"""DeepSeek's official OpenAI-compatible API provider."""

from __future__ import annotations

from .base import ProviderCapabilities
from .openai_compatible_provider import OpenAICompatibleProvider


class DeepSeekProvider(OpenAICompatibleProvider):
    """Use a dedicated credential and the official DeepSeek API endpoint."""

    provider_id = "deepseek"
    capabilities = ProviderCapabilities(tool_calling=True)

    def __init__(
        self, *, base_url: str = "https://api.deepseek.com", api_key: str = ""
    ):
        super().__init__(
            base_url=base_url or "https://api.deepseek.com",
            api_key=api_key,
        )
