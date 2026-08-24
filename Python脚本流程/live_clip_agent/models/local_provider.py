"""Local OpenAI-compatible provider."""

from .base import ProviderCapabilities
from .openai_compatible_provider import OpenAICompatibleProvider


class LocalProvider(OpenAICompatibleProvider):
    provider_id = "local"
    capabilities = ProviderCapabilities(vision=False, tool_calling=False)

    def __init__(self, *, base_url: str = "http://127.0.0.1:11434/v1", api_key: str = "local"):
        super().__init__(base_url=base_url or "http://127.0.0.1:11434/v1", api_key=api_key or "local")
