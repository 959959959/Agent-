"""OpenAI provider."""

from .openai_compatible_provider import OpenAICompatibleProvider


class OpenAIProvider(OpenAICompatibleProvider):
    provider_id = "openai"

    def __init__(self, *, base_url: str = "https://api.openai.com/v1", api_key: str = ""):
        super().__init__(base_url=base_url or "https://api.openai.com/v1", api_key=api_key)
