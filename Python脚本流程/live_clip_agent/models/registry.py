"""Provider construction and metadata registry."""

from __future__ import annotations

from typing import Type

from .anthropic_provider import AnthropicProvider
from .base import ModelProvider
from .dashscope_provider import DashScopeProvider
from .deepseek_provider import DeepSeekProvider
from .local_provider import LocalProvider
from .openai_compatible_provider import OpenAICompatibleProvider
from .openai_provider import OpenAIProvider


class ProviderRegistry:
    def __init__(self):
        self._providers: dict[str, Type[ModelProvider]] = {}

    def register(self, provider: Type[ModelProvider]) -> None:
        self._providers[provider.provider_id] = provider

    def create(self, provider_id: str, **config) -> ModelProvider:
        try:
            provider = self._providers[provider_id]
        except KeyError as exc:
            raise ValueError(f"未知模型 Provider：{provider_id}") from exc
        return provider(**config)

    def describe(self) -> list[dict]:
        return [
            {"id": provider_id, "capabilities": cls.capabilities.to_dict()}
            for provider_id, cls in sorted(self._providers.items())
        ]


default_registry = ProviderRegistry()
for _provider in (
    OpenAIProvider, AnthropicProvider, DashScopeProvider,
    DeepSeekProvider, OpenAICompatibleProvider, LocalProvider,
):
    default_registry.register(_provider)
