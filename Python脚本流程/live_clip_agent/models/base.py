"""Provider-neutral model contracts."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ProviderCapabilities:
    text: bool = True
    structured_output: bool = True
    vision: bool = False
    audio: bool = False
    tool_calling: bool = False

    def to_dict(self) -> dict[str, bool]:
        return asdict(self)


@dataclass
class ProviderRequest:
    model: str
    prompt: str
    system: str = ""
    temperature: float = 0.1
    max_tokens: int = 4096
    media: list[str] | None = None
    endpoint: str = "auto"


class ModelProvider(ABC):
    provider_id = "base"
    capabilities = ProviderCapabilities()

    def __init__(self, *, base_url: str = "", api_key: str = ""):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key

    @abstractmethod
    def text(self, request: ProviderRequest) -> str:
        raise NotImplementedError

    def structured(self, request: ProviderRequest, schema: dict[str, Any]) -> str:
        if not self.capabilities.structured_output:
            raise RuntimeError(f"{self.provider_id} 不支持结构化输出")
        return self.text(request)

    def vision(self, request: ProviderRequest) -> str:
        if not self.capabilities.vision:
            raise RuntimeError(f"{self.provider_id} 不支持视觉输入")
        return self.text(request)

    def audio(self, request: ProviderRequest) -> str:
        if not self.capabilities.audio:
            raise RuntimeError(f"{self.provider_id} 不支持音频输入")
        return self.text(request)

    def health_check(self) -> dict[str, Any]:
        return {"ok": True, "provider": self.provider_id, "capabilities": self.capabilities.to_dict()}

    def list_models(self) -> list[str]:
        return []
