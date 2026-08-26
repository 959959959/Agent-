"""Provider-neutral model profile resolution used by the pipeline and supervisor."""

from __future__ import annotations

import base64
import os
from pathlib import Path
from typing import Any

from .contracts import ContractError, load_model_profile
from .credentials import get_secret
from .models import ProviderRequest, default_registry


ROLE_CAPABILITY = {
    "supervisor": "text",
    "asr_refine": "audio",
    "segment_classification": "text",
    "vision_match": "vision",
    "subtitle_refine": "audio",
    "quality_review": "text",
}

PROVIDER_CAPABILITIES = {
    "dashscope": {"text", "vision", "audio", "structured", "tools"},
    "openai": {"text", "vision", "structured", "tools"},
    "anthropic": {"text", "vision", "structured", "tools"},
    "openai_compatible": {"text", "vision", "structured", "tools"},
    "local": {"text", "structured"},
}

MODEL_CAPABILITY_HINTS = {
    "qwen3.8-max": {"text", "vision", "structured", "tools"},
    "qwen3.7-max": {"text", "vision", "structured", "tools"},
    "qwen3.7-plus": {"text", "vision", "structured", "tools"},
    "qwen3.7-flash": {"text", "vision", "structured", "tools"},
    "qwen3.5-plus": {"text", "vision", "structured", "tools"},
    "qwen3.5-omni-flash": {"text", "audio", "structured"},
    "qwen-vl-plus": {"text", "vision", "structured"},
    "qwen-plus": {"text", "structured", "tools"},
}


def active_profile_path() -> Path | None:
    raw = os.environ.get("LIVE_CLIP_MODEL_PROFILE", "").strip()
    return Path(raw).expanduser().resolve() if raw else None


def load_active_profile() -> dict[str, Any] | None:
    path = active_profile_path()
    return load_model_profile(path) if path and path.is_file() else None


def resolve_role(profile: dict[str, Any], role: str) -> dict[str, Any]:
    if role == "supervisor":
        return dict(profile["supervisor"])
    spec = dict(profile.get("steps", {}).get(role, {"mode": "follow_supervisor"}))
    if spec.get("mode") == "follow_supervisor":
        supervisor = dict(profile["supervisor"])
        capability = ROLE_CAPABILITY.get(role, "text")
        if capability in _capabilities(supervisor):
            return supervisor
        fallback = spec.get("fallback")
        if isinstance(fallback, dict) and fallback.get("provider") and fallback.get("model"):
            return dict(fallback)
        return supervisor
    return spec


def _capabilities(spec: dict[str, Any]) -> set[str]:
    return set(
        spec.get(
            "capabilities",
            MODEL_CAPABILITY_HINTS.get(
                str(spec.get("model", "")), PROVIDER_CAPABILITIES.get(str(spec.get("provider", "")), set())
            ),
        )
    )


def validate_profile_capabilities(profile: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    for role, capability in ROLE_CAPABILITY.items():
        spec = resolve_role(profile, role)
        provider = str(spec.get("provider", ""))
        model = str(spec.get("model", "")).strip()
        if "," in model or "，" in model:
            errors.append(
                f"{role} 的模型 ID {model!r} 使用了逗号；版本号必须使用英文句点，例如 qwen3.7-plus"
            )
            continue
        capabilities = _capabilities(spec)
        if capability not in capabilities:
            errors.append(f"{role} 需要 {capability} 能力，但 {provider}:{spec.get('model')} 不支持")
    return errors


def role_model(role: str, fallback: str) -> str:
    profile = load_active_profile()
    if not profile:
        return fallback
    return str(resolve_role(profile, role).get("model") or fallback)


class ModelRouter:
    """Small production router. Secrets are read from environment, never from profiles."""

    def __init__(self, profile: dict[str, Any]):
        self.profile = profile

    def structured_text(self, role: str, prompt: str) -> str:
        spec = resolve_role(self.profile, role)
        provider_id = str(spec["provider"])
        model = str(spec["model"])
        # A VL model is valid for a visual role, but DashScope's text
        # Generation endpoint rejects some VL model/API combinations and the
        # multimodal endpoint is less reliable at strict JSON-only text
        # classification. Route pure-text roles to the provider's text model
        # while preserving the configured VL model for actual vision calls.
        if provider_id == "dashscope" and ROLE_CAPABILITY.get(role, "text") == "text" and "-vl" in model.lower():
            model = "qwen-plus"
        env_names = {
            "dashscope": "DASHSCOPE_API_KEY", "openai": "OPENAI_API_KEY",
            "anthropic": "ANTHROPIC_API_KEY", "openai_compatible": "OPENAI_COMPATIBLE_API_KEY",
            "local": "LOCAL_MODEL_API_KEY",
        }
        defaults = {
            "openai": "https://api.openai.com/v1",
            "anthropic": "https://api.anthropic.com/v1",
            "local": "http://127.0.0.1:11434/v1",
        }
        base_url = str(spec.get("base_url") or os.environ.get(
            f"{provider_id.upper()}_BASE_URL", defaults.get(provider_id, "")
        ))
        provider = default_registry.create(
            provider_id,
            base_url=base_url,
            api_key=get_secret(provider_id, env_names.get(provider_id, "")),
        )
        return provider.structured(ProviderRequest(model=model, prompt=prompt), {})

def data_url(path: Path, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"
