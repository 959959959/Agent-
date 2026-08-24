"""Privacy-safe per-task model usage metering.

Only operational metadata is persisted. Prompts, responses, media, API keys,
and service error bodies are intentionally excluded.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


def _usage_log_path() -> Path | None:
    explicit = os.environ.get("LIVE_CLIP_MODEL_USAGE_LOG", "").strip()
    if explicit:
        return Path(explicit).expanduser()
    work = os.environ.get("LIVE_CLIP_TASK_WORK_DIR", "").strip()
    return Path(work).expanduser() / "model_usage.jsonl" if work else None


def _mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    for name in ("to_dict", "model_dump"):
        method = getattr(value, name, None)
        if callable(method):
            try:
                result = method()
            except Exception:
                continue
            if isinstance(result, dict):
                return result
    raw = getattr(value, "__dict__", None)
    return raw if isinstance(raw, dict) else {}


def _integer(mapping: dict[str, Any], *keys: str) -> int | None:
    for key in keys:
        value = mapping.get(key)
        if value is None:
            continue
        try:
            return int(value)
        except (TypeError, ValueError):
            continue
    return None


def _number(mapping: dict[str, Any], *keys: str) -> float | None:
    for key in keys:
        value = mapping.get(key)
        if value is None:
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return None


def record_model_usage(
    response: Any,
    *,
    provider: str,
    model: str,
    endpoint: str,
    duration_ms: int,
    error_type: str | None = None,
) -> None:
    path = _usage_log_path()
    if path is None:
        return
    if isinstance(response, dict):
        usage = _mapping(response.get("usage"))
    else:
        usage = _mapping(getattr(response, "usage", None)) if response is not None else {}
    input_tokens = _integer(usage, "input_tokens", "prompt_tokens")
    output_tokens = _integer(usage, "output_tokens", "completion_tokens")
    total_tokens = _integer(usage, "total_tokens")
    if total_tokens is None and input_tokens is not None and output_tokens is not None:
        total_tokens = input_tokens + output_tokens
    status_code = (
        response.get("status_code") if isinstance(response, dict)
        else (getattr(response, "status_code", None) if response is not None else None)
    )
    success = error_type is None and (status_code is None or int(status_code) == 200)
    cost_cny = _number(usage, "cost_cny", "fee_cny", "total_fee_cny")
    record = {
        "schema_version": 1,
        "at": datetime.now(timezone.utc).isoformat(),
        "provider": str(provider),
        "model": str(model),
        "endpoint": str(endpoint),
        "success": success,
        "status_code": int(status_code) if isinstance(status_code, (int, float)) else None,
        "duration_ms": max(0, int(duration_ms)),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "cost_cny": cost_cny,
        "request_id": str(
            (
                response.get("request_id") or response.get("id")
                if isinstance(response, dict)
                else getattr(response, "request_id", "")
            )
            or ""
        ) or None,
        "error_type": error_type,
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
            handle.write("\n")
    except OSError:
        # Metering must never break the editing task. Missing evidence is shown
        # as UNKNOWN by the acceptance report instead of fabricating a value.
        return


def install_call_usage_hook(target: type, *, endpoint: str) -> None:
    if bool(getattr(target, "__liveclip_usage_hook_installed__", False)):
        return
    original: Callable[..., Any] = target.call

    def wrapped(_class: type, *args: Any, **kwargs: Any) -> Any:
        started = time.perf_counter()
        model = str(kwargs.get("model") or "unknown")
        try:
            response = original(*args, **kwargs)
        except Exception as exc:
            record_model_usage(
                None,
                provider="dashscope",
                model=model,
                endpoint=endpoint,
                duration_ms=round((time.perf_counter() - started) * 1000),
                error_type=type(exc).__name__,
            )
            raise
        record_model_usage(
            response,
            provider="dashscope",
            model=model,
            endpoint=endpoint,
            duration_ms=round((time.perf_counter() - started) * 1000),
        )
        return response

    target.call = classmethod(wrapped)
    target.__liveclip_usage_hook_installed__ = True


def install_dashscope_usage_hooks() -> None:
    try:
        from dashscope import Generation, MultiModalConversation
    except (ImportError, AttributeError):
        return
    install_call_usage_hook(Generation, endpoint="text")
    install_call_usage_hook(MultiModalConversation, endpoint="multimodal")
