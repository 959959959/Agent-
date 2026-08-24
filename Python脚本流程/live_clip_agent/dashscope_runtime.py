"""Shared DashScope network policy for workflow model calls."""

from __future__ import annotations

import os

from .model_usage import install_dashscope_usage_hooks


DEFAULT_REQUEST_TIMEOUT_SECONDS = 60
_DIRECT_HOSTS = ("127.0.0.1", "localhost", "::1", "dashscope.aliyuncs.com", ".aliyuncs.com")
_TRUE_VALUES = {"1", "true", "yes", "on"}


install_dashscope_usage_hooks()


def configure_dashscope_network() -> None:
    """Bypass desktop/system proxies for Alibaba endpoints unless explicitly allowed."""
    if os.environ.get("LIVE_CLIP_DASHSCOPE_USE_PROXY", "").strip().lower() in _TRUE_VALUES:
        return
    for name in ("NO_PROXY", "no_proxy"):
        values = [item.strip() for item in os.environ.get(name, "").split(",") if item.strip()]
        known = {item.lower() for item in values}
        for host in _DIRECT_HOSTS:
            if host.lower() not in known:
                values.append(host)
        os.environ[name] = ",".join(values)


def dashscope_timeout_seconds() -> int:
    raw = os.environ.get("LIVE_CLIP_DASHSCOPE_TIMEOUT_SECONDS", "").strip()
    try:
        timeout = int(raw) if raw else DEFAULT_REQUEST_TIMEOUT_SECONDS
    except ValueError:
        timeout = DEFAULT_REQUEST_TIMEOUT_SECONDS
    return max(10, min(timeout, 300))


def dashscope_request_options() -> dict[str, int]:
    configure_dashscope_network()
    return {"request_timeout": dashscope_timeout_seconds()}
