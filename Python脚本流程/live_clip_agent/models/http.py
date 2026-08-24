"""Small JSON HTTP helpers shared by providers."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from typing import Any


def redact_secrets(text: str) -> str:
    return re.sub(r"sk-[A-Za-z0-9_-]{8,}", "sk-***REDACTED***", text)


def json_request(
    url: str, *, headers: dict[str, str] | None = None,
    payload: dict[str, Any] | None = None, timeout: int = 30,
) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=(json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None),
        headers={"Content-Type": "application/json", **(headers or {})},
        method="POST" if payload is not None else "GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = redact_secrets(exc.read().decode("utf-8", errors="replace")[:500])
        raise RuntimeError(f"模型接口 HTTP {exc.code}：{body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"模型接口不可用：{exc.reason}") from exc
    if not isinstance(data, dict):
        raise RuntimeError("模型接口返回的顶层不是 JSON 对象")
    return data
