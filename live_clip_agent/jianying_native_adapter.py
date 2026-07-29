"""Jianying 8.9 native draft adapter boundary.

The 8.9 editor owns the DraftIO cipher context.  This module deliberately
keeps encrypted projects out of the legacy JSON writers and exposes a stable
backend contract for a process-hosted native bridge.
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from jianying_compat import draft_storage_format, version_tuple


class JianyingNativeAdapterError(RuntimeError):
    """Raised when an 8.9 project cannot be handled by a verified backend."""


@dataclass(frozen=True)
class NativeAdapterCapability:
    executable: Path
    version: tuple[int, ...]
    sealed_draft: bool
    bridge: Path | None
    ready: bool
    reason: str


def resolve_native_bridge() -> Path | None:
    configured = os.environ.get("LIVECLIP_JIANYING_NATIVE_BRIDGE", "").strip()
    if not configured:
        return None
    bridge = Path(configured).expanduser()
    return bridge.resolve() if bridge.is_file() else None


def probe_native_adapter(draft: Path, executable: Path) -> NativeAdapterCapability:
    storage = draft_storage_format(draft)
    bridge = resolve_native_bridge()
    version = version_tuple(executable)
    sealed = bool(storage["migrated_89"])
    if not sealed:
        return NativeAdapterCapability(
            executable, version, False, bridge, False, "legacy_plaintext_draft"
        )
    if version[:1] != (8,):
        return NativeAdapterCapability(
            executable, version, True, bridge, False, "jianying_8_executable_required"
        )
    if bridge is None:
        return NativeAdapterCapability(
            executable, version, True, None, False, "native_bridge_not_configured"
        )
    return NativeAdapterCapability(executable, version, True, bridge, True, "ready")


def apply_native_operations(
    draft: Path,
    executable: Path,
    operations: list[dict[str, Any]],
    *,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any]:
    """Apply operations through a verified process-hosted Jianying bridge.

    The bridge must load inside Jianying's initialized runtime, use DraftStore
    to decrypt/save, and return evidence that the result was reopened by 8.9.
    Direct DLL calls from Python are intentionally unsupported because they do
    not have Jianying's IOManager/key-store initialization.
    """
    capability = probe_native_adapter(draft, executable)
    if not capability.ready or capability.bridge is None:
        raise JianyingNativeAdapterError(
            "剪映 8.9 原生写入后端尚未就绪："
            f"{capability.reason}。密文草稿不会退回 5.9 明文覆盖。"
        )
    request = {
        "schema": "liveclip.jianying-native.v1",
        "draft": str(draft.resolve()),
        "jianying_executable": str(executable.resolve()),
        "operations": operations,
        "requirements": {
            "use_draft_store": True,
            "preserve_cipher": True,
            "reopen_verify": True,
        },
    }
    result = runner(
        [str(capability.bridge), "apply", "--request-stdin"],
        input=json.dumps(request, ensure_ascii=False),
        text=True,
        capture_output=True,
        timeout=120,
    )
    if result.returncode:
        detail = (result.stderr or result.stdout or "native bridge failed").strip()
        raise JianyingNativeAdapterError(detail)
    try:
        evidence = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise JianyingNativeAdapterError("原生写入后端返回了无效证据") from exc
    required = ("saved_with_draft_store", "cipher_preserved", "reopen_verified")
    if not all(evidence.get(key) is True for key in required):
        raise JianyingNativeAdapterError(f"原生写入未通过验证门禁：{evidence}")
    return evidence

