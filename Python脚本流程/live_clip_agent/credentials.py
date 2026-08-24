"""Secret storage backed by Windows Credential Manager, with environment fallback."""

from __future__ import annotations

import ctypes
import os
from ctypes import wintypes


SERVICE_PREFIX = "LiveClipAgent/provider/"


class CREDENTIALW(ctypes.Structure):
    _fields_ = [
        ("Flags", wintypes.DWORD), ("Type", wintypes.DWORD),
        ("TargetName", wintypes.LPWSTR), ("Comment", wintypes.LPWSTR),
        ("LastWritten", wintypes.FILETIME), ("CredentialBlobSize", wintypes.DWORD),
        ("CredentialBlob", ctypes.POINTER(ctypes.c_ubyte)),
        ("Persist", wintypes.DWORD), ("AttributeCount", wintypes.DWORD),
        ("Attributes", wintypes.LPVOID), ("TargetAlias", wintypes.LPWSTR),
        ("UserName", wintypes.LPWSTR),
    ]


def _target(provider_id: str) -> str:
    return SERVICE_PREFIX + provider_id


def set_secret(provider_id: str, secret: str) -> str:
    if os.name != "nt":
        raise RuntimeError("当前系统不支持安全持久化，请使用环境变量")
    encoded = secret.encode("utf-16-le")
    blob = (ctypes.c_ubyte * len(encoded)).from_buffer_copy(encoded)
    credential = CREDENTIALW(
        0, 1, _target(provider_id), "Live Clip Agent API credential", wintypes.FILETIME(),
        len(encoded), ctypes.cast(blob, ctypes.POINTER(ctypes.c_ubyte)), 2, 0, None, None,
        "LiveClipAgent",
    )
    if not ctypes.windll.advapi32.CredWriteW(ctypes.byref(credential), 0):
        raise ctypes.WinError()
    return _target(provider_id)


def get_secret(provider_id: str, env_name: str = "") -> str:
    if os.name == "nt":
        pointer = ctypes.POINTER(CREDENTIALW)()
        if ctypes.windll.advapi32.CredReadW(_target(provider_id), 1, 0, ctypes.byref(pointer)):
            try:
                item = pointer.contents
                raw = ctypes.string_at(item.CredentialBlob, item.CredentialBlobSize)
                return raw.decode("utf-16-le")
            finally:
                ctypes.windll.advapi32.CredFree(pointer)
    return os.environ.get(env_name, "") if env_name else ""
