"""平台适配器选择。"""

from __future__ import annotations

from pathlib import Path

from .adapters import MacOSAdapter, WindowsJianyingAdapter


def create_adapter(platform_name: str, root: Path):
    if platform_name == "windows":
        return WindowsJianyingAdapter(root)
    if platform_name == "macos":
        return MacOSAdapter(root)
    raise ValueError(f"不支持的平台：{platform_name}")
