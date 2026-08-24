"""平台适配器。"""

from .macos import MacOSAdapter
from .windows import WindowsJianyingAdapter

__all__ = ["MacOSAdapter", "WindowsJianyingAdapter"]
