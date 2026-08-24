"""Normalize subtitle text to Simplified Chinese without changing timing."""

from __future__ import annotations

from functools import lru_cache


@lru_cache(maxsize=1)
def _converter():
    try:
        from opencc import OpenCC

        return OpenCC("t2s")
    except Exception:
        return None


def to_simplified(text: str) -> str:
    """Convert Traditional Chinese when OpenCC is available.

    Keeping a no-op fallback lets the pipeline remain usable in a minimal
    environment; the packaged runtime installs OpenCC from requirements.txt.
    """
    value = str(text or "")
    converter = _converter()
    return converter.convert(value) if converter else value
