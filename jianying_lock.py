"""Cross-process ownership for the single Jianying desktop application."""

from __future__ import annotations

import os


JIANYING_MUTEX_NAME = r"Local\LiveClipAgent.Jianying.Export"


class JianyingLockTimeout(TimeoutError):
    """Raised when another Runtime currently owns Jianying automation."""


class JianyingProcessLock:
    """A Windows named mutex that serializes open/export/cleanup operations."""

    def __init__(self, timeout_seconds: float = 10.0, name: str = JIANYING_MUTEX_NAME):
        self.timeout_seconds = max(0.0, float(timeout_seconds))
        self.name = name
        self._handle = None

    def acquire(self) -> "JianyingProcessLock":
        if os.name != "nt":
            return self

        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateMutexW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
        kernel32.CreateMutexW.restype = wintypes.HANDLE
        kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel32.WaitForSingleObject.restype = wintypes.DWORD
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        kernel32.ReleaseMutex.argtypes = [wintypes.HANDLE]
        kernel32.ReleaseMutex.restype = wintypes.BOOL

        handle = kernel32.CreateMutexW(None, False, self.name)
        if not handle:
            raise OSError(ctypes.get_last_error(), "CreateMutexW failed")

        wait_ms = min(0xFFFFFFFE, int(self.timeout_seconds * 1000))
        result = kernel32.WaitForSingleObject(handle, wait_ms)
        if result not in (0x00000000, 0x00000080):  # acquired or abandoned
            kernel32.CloseHandle(handle)
            if result == 0x00000102:
                raise JianyingLockTimeout(
                    f"Jianying is controlled by another task (mutex={self.name})"
                )
            raise OSError(ctypes.get_last_error(), f"WaitForSingleObject failed: {result}")
        self._handle = (kernel32, handle)
        return self

    def release(self) -> None:
        if self._handle is None:
            return
        kernel32, handle = self._handle
        self._handle = None
        try:
            kernel32.ReleaseMutex(handle)
        finally:
            kernel32.CloseHandle(handle)

    def __enter__(self) -> "JianyingProcessLock":
        return self.acquire()

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.release()
