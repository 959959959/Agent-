"""Cross-process ownership for one persistent Live Clip Agent data directory."""

from __future__ import annotations

import hashlib
import os
import threading
from pathlib import Path


class RuntimeOwnershipError(RuntimeError):
    """Raised when another Runtime already owns the same persistent queue."""


_LOCAL_OWNERS_LOCK = threading.Lock()
_LOCAL_OWNERS: set[str] = set()


def _data_dir_key(data_dir: Path) -> str:
    normalized = os.path.normcase(str(data_dir.expanduser().resolve()))
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:24]


class RuntimeOwnershipLock:
    """Give exactly one Runtime permission to consume and maintain a queue.

    SQLite safely serializes individual writes, but that does not make two queue
    workers safe: each process has a different in-memory child-process map.  A
    named mutex, scoped by the normalized data directory, prevents one Runtime
    from treating the other Runtime's active Agent as orphaned.
    """

    def __init__(self, data_dir: Path):
        self.data_dir = data_dir.expanduser().resolve()
        self.key = _data_dir_key(self.data_dir)
        self.name = rf"Local\LiveClipAgent.Runtime.{self.key}"
        self._handle = None
        self._locally_owned = False

    def acquire(self) -> "RuntimeOwnershipLock":
        if self._locally_owned or self._handle is not None:
            return self

        with _LOCAL_OWNERS_LOCK:
            if self.key in _LOCAL_OWNERS:
                raise RuntimeOwnershipError(self._message())
            _LOCAL_OWNERS.add(self.key)
            self._locally_owned = True

        if os.name != "nt":
            return self

        try:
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
            wait_result = kernel32.WaitForSingleObject(handle, 0)
            if wait_result == 0x00000102:  # WAIT_TIMEOUT
                kernel32.CloseHandle(handle)
                raise RuntimeOwnershipError(self._message())
            if wait_result not in (0x00000000, 0x00000080):  # acquired or abandoned
                kernel32.CloseHandle(handle)
                raise OSError(
                    ctypes.get_last_error(),
                    f"WaitForSingleObject failed: {wait_result}",
                )
            self._handle = (kernel32, handle)
            return self
        except Exception:
            self._release_local()
            raise

    def _message(self) -> str:
        return (
            "另一个 Live Clip Agent 实例正在使用同一任务数据目录："
            f"{self.data_dir}。请关闭重复实例，或为它指定不同的 --data-dir。"
        )

    def _release_local(self) -> None:
        if not self._locally_owned:
            return
        with _LOCAL_OWNERS_LOCK:
            _LOCAL_OWNERS.discard(self.key)
        self._locally_owned = False

    def release(self) -> None:
        if self._handle is not None:
            kernel32, handle = self._handle
            self._handle = None
            try:
                kernel32.ReleaseMutex(handle)
            finally:
                kernel32.CloseHandle(handle)
        self._release_local()

    def __enter__(self) -> "RuntimeOwnershipLock":
        return self.acquire()

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.release()
