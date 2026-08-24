"""GPU-only CUDA runtime discovery for Faster-Whisper/CTranslate2."""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
from pathlib import Path


DLL_HANDLES = []
LOADED_DLLS: set[str] = set()
CUDA_PACKAGES = ("cublas", "cuda_runtime", "cudnn", "cuda_nvrtc")
REQUIRED_DLLS = ("cublas64_12.dll", "cudart64_12.dll", "cudnn64_9.dll")


def cuda_bin_dirs() -> list[Path]:
    bundle_root = Path(getattr(sys, "_MEIPASS", Path(sys.prefix))).resolve()
    roots = [
        Path(sys.prefix) / "Lib/site-packages/nvidia",
        bundle_root / "nvidia",
    ]
    result: list[Path] = []
    seen: set[str] = set()
    for root in roots:
        for package in CUDA_PACKAGES:
            path = (root / package / "bin").resolve()
            key = str(path).casefold()
            if path.is_dir() and key not in seen:
                seen.add(key)
                result.append(path)
    return result


def configure_cuda_runtime() -> list[Path]:
    paths = cuda_bin_dirs()
    if not paths:
        raise RuntimeError("未找到随客户端安装的 CUDA 12/cuDNN 9 运行库")
    # This function is called during every Agent/legacy-step preflight.  The
    # desktop fallback can run those calls in one long-lived process, so blindly
    # prepending the same directories eventually exceeds Windows' 32,767-char
    # environment-variable limit.  Keep CUDA entries first, but add each PATH
    # component only once (case-insensitive on Windows).
    merged: list[str] = []
    seen: set[str] = set()
    for item in [*(str(path) for path in paths), *os.environ.get("PATH", "").split(os.pathsep)]:
        value = item.strip()
        if not value:
            continue
        key = os.path.normcase(os.path.normpath(value))
        if key not in seen:
            seen.add(key)
            merged.append(value)
    os.environ["PATH"] = os.pathsep.join(merged)
    if hasattr(os, "add_dll_directory") and not DLL_HANDLES:
        DLL_HANDLES.extend(os.add_dll_directory(str(path)) for path in paths)
    return paths


def verify_gpu_runtime() -> dict[str, object]:
    paths = configure_cuda_runtime()
    missing = [name for name in REQUIRED_DLLS if not any((path / name).is_file() for path in paths)]
    if missing:
        raise RuntimeError(f"GPU 运行库不完整，缺少：{', '.join(missing)}")
    if os.name == "nt":
        for name in REQUIRED_DLLS:
            if name.casefold() not in LOADED_DLLS:
                DLL_HANDLES.append(ctypes.WinDLL(name))
                LOADED_DLLS.add(name.casefold())

    import ctranslate2

    count = ctranslate2.get_cuda_device_count()
    driver = subprocess.run(
        ["nvidia-smi", "-L"], capture_output=True, text=True, timeout=8, encoding="utf-8", errors="replace"
    )
    if count < 1 or driver.returncode != 0 or not driver.stdout.strip():
        raise RuntimeError(
            f"未检测到可用 NVIDIA GPU（CTranslate2={count}, nvidia-smi={driver.returncode}）"
        )
    return {"device_count": count, "driver": driver.stdout.strip(), "paths": [str(path) for path in paths]}
