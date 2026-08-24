"""Load the CUDA runtime bundled with the portable client by absolute path."""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
from pathlib import Path


DLL_HANDLES: list[object] = []
PRELOAD_ORDER = (
    "cudart64_12.dll",
    "cublasLt64_12.dll",
    "cublas64_12.dll",
    "cudnn64_9.dll",
)
CUDA_SUBDIRS = (
    "nvidia/cuda_runtime/bin",
    "nvidia/cublas/bin",
    "nvidia/cudnn/bin",
    "nvidia/cuda_nvrtc/bin",
    "torch/lib",
    "ctranslate2",
)


def _bundle_roots() -> list[Path]:
    roots = [
        Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent)),
        Path(__file__).resolve().parent,
        Path(sys.executable).resolve().parent / "_internal",
    ]
    result: list[Path] = []
    seen: set[str] = set()
    for root in roots:
        resolved = root.resolve()
        key = os.path.normcase(str(resolved))
        if resolved.is_dir() and key not in seen:
            seen.add(key)
            result.append(resolved)
    return result


def configure_bundled_cuda_runtime() -> tuple[list[Path], dict[str, Path]]:
    directories: list[Path] = []
    seen: set[str] = set()
    for root in _bundle_roots():
        for relative in CUDA_SUBDIRS:
            directory = (root / relative).resolve()
            key = os.path.normcase(str(directory))
            if directory.is_dir() and key not in seen:
                seen.add(key)
                directories.append(directory)
    if not directories:
        raise RuntimeError("便携包内未找到 CUDA 运行库目录：LiveClipAgent\\_internal\\nvidia")

    old_path = [item for item in os.environ.get("PATH", "").split(os.pathsep) if item]
    merged = [str(item) for item in directories]
    merged_keys = {os.path.normcase(os.path.normpath(item)) for item in merged}
    merged.extend(
        item for item in old_path
        if os.path.normcase(os.path.normpath(item)) not in merged_keys
    )
    os.environ["PATH"] = os.pathsep.join(merged)

    if hasattr(os, "add_dll_directory"):
        for directory in directories:
            DLL_HANDLES.append(os.add_dll_directory(str(directory)))

    located: dict[str, Path] = {}
    for name in PRELOAD_ORDER:
        match = next((directory / name for directory in directories if (directory / name).is_file()), None)
        if match is None:
            raise RuntimeError(f"便携包 GPU 运行库不完整，缺少：{name}")
        located[name] = match

    # PyInstaller may reject a bare DLL name before Windows searches the
    # directories registered above.  Absolute paths avoid that host-specific
    # behavior and keep this package independent of a system CUDA Toolkit.
    for name in PRELOAD_ORDER:
        DLL_HANDLES.append(ctypes.WinDLL(str(located[name])))
    return directories, located


def verify_gpu_runtime() -> dict[str, object]:
    directories, located = configure_bundled_cuda_runtime()
    import ctranslate2

    count = ctranslate2.get_cuda_device_count()
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        system_smi = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/nvidia-smi.exe"
        nvidia_smi = str(system_smi) if system_smi.is_file() else None
    if not nvidia_smi:
        raise RuntimeError("未找到 nvidia-smi；请安装或修复 NVIDIA 显卡驱动")
    driver = subprocess.run(
        [nvidia_smi, "-L"], capture_output=True, text=True, timeout=8,
        encoding="utf-8", errors="replace",
    )
    if count < 1 or driver.returncode != 0 or not driver.stdout.strip():
        raise RuntimeError(
            f"RTX GPU 驱动不可用（CTranslate2={count}, nvidia-smi={driver.returncode}）"
        )
    return {
        "device_count": count,
        "driver": driver.stdout.strip(),
        "paths": [str(path) for path in directories],
        "dlls": {name: str(path) for name, path in located.items()},
    }


if __name__ == "__main__":
    result = verify_gpu_runtime()
    print("[通过] 已使用便携包内 GPU 运行库")
    print(result["driver"])
    for name, path in result["dlls"].items():
        print(f"  {name}: {path}")
