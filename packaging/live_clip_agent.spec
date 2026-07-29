# -*- mode: python ; coding: utf-8 -*-

from pathlib import Path
import sys
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs


root = Path(SPECPATH).resolve().parent
nvidia_root = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
legacy_scripts = [
    "auto_run.py",
    "auto_exporter.py",
    "jianying_compat.py",
    "jianying_lock.py",
    "open_draft.py",
    "导入视频到剪映.py",
    "步骤2-分离音频.py",
    "步骤3-文本匹配ASR.py",
    "步骤4-切割排序.py",
    "步骤5-淡入淡出.py",
    "步骤6-画面匹配.py",
    "步骤7-生成字幕.py",
    "步骤7_注入字幕.py",
    "步骤8-转场特效.py",
    "步骤9-花字音效.py",
    "步骤10-添加BGM.py",
    "步骤11-添加水印.py",
    "步骤12-字体样式.py",
]
datas = [
    (str(root / "desktop_client" / "web"), "desktop_client/web"),
    (str(root / "config"), "config"),
    (str(root / "schemas"), "schemas"),
    (str(root / "scripts"), "scripts"),
    (str(root / "skills"), "skills"),
]
datas += [(str(root / name), ".") for name in legacy_scripts]
try:
    datas += collect_data_files("rapidocr_onnxruntime")
    ocr_binaries = collect_dynamic_libs("rapidocr_onnxruntime")
except ImportError:
    ocr_binaries = []
for package in ("cublas", "cuda_runtime", "cudnn", "cuda_nvrtc"):
    folder = nvidia_root / package / "bin"
    if folder.is_dir():
        datas.append((str(folder), f"nvidia/{package}/bin"))

hiddenimports = [
    "auto_exporter",
    "auto_run",
    "dashscope",
    "desktop_client.dialog_helper",
    "faster_whisper",
    "funasr",
    "live_clip_agent.bgm_library",
    "live_clip_agent.cli",
    "live_clip_agent.flower_sfx_library",
    "live_clip_agent.gpu_runtime",
    "live_clip_agent.jianying_native_adapter",
    "live_clip_agent.jianying_subagent",
    "live_clip_agent.subtitle_style",
    "jianying_compat",
    "open_draft",
    "pywinauto",
    "rapidocr_onnxruntime",
    "torch",
    "whisperx",
]

a = Analysis(
    [str(root / "run_desktop_client.py")],
    pathex=[str(root)],
    binaries=ocr_binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="LiveClipAgent",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="LiveClipAgent",
)

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="Live Clip Agent.app",
        icon=None,
        bundle_identifier="com.liveclip.agent",
        info_plist={"NSHighResolutionCapable": True},
    )
