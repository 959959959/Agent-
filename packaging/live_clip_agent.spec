# -*- mode: python ; coding: utf-8 -*-

from pathlib import Path
import sys

if sys.version_info[:2] != (3, 13):
    raise RuntimeError(
        "LiveClipAgent must be built with Python 3.13; "
        f"the current interpreter is Python {sys.version_info.major}.{sys.version_info.minor}."
    )

from PyInstaller.utils.hooks import (
    collect_all,
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
    copy_metadata,
)


# PyInstaller 6 exposes SPECPATH as the directory containing this spec.
root = Path(SPECPATH).resolve().parent
flow_root = root / "Python脚本流程"
# Hook helpers such as collect_submodules() run while evaluating this spec,
# before Analysis applies its pathex.  Make the source package importable at
# collection time as well as analysis time.
flow_root = root / "Python脚本流程"
if str(flow_root) not in sys.path:
    sys.path.insert(0, str(flow_root))
nvidia_root = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
legacy_scripts = [
    "packaging_self_check.py",
    "auto_run.py",
    "auto_exporter.py",
    "jianying_compat.py",
    "jianying_lock.py",
    "open_draft.py",
    "导入视频到剪映.py",
    "步骤2-分离音频.py",
    "步骤3-ASR转写.py",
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
    (str(flow_root / "desktop_client" / "web"), "desktop_client/web"),
    (str(root / "config"), "config"),
    (str(root / "schemas"), "schemas"),
    (str(root / "scripts"), "scripts"),
    (str(root / "skills"), "skills"),
]
datas += [(str(root / "Python脚本流程" / name), ".") for name in legacy_scripts]
try:
    datas += collect_data_files("rapidocr_onnxruntime")
    ocr_binaries = collect_dynamic_libs("rapidocr_onnxruntime")
except ImportError:
    ocr_binaries = []
try:
    datas += collect_data_files("opencc")
except ImportError:
    pass
# WhisperX and pyannote keep runtime assets outside their Python modules.
# Include them explicitly because PyInstaller otherwise only bundles code.
datas += collect_data_files("whisperx")
datas += collect_data_files("pyannote.audio")
# Faster-Whisper loads Silero VAD through importlib.resources at runtime.
# Hidden-importing the package is not enough: the ONNX file must be copied.
faster_whisper_datas = collect_data_files("faster_whisper")
if not any(Path(source).name == "silero_vad_v6.onnx" for source, _ in faster_whisper_datas):
    fallback_vad = Path(sys.prefix) / "Lib" / "site-packages" / "faster_whisper" / "assets" / "silero_vad_v6.onnx"
    if fallback_vad.is_file():
        faster_whisper_datas.append((str(fallback_vad), "faster_whisper/assets"))
    else:
        raise RuntimeError(
            "faster-whisper VAD asset silero_vad_v6.onnx was not found; "
            "install faster-whisper before building the client"
        )
datas += faster_whisper_datas
numpy_datas, numpy_binaries, numpy_hiddenimports = collect_all("numpy")
datas += numpy_datas
torchcodec_datas, torchcodec_binaries, torchcodec_hiddenimports = collect_all("torchcodec")
datas += torchcodec_datas + copy_metadata("torchcodec")
try:
    funasr_datas, funasr_binaries, funasr_hiddenimports = collect_all("funasr")
    datas += funasr_datas + copy_metadata("funasr")
except ImportError:
    # Source/test environments may intentionally omit the optional second
    # recognizer. Release builds install requirements.txt and bundle it.
    funasr_binaries, funasr_hiddenimports = [], []
hiddenimports = collect_submodules("pyannote.audio")
hiddenimports += collect_submodules("whisperx")
hiddenimports += collect_submodules("transformers")
hiddenimports += collect_submodules("scenedetect")
# The legacy step scripts are bundled as data and executed through runpy at
# runtime, so PyInstaller cannot discover their live_clip_agent imports during
# static analysis.  Collect the complete package to keep every dynamically
# executed editing step usable in the frozen client.
hiddenimports += collect_submodules("live_clip_agent")
hiddenimports += numpy_hiddenimports
hiddenimports += torchcodec_hiddenimports
hiddenimports += funasr_hiddenimports
for package in ("cublas", "cuda_runtime", "cudnn", "cuda_nvrtc"):
    folder = nvidia_root / package / "bin"
    if folder.is_dir():
        datas.append((str(folder), f"nvidia/{package}/bin"))

hiddenimports += [
    "auto_exporter",
    "auto_run",
    "cv2",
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
    "live_clip_agent.selection_boundaries",
    "live_clip_agent.subtitle_style",
    "live_clip_agent.subtitle_segmentation",
    "jianying_compat",
    "open_draft",
    "opencc",
    "pywinauto",
    "rapidocr_onnxruntime",
    "torch",
    "whisperx",
    # WhisperX imports VAD implementations dynamically from its package.
    # PyInstaller does not discover these modules from the lazy loader alone.
    "whisperx.vads",
    "whisperx.vads.pyannote",
    "whisperx.vads.silero",
    "whisperx.vads.vad",
]

a = Analysis(
    [str(flow_root / "run_desktop_client.py")],
    pathex=[str(flow_root), str(root)],
    binaries=ocr_binaries + numpy_binaries + torchcodec_binaries + funasr_binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    # Librosa decorates several functions with Numba's on-disk cache.  Keep
    # its modules as real source files so frozen builds provide a cache
    # locator instead of loading those modules only from the PYZ archive.
    module_collection_mode={"librosa": "py"},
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
