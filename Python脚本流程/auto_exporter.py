"""通过剪映桌面界面导出草稿，兼容不同 Windows 剪映版本和键位方案。"""

from __future__ import annotations

import argparse
from datetime import date
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from jianying_compat import (
    discover_jianying,
    draft_lock_files,
    draft_identity,
    export_shortcuts,
    profile_points,
    relative_point,
    select_profile,
    send_hotkey,
    wait_for_draft_open,
)
from jianying_lock import JianyingLockTimeout, JianyingProcessLock

ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent)).resolve()
DEFAULT_EXPORT_ROOT = Path(os.environ.get("LIVE_CLIP_EXPORT_ROOT", r"D:\视频成品"))
EXIT_MEMBERSHIP_BLOCKED = 10
EXIT_MEMBERSHIP_UNKNOWN = 11
EXIT_EDITOR_NOT_READY = 12
EXIT_OPEN_DRAFT_TIMEOUT = 13
EXIT_JIANYING_BUSY = 14
EXPORT_DIALOG_TITLES = ("导出", "导出设置", "导出视频", "Export")
EXPORT_COMPLETION_MARKERS = ("发布视频", "分享链接", "打开文件夹")
MEMBERSHIP_BUTTON_MARKERS = ("开通会员", "立即开通", "购买会员", "会员并导出")
ACTIVE_MEMBERSHIP_MARKERS = (
    "会员有效期至",
    "会员将于",
    "已开通会员",
    "会员已生效",
    "续费会员",
    "SVIP有效期至",
)
_OCR_ENGINE = None
EDITOR_STATE_PATH = Path(
    os.environ.get(
        "LIVE_CLIP_JIANYING_EDITOR_STATE",
        Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local"))
        / "LiveClipAgent/jianying_editor_state.json",
    )
)


def draft_export_name(draft: str | Path) -> str:
    name = Path(draft).expanduser().name.strip() or "draft"
    return re.sub(r'[<>:"/\\|?*]', "_", name).rstrip(". ") or "draft"


def default_export_path(
    draft: str | Path,
    export_date: date | None = None,
    root: Path | None = None,
) -> Path:
    day = (export_date or date.today()).isoformat()
    name = draft_export_name(draft)
    # 成品统一放在当天目录，不再按草稿名额外创建一级文件夹。
    return ((root or DEFAULT_EXPORT_ROOT) / day / f"{name}.mp4").resolve()


def same_windows_path(left: Path, right: Path) -> bool:
    return os.path.normcase(str(left.resolve())) == os.path.normcase(str(right.resolve()))


def enforce_default_export_path(
    draft: str | Path,
    requested: Path,
    export_date: date | None = None,
    root: Path | None = None,
) -> tuple[Path, dict[str, object]]:
    requested = requested.expanduser().resolve()
    expected = default_export_path(draft, export_date, root)
    matched = same_windows_path(requested, expected)
    return expected, {
        "default_export_folder": str(expected.parent),
        "requested_output": str(requested),
        "final_output": str(expected),
        "output_was_default": matched,
        "output_corrected": not matched,
    }


def desktop():
    try:
        from pywinauto import Desktop
    except Exception as exc:
        raise RuntimeError("pywinauto 初始化失败，请在普通 Windows 用户桌面运行。") from exc
    return Desktop(backend="uia")


def send_text(value: str) -> None:
    from pywinauto.keyboard import send_keys

    send_keys("^a" + value, with_spaces=True)


def visible_windows():
    return desktop().windows(visible_only=True)


def is_jianying_title(title: str) -> bool:
    return any(label in title for label in ("剪映", "Jianying", "CapCut"))


def find_jianying_window(timeout: int):
    from pywinauto import Desktop

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        candidates = []
        for native in Desktop(backend="win32").windows(visible_only=True):
            title = native.window_text() or ""
            rect = native.rectangle()
            if not is_jianying_title(title) or rect.width() < 700 or rect.height() < 500:
                continue
            try:
                attached = desktop().window(handle=native.handle)
            except Exception:
                attached = native
            candidates.append((title, attached))
        if candidates:
            def rank(item):
                title, window = item
                normalized = title.casefold()
                title_score = (
                    4 if "剪映专业版" in title
                    else 3 if "剪映" in title
                    else 2 if "capcut" in normalized
                    else 1
                )
                return title_score, window.rectangle().width() * window.rectangle().height()

            return max(candidates, key=rank)[1]
        time.sleep(0.5)
    return None


def editor_is_verified_for_draft(
    editor, draft_path: Path, state_path: Path | None = None
) -> bool:
    """Accept an already-open editor only with target identity and editor evidence."""
    if not draft_path.is_dir():
        return False
    try:
        identity = draft_identity(draft_path.resolve())
        # Index consistency proves the draft exists, but not that this editor has it open.
        # Reuse is safe only when Jianying's lock belongs to the requested draft.
        if not identity.get("index_consistent"):
            return False
        marker = state_path or EDITOR_STATE_PATH
        state = json.loads(marker.read_text(encoding="utf-8"))
        if int(state.get("pid", -1)) != int(editor.process_id()):
            return False
        recorded_created = float(state.get("process_created_at") or 0)
        if recorded_created:
            current_created = process_created_at(int(editor.process_id()))
            if current_created <= 0 or abs(current_created - recorded_created) > 2:
                return False
        if not same_windows_path(Path(str(state.get("draft", ""))), draft_path.resolve()):
            return False
        current_fingerprint = draft_content_fingerprint(draft_path)
        if (
            not current_fingerprint
            or state.get("draft_content_sha256") != current_fingerprint
        ):
            return False
        controls = list(editor.descendants())
        if getattr(editor, "element_info", None) is not None:
            controls.insert(0, editor)
        for control in controls:
            info = control.element_info
            label = " ".join(
                str(value or "")
                for value in (
                    getattr(info, "class_name", ""),
                    getattr(info, "control_type", ""),
                    control.window_text(),
                )
            ).upper()
            if "QQUICK" in label or "FLUTTERVIEW" in label:
                return True
            rect = control.rectangle()
            is_main_qt_window = (
                ("QT" in label and "QWINDOW" in label)
                and rect.width() >= 700 and rect.height() >= 500
            )
            if is_main_qt_window:
                return True
        visual_text = window_text(editor)
        if not any(marker in visual_text for marker in ("导出", "Export")):
            visual_text = ocr_window_text(editor)
        return any(marker in visual_text for marker in ("导出", "Export"))
    except Exception:
        return False
    return False


def remember_editor_draft(editor, draft_path: Path, state_path: Path | None = None) -> None:
    marker = state_path or EDITOR_STATE_PATH
    marker.parent.mkdir(parents=True, exist_ok=True)
    write_export_status(
        marker,
        {
            "pid": int(editor.process_id()),
            "process_created_at": process_created_at(int(editor.process_id())),
            "draft": str(draft_path.resolve()),
            "draft_content_sha256": draft_content_fingerprint(draft_path),
            "updated_at": time.time(),
        },
    )


def process_created_at(pid: int) -> float:
    """Return the Windows process creation time so a recycled PID is rejected."""
    if os.name != "nt" or pid <= 0:
        return 0.0
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.GetProcessTimes.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(wintypes.FILETIME),
            ctypes.POINTER(wintypes.FILETIME),
            ctypes.POINTER(wintypes.FILETIME),
            ctypes.POINTER(wintypes.FILETIME),
        ]
        kernel32.GetProcessTimes.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        handle = kernel32.OpenProcess(0x1000, False, pid)
        if not handle:
            return 0.0
        try:
            created = wintypes.FILETIME()
            exited = wintypes.FILETIME()
            kernel = wintypes.FILETIME()
            user = wintypes.FILETIME()
            if not kernel32.GetProcessTimes(
                handle,
                ctypes.byref(created),
                ctypes.byref(exited),
                ctypes.byref(kernel),
                ctypes.byref(user),
            ):
                return 0.0
            ticks = (created.dwHighDateTime << 32) | created.dwLowDateTime
            return ticks / 10_000_000 - 11_644_473_600
        finally:
            kernel32.CloseHandle(handle)
    except Exception:
        return 0.0


def controls_by_text(window, text: str, *, exact: bool = False):
    result = []
    try:
        controls = window.descendants()
    except Exception:
        controls = []
    for control in controls:
        try:
            label = (control.window_text() or "").strip()
            if text == label or (not exact and text in label):
                result.append(control)
        except Exception:
            pass
    return result


def click_text(window, labels: tuple[str, ...]) -> bool:
    for label in labels:
        for control in controls_by_text(window, label, exact=True):
            try:
                control.click_input()
                return True
            except Exception:
                continue
    return False


def click_relative(window, point: tuple[float, float]) -> bool:
    try:
        rect = window.rectangle()
        x, y = relative_point(rect, point)
        window.click_input(coords=(x - rect.left, y - rect.top))
        return True
    except Exception:
        return False


def window_text(window) -> str:
    values = [window.window_text() or ""]
    try:
        values.extend(control.window_text() or "" for control in window.descendants())
    except Exception:
        pass
    return "\n".join(values)


def membership_block(text: str) -> dict[str, object] | None:
    """Detect paid assets without attempting purchase or entitlement bypass."""
    normalized = text.replace(" ", "")
    match = re.search(r"会员权益\s*[:：]?\s*(\d+)\s*项", text)
    paid_button = next((item for item in MEMBERSHIP_BUTTON_MARKERS if item in normalized), "")
    count = int(match.group(1)) if match else (1 if paid_button else 0)
    if count <= 0 and not paid_button:
        return None
    return {
        "blocked": True,
        "reason": "membership_asset",
        "count": count,
        "policy": "block",
        "message": "草稿包含会员素材，已停止导出；不会自动购买会员或绕过授权。",
        "recommended_action": "在剪映中定位该素材，替换为免费素材或删除后重试。",
    }


def account_membership_state(text: str) -> str:
    """Use visible Jianying evidence only; never inspect account tokens/cookies."""
    normalized = text.replace(" ", "")
    if any(marker.replace(" ", "") in normalized for marker in ACTIVE_MEMBERSHIP_MARKERS):
        return "active"
    if any(marker in normalized for marker in MEMBERSHIP_BUTTON_MARKERS):
        return "not_active"
    lines = {line.replace(" ", "").strip() for line in text.splitlines() if line.strip()}
    # 在导出弹窗内，普通“导出/开始导出”按钮是当前账号拥有所需权益的最终证据。
    if "开始导出" in lines or "导出" in lines:
        return "active"
    return "unknown"


def membership_export_gate(text: str) -> dict[str, object] | None:
    """Return an export decision only when paid assets need account handling."""
    paid_asset = membership_block(text)
    if paid_asset is None:
        return None
    account_state = account_membership_state(text)
    if account_state == "active":
        return None
    if account_state == "not_active":
        paid_asset["account_membership"] = account_state
        return paid_asset
    return {
        "blocked": True,
        "reason": "membership_status_unknown",
        "count": paid_asset["count"],
        "policy": "manual_check",
        "account_membership": "unknown",
        "message": "草稿使用会员素材，但无法确认当前账号会员状态，已停止自动点击。",
        "recommended_action": "请保持剪映账号登录并确认会员状态后重试。",
    }


def ocr_window_text(window) -> str:
    """Read QML-only export labels when OCR is available in the runtime."""
    global _OCR_ENGINE
    try:
        import numpy as np
        from rapidocr_onnxruntime import RapidOCR

        if _OCR_ENGINE is None:
            _OCR_ENGINE = RapidOCR()
        from PIL import ImageGrab

        try:
            window.set_focus()
            time.sleep(0.2)
        except Exception:
            pass
        rect = window.rectangle()
        image = ImageGrab.grab(
            (rect.left, rect.top, rect.right, rect.bottom), all_screens=True
        )
        # 会员状态只出现在导出弹窗或编辑器顶部。限制识别区域并缩小
        # 大画面，避免对 2K/4K 编辑器全屏重复 OCR 导致长时间占用 CPU。
        width, height = image.size
        title = (window.window_text() or "").strip()
        if title in EXPORT_DIALOG_TITLES:
            bottom_height = min(height, max(180, int(height * 0.28)))
            image = image.crop((0, height - bottom_height, width, height))
        elif width > 1000:
            top_height = min(height, max(180, int(height * 0.16)))
            image = image.crop((0, 0, width, top_height))
        if image.width > 1280:
            scale = 1280 / image.width
            image = image.resize((1280, max(1, int(image.height * scale))))
        rows, _ = _OCR_ENGINE(np.asarray(image))
        return "\n".join(str(row[1]) for row in rows or [] if len(row) > 1)
    except Exception:
        return ""


def export_membership_text(dialog, editor) -> str:
    """Merge UI Automation and visual labels to survive different Jianying UIs."""
    visual = ocr_window_text(dialog)
    return visual or window_text(dialog)


def stop_for_membership_decision(
    decision: dict[str, object] | None,
    draft: str,
    output: Path,
    status_path: Path,
    output_policy: dict[str, object] | None = None,
) -> int | None:
    if not decision:
        return None
    decision.update({"draft": draft, "output": str(output)})
    if output_policy:
        decision.update(output_policy)
    write_export_status(status_path, decision)
    print(json.dumps(decision, ensure_ascii=False), file=sys.stderr)
    print(f"会员状态门禁已停止自动导出，状态已保存：{status_path}", file=sys.stderr)
    if decision["reason"] == "membership_asset":
        return EXIT_MEMBERSHIP_BLOCKED
    return EXIT_MEMBERSHIP_UNKNOWN


def write_export_status(path: Path, status: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def read_export_status(path: Path) -> dict[str, object]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def draft_content_fingerprint(draft: Path) -> str:
    """Identify the exact draft revision that produced a protected export."""
    content = draft.expanduser().resolve() / "draft_content.json"
    if not content.is_file():
        return ""
    digest = hashlib.sha256()
    with content.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def probe_exported_media(path: Path) -> dict[str, object]:
    """Verify a newly-created MP4 before it is marked as protected."""
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-show_entries",
            "format=duration,size:stream=codec_type,codec_name", "-of", "json", str(path),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or "ffprobe 无法解码成片")
    data = json.loads(result.stdout)
    streams = data.get("streams", [])
    duration = float(data.get("format", {}).get("duration") or 0)
    if duration <= 0 or not any(item.get("codec_type") == "video" for item in streams):
        raise RuntimeError("成片缺少可解码的视频轨或有效时长")
    return {
        "duration_seconds": duration,
        "streams": [
            {"codec_type": item.get("codec_type"), "codec_name": item.get("codec_name")}
            for item in streams
        ],
    }


def protected_export(status_path: Path, output: Path, draft: Path) -> bool:
    status = read_export_status(status_path)
    if status.get("media_export_status") != "completed" or status.get("output_verified") is not True:
        return False
    status_output = Path(str(status.get("output", ""))).expanduser()
    status_draft = Path(str(status.get("draft", ""))).expanduser()
    current_fingerprint = draft_content_fingerprint(draft)
    try:
        return (
            status_output.is_file()
            and same_windows_path(status_output, output)
            and same_windows_path(status_draft, draft)
            and bool(current_fingerprint)
            and status.get("draft_content_sha256") == current_fingerprint
            and bool(probe_exported_media(status_output))
        )
    except (OSError, RuntimeError, ValueError, json.JSONDecodeError):
        return False


def prepare_output_for_export(
    output: Path, status_path: Path, draft: Path, rerender: bool = False
) -> str:
    """Keep valid existing media unless it is invalid or an explicit current-task rerender."""
    if not output.exists():
        return "missing"
    if output.stat().st_size == 0:
        output.unlink()
        return "deleted_empty"
    try:
        probe_exported_media(output)
    except Exception:
        output.unlink()
        return "deleted_invalid"
    status = read_export_status(status_path)
    same_task = False
    try:
        same_task = same_windows_path(Path(str(status.get("draft", ""))), draft)
    except (OSError, ValueError):
        same_task = False
    if rerender and same_task and status.get("media_export_status") != "completed":
        output.unlink()
        return "deleted_for_rerender"
    return "preserved_valid"


def _is_export_surface(control) -> bool:
    try:
        title = (control.window_text() or "").strip()
        control_type = str(control.element_info.control_type or "")
    except Exception:
        return False
    if title in EXPORT_DIALOG_TITLES and control_type in ("Window", "Pane", "Dialog"):
        return True
    text = window_text(control)
    return "导出设置" in text or ("视频导出" in text and "保存至" in text)


def find_export_dialog(timeout: int, editor=None, allow_embedded: bool = False):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for window in visible_windows():
            if _is_export_surface(window):
                return window
        # 剪映 8.x 会把导出面板暴露为主窗口的 Window 子控件。
        if allow_embedded and editor is not None:
            try:
                for control in editor.descendants():
                    if _is_export_surface(control):
                        return control
            except Exception:
                pass
        time.sleep(0.5)
    return None


def _completion_surface_text(control) -> str:
    """Read the post-export publish/share surface across QML and UIA variants."""
    text = window_text(control)
    if any(marker in text for marker in EXPORT_COMPLETION_MARKERS):
        return text
    try:
        title = (control.window_text() or "").strip()
        rect = control.rectangle()
        control_type = str(control.element_info.control_type or "")
        likely_dialog = title in EXPORT_DIALOG_TITLES or (
            control_type in ("Window", "Dialog")
            and rect.width() >= 480
            and rect.height() >= 360
        )
    except Exception:
        likely_dialog = False
    if likely_dialog:
        visual = ocr_window_text(control)
        if visual:
            return f"{text}\n{visual}"
    return text


def _is_export_completion_surface(control) -> bool:
    text = _completion_surface_text(control)
    return any(marker in text for marker in EXPORT_COMPLETION_MARKERS)


def find_export_completion_dialog(timeout: float, editor=None):
    """Find the publish/share dialog that remains after the MP4 is written."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        surfaces = []
        editor_pid = None
        if editor is not None:
            try:
                editor_pid = editor.process_id()
            except Exception:
                editor_pid = None
        for window in visible_windows():
            try:
                if editor_pid is not None and window.process_id() != editor_pid:
                    continue
                if editor_pid is None and not is_jianying_title(window.window_text() or ""):
                    continue
                surfaces.append(window)
            except Exception:
                continue
        if editor is not None:
            try:
                surfaces.extend(editor.descendants())
            except Exception:
                pass
        for surface in surfaces:
            try:
                if _is_export_completion_surface(surface):
                    return surface
            except Exception:
                continue
        time.sleep(0.5)
    return None


def _editor_ready_after_export(editor, draft_path: Path) -> bool:
    if editor is None or find_export_completion_dialog(0.05, editor) is not None:
        return False
    try:
        identity = draft_identity(draft_path.resolve())
        if not identity.get("index_consistent"):
            return False
        for control in editor.descendants():
            info = control.element_info
            label = " ".join(
                str(value or "")
                for value in (
                    getattr(info, "class_name", ""),
                    getattr(info, "control_type", ""),
                    control.window_text(),
                )
            ).upper()
            if "QQUICK" in label or "FLUTTERVIEW" in label:
                return True
    except Exception:
        return False
    return False


def close_export_completion(editor, draft_path: Path, timeout: int = 15) -> tuple[bool, str]:
    """Close the publish/share modal and verify the target editor is usable again."""
    completion = find_export_completion_dialog(timeout, editor)
    if completion is None:
        return _editor_ready_after_export(editor, draft_path), "弹窗已自动关闭"

    methods = []

    def ready_after_action(wait_seconds: float = 1.5) -> bool:
        deadline = time.monotonic() + wait_seconds
        while time.monotonic() < deadline:
            if _editor_ready_after_export(editor, draft_path):
                return True
            time.sleep(0.2)
        return False

    # 点击必须落在承载“关闭”按钮的最小 QML 文档/窗口上。父编辑器上也会
    # 聚合出同名后代，但 click_input 经常只获得焦点而不真正触发按钮。
    candidates = []
    surfaces = [completion]
    try:
        surfaces.extend(completion.descendants())
    except Exception:
        pass
    for surface in surfaces:
        if not _is_export_completion_surface(surface):
            continue
        for control in controls_by_text(surface, "关闭", exact=True):
            try:
                area = control.rectangle().width() * control.rectangle().height()
            except Exception:
                area = 10**12
            candidates.append((area, control))
    for _, control in sorted(candidates, key=lambda item: item[0]):
        for action, label in (
            ("invoke", "UIA Invoke 关闭按钮"),
            ("click", "UIA Click 关闭按钮"),
            ("click_input", "UIA 输入关闭按钮"),
        ):
            try:
                method = getattr(control, action)
            except Exception:
                continue
            try:
                method()
                methods.append(label)
                if ready_after_action():
                    return True, " + ".join(methods)
            except Exception:
                continue
    qml_surfaces = []
    for surface in surfaces:
        if not _is_export_completion_surface(surface):
            continue
        try:
            rect = surface.rectangle()
            if rect.width() >= 480 and rect.height() >= 360:
                qml_surfaces.append((rect.width() * rect.height(), surface))
        except Exception:
            continue
    # 剪映 8.9 的完成弹窗是 640x534/570 QML Window，关闭按钮位于右下角。
    # 即使 UIA click_input 没有抛异常，也可能只获得焦点，所以必须继续验证
    # 并在弹窗仍存在时执行坐标与 Esc 后备策略。
    for _, surface in sorted(qml_surfaces, key=lambda item: item[0]):
        for point in ((0.86, 0.951), (0.916, 0.951), (0.90, 0.95)):
            if not click_relative(surface, point):
                continue
            methods.append("完成弹窗右下角")
            if ready_after_action():
                return True, " + ".join(methods)

    try:
        editor.set_focus()
    except Exception:
        pass
    try:
        send_hotkey("Esc")
        methods.append("Esc")
        if ready_after_action():
            return True, " + ".join(methods)
    except Exception:
        pass

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if _editor_ready_after_export(editor, draft_path):
            return True, " + ".join(methods) or "关闭完成弹窗"
        time.sleep(0.5)
    return False, " + ".join(methods) or "未能关闭完成弹窗"


def trigger_export(editor, executable: Path) -> tuple[bool, str]:
    if click_text(editor, ("导出",)):
        time.sleep(1)
        return True, "UIA 导出按钮"
    try:
        editor.set_focus()
    except Exception:
        pass
    for shortcut in export_shortcuts():
        try:
            send_hotkey(shortcut)
            time.sleep(2)
            if find_export_dialog(2, editor, allow_embedded=True) is not None:
                return True, f"快捷键 {shortcut}"
        except Exception:
            continue
    profile = select_profile(executable)
    for index, point in enumerate(profile_points(profile, "editor_export")):
        if click_relative(editor, point):
            time.sleep(2)
            if find_export_dialog(2, editor, allow_embedded=True) is not None:
                return True, f"版本配置 {profile.name} #{index + 1}"
    return False, ""


def set_near_label(window, label: str, value: str) -> bool:
    labels = controls_by_text(window, label)
    try:
        candidates = [
            *window.descendants(control_type="Edit"),
            *window.descendants(control_type="ComboBox"),
        ]
    except Exception:
        candidates = []
    if not labels:
        return False
    anchor = labels[0].rectangle()
    ranked = []
    for control in candidates:
        rect = control.rectangle()
        if rect.left >= anchor.left and abs(rect.top - anchor.top) < 90:
            ranked.append((abs(rect.left - anchor.right) + abs(rect.top - anchor.top), control))
    if not ranked:
        return False
    control = min(ranked, key=lambda item: item[0])[1]
    try:
        if control.element_info.control_type == "ComboBox":
            control.select(value)
        else:
            control.set_edit_text(value)
        return True
    except Exception:
        try:
            control.click_input()
            send_text(value)
            return True
        except Exception:
            return False


def set_relative_text(window, point: tuple[float, float], value: str) -> bool:
    if not click_relative(window, point):
        return False
    try:
        send_text(value)
        return True
    except Exception:
        return False


def set_relative_text_candidates(window, points, value: str) -> bool:
    return any(set_relative_text(window, point, value) for point in points)


def find_native_export_folder_dialog(timeout: int, process_id: int | None = None):
    """Find Jianying's native Windows folder picker.

    某些剪映版本会把系统文件夹选择器托管到 explorer/dialog 进程，不能只按
    JianyingPro 的 PID 筛选；否则窗口已经打开，自动化却永远找不到它。
    """
    from pywinauto import Desktop

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        candidates = []
        top_windows = Desktop(backend="win32").windows(visible_only=True)
        surfaces = list(top_windows)
        # 8.9 实测中“请选择导出路径”是剪映导出窗口的嵌套 Dialog，
        # 不会作为 Desktop.windows() 的独立顶层窗口返回。
        for window in top_windows:
            try:
                surfaces.extend(window.descendants())
            except Exception:
                continue
        for window in surfaces:
            try:
                title = (window.window_text() or "").strip()
                if title not in {"请选择导出路径", "选择文件夹", "浏览文件夹"}:
                    continue
                rect = window.rectangle()
                # 排除剪映弹出的小型报错框，只接受截图中的大型文件夹选择器。
                if rect.width() >= 700 and rect.height() >= 420:
                    candidates.append(window)
            except Exception:
                continue
        if candidates:
            return max(
                candidates,
                key=lambda item: (
                    int((item.window_text() or "").strip() == "请选择导出路径"),
                    int(process_id is not None and item.process_id() == process_id),
                    item.rectangle().width() * item.rectangle().height(),
                ),
            )
        time.sleep(0.2)
    return None


def _visible_enabled(control) -> bool:
    try:
        return bool(control.is_visible() and control.is_enabled())
    except Exception:
        return True


def _picker_controls(picker, control_type: str):
    """Read picker controls across win32/UIA wrappers used by Windows versions."""
    controls = []
    try:
        controls.extend(picker.descendants(control_type=control_type))
    except Exception:
        pass
    if controls:
        return [item for item in controls if _visible_enabled(item)]
    try:
        class_names = {
            "Edit": {"Edit"},
            "Button": {"Button"},
        }.get(control_type, {control_type})
        return [
            item
            for item in picker.descendants()
            if (
                getattr(item.element_info, "control_type", "") == control_type
                or getattr(item.element_info, "class_name", "") in class_names
            )
            and _visible_enabled(item)
        ]
    except Exception:
        return []


def _control_id(control) -> str:
    for name in ("automation_id", "control_id"):
        try:
            value = getattr(control.element_info, name, "")
            if value not in (None, ""):
                return str(value)
        except Exception:
            continue
    return ""


def _folder_picker_edit(picker):
    edits = _picker_controls(picker, "Edit")
    if not edits:
        return None
    # Windows 原生文件夹选择器的稳定控件 ID：1152。截图实测该控件
    # 可访问名称为“文件夹:”，搜索框则是 SearchEditBox。
    exact = [
        item for item in edits
        if _control_id(item) == "1152" or (item.window_text() or "").strip() == "文件夹:"
    ]
    if exact:
        return max(exact, key=lambda item: item.rectangle().top)
    picker_rect = picker.rectangle()
    lower_edits = [
        item for item in edits
        if item.rectangle().top >= picker_rect.top + picker_rect.height() * 0.72
    ]
    return max(
        lower_edits or edits,
        key=lambda item: (item.rectangle().top, item.rectangle().width()),
    )


def _click_folder_picker_confirm(picker) -> bool:
    """Click the lower-right action; success means the picker actually closed."""
    buttons = [
        item
        for item in _picker_controls(picker, "Button")
        if _control_id(item) == "1"
        or (item.window_text() or "").strip() in {"选择文件夹", "选择(&S)", "确定"}
    ]
    if buttons:
        button = max(buttons, key=lambda item: (item.rectangle().top, item.rectangle().left))
        # Win32 ButtonWrapper.click() sends BM_CLICK and reliably activates ID=1.
        # click_input() may only focus the button on this Jianying-hosted dialog.
        for action in ("click", "invoke", "click_input"):
            try:
                getattr(button, action)()
                time.sleep(0.3)
                try:
                    if not picker.exists():
                        return True
                except Exception:
                    return True
            except Exception:
                continue
    # 8.9 的原生窗口按钮位于右下角；仅在已严格确认选择器窗口时使用。
    for point in ((0.915, 0.962), (0.89, 0.962)):
        if not click_relative(picker, point):
            continue
        time.sleep(0.3)
        try:
            if not picker.exists():
                return True
        except Exception:
            return True
    return False


def set_native_export_folder(editor, dialog, folder: Path, timeout: int = 8) -> bool:
    """Set the real export folder through the Windows folder picker used by Jianying 8.x."""
    folder.mkdir(parents=True, exist_ok=True)
    try:
        process_id = editor.process_id()
    except Exception:
        process_id = None
    picker = find_native_export_folder_dialog(1, process_id)
    if picker is None:
        for point in ((0.955, 0.14), (0.94, 0.14), (0.95, 0.30)):
            if not click_relative(dialog, point):
                continue
            picker = find_native_export_folder_dialog(2, process_id)
            if picker is not None:
                break
    if picker is None:
        return False
    try:
        edit = _folder_picker_edit(picker)
        if edit is None:
            return False
        edit.click_input()
        edit.set_edit_text(str(folder))
        if not same_windows_path(Path(edit.window_text()), folder):
            send_text(str(folder))
            if not same_windows_path(Path(edit.window_text()), folder):
                return False
        if not _click_folder_picker_confirm(picker):
            return False
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if find_native_export_folder_dialog(0.2, process_id) is None:
                return True
            time.sleep(0.2)
        # 部分 UIA 包装器第一次 click_input 只获得焦点；重试一次右下确认。
        if _click_folder_picker_confirm(picker):
            deadline = time.monotonic() + min(timeout, 3)
            while time.monotonic() < deadline:
                if find_native_export_folder_dialog(0.2, process_id) is None:
                    return True
                time.sleep(0.2)
    except Exception:
        return False
    return False


def normal_export_button_visible(text: str) -> bool:
    normalized_lines = {
        line.replace(" ", "").strip() for line in text.splitlines() if line.strip()
    }
    return bool({"导出", "开始导出"} & normalized_lines) and not any(
        marker in text.replace(" ", "") for marker in MEMBERSHIP_BUTTON_MARKERS
    )


def click_confirm_export(dialog, profile, visual_text: str) -> bool:
    if click_text(dialog, ("开始导出", "导出")):
        return True
    if not normal_export_button_visible(visual_text):
        return False
    points = [(0.79, 0.962), *profile_points(profile, "dialog_export")]
    return any(click_relative(dialog, point) for point in points)


def dump_ui(path: Path, executable: Path | None = None) -> None:
    lines = []
    if executable:
        profile = select_profile(executable)
        lines.append(f"EXE: {executable}")
        lines.append(f"PROFILE: {profile.name}")
        lines.append(f"EXPORT_SHORTCUTS: {export_shortcuts()}")
    for window in visible_windows():
        try:
            lines.append(f"WINDOW: {window.window_text()} {window.rectangle()}")
            for control in window.descendants():
                try:
                    lines.append(
                        f"  {control.element_info.control_type}: "
                        f"{control.window_text()!r} {control.rectangle()}"
                    )
                except Exception:
                    pass
        except Exception:
            pass
    path.write_text("\n".join(lines), encoding="utf-8")


def wait_for_output(output: Path, timeout: int) -> bool:
    return wait_for_output_path(output, timeout) is not None


def numbered_export_candidates(output: Path) -> list[Path]:
    """Return Jianying's Windows conflict names such as draft(1).mp4."""
    pattern = re.compile(
        rf"^{re.escape(output.stem)}\((\d+)\){re.escape(output.suffix)}$",
        re.IGNORECASE,
    )
    candidates = []
    if output.parent.is_dir():
        for path in output.parent.iterdir():
            match = pattern.match(path.name) if path.is_file() else None
            if match:
                candidates.append((path.stat().st_mtime_ns, int(match.group(1)), path))
    return [item[2] for item in sorted(candidates, reverse=True)]


def wait_for_output_path(
    output: Path,
    timeout: int,
    since: float | None = None,
    baseline_numbered: set[Path] | None = None,
) -> Path | None:
    deadline = time.monotonic() + timeout
    observations: dict[Path, tuple[int, int]] = {}
    output_existed_at_start = output.is_file()
    baseline_numbered = (
        set(numbered_export_candidates(output))
        if baseline_numbered is None
        else set(baseline_numbered)
    )
    while time.monotonic() < deadline:
        candidates = [output, *numbered_export_candidates(output)]
        for candidate in candidates:
            if not candidate.is_file():
                continue
            stat = candidate.stat()
            # Some Jianying builds preserve the draft timestamp on the exported MP4,
            # so mtime cannot be used as the sole freshness signal. A newly appearing
            # conflict-suffixed path is fresh even when its timestamp is old.
            if (
                since is not None
                and same_windows_path(candidate, output)
                and output_existed_at_start
                and stat.st_mtime < since
            ):
                continue
            if (
                candidate != output
                and candidate in baseline_numbered
                and (since is None or stat.st_mtime < since)
            ):
                continue
            previous, stable_count = observations.get(candidate, (-1, 0))
            stable_count = stable_count + 1 if stat.st_size > 0 and stat.st_size == previous else 0
            observations[candidate] = (stat.st_size, stable_count)
            if stable_count >= 5:
                return candidate
        time.sleep(2)
    return None


def normalize_export_output(actual: Path, expected: Path, protect_expected: bool = False) -> Path:
    """Rename Jianying's conflict-suffixed result to the verified requested path."""
    if same_windows_path(actual, expected):
        return expected
    if expected.exists():
        if protect_expected:
            return actual
        expected.unlink()
    actual.replace(expected)
    return expected


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="自动操作剪映导出草稿")
    parser.add_argument("draft", help="剪映草稿名称或目录")
    parser.add_argument("output", type=Path, help="输出 MP4 路径")
    parser.add_argument("--res", default="1080", help="导出分辨率，例如 1080")
    parser.add_argument("--fps", default="30", help="导出帧率")
    parser.add_argument("--timeout", type=int, default=900, help="导出超时秒数")
    parser.add_argument(
        "--status-json",
        type=Path,
        help="导出状态 JSON；默认写到输出文件旁边的 *.export-status.json",
    )
    parser.add_argument(
        "--restart-editor",
        action="store_true",
        help="强制重启剪映；默认在目标草稿已打开并通过身份门禁时复用当前编辑器",
    )
    parser.add_argument(
        "--rerender",
        action="store_true",
        help="明确重新渲染本任务尚未完成的旧输出；已验证成片仍受保护",
    )
    return parser.parse_args(argv)


def _export_with_args(args: argparse.Namespace) -> int:

    try:
        desktop()
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 8
    executable = discover_jianying()
    if executable is None:
        print("找不到 JianyingPro.exe。", file=sys.stderr)
        return 3
    output, output_policy = enforce_default_export_path(args.draft, args.output)
    if output_policy["output_corrected"]:
        print(
            "请求的导出位置不是默认目录，已自动纠正："
            f"{output_policy['requested_output']} -> {output}"
        )
    else:
        print(f"默认导出目录校验通过：{output.parent}")
    output.parent.mkdir(parents=True, exist_ok=True)
    status_path = (
        args.status_json.expanduser().resolve()
        if args.status_json
        else output.with_suffix(".export-status.json")
    )
    draft_path = Path(args.draft).expanduser()
    output_was_protected = protected_export(status_path, output, draft_path)
    editor = find_jianying_window(3)
    reuse_editor = (
        not args.restart_editor
        and editor is not None
        and editor_is_verified_for_draft(editor, draft_path)
    )
    if reuse_editor:
        print("已验证目标草稿处于剪映编辑器，跳过重启。")
    else:
        try:
            from open_draft import (
                _restart_jianying,
                open_draft as open_target_draft,
                resolve_draft,
            )

            draft_name, resolved_draft = resolve_draft(args.draft)
            if args.restart_editor:
                _restart_jianying()
            _, open_evidence = open_target_draft(
                draft_name,
                resolved_draft,
                executable,
                75,
                restart_each_strategy=False,
            )
        except TimeoutError:
            print(
                "export_open_timeout: 打开目标剪映草稿超时，已停止导出，不重复启动剪映。",
                file=sys.stderr,
            )
            return EXIT_OPEN_DRAFT_TIMEOUT
        except Exception as exc:
            print(f"剪映草稿打开失败：{exc}", file=sys.stderr)
            return 4
        if not open_evidence.get("verified"):
            print("草稿未通过编辑器身份门禁，已停止导出。", file=sys.stderr)
            return 9
        if draft_path.is_dir() and not wait_for_draft_open(draft_path.resolve(), 5):
            editor = find_jianying_window(5)
            if editor is None or not editor_is_verified_for_draft(editor, draft_path):
                print("草稿未通过编辑器身份门禁，已停止导出。", file=sys.stderr)
                return 9
        editor = find_jianying_window(15)
    if editor is None:
        print("未找到剪映窗口。", file=sys.stderr)
        return 3
    remember_editor_draft(editor, draft_path)
    stale_completion = find_export_completion_dialog(1, editor)
    if stale_completion is not None:
        cleared, cleanup_method = close_export_completion(editor, draft_path)
        if not cleared:
            if output.is_file() and output.stat().st_size > 0:
                write_export_status(
                    status_path,
                    {
                        "status": "media_completed_editor_not_ready",
                        "draft": str(args.draft),
                        "draft_content_sha256": draft_content_fingerprint(draft_path),
                        **output_policy,
                        "output": str(output),
                        "size_bytes": output.stat().st_size,
                        "media_export_status": "completed",
                        "editor_cleanup_status": "failed",
                    },
                )
            print("任务开始前发现遗留发布/分享弹窗，但未能恢复编辑器。", file=sys.stderr)
            return EXIT_EDITOR_NOT_READY
        print(f"已清理上一任务遗留的发布/分享弹窗：{cleanup_method}")
        if output_was_protected and output.is_file() and output.stat().st_size > 0:
            write_export_status(
                status_path,
                {
                    "status": "completed",
                    "draft": str(args.draft),
                    "draft_content_sha256": draft_content_fingerprint(draft_path),
                    **output_policy,
                    "output": str(output),
                    "size_bytes": output.stat().st_size,
                    "media_export_status": "completed",
                    "editor_cleanup_status": "completed",
                    "editor_ready": True,
                    "cleanup_method": cleanup_method,
                    "recovered_without_reexport": True,
                },
            )
            print(f"已有成片受保护，恢复编辑器后直接完成：{output}")
            return 0
    if output_was_protected:
        print(f"成片已通过 ffprobe 验证并受保护，跳过重复导出：{output}")
        return 0
    output_preparation = prepare_output_for_export(output, status_path, draft_path, args.rerender)
    if output_preparation == "preserved_valid":
        print("目标位置已有其他有效成片，已保留；本次导出将接收剪映自动编号文件。")
    elif output_preparation.startswith("deleted_"):
        print(f"已按安全策略清理旧输出：{output_preparation}")
    write_export_status(
        status_path,
        {
            "status": "export_path_verified",
            "draft": str(args.draft),
            "draft_content_sha256": draft_content_fingerprint(draft_path),
            **output_policy,
            "media_export_status": "pending",
            "editor_cleanup_status": "pending",
        },
    )
    triggered, method = trigger_export(editor, executable)
    if not triggered:
        diagnostic = ROOT / "jianying_ui_diagnostic.txt"
        dump_ui(diagnostic, executable)
        print(f"未能触发导出，UI 诊断已保存：{diagnostic}", file=sys.stderr)
        return 4
    print(f"已通过{method}触发导出")

    dialog = find_export_dialog(8, editor, allow_embedded=True)
    if dialog is None:
        print("未找到导出设置界面。", file=sys.stderr)
        return 5
    blocked = membership_export_gate(export_membership_text(dialog, editor))
    membership_exit = stop_for_membership_decision(
        blocked, str(args.draft), output, status_path, output_policy
    )
    if membership_exit is not None:
        return membership_exit
    profile = select_profile(executable)
    name_set = set_near_label(dialog, "名称", output.stem) or set_near_label(
        dialog, "标题", output.stem
    )
    path_set = set_native_export_folder(editor, dialog, output.parent)
    if not path_set:
        path_set = set_near_label(dialog, "保存至", str(output.parent)) or set_near_label(
            dialog, "位置", str(output.parent)
        )
    set_near_label(dialog, "分辨率", args.res)
    set_near_label(dialog, "帧率", args.fps)
    if not name_set and output.stem != draft_export_name(args.draft):
        print("未能确认导出标题，已停止以避免写入错误文件名。", file=sys.stderr)
        return 6
    if not path_set:
        print("未能把剪映导出目录设置为默认目录。", file=sys.stderr)
        return 6

    # QML 界面可能在参数更新后刷新按钮，输入前必须再次执行门禁。
    visual_text = export_membership_text(dialog, editor)
    blocked = membership_export_gate(visual_text)
    membership_exit = stop_for_membership_decision(
        blocked, str(args.draft), output, status_path, output_policy
    )
    if membership_exit is not None:
        return membership_exit

    numbered_before_export = set(numbered_export_candidates(output))
    export_clicked = click_confirm_export(dialog, profile, visual_text)
    if not export_clicked:
        diagnostic = ROOT / "jianying_ui_diagnostic.txt"
        dump_ui(diagnostic, executable)
        print(f"未找到确认导出按钮，UI 诊断已保存：{diagnostic}", file=sys.stderr)
        return 6

    export_started = time.time() - 1
    print(f"正在导出：{output}")
    actual_output = wait_for_output_path(
        output, args.timeout, export_started, baseline_numbered=numbered_before_export
    )
    if actual_output is not None:
        if not same_windows_path(actual_output, output):
            print(f"检测到剪映自动编号成片：{actual_output.name}，正在归一为 {output.name}")
            output = normalize_export_output(
                actual_output,
                output,
                protect_expected=output_preparation == "preserved_valid",
            )
        try:
            media_probe = probe_exported_media(output)
        except Exception as exc:
            print(f"成片未通过 ffprobe 验证：{exc}", file=sys.stderr)
            return 7
        write_export_status(
            status_path,
            {
                "status": "media_completed_editor_pending",
                "draft": str(args.draft),
                "draft_content_sha256": draft_content_fingerprint(draft_path),
                **output_policy,
                "output": str(output),
                "size_bytes": output.stat().st_size,
                "output_verified": True,
                "media_probe": media_probe,
                "media_export_status": "completed",
                "editor_cleanup_status": "pending",
            },
        )
        editor_ready, cleanup_method = close_export_completion(editor, draft_path)
        if not editor_ready:
            write_export_status(
                status_path,
                {
                    "status": "editor_not_ready",
                    "draft": str(args.draft),
                    "draft_content_sha256": draft_content_fingerprint(draft_path),
                    **output_policy,
                    "output": str(output),
                    "size_bytes": output.stat().st_size,
                    "cleanup_method": cleanup_method,
                    "output_verified": True,
                    "media_probe": media_probe,
                    "media_export_status": "completed",
                    "editor_cleanup_status": "failed",
                },
            )
            diagnostic = ROOT / "jianying_ui_diagnostic.txt"
            dump_ui(diagnostic, executable)
            print(
                f"成片已生成，但未能关闭发布/分享弹窗并恢复编辑器；UI 诊断已保存：{diagnostic}",
                file=sys.stderr,
            )
            return EXIT_EDITOR_NOT_READY
        write_export_status(
            status_path,
            {
                "status": "completed",
                "draft": str(args.draft),
                "draft_content_sha256": draft_content_fingerprint(draft_path),
                **output_policy,
                "output": str(output),
                "size_bytes": output.stat().st_size,
                "editor_ready": True,
                "cleanup_method": cleanup_method,
                "output_verified": True,
                "media_probe": media_probe,
                "media_export_status": "completed",
                "editor_cleanup_status": "completed",
            },
        )
        print(
            f"导出完成并已恢复编辑器：{output} "
            f"({output.stat().st_size / 1024 / 1024:.1f} MB)；收尾={cleanup_method}"
        )
        return 0
    diagnostic = ROOT / "jianying_ui_diagnostic.txt"
    dump_ui(diagnostic, executable)
    print(f"等待导出超时，UI 诊断已保存：{diagnostic}", file=sys.stderr)
    return 7


def _main_under_lock() -> int:
    return _export_with_args(_parse_args())


def run_export(
    draft: str | Path,
    output: Path,
    *,
    res: str = "1080",
    fps: str = "30",
    timeout: int = 900,
    status_json: Path | None = None,
    restart_editor: bool = False,
    rerender: bool = False,
    lock_timeout: float = 900.0,
) -> int:
    """Run Jianying open/export/verify/cleanup inside the owning Agent process."""
    args = argparse.Namespace(
        draft=str(draft), output=Path(output), res=str(res), fps=str(fps),
        timeout=int(timeout), status_json=status_json,
        restart_editor=bool(restart_editor), rerender=bool(rerender),
    )
    try:
        with JianyingProcessLock(lock_timeout):
            return _export_with_args(args)
    except JianyingLockTimeout as exc:
        print(f"jianying_busy: {exc}", file=sys.stderr)
        return EXIT_JIANYING_BUSY


def main() -> int:
    timeout = float(os.environ.get("LIVE_CLIP_JIANYING_LOCK_TIMEOUT", "10"))
    try:
        with JianyingProcessLock(timeout):
            return _main_under_lock()
    except JianyingLockTimeout as exc:
        print(f"jianying_busy: {exc}", file=sys.stderr)
        return EXIT_JIANYING_BUSY


if __name__ == "__main__":
    raise SystemExit(main())
