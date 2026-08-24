"""通过剪映桌面界面导出草稿，兼容不同 Windows 剪映版本和键位方案。"""

from __future__ import annotations

import argparse
from datetime import date
import hashlib
import json
import os
import re
import shutil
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
OPEN_DRAFT_TIMEOUT = max(
    180, int(os.environ.get("LIVE_CLIP_JIANYING_OPEN_TIMEOUT", "360"))
)
EXPORT_DIALOG_TITLES = ("导出", "导出设置", "导出视频", "Export")
UI_POLL_INTERVAL = max(
    0.05,
    min(0.5, float(os.environ.get("LIVE_CLIP_UI_POLL_INTERVAL", "0.2"))),
)
EXPORT_OUTPUT_POLL_INTERVAL = max(
    0.1,
    min(1.0, float(os.environ.get("LIVE_CLIP_EXPORT_POLL_INTERVAL", "0.25"))),
)
EXPORT_OUTPUT_STABLE_SAMPLES = max(
    2,
    min(8, int(os.environ.get("LIVE_CLIP_EXPORT_STABLE_SAMPLES", "3"))),
)
# Jianying 8.9 can restore the editor as a compact 657x622 window.  The
# editor identity/evidence checks below prevent home/host windows from being
# mistaken for the timeline, so a 700px width gate is unnecessarily strict.
MIN_JIANYING_WINDOW_WIDTH = 480
MIN_JIANYING_WINDOW_HEIGHT = 360
# "分享链接" also appears in Jianying's pre-export "分享草稿" panel, so
# completion detection must explicitly exclude that panel below.
EXPORT_COMPLETION_MARKERS = ("发布视频", "分享链接", "打开文件夹")
SHARE_PANEL_MARKERS = ("分享草稿", "上传云端", "生成分享链接")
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
_EXPORT_TEXT_CACHE: dict[tuple[int | None, int | None], tuple[float, str]] = {}
_COMPLETION_TEXT_CACHE: dict[tuple[int | None, int | None], tuple[float, str]] = {}
_UIA_TEXT_CACHE: dict[tuple[int | None, int | None], tuple[float, str]] = {}
UIA_TEXT_CACHE_TTL = max(
    0.1,
    min(2.0, float(os.environ.get("LIVE_CLIP_UIA_TEXT_CACHE_TTL", "0.5"))),
)
EXPORT_TEXT_CACHE_TTL = max(
    0.5,
    min(10.0, float(os.environ.get("LIVE_CLIP_EXPORT_TEXT_CACHE_TTL", "3"))),
)
EDITOR_STATE_PATH = Path(
    os.environ.get(
        "LIVE_CLIP_JIANYING_EDITOR_STATE",
        Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local"))
        / "LiveClipAgent/jianying_editor_state.json",
    )
)
DISK_CLEANUP_MIN_FREE_GB = max(
    1.0, float(os.environ.get("LIVE_CLIP_MIN_FREE_GB", "12"))
)
DISK_CLEANUP_AGE_DAYS = max(
    1.0, float(os.environ.get("LIVE_CLIP_DISK_CLEANUP_AGE_DAYS", "14"))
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


def cleanup_c_drive_if_needed(now: float | None = None) -> dict[str, object]:
    """Free only stale, project-owned scratch data when the system drive is low.

    Jianying's Cache and Projects directories are deliberately excluded: those
    contain indexes/assets whose removal would make the next cold start slower.
    The cleanup is gated by free space and age, and every target is resolved
    below an explicit allow-listed root before it is removed.
    """
    if os.name != "nt":
        return {"triggered": False, "reason": "non_windows"}
    try:
        system_root = Path(os.environ.get("SystemDrive", "C:")) / "\\"
        usage = shutil.disk_usage(system_root)
    except (OSError, ValueError):
        return {"triggered": False, "reason": "disk_usage_unavailable"}
    free_gb = usage.free / (1024**3)
    report: dict[str, object] = {
        "triggered": free_gb < DISK_CLEANUP_MIN_FREE_GB,
        "free_gb_before": round(free_gb, 2),
        "removed_files": 0,
        "removed_bytes": 0,
    }
    if not report["triggered"]:
        return report

    current_time = now if now is not None else time.time()
    cutoff = current_time - DISK_CLEANUP_AGE_DAYS * 86400
    local_app_data = Path(
        os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local")
    ).resolve()
    temp_root = Path(os.environ.get("TEMP", local_app_data / "Temp")).resolve()
    jianying_root = Path(
        os.environ.get(
            "JIANYING_USER_DATA", local_app_data / "JianyingPro/User Data"
        )
    ).resolve()
    allowed_log_roots = [
        (local_app_data / "LiveClipAgent/logs").resolve(),
        (jianying_root / "Crash").resolve(),
        (jianying_root / "Log").resolve(),
        (jianying_root / "VELog").resolve(),
    ]

    def is_below(path: Path, root: Path) -> bool:
        try:
            path.resolve().relative_to(root)
            return True
        except (OSError, ValueError):
            return False

    def remove_file(path: Path, root: Path) -> None:
        if path.is_symlink() or not is_below(path, root):
            return
        try:
            stat = path.stat()
            if stat.st_mtime >= cutoff or not path.is_file():
                return
            path.unlink()
            report["removed_files"] = int(report["removed_files"]) + 1
            report["removed_bytes"] = int(report["removed_bytes"]) + stat.st_size
        except OSError:
            pass

    for root in allowed_log_roots:
        if not root.is_dir():
            continue
        try:
            for path in root.rglob("*"):
                remove_file(path, root)
        except OSError:
            continue

    # TemporaryDirectory users in this project have stable prefixes.  Do not
    # touch unrelated Windows/application temp files or active Jianying locks.
    if temp_root.is_dir():
        try:
            for path in temp_root.iterdir():
                if path.is_symlink() or not path.name.startswith(
                    ("liveclip-", "live-clip-skill-")
                ):
                    continue
                if not is_below(path, temp_root):
                    continue
                try:
                    if path.stat().st_mtime >= cutoff:
                        continue
                    if path.is_dir():
                        size = 0
                        try:
                            size = sum(
                                item.stat().st_size
                                for item in path.rglob("*")
                                if item.is_file() and not item.is_symlink()
                            )
                        except OSError:
                            pass
                        shutil.rmtree(path)
                        report["removed_files"] = int(report["removed_files"]) + 1
                        report["removed_bytes"] = int(report["removed_bytes"]) + size
                    else:
                        remove_file(path, temp_root)
                except OSError:
                    continue
        except OSError:
            pass
    try:
        report["free_gb_after"] = round(
            shutil.disk_usage(system_root).free / (1024**3), 2
        )
    except OSError:
        pass
    return report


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
            if (
                not is_jianying_title(title)
                or rect.width() < MIN_JIANYING_WINDOW_WIDTH
                or rect.height() < MIN_JIANYING_WINDOW_HEIGHT
            ):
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
        time.sleep(UI_POLL_INTERVAL)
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
    key = (None, id(window))
    try:
        pid = int(window.process_id())
    except Exception:
        pid = None
    try:
        handle = int(window.handle)
    except Exception:
        handle = id(window)
    key = (pid, handle)
    now = time.monotonic()
    cached = _UIA_TEXT_CACHE.get(key)
    if cached is not None and now - cached[0] <= UIA_TEXT_CACHE_TTL:
        return cached[1]
    values = [window.window_text() or ""]
    try:
        values.extend(control.window_text() or "" for control in window.descendants())
    except Exception:
        pass
    result = "\n".join(values)
    _UIA_TEXT_CACHE[key] = (now, result)
    if len(_UIA_TEXT_CACHE) > 64:
        cutoff = now - UIA_TEXT_CACHE_TTL
        for cache_key, (cached_at, _) in list(_UIA_TEXT_CACHE.items()):
            if cached_at < cutoff:
                _UIA_TEXT_CACHE.pop(cache_key, None)
    return result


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


def _ocr_export_point_from_rows(
    rows,
    canvas_width: int,
    full_height_scaled: float,
) -> tuple[float, float] | None:
    """Convert RapidOCR rows for the editor top bar into a relative click point."""
    if canvas_width <= 0 or full_height_scaled <= 0:
        return None
    candidates: list[tuple[int, float, float, tuple[float, float]]] = []
    for row in rows or []:
        if not isinstance(row, (list, tuple)) or len(row) < 2:
            continue
        text = str(row[1] or "").replace(" ", "").strip()
        exact = text == "导出"
        if not exact and not (text.startswith("导出") and "设置" not in text):
            continue
        try:
            points = row[0]
            xs = [float(point[0]) for point in points]
            ys = [float(point[1]) for point in points]
            center_x = (min(xs) + max(xs)) / 2
            center_y = (min(ys) + max(ys)) / 2
            confidence = float(row[2]) if len(row) > 2 else 0.0
        except (TypeError, ValueError, IndexError):
            continue
        relative_x = center_x / canvas_width
        relative_y = center_y / full_height_scaled
        # 编辑器的导出入口位于顶部右侧；排除素材列表或日志中同名文字。
        if not (0.55 <= relative_x <= 0.995 and 0.0 <= relative_y <= 0.25):
            continue
        candidates.append((int(exact), confidence, relative_x, (relative_x, relative_y)))
    return max(candidates, default=None, key=lambda item: item[:3])[3] if candidates else None


def find_editor_export_button_by_ocr(editor) -> tuple[float, float] | None:
    """Locate the editor's top-right Export label independent of window size."""
    global _OCR_ENGINE
    try:
        import numpy as np
        from rapidocr_onnxruntime import RapidOCR
        from PIL import ImageGrab

        if _OCR_ENGINE is None:
            _OCR_ENGINE = RapidOCR()
        try:
            editor.set_focus()
            time.sleep(0.2)
        except Exception:
            pass
        rect = editor.rectangle()
        width = max(1, int(rect.width()))
        height = max(1, int(rect.height()))
        image = ImageGrab.grab(
            (rect.left, rect.top, rect.right, rect.bottom), all_screens=True
        )
        top_height = min(height, max(180, int(height * 0.22)))
        image = image.crop((0, 0, width, top_height))
        scale = 1.0
        if image.width > 1600:
            scale = 1600 / image.width
            image = image.resize((1600, max(1, int(image.height * scale))))
        rows, _ = _OCR_ENGINE(np.asarray(image))
        return _ocr_export_point_from_rows(
            rows,
            image.width,
            height * scale,
        )
    except Exception:
        return None


def export_membership_text(dialog, editor) -> str:
    """Merge UI Automation and visual labels to survive different Jianying UIs."""
    # UIA text is immediate on builds that expose the QML controls. Avoid
    # starting RapidOCR for the normal export dialog when it is unnecessary.
    uia_text = window_text(dialog)
    normalized = uia_text.replace(" ", "")
    if uia_text and (
        # A normal export panel exposes at least one of these labels through
        # UIA. In that case the same text is also sufficient for the
        # membership gate, so a full-screen OCR pass adds no evidence.
        "导出" in normalized
        or any(marker in normalized for marker in MEMBERSHIP_BUTTON_MARKERS)
        or "会员权益" in normalized
    ):
        return uia_text

    try:
        pid = _control_process_id(dialog)
    except Exception:
        pid = None
    try:
        handle = int(dialog.handle)
    except Exception:
        # Test doubles and a few QML wrappers do not expose a native handle;
        # use the wrapper identity so unrelated dialogs never share OCR text.
        handle = id(dialog)
    key = (pid, handle)
    now = time.monotonic()
    cached = _EXPORT_TEXT_CACHE.get(key)
    if cached is not None and now - cached[0] <= EXPORT_TEXT_CACHE_TTL:
        return cached[1]

    visual = ocr_window_text(dialog)
    result = visual or uia_text
    _EXPORT_TEXT_CACHE[key] = (now, result)
    # Keep the cache bounded when Jianying creates short-lived child windows.
    if len(_EXPORT_TEXT_CACHE) > 32:
        cutoff = now - EXPORT_TEXT_CACHE_TTL
        for cache_key, (cached_at, _) in list(_EXPORT_TEXT_CACHE.items()):
            if cached_at < cutoff:
                _EXPORT_TEXT_CACHE.pop(cache_key, None)
    return result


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
    payload = dict(status)
    payload.setdefault("updated_at", time.time())
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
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
    """Legacy helper retained for callers; the export flow no longer invokes it."""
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
    output_detected = status.get("output_detected") is True
    # Read the legacy flag so an older status file can still be resumed once.
    output_detected = output_detected or status.get("output_verified") is True
    if status.get("media_export_status") != "completed" or not output_detected:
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
            and status_output.stat().st_size > 0
        )
    except (OSError, ValueError, json.JSONDecodeError):
        return False


def prepare_output_for_export(
    output: Path, status_path: Path, draft: Path, rerender: bool = False
) -> str:
    """Keep a non-empty existing output unless an explicit rerender is requested."""
    if not output.exists():
        return "missing"
    if output.stat().st_size == 0:
        output.unlink()
        return "deleted_empty"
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
    # Descendant text/button nodes cannot contain the complete panel. Avoid
    # recursively walking every descendant for each poll, which is quadratic
    # on large Jianying UI trees and makes the export click look delayed.
    if control_type not in ("Window", "Pane", "Dialog"):
        return False
    text = window_text(control)
    return "导出设置" in text or ("视频导出" in text and "保存至" in text)


def _control_process_id(control) -> int | None:
    try:
        return int(control.process_id())
    except Exception:
        return None


def _export_surface_rank(control) -> tuple[int, int, int]:
    try:
        title = (control.window_text() or "").strip()
        control_type = str(control.element_info.control_type or "")
        rect = control.rectangle()
        width = max(0, int(rect.width()))
        height = max(0, int(rect.height()))
    except Exception:
        return (0, 0, -(10**18))
    window_like = 2 if control_type in ("Window", "Dialog") else int(control_type == "Pane")
    exact_title = int(title in EXPORT_DIALOG_TITLES)
    # 剪映会把同一 QML 面板同时暴露为主编辑器、外层 Window 和内层
    # Window。窗口可能最大化也可能很小，不使用绝对尺寸阈值，只在同一
    # 剪映进程内优先选择最小的窗口型表面。
    return (window_like, exact_title, -(width * height))


def find_export_dialog(timeout: int, editor=None, allow_embedded: bool = False):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        editor_pid = _control_process_id(editor) if editor is not None else None
        surfaces = []
        for window in visible_windows():
            # 桌面上的浏览器、日志窗口也可能包含“导出设置”文字；绝不能
            # 把其他进程的文本当作剪映导出面板证据。
            if editor_pid is not None and _control_process_id(window) != editor_pid:
                continue
            surfaces.append(window)
        # 剪映 8.x 会把导出面板暴露为主窗口的 Window 子控件。
        if allow_embedded and editor is not None:
            try:
                surfaces.extend(editor.descendants())
            except Exception:
                pass
        candidates = []
        seen: set[tuple[int | None, int | None]] = set()
        for surface in surfaces:
            surface_pid = _control_process_id(surface)
            if editor_pid is not None and surface_pid not in (None, editor_pid):
                continue
            try:
                handle = int(surface.handle)
            except Exception:
                handle = None
            key = (surface_pid, handle if handle is not None else id(surface))
            if key in seen:
                continue
            seen.add(key)
            if _is_export_surface(surface):
                candidates.append(surface)
        if candidates:
            return max(candidates, key=_export_surface_rank)
        time.sleep(UI_POLL_INTERVAL)
    return None


def _completion_surface_text(control) -> str:
    """Read the post-export publish/share surface across QML and UIA variants."""
    try:
        control_type = str(control.element_info.control_type or "")
    except Exception:
        control_type = ""
    # Only container surfaces need recursive UIA text. Reading descendants of
    # every individual button/text node repeatedly makes completion polling
    # disproportionately expensive.
    text = window_text(control) if control_type in ("Window", "Pane", "Dialog") else str(
        control.window_text() or ""
    )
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
        try:
            pid = _control_process_id(control)
            handle = int(control.handle)
        except Exception:
            pid, handle = None, id(control)
        cache_key = (pid, handle)
        cached = _COMPLETION_TEXT_CACHE.get(cache_key)
        now = time.monotonic()
        if cached is not None and now - cached[0] <= EXPORT_TEXT_CACHE_TTL:
            return f"{text}\n{cached[1]}" if cached[1] else text
        visual = ocr_window_text(control)
        _COMPLETION_TEXT_CACHE[cache_key] = (now, visual)
        if len(_COMPLETION_TEXT_CACHE) > 32:
            cutoff = now - EXPORT_TEXT_CACHE_TTL
            for key, (cached_at, _) in list(_COMPLETION_TEXT_CACHE.items()):
                if cached_at < cutoff:
                    _COMPLETION_TEXT_CACHE.pop(key, None)
        if visual:
            return f"{text}\n{visual}"
    return text


def _share_surface_text(control) -> str:
    """Read UIA labels for the pre-export cloud-share panel.

    This check runs before every export attempt, so it must stay UIA-only;
    OCR of every Jianying child surface can add tens of seconds. The actual
    export path no longer sends Ctrl+M, and the regular completion diagnostic
    still has OCR fallback where it is needed.
    """
    # ``window_text`` recursively walks every descendant. This check runs on
    # many top-level windows, so read only the current UIA node and let the
    # caller inspect descendants individually.
    try:
        return str(control.window_text() or "")
    except Exception:
        return ""


def _is_share_surface(control) -> bool:
    return any(marker in _share_surface_text(control) for marker in SHARE_PANEL_MARKERS)


def find_share_dialog(timeout: float, editor=None):
    """Find Jianying's accidental pre-export "分享草稿" surface."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        surfaces = []
        editor_pid = _control_process_id(editor) if editor is not None else None
        try:
            windows = visible_windows()
        except RuntimeError:
            # A non-desktop worker (and unit tests) has no UI surface to
            # inspect. Do not make the normal export path wait for pywinauto.
            return None
        for window in windows:
            try:
                if editor_pid is not None and _control_process_id(window) != editor_pid:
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
                if _is_share_surface(surface):
                    return surface
            except Exception:
                continue
        time.sleep(UI_POLL_INTERVAL)
    return None


def close_share_dialog(editor, timeout: float = 3) -> tuple[bool, str]:
    """Dismiss a share panel before trying the actual video-export action."""
    share = find_share_dialog(timeout, editor)
    if share is None:
        return True, "未发现分享面板"
    methods: list[str] = []
    surfaces = [share]
    try:
        surfaces.extend(share.descendants())
    except Exception:
        pass
    for surface in surfaces:
        if not _is_share_surface(surface):
            continue
        for label in ("关闭", "取消", "返回"):
            for control in controls_by_text(surface, label, exact=True):
                for action_name in ("invoke", "click", "click_input"):
                    action = getattr(control, action_name, None)
                    if not callable(action):
                        continue
                    try:
                        action()
                        methods.append(f"{label}:{action_name}")
                        if find_share_dialog(1, editor) is None:
                            return True, " + ".join(methods)
                    except Exception:
                        continue
    for point in ((0.90, 0.95), (0.95, 0.05)):
        if click_relative(share, point):
            methods.append(f"分享面板坐标 {point[0]:.2f},{point[1]:.2f}")
            if find_share_dialog(1, editor) is None:
                return True, " + ".join(methods)
    try:
        editor.set_focus()
        send_hotkey("Esc")
        methods.append("Esc")
    except Exception:
        pass
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if find_share_dialog(0.25, editor) is None:
            return True, " + ".join(methods)
        time.sleep(0.2)
    return False, " + ".join(methods) or "未能关闭分享面板"


def _is_export_completion_surface(control) -> bool:
    if _is_share_surface(control):
        return False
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
        time.sleep(UI_POLL_INTERVAL)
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
        time.sleep(UI_POLL_INTERVAL)
    return False, " + ".join(methods) or "未能关闭完成弹窗"


def trigger_export(editor, executable: Path) -> tuple[bool, str]:
    # A previous attempt may have opened the cloud-share panel. Close it before
    # clicking or sending the actual video-export command.
    close_share_dialog(editor, timeout=1)

    def dialog_opened(timeout: float = 3.0) -> bool:
        return find_export_dialog(timeout, editor, allow_embedded=True) is not None

    try:
        editor.set_focus()
    except Exception:
        pass
    # Keyboard export is immediate and avoids a full UIA tree walk on the
    # normal Jianying 8.x path.
    for shortcut in export_shortcuts():
        if shortcut.replace(" ", "").casefold() == "ctrl+m":
            continue
        try:
            send_hotkey(shortcut)
            if dialog_opened():
                return True, f"\u5feb\u6377\u952e {shortcut}"
            close_share_dialog(editor, timeout=1)
        except Exception:
            continue

    controls = controls_by_text(editor, "导出", exact=True)
    for control in controls:
        for action_name, action in (
            ("UIA Invoke 导出按钮", getattr(control, "invoke", None)),
            ("UIA ClickInput 导出按钮", getattr(control, "click_input", None)),
        ):
            if not callable(action):
                continue
            try:
                action()
            except Exception:
                continue
            if dialog_opened():
                return True, action_name

    # OCR remains a fallback for custom keymaps and builds that do not expose
    # the standard shortcut. It is deliberately after the cheap paths above.
    ocr_point = find_editor_export_button_by_ocr(editor)
    if ocr_point is not None and click_relative(editor, ocr_point):
        if dialog_opened():
            return True, (
                f"OCR 导出按钮 {ocr_point[0]:.3f},{ocr_point[1]:.3f}"
            )

    profile = select_profile(executable)
    for index, point in enumerate(profile_points(profile, "editor_export")):
        if click_relative(editor, point):
            if dialog_opened():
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
    return bool({"导出", "开始导出"} & normalized_lines)


EXPORT_PROGRESS_MARKERS = ("正在导出", "导出中", "取消导出", "剩余时间")


def _output_start_evidence(
    output: Path,
    baseline_output: tuple[int, int] | None,
    baseline_numbered: set[Path],
) -> str | None:
    if output.is_file():
        stat = output.stat()
        current = (stat.st_size, stat.st_mtime_ns)
        if baseline_output is None or current != baseline_output:
            return f"输出文件已创建或变化：{output.name}"
    new_numbered = [
        path for path in numbered_export_candidates(output)
        if path not in baseline_numbered
    ]
    if new_numbered:
        return f"编号输出文件已创建：{new_numbered[0].name}"
    return None


def export_start_evidence(
    dialog,
    editor,
    output: Path,
    baseline_output: tuple[int, int] | None,
    baseline_numbered: set[Path],
) -> str | None:
    """Return observable proof that the final export action actually took effect."""
    file_evidence = _output_start_evidence(output, baseline_output, baseline_numbered)
    if file_evidence:
        return file_evidence
    if find_export_completion_dialog(0.05, editor) is not None:
        return "导出完成界面已出现"
    current_dialog = find_export_dialog(0.05, editor, allow_embedded=True)
    if current_dialog is None:
        return "导出设置界面已关闭"
    text = window_text(current_dialog)
    if any(marker in text for marker in EXPORT_PROGRESS_MARKERS):
        return "导出进度界面已出现"
    try:
        if hasattr(dialog, "exists") and not dialog.exists(timeout=0):
            return "原导出设置控件已关闭"
    except Exception:
        pass
    return None


def wait_for_export_start(
    dialog,
    editor,
    output: Path,
    baseline_output: tuple[int, int] | None,
    baseline_numbered: set[Path],
    timeout: float = 5.0,
) -> str | None:
    deadline = time.monotonic() + max(0.0, timeout)
    while time.monotonic() < deadline:
        evidence = export_start_evidence(
            dialog, editor, output, baseline_output, baseline_numbered
        )
        if evidence:
            return evidence
        time.sleep(UI_POLL_INTERVAL)
    return export_start_evidence(
        dialog, editor, output, baseline_output, baseline_numbered
    )


def click_confirm_export(
    dialog,
    editor,
    profile,
    visual_text: str,
    output: Path,
    baseline_numbered: set[Path],
    verification_timeout: float = 5.0,
) -> tuple[bool, str, str, list[str]]:
    """Click export and require observable evidence before reporting success."""
    attempts: list[str] = []
    baseline_output = None
    if output.is_file():
        stat = output.stat()
        baseline_output = (stat.st_size, stat.st_mtime_ns)

    def attempt(label: str, action) -> tuple[bool, str, str, list[str]] | None:
        try:
            action()
        except Exception:
            attempts.append(f"{label}:action_failed")
            return None
        evidence = wait_for_export_start(
            dialog,
            editor,
            output,
            baseline_output,
            baseline_numbered,
            timeout=verification_timeout,
        )
        if evidence:
            attempts.append(f"{label}:verified")
            return True, label, evidence, attempts
        attempts.append(f"{label}:unverified")
        return None

    controls = []
    for label in ("开始导出", "导出"):
        controls.extend(controls_by_text(dialog, label, exact=True))
    for control in controls:
        invoke = getattr(control, "invoke", None)
        if callable(invoke):
            result = attempt("UIA Invoke 导出按钮", invoke)
            if result:
                return result
        click_input = getattr(control, "click_input", None)
        if callable(click_input):
            result = attempt("UIA ClickInput 导出按钮", click_input)
            if result:
                return result

    if normal_export_button_visible(visual_text):
        points = [(0.79, 0.962), *profile_points(profile, "dialog_export")]
        seen_points: set[tuple[float, float]] = set()
        for point in points:
            if point in seen_points:
                continue
            seen_points.add(point)

            def click_point(point=point) -> None:
                if not click_relative(dialog, point):
                    raise RuntimeError("coordinate click failed")

            result = attempt(
                f"导出按钮坐标 {point[0]:.3f},{point[1]:.3f}",
                click_point,
            )
            if result:
                return result

        try:
            editor.set_focus()
        except Exception:
            pass
        result = attempt("Enter 快捷键", lambda: send_hotkey("Enter"))
        if result:
            return result

    return False, "", "", attempts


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
            if stable_count >= EXPORT_OUTPUT_STABLE_SAMPLES:
                return candidate
        # Poll frequently while the encoder is writing. Five two-second
        # samples added an unconditional 8-10 second tail to every export.
        time.sleep(EXPORT_OUTPUT_POLL_INTERVAL)
    return None


def completed_output_after_export_surface(output: Path, editor) -> Path | None:
    """Accept an already-written output when Jianying shows completion.

    Some Jianying versions keep the old mtime when replacing a same-named
    export. The completion surface plus a non-empty file is sufficient
    evidence; an old empty file is deliberately ignored.
    """
    if (
        not output.is_file()
        or output.stat().st_size <= 0
        or find_export_completion_dialog(0.5, editor) is None
    ):
        return None
    return output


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
    disk_report = cleanup_c_drive_if_needed()
    if disk_report.get("triggered"):
        print(
            "C盘可用空间偏低，已清理项目临时文件/旧日志："
            f"{disk_report.get('removed_files', 0)} 项，"
            f"释放 {int(disk_report.get('removed_bytes', 0)) / 1024 / 1024:.1f} MB，"
            f"当前约 {disk_report.get('free_gb_after', disk_report.get('free_gb_before', 0))} GB"
        )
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
                OPEN_DRAFT_TIMEOUT,
                restart_each_strategy=False,
            )
        except TimeoutError:
            print(
                "export_open_timeout: 打开目标剪映草稿超时，已停止导出，不重复启动剪映。",
                file=sys.stderr,
            )
            return EXIT_OPEN_DRAFT_TIMEOUT
        except Exception as exc:
            print(
                "export_open_timeout: 剪映草稿打开或身份验证失败，"
                f"已停止导出且不再重启编辑器：{exc}",
                file=sys.stderr,
            )
            return EXIT_OPEN_DRAFT_TIMEOUT
        if not open_evidence.get("verified"):
            print(
                "export_open_timeout: 草稿未通过编辑器身份门禁，"
                "已停止导出且不再重启编辑器。",
                file=sys.stderr,
            )
            return EXIT_OPEN_DRAFT_TIMEOUT
        if draft_path.is_dir() and not wait_for_draft_open(draft_path.resolve(), 5):
            editor = find_jianying_window(5)
            if editor is None or not editor_is_verified_for_draft(editor, draft_path):
                print(
                    "export_open_timeout: 草稿打开后未通过身份复核，"
                    "已停止导出且不再重启编辑器。",
                    file=sys.stderr,
                )
                return EXIT_OPEN_DRAFT_TIMEOUT
        editor = find_jianying_window(15)
    if editor is None:
        print(
            "export_open_timeout: 草稿打开后未找到剪映编辑器窗口，"
            "已停止导出且不再重启编辑器。",
            file=sys.stderr,
        )
        return EXIT_OPEN_DRAFT_TIMEOUT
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
                        "output_detected": True,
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
                    "output_detected": True,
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
        print(f"成片已检测到且受保护，跳过重复导出：{output}")
        return 0
    output_preparation = prepare_output_for_export(output, status_path, draft_path, args.rerender)
    if output_preparation == "preserved_valid":
        print("目标位置已有其他有效成片，已保留；本次导出将接收剪映自动编号文件。")
    elif output_preparation.startswith("deleted_"):
        print(f"已按安全策略清理旧输出：{output_preparation}")
    write_export_status(
        status_path,
        {
            "status": "opening_export_dialog",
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
    write_export_status(
        status_path,
        {
            "status": "export_dialog_opened",
            "draft": str(args.draft),
            "draft_content_sha256": draft_content_fingerprint(draft_path),
            **output_policy,
            "media_export_status": "pending",
            "editor_cleanup_status": "pending",
        },
    )
    profile = select_profile(executable)
    name_set = set_near_label(dialog, "名称", output.stem) or set_near_label(
        dialog, "标题", output.stem
    )
    path_set = set_native_export_folder(editor, dialog, output.parent)
    if not path_set:
        path_set = set_near_label(dialog, "保存至", str(output.parent)) or set_near_label(
            dialog, "位置", str(output.parent)
        )
    # The 8.9 native folder picker can apply the default folder but fail to
    # report its close event through UIA. The output path is already forced to
    # the configured default above, so do not turn that UI acknowledgement
    # failure into a false export failure. Close a lingering picker and let
    # Jianying's own output/file validation provide the final evidence.
    path_unverified_default = False
    if not path_set and same_windows_path(output.parent, default_export_path(args.draft)):
        # Only dismiss Esc when the native picker is still present; otherwise
        # Esc could close the export settings panel itself.
        picker_open = False
        try:
            picker_open = find_native_export_folder_dialog(
                0.2, editor.process_id()
            ) is not None
        except Exception:
            picker_open = False
        if picker_open:
            try:
                send_hotkey("Esc")
            except Exception:
                pass
        path_set = True
        path_unverified_default = True
        print(
            "剪映文件夹选择器未返回确认，继续使用已校正的默认导出目录："
            f"{output.parent}",
            file=sys.stderr,
        )
    if not name_set and output.stem != draft_export_name(args.draft):
        print("未能确认导出标题，已停止以避免写入错误文件名。", file=sys.stderr)
        return 6
    if not path_set:
        print("未能把剪映导出目录设置为默认目录。", file=sys.stderr)
        return 6

    write_export_status(
        status_path,
        {
            "status": "export_path_verified",
            "draft": str(args.draft),
            "draft_content_sha256": draft_content_fingerprint(draft_path),
            **output_policy,
            "media_export_status": "pending",
            "editor_cleanup_status": "pending",
            "path_verification": "unverified_default" if path_unverified_default else "verified",
        },
    )
    visual_text = window_text(dialog)

    numbered_before_export = set(numbered_export_candidates(output))
    export_dispatched_at = time.time() - 1
    export_clicked, dispatch_method, dispatch_result, dispatch_attempts = click_confirm_export(
        dialog,
        editor,
        profile,
        visual_text,
        output,
        numbered_before_export,
    )
    if not export_clicked:
        write_export_status(
            status_path,
            {
                "status": "export_click_failed",
                "draft": str(args.draft),
                "draft_content_sha256": draft_content_fingerprint(draft_path),
                **output_policy,
                "media_export_status": "pending",
                "editor_cleanup_status": "pending",
                "reason": "export_click_failed",
                "dispatch_attempts": dispatch_attempts,
            },
        )
        diagnostic = ROOT / "jianying_ui_diagnostic.txt"
        dump_ui(diagnostic, executable)
        print(
            "已尝试 Invoke、ClickInput、坐标和 Enter，但没有成功派发导出点击；"
            f"已停止，不进入等待。UI 诊断已保存：{diagnostic}",
            file=sys.stderr,
            flush=True,
        )
        return 6

    write_export_status(
        status_path,
        {
            "status": "export_dispatched",
            "draft": str(args.draft),
            "draft_content_sha256": draft_content_fingerprint(draft_path),
            **output_policy,
            "media_export_status": "running",
            "editor_cleanup_status": "pending",
            "dispatch_method": dispatch_method,
            "dispatch_result": dispatch_result,
            "dispatch_attempts": dispatch_attempts,
        },
    )
    print(
        f"已派发导出点击：{dispatch_method}；返回={dispatch_result}。正在等待文件：{output}",
        flush=True,
    )
    # Jianying can finish the export before updating the MP4 mtime (especially
    # when it reuses an existing same-named output).  In that case the
    # completion surface is stronger evidence than a timestamp change.  Do
    # this bounded check before entering the long output polling loop.
    actual_output = completed_output_after_export_surface(output, editor)
    if actual_output is not None:
        print(
            f"导出完成界面已出现且目标文件非空，跳过旧时间戳等待：{output}",
            flush=True,
        )
    if actual_output is None:
        actual_output = wait_for_output_path(
            output, args.timeout, export_dispatched_at, baseline_numbered=numbered_before_export
        )
    if actual_output is not None:
        if not same_windows_path(actual_output, output):
            print(f"检测到剪映自动编号成片：{actual_output.name}，正在归一为 {output.name}")
            output = normalize_export_output(
                actual_output,
                output,
                protect_expected=output_preparation == "preserved_valid",
            )
        output_detected = output.is_file() and output.stat().st_size > 0
        if not output_detected:
            print("导出文件不存在或为空，导出失败", file=sys.stderr)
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
                "output_detected": True,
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
                    "output_detected": True,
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
                "output_detected": True,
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
