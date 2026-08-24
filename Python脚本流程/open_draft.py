"""启动剪映并打开指定本地草稿，兼容多个 Windows 剪映版本。"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from jianying_lock import JianyingLockTimeout, JianyingProcessLock

from jianying_compat import (
    USER_DATA,
    discover_jianying,
    draft_health,
    draft_identity,
    jianying_launch_command,
    jianying_bootstrap_command,
    newest_first,
    pin_draft_on_home,
    profile_points,
    relative_point,
    restore_home_pin,
    select_profile,
    sync_draft_index,
    version_tuple,
    wait_for_draft_open,
)
from live_clip_agent.jianying_subagent import JianyingStrategyMemory, Strategy, run_strategies


DEFAULT_DRAFT_ROOT = Path(
    os.environ.get(
        "JIANYING_DRAFT_ROOT",
        USER_DATA / "Projects/com.lveditor.draft",
    )
)
MIN_JIANYING_WINDOW_WIDTH = 480
MIN_JIANYING_WINDOW_HEIGHT = 360
OPEN_DRAFT_STRATEGY_ACTION = "open_draft_v3"
JIANYING_8_HOME_READY_TIMEOUT = max(
    30, int(os.environ.get("LIVE_CLIP_JIANYING_HOME_READY_TIMEOUT", "90"))
)
JIANYING_8_HOME_MIN_VISIBLE_SECONDS = max(
    10.0, float(os.environ.get("LIVE_CLIP_JIANYING_HOME_MIN_VISIBLE_SECONDS", "30"))
)
JIANYING_8_EDITOR_READY_TIMEOUT = max(
    30, int(os.environ.get("LIVE_CLIP_JIANYING_EDITOR_READY_TIMEOUT", "90"))
)
JIANYING_8_CARD_OPEN_TIMEOUT = max(
    20, int(os.environ.get("LIVE_CLIP_JIANYING_CARD_OPEN_TIMEOUT", "60"))
)
JIANYING_8_HOME_CLICK_TRANSITION_TIMEOUT = max(
    5, int(os.environ.get("LIVE_CLIP_JIANYING_HOME_CLICK_TRANSITION_TIMEOUT", "12"))
)
JIANYING_PROCESS_EXIT_TIMEOUT = max(
    10, int(os.environ.get("LIVE_CLIP_JIANYING_PROCESS_EXIT_TIMEOUT", "20"))
)
JIANYING_RESTART_SETTLE_SECONDS = max(
    1.0, float(os.environ.get("LIVE_CLIP_JIANYING_RESTART_SETTLE_SECONDS", "3"))
)
HOME_UI_MARKERS = (
    "本地草稿",
    "云草稿",
    "开始创作",
    "我的草稿",
    "最近使用",
    "Local drafts",
    "Cloud drafts",
    "New project",
)
HOME_POPUP_RULES = {
    "update": ("发现新版本", "版本更新", "立即更新", "Update available"),
    "login": ("扫码登录", "手机号登录", "登录后即可", "Sign in with"),
    "onboarding": ("新手引导", "跳过引导", "我知道了", "Quick tour"),
    "network": ("页面加载失败", "网络异常", "无法连接网络", "Page failed to load"),
    "recovery": ("异常退出", "恢复草稿", "草稿恢复", "Recover project"),
}
SAFE_HOME_DISMISS_LABELS = (
    "稍后",
    "稍后更新",
    "暂不更新",
    "以后再说",
    "下次再说",
    "跳过",
    "跳过引导",
    "取消",
    "关闭",
    "我知道了",
    "知道了",
    "Later",
    "Not now",
    "Skip",
    "Cancel",
    "Close",
)
SAFE_ESCAPE_POPUP_CATEGORIES = frozenset({"update", "login", "onboarding"})
_HOME_OCR_ENGINE = None


def resolve_draft(value: str) -> tuple[str, Path]:
    path = Path(value).expanduser()
    draft_path = path.resolve() if path.is_dir() else DEFAULT_DRAFT_ROOT / value
    if not (draft_path / "draft_content.json").is_file():
        raise FileNotFoundError(f"未找到有效剪映草稿：{draft_path}")
    return draft_path.name, draft_path.resolve()


def desktop():
    from pywinauto import Desktop

    return Desktop(backend="uia")


def find_jianying_window(timeout: int):
    from pywinauto import Desktop

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        candidates = []
        for native in Desktop(backend="win32").windows(visible_only=True):
            title = native.window_text() or ""
            rect = native.rectangle()
            try:
                minimized = bool(native.is_minimized())
            except Exception:
                minimized = (
                    int(getattr(rect, "left", 0)) <= -30000
                    or int(getattr(rect, "top", 0)) <= -30000
                )
            if (
                ("剪映" in title or "Jianying" in title or "CapCut" in title)
                and (
                    minimized
                    or (
                        rect.width() >= MIN_JIANYING_WINDOW_WIDTH
                        and rect.height() >= MIN_JIANYING_WINDOW_HEIGHT
                    )
                )
            ):
                try:
                    attached = desktop().window(handle=native.handle)
                except Exception:
                    attached = native
                candidates.append((title, attached, minimized))
        if candidates:
            def rank(item):
                title, window, minimized = item
                normalized = title.casefold()
                title_score = (
                    4 if "剪映专业版" in title
                    else 3 if "剪映" in title
                    else 2 if "capcut" in normalized
                    else 1
                )
                return (
                    title_score,
                    0 if minimized else 1,
                    window.rectangle().width() * window.rectangle().height(),
                )

            return max(candidates, key=rank)[1]
        time.sleep(0.5)
    return None


def editor_surface_evidence(window) -> dict[str, object]:
    """识别进入编辑器后的 Qt/Flutter 子表面；首页通常不暴露这些子窗口。"""
    surfaces = []
    host_surfaces = []
    editor_labels = []
    top_level_surface = ""
    home_ui_detected = False
    try:
        root_info = getattr(window, "element_info", None)
        if root_info is not None:
            top_level_surface = " ".join(
                str(value or "")
                for value in (
                    getattr(root_info, "class_name", ""),
                    getattr(root_info, "control_type", ""),
                    getattr(root_info, "automation_id", ""),
                    window.window_text(),
                )
            ).strip()
            home_ui_detected = "HOMEWINDOW" in top_level_surface.upper()
        controls = list(window.descendants())
        if getattr(window, "element_info", None) is not None:
            controls.insert(0, window)
        for control in controls:
            info = control.element_info
            label = " ".join(
                str(value or "")
                for value in (
                    getattr(info, "class_name", ""),
                    getattr(info, "control_type", ""),
                    control.window_text(),
                )
            )
            upper = label.upper()
            normalized_text = (control.window_text() or "").strip()
            if normalized_text in {"导出", "Export"}:
                editor_labels.append(normalized_text)
            if "FLUTTERVIEW" in upper or "QQUICK" in upper:
                surfaces.append(label.strip())
                continue
            rect = control.rectangle()
            if (
                ("QT" in upper and "QWINDOW" in upper)
                and rect.width() >= 700 and rect.height() >= 500
            ):
                surfaces.append(label.strip())
            elif (
                "VEBROWSERWIDGET" in upper
                and rect.width() >= 700 and rect.height() >= 500
            ):
                host_surfaces.append(label.strip())
    except Exception:
        pass
    if not editor_labels:
        try:
            from auto_exporter import ocr_window_text

            visual_text = ocr_window_text(window)
            editor_labels.extend(
                marker for marker in ("导出", "Export") if marker in visual_text
            )
        except Exception:
            pass
    return {
        "editor_surfaces": surfaces,
        "editor_surface_count": len(surfaces),
        "host_surfaces": host_surfaces,
        "host_surface_count": len(host_surfaces),
        "editor_labels": editor_labels,
        "top_level_surface": top_level_surface,
        "home_ui_detected": home_ui_detected,
        # Jianying 8.9's home page itself owns a QQuickWindow child.  It is
        # only editor evidence after the top-level HomeWindow has gone away.
        "editor_ui_verified": bool(editor_labels or surfaces) and not home_ui_detected,
    }


def wait_for_editor(
    draft_path: Path,
    timeout: int,
    since: float,
    *,
    mismatch_grace_seconds: float | None = None,
    home_no_transition_seconds: float | None = None,
) -> dict[str, object]:
    deadline = time.monotonic() + timeout
    last_evidence: dict[str, object] | None = None
    unverified_editor_since: float | None = None
    home_still_visible_since: float | None = None
    while time.monotonic() < deadline:
        window = find_jianying_window(2)
        if window is not None:
            evidence = editor_surface_evidence(window)
            lock_verified = wait_for_draft_open(draft_path, 1, since)
            activity_files = (
                "draft_content.json",
                "draft.extra",
                "template-2.tmp",
                "draft_meta_info.json",
                "attachment_editing.json",
                "attachment_pc_common.json",
            )
            draft_activity = any(
                (draft_path / name).is_file()
                and (draft_path / name).stat().st_mtime >= since
                for name in activity_files
            )
            evidence.update(
                {
                    "lock_verified": lock_verified,
                    "draft_activity_verified": draft_activity,
                    "identity": draft_identity(draft_path),
                }
            )
            # A VEBrowserWidget only proves that Jianying's host exists; the
            # white/crashed host exposes the same surface.  Without a fresh
            # draft lock, require real editor UI evidence such as Export.
            evidence["verified"] = bool(
                lock_verified
                or (
                    evidence["identity"]["index_consistent"]
                    and evidence["editor_ui_verified"]
                    and draft_activity
                )
            )
            last_evidence = evidence
            if evidence["verified"]:
                return evidence
            if home_no_transition_seconds is not None and evidence.get(
                "home_ui_detected"
            ):
                now = time.monotonic()
                if home_still_visible_since is None:
                    home_still_visible_since = now
                elif now - home_still_visible_since >= home_no_transition_seconds:
                    evidence["reason"] = "home_click_no_transition"
                    return evidence
            else:
                home_still_visible_since = None
            if (
                mismatch_grace_seconds is not None
                and evidence["editor_ui_verified"]
                and not lock_verified
                and not draft_activity
            ):
                now = time.monotonic()
                if unverified_editor_since is None:
                    unverified_editor_since = now
                elif now - unverified_editor_since >= mismatch_grace_seconds:
                    evidence["reason"] = "editor_identity_mismatch"
                    return evidence
            else:
                unverified_editor_since = None
        time.sleep(0.5)
    if last_evidence is not None:
        last_evidence["verified"] = False
        return last_evidence
    return {"verified": False, "identity": draft_identity(draft_path)}


def click_uia_draft(window, draft_name: str) -> bool:
    try:
        matches = window.descendants(title=draft_name)
        if not matches:
            matches = [
                control
                for control in window.descendants()
                if draft_name in (control.window_text() or "")
            ]
        if matches:
            matches[0].double_click_input()
            return True
    except Exception:
        pass
    return False


def _normalized_draft_label(value: object) -> str:
    return re.sub(r"[\s_\-]+", "", str(value or "")).casefold()


def _control_center_relative(window, control) -> tuple[float, float] | None:
    try:
        outer = window.rectangle()
        rect = control.rectangle()
        if outer.width() <= 0 or outer.height() <= 0 or rect.width() <= 0 or rect.height() <= 0:
            return None
        x = ((rect.left + rect.right) / 2 - outer.left) / outer.width()
        y = ((rect.top + rect.bottom) / 2 - outer.top) / outer.height()
        if 0.08 <= x <= 0.98 and 0.15 <= y <= 0.92:
            return float(x), float(y)
    except Exception:
        pass
    return None


def find_named_draft_card_points(window, draft_name: str) -> list[tuple[float, float]]:
    """Locate a home card from its visible title before using layout coordinates."""
    global _HOME_OCR_ENGINE
    target = _normalized_draft_label(draft_name)
    if not target:
        return []
    candidates: list[tuple[int, float, float, tuple[float, float]]] = []
    try:
        for control in window.descendants():
            label = _normalized_draft_label(control.window_text())
            if not label or (label != target and target not in label):
                continue
            point = _control_center_relative(window, control)
            if point is None:
                continue
            exact = int(label == target)
            # Draft cards occupy the content area. Prefer exact labels, then
            # the first row/left-most match created by pin_draft_on_home.
            candidates.append((exact, -point[1], -point[0], point))
    except Exception:
        pass
    if candidates:
        return [max(candidates, key=lambda item: item[:3])[3]]

    try:
        import numpy as np
        from rapidocr_onnxruntime import RapidOCR

        image = window.capture_as_image()
        width, height = image.size
        if width <= 0 or height <= 0:
            return []
        scale = 1.0
        if width > 1600:
            scale = 1600 / width
            image = image.resize((1600, max(1, int(height * scale))))
        if _HOME_OCR_ENGINE is None:
            _HOME_OCR_ENGINE = RapidOCR()
        rows, _ = _HOME_OCR_ENGINE(np.asarray(image))
        for row in rows or []:
            if not isinstance(row, (list, tuple)) or len(row) < 2:
                continue
            label = _normalized_draft_label(row[1])
            if not label or (label != target and target not in label):
                continue
            try:
                xs = [float(point[0]) for point in row[0]]
                ys = [float(point[1]) for point in row[0]]
                point = (
                    ((min(xs) + max(xs)) / 2) / image.width,
                    ((min(ys) + max(ys)) / 2) / (height * scale),
                )
                confidence = float(row[2]) if len(row) > 2 else 0.0
            except (TypeError, ValueError, IndexError):
                continue
            if not (0.08 <= point[0] <= 0.98 and 0.15 <= point[1] <= 0.92):
                continue
            candidates.append((int(label == target), confidence, -point[0], point))
    except Exception:
        return []
    return [max(candidates, key=lambda item: item[:3])[3]] if candidates else []


def click_draft_point(window, point: tuple[float, float]) -> bool:
    try:
        rect = window.rectangle()
        x, y = relative_point(rect, point)
        window.click_input(coords=(x - rect.left, y - rect.top), double=True)
        return True
    except Exception:
        return False


def click_latest_draft(window, executable: Path, draft_path: Path) -> bool:
    try:
        from jianying_compat import read_json

        root = read_json(draft_path.parent / "root_meta_info.json")
        stores = [row for row in root.get("all_draft_store", []) if isinstance(row, dict)]
        first_path = (
            str(stores[0].get("draft_fold_path", "")).replace("\\", "/").rstrip("/")
            if stores
            else ""
        )
        target_path = draft_path.resolve().as_posix().rstrip("/")
        if first_path.casefold() != target_path.casefold():
            return False
    except (OSError, ValueError, IndexError, TypeError):
        drafts = [item for item in DEFAULT_DRAFT_ROOT.iterdir() if item.is_dir()]
        ordered = newest_first(drafts)
        if not ordered or ordered[0].resolve() != draft_path.resolve():
            return False
    return click_first_draft(window, executable)


def click_first_draft(window, executable: Path, point=None) -> bool:
    profile = select_profile(executable)
    return click_draft_point(window, point or profile.home_latest_draft)


def _jianying_process_ids() -> list[int]:
    try:
        result = subprocess.run(
            ["tasklist", "/fi", "imagename eq JianyingPro.exe", "/fo", "csv", "/nh"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except (OSError, subprocess.SubprocessError):
        return []
    process_ids: list[int] = []
    for line in result.stdout.splitlines():
        match = re.match(r'^"?JianyingPro\.exe"?,"?(\d+)"?', line.strip(), re.I)
        if match:
            process_ids.append(int(match.group(1)))
    return process_ids


def _wait_for_jianying_exit(timeout: float) -> list[int]:
    deadline = time.monotonic() + max(1.0, timeout)
    remaining = _jianying_process_ids()
    while remaining and time.monotonic() < deadline:
        time.sleep(0.25)
        remaining = _jianying_process_ids()
    return remaining


def _restart_jianying() -> None:
    # The dispatcher and editor form a process tree. Killing by image without
    # /t can leave the original src1 process alive, so later launches inherit
    # stale GPU flags and invalidate compatibility tests.
    subprocess.run(
        ["taskkill", "/f", "/t", "/im", "JianyingPro.exe"], capture_output=True
    )
    remaining = _wait_for_jianying_exit(JIANYING_PROCESS_EXIT_TIMEOUT)
    if remaining:
        # A late child process can appear while the first tree is exiting.
        # Kill once more, then refuse to launch another home shell if it still
        # survives; overlapping Jianying trees are what poison long batches.
        subprocess.run(
            ["taskkill", "/f", "/t", "/im", "JianyingPro.exe"],
            capture_output=True,
        )
        remaining = _wait_for_jianying_exit(5)
    if remaining:
        raise RuntimeError(
            "剪映旧进程未完全退出，已停止重启以避免批量任务状态叠加："
            + ",".join(map(str, remaining))
        )
    time.sleep(JIANYING_RESTART_SETTLE_SECONDS)


def _image_values(image) -> tuple[int, ...]:
    flattened = getattr(image, "get_flattened_data", None)
    values = flattened() if callable(flattened) else image.getdata()
    return tuple(int(value) for value in values)


def _window_is_blank(window) -> bool:
    """Detect the 8.9 white host produced when src3 is used before bootstrap."""
    try:
        image = window.capture_as_image().convert("L").resize((64, 64))
        values = _image_values(image)
        mean = sum(values) / len(values)
        dark_ratio = sum(value < 235 for value in values) / len(values)
        # The broken 8.9 host is virtually all white. A splash screen and the
        # dark home UI are both valid initialization progress.
        return mean > 245 and dark_ratio < 0.02
    except Exception:
        return False


def _window_descriptor(window) -> str:
    try:
        info = window.element_info
        return " ".join(
            str(value or "")
            for value in (
                getattr(info, "class_name", ""),
                getattr(info, "control_type", ""),
                getattr(info, "automation_id", ""),
                window.window_text(),
            )
        ).strip()
    except Exception:
        try:
            return str(window.window_text() or "").strip()
        except Exception:
            return ""


def _restore_home_window(window) -> bool:
    """Restore a minimized/off-screen Jianying window before any readiness probe."""
    try:
        minimized = bool(window.is_minimized())
    except Exception:
        try:
            rect = window.rectangle()
            minimized = rect.left <= -30000 or rect.top <= -30000
        except Exception:
            minimized = False
    if minimized:
        try:
            window.restore()
        except Exception:
            try:
                import ctypes

                ctypes.windll.user32.ShowWindow(int(window.handle), 9)  # SW_RESTORE
            except Exception:
                return False
        time.sleep(0.5)
    try:
        rect = window.rectangle()
        if (
            rect.left <= -30000
            or rect.top <= -30000
            or rect.width() < MIN_JIANYING_WINDOW_WIDTH
            or rect.height() < MIN_JIANYING_WINDOW_HEIGHT
        ):
            return False
        window.set_focus()
        return True
    except Exception:
        return False


def _visible_control_text(window) -> list[str]:
    texts: list[str] = []
    try:
        controls = [window, *list(window.descendants())[:300]]
    except Exception:
        controls = [window]
    for control in controls:
        try:
            text = str(control.window_text() or "").strip()
        except Exception:
            continue
        if text and text not in texts:
            texts.append(text)
    return texts


def _same_process_surfaces(window) -> list[object]:
    surfaces: list[object] = [window]
    try:
        process_id = int(window.process_id())
    except Exception:
        return surfaces
    try:
        root_handle = getattr(window, "handle", None)
        for candidate in desktop().windows(visible_only=True):
            if int(candidate.process_id()) != process_id:
                continue
            if root_handle is not None and getattr(candidate, "handle", None) == root_handle:
                continue
            surfaces.append(candidate)
    except Exception:
        pass
    return surfaces


def _rendered_home_surface(window, card_point: tuple[float, float] | None) -> bool:
    """Require meaningful pixels in both the home window and draft-card area."""
    try:
        image = window.capture_as_image().convert("L")
        width, height = image.size
        if width < MIN_JIANYING_WINDOW_WIDTH or height < MIN_JIANYING_WINDOW_HEIGHT:
            return False

        def informative(sample) -> bool:
            values = sorted(_image_values(sample.resize((64, 64))))
            if not values:
                return False
            low = values[len(values) // 10]
            high = values[(len(values) * 9) // 10]
            buckets = len({value // 16 for value in values})
            return high - low >= 18 and buckets >= 4

        if not informative(image):
            return False
        if card_point is None:
            return True
        center_x = int(width * card_point[0])
        center_y = int(height * card_point[1])
        radius_x = max(40, int(width * 0.10))
        radius_y = max(30, int(height * 0.08))
        card = image.crop(
            (
                max(0, center_x - radius_x),
                max(0, center_y - radius_y),
                min(width, center_x + radius_x),
                min(height, center_y + radius_y),
            )
        )
        return informative(card)
    except Exception:
        return False


def home_readiness_evidence(
    window, card_point: tuple[float, float] | None = None
) -> dict[str, object]:
    descriptor = _window_descriptor(window)
    upper_descriptor = descriptor.upper()
    home_ui_detected = (
        "HOMEWINDOW" in upper_descriptor or "HOMEPAGE" in upper_descriptor
    )
    surfaces = _same_process_surfaces(window)
    texts: list[str] = []
    for surface in surfaces:
        for text in _visible_control_text(surface):
            if text not in texts:
                texts.append(text)
    combined_text = "\n".join(texts)
    home_markers = [marker for marker in HOME_UI_MARKERS if marker in combined_text]
    rendered = _rendered_home_surface(window, card_point)
    visual_text = ""
    if not home_markers or not rendered:
        try:
            from auto_exporter import ocr_window_text

            visual_text = str(ocr_window_text(window) or "")
        except Exception:
            visual_text = ""
        if not home_markers:
            home_markers = [marker for marker in HOME_UI_MARKERS if marker in visual_text]
    popup_text = f"{combined_text}\n{visual_text}"
    blocking_popups = [
        category
        for category, markers in HOME_POPUP_RULES.items()
        if any(marker in popup_text for marker in markers)
    ]
    return {
        "descriptor": descriptor,
        "additional_surfaces": [
            _window_descriptor(surface) for surface in surfaces[1:]
        ],
        "home_ui_detected": home_ui_detected,
        "home_markers": home_markers,
        "surface_rendered": rendered,
        "blocking_popups": blocking_popups,
        "ready": bool(
            home_ui_detected
            and not blocking_popups
            and (home_markers or rendered)
        ),
    }


def dismiss_known_home_popups(window, evidence: dict[str, object]) -> list[str]:
    """Dismiss only recognized, non-destructive home popups."""
    categories = {
        str(item) for item in evidence.get("blocking_popups", []) if str(item)
    }
    # Recovery and network-error prompts carry user data or need an explicit
    # retry decision. Keep them visible and report them instead of guessing.
    if not categories or not categories <= SAFE_ESCAPE_POPUP_CATEGORIES:
        return []
    surfaces = _same_process_surfaces(window)
    safe_labels = {label.casefold() for label in SAFE_HOME_DISMISS_LABELS}
    for surface in surfaces:
        try:
            controls = [surface, *list(surface.descendants())[:300]]
        except Exception:
            controls = [surface]
        for control in controls:
            try:
                label = str(control.window_text() or "").strip()
            except Exception:
                continue
            if label.casefold() not in safe_labels:
                continue
            try:
                control.click_input()
                return [f"button:{label}"]
            except Exception:
                continue
    if categories <= SAFE_ESCAPE_POPUP_CATEGORIES:
        try:
            from pywinauto.keyboard import send_keys

            window.set_focus()
            send_keys("{ESC}")
            return ["keyboard:ESC"]
        except Exception:
            pass
    return []


def wait_for_jianying_home_ready(
    timeout: int,
    *,
    card_point: tuple[float, float] | None = None,
    minimum_visible_seconds: float = JIANYING_8_HOME_MIN_VISIBLE_SECONDS,
    diagnostics: dict[str, object] | None = None,
):
    """Wait until Jianying's home shell is visible, rendered and unobstructed."""
    deadline = time.monotonic() + max(5, timeout)
    first_visible_at = 0.0
    dismissed: list[str] = []
    last_evidence: dict[str, object] = {"reason": "window_not_found"}
    while time.monotonic() < deadline:
        window = find_jianying_window(2)
        now = time.monotonic()
        if window is None:
            first_visible_at = 0.0
            last_evidence = {"reason": "window_not_found"}
            time.sleep(0.5)
            continue
        if not _restore_home_window(window):
            first_visible_at = 0.0
            last_evidence = {"reason": "window_not_interactable"}
            time.sleep(0.5)
            continue
        if first_visible_at <= 0:
            first_visible_at = now
        if now - first_visible_at < minimum_visible_seconds:
            last_evidence = {
                "reason": "minimum_visible_period",
                "visible_seconds": max(0.0, now - first_visible_at),
            }
            time.sleep(1)
            continue
        last_evidence = home_readiness_evidence(window, card_point)
        blockers = list(last_evidence.get("blocking_popups", []))
        if blockers:
            actions = dismiss_known_home_popups(window, last_evidence)
            if actions:
                dismissed.extend(actions)
                first_visible_at = time.monotonic()
                last_evidence["dismissed_popups"] = list(dismissed)
                time.sleep(1)
                continue
            last_evidence["reason"] = "blocking_home_popup"
        elif last_evidence.get("ready"):
            last_evidence["reason"] = "home_ready"
            last_evidence["dismissed_popups"] = list(dismissed)
            if diagnostics is not None:
                diagnostics.clear()
                diagnostics.update(last_evidence)
            return window
        else:
            last_evidence["reason"] = "home_surface_not_ready"
        time.sleep(1)
    last_evidence["dismissed_popups"] = list(dismissed)
    if diagnostics is not None:
        diagnostics.clear()
        diagnostics.update(last_evidence)
    return None


def ensure_jianying_bootstrapped(executable: Path, timeout: int = 30) -> None:
    window = find_jianying_window(2)
    if window is not None and not _window_is_blank(window):
        return
    _restart_jianying()
    environment = os.environ.copy()
    subprocess.Popen(
        jianying_bootstrap_command(executable), cwd=str(executable.parent), env=environment
    )
    # 8.9 cold-starts its CEF home process slowly on some dual-GPU systems.
    # Keep Qt's renderer untouched: forcing QML software mode fixes the home
    # shell but can leave the actual timeline editor blank.
    deadline = time.monotonic() + max(70, timeout)
    stable_since = 0.0
    while time.monotonic() < deadline:
        window = find_jianying_window(2)
        if window is not None and not _window_is_blank(window):
            if stable_since <= 0:
                stable_since = time.monotonic()
            if time.monotonic() - stable_since >= 5:
                return
        else:
            stable_since = 0.0
        time.sleep(1)
    raise TimeoutError("剪映 8.9 冷启动首页未完成，仍停留在白色宿主窗口")


def open_draft(
    draft_name: str,
    draft_path: Path,
    executable: Path,
    timeout: int,
    *,
    restart_each_strategy: bool = False,
) -> tuple[str, dict[str, object]]:
    # A verified editor is cheaper and safer to reuse than rebuilding the 8.x
    # home shell.  The verifier checks the PID, process creation time, draft
    # fingerprint and real editor surface, so a different/stale project never
    # takes this fast path.
    if not restart_each_strategy:
        try:
            from auto_exporter import editor_is_verified_for_draft

            current_editor = find_jianying_window(1)
            if current_editor is not None and editor_is_verified_for_draft(
                current_editor, draft_path
            ):
                try:
                    current_editor.set_focus()
                except Exception:
                    pass
                return "reused_editor", {
                    "verified": True,
                    "reused_editor": True,
                    "draft": str(draft_path.resolve()),
                }
        except Exception:
            # Reuse is an optimization.  Any missing marker/UI evidence falls
            # through to the existing pinned-home strategies.
            pass
    index_result = sync_draft_index(draft_path)
    health = draft_health(draft_path)
    memory = JianyingStrategyMemory(executable)
    deadline = time.monotonic() + max(5, timeout)
    jianying_8 = version_tuple(executable)[:1] == (8,)
    profile = select_profile(executable)
    home_card_points = profile_points(profile, "home_latest_draft")
    if not jianying_8:
        ensure_jianying_bootstrapped(executable, min(30, max(10, timeout // 2)))
    strategies = [
        *([] if jianying_8 else [
            Strategy(
                "official_draft_path",
                "process_args",
                {"draft_from": "0", "draft_type": "0", "open_timestamp": True},
                "builtin",
                20,
            ),
            Strategy("uia_draft_card", "uia", {}, "builtin", 10),
        ]),
        *(
            [
                Strategy(
                    "pinned_home_cards",
                    "pinned_home_candidates",
                    {"points": home_card_points},
                    "builtin",
                    15,
                )
            ]
            if jianying_8
            else [
                Strategy(
                    f"pinned_home_card_{index}",
                    "pinned_home",
                    {"point": point},
                    "builtin",
                    15 - index,
                )
                for index, point in enumerate(home_card_points)
            ]
        ),
        Strategy("latest_card_profile", "relative_profile", {}, "builtin", 0),
    ]

    def execute(strategy: Strategy) -> dict[str, object]:
        remaining = int(deadline - time.monotonic())
        if remaining <= 0:
            return {"verified": False, "reason": "open_budget_exhausted"}
        strategy_budget = max(5, min(120 if jianying_8 else 20, remaining))
        # Do not destroy a healthy editor before every fallback strategy.
        # Jianying can route a new launch request to its existing main process;
        # repeated hard restarts consumed the whole open budget and discarded
        # useful editor state.
        if restart_each_strategy:
            _restart_jianying()
        attempt_started = time.time() - 1
        pin_snapshot = None
        try:
            if strategy.kind == "process_args":
                command = jianying_launch_command(
                    executable,
                    f"--draft_path={draft_path.as_posix()}",
                    f"--draft_from={strategy.params.get('draft_from', '0')}",
                    f"--draft_type={strategy.params.get('draft_type', '0')}",
                    f"--open_timestamp={int(time.time() * 1000)}",
                )
                subprocess.Popen(command, cwd=str(executable.parent))
            else:
                if jianying_8 and strategy.kind in {
                    "pinned_home_candidates",
                    "relative_profile",
                }:
                    # 8.9 reads the card order only while constructing the home
                    # shell. Pinning after startup leaves the stale first card
                    # visible and can open a different project. Stop first so
                    # shutdown cannot overwrite the freshly pinned root index.
                    _restart_jianying()
                    pin_snapshot = pin_draft_on_home(draft_path)
                    subprocess.Popen(
                        jianying_bootstrap_command(executable),
                        cwd=str(executable.parent),
                    )
                    remaining = max(1, int(deadline - time.monotonic()))
                    home_budget = max(
                        5,
                        min(
                            JIANYING_8_HOME_READY_TIMEOUT,
                            max(5, remaining - JIANYING_8_EDITOR_READY_TIMEOUT),
                        ),
                    )
                    print(
                        "剪映 8.9：首页正在加载，完成保护等待后再打开草稿"
                        f"（最多 {home_budget} 秒）。"
                    )
                    points = [
                        tuple(point)
                        for point in strategy.params.get("points", ())
                        if len(point) == 2
                    ]
                    card_point = points[0] if points else None
                    home_diagnostics: dict[str, object] = {}
                    window = wait_for_jianying_home_ready(
                        home_budget,
                        card_point=card_point,
                        diagnostics=home_diagnostics,
                    )
                    if window is None:
                        return {
                            "verified": False,
                            "reason": "home_not_ready_before_timeout",
                            "home_wait_seconds": home_budget,
                            "home_readiness": home_diagnostics,
                        }
                else:
                    if strategy.kind == "pinned_home":
                        pin_snapshot = pin_draft_on_home(draft_path)
                    subprocess.Popen(
                        jianying_launch_command(executable), cwd=str(executable.parent)
                    )
                if not (
                    jianying_8
                    and strategy.kind in {"pinned_home_candidates", "relative_profile"}
                ):
                    window = find_jianying_window(min(12, strategy_budget))
                if window is None:
                    return {"verified": False, "reason": "window_not_found"}
                try:
                    window.set_focus()
                except Exception:
                    pass
                if strategy.kind == "uia" and not click_uia_draft(window, draft_name):
                    return {"verified": False, "reason": "uia_card_not_found"}
                if strategy.kind == "pinned_home" and not click_first_draft(
                    window, executable, tuple(strategy.params.get("point", ())) or None
                ):
                    return {"verified": False, "reason": "pinned_card_click_failed"}
                if strategy.kind == "pinned_home_candidates":
                    candidate_attempts = []
                    located_points = find_named_draft_card_points(window, draft_name)
                    candidate_points: list[tuple[str, tuple[float, float]]] = []
                    for source, source_points in (
                        ("named_card", located_points),
                        ("profile", points),
                    ):
                        for point in source_points:
                            normalized_point = (float(point[0]), float(point[1]))
                            if any(
                                abs(existing[0] - normalized_point[0]) < 0.005
                                and abs(existing[1] - normalized_point[1]) < 0.005
                                for _, existing in candidate_points
                            ):
                                continue
                            candidate_points.append((source, normalized_point))
                    for index, (source, point) in enumerate(candidate_points):
                        click_started = time.time() - 1
                        if not click_first_draft(window, executable, point):
                            candidate_attempts.append(
                                {
                                    "index": index,
                                    "source": source,
                                    "point": point,
                                    "verified": False,
                                    "reason": "click_failed",
                                }
                            )
                            continue
                        remaining = max(1, int(deadline - time.monotonic()))
                        candidate_evidence = wait_for_editor(
                            draft_path,
                            max(3, min(JIANYING_8_CARD_OPEN_TIMEOUT, remaining)),
                            click_started,
                            mismatch_grace_seconds=20,
                            home_no_transition_seconds=JIANYING_8_HOME_CLICK_TRANSITION_TIMEOUT,
                        )
                        candidate_attempts.append(
                            {
                                "index": index,
                                "source": source,
                                "point": point,
                                "verified": bool(candidate_evidence.get("verified")),
                                "reason": candidate_evidence.get("reason"),
                                "editor_ui_verified": bool(
                                    candidate_evidence.get("editor_ui_verified")
                                ),
                                "lock_verified": bool(
                                    candidate_evidence.get("lock_verified")
                                ),
                                "draft_activity_verified": bool(
                                    candidate_evidence.get("draft_activity_verified")
                                ),
                            }
                        )
                        if candidate_evidence.get("verified"):
                            candidate_evidence["selected_home_card_index"] = index
                            candidate_evidence["selected_home_card_point"] = point
                            candidate_evidence["candidate_attempts"] = candidate_attempts
                            candidate_evidence["index_sync"] = index_result
                            candidate_evidence["draft_health"] = health
                            return candidate_evidence
                        if candidate_evidence.get("editor_ui_verified"):
                            if index + 1 >= len(candidate_points):
                                candidate_evidence["reason"] = "editor_identity_mismatch"
                                candidate_evidence["candidate_attempts"] = candidate_attempts
                                candidate_evidence["index_sync"] = index_result
                                candidate_evidence["draft_health"] = health
                                return candidate_evidence
                            _restart_jianying()
                            pin_draft_on_home(draft_path)
                            subprocess.Popen(
                                jianying_bootstrap_command(executable),
                                cwd=str(executable.parent),
                            )
                            remaining = max(1, int(deadline - time.monotonic()))
                            next_home_budget = max(
                                5,
                                min(
                                    JIANYING_8_HOME_READY_TIMEOUT,
                                    max(5, remaining - JIANYING_8_CARD_OPEN_TIMEOUT),
                                ),
                            )
                            home_diagnostics = {}
                            window = wait_for_jianying_home_ready(
                                next_home_budget,
                                card_point=candidate_points[index + 1][1],
                                diagnostics=home_diagnostics,
                            )
                            if window is None:
                                return {
                                    "verified": False,
                                    "reason": "home_not_ready_before_timeout",
                                    "home_wait_seconds": next_home_budget,
                                    "home_readiness": home_diagnostics,
                                    "candidate_attempts": candidate_attempts,
                                    "index_sync": index_result,
                                    "draft_health": health,
                                }
                            try:
                                window.set_focus()
                            except Exception:
                                pass
                            continue
                        if index + 1 < len(candidate_points):
                            remaining = max(1, int(deadline - time.monotonic()))
                            window = find_jianying_window(min(10, remaining))
                            if window is None:
                                break
                            try:
                                window.set_focus()
                            except Exception:
                                pass
                    return {
                        "verified": False,
                        "reason": "home_card_candidates_exhausted",
                        "candidate_attempts": candidate_attempts,
                        "index_sync": index_result,
                        "draft_health": health,
                    }
                if strategy.kind == "relative_profile" and not click_latest_draft(
                    window, executable, draft_path
                ):
                    return {"verified": False, "reason": "target_not_latest_or_click_failed"}
            remaining = max(1, int(deadline - time.monotonic()))
            evidence = wait_for_editor(
                draft_path,
                max(
                    3,
                    min(
                JIANYING_8_EDITOR_READY_TIMEOUT if jianying_8 else strategy_budget,
                        remaining,
                    ),
                ),
                attempt_started,
            )
            evidence["index_sync"] = index_result
            evidence["draft_health"] = health
            return evidence
        finally:
            if pin_snapshot:
                restore_home_pin(pin_snapshot)

    # Strategy names and timing semantics changed in v2. Do not let historical
    # pinned_home_card_N records consume the budget before the single-start,
    # multi-coordinate strategy can run.
    strategy, evidence = run_strategies(
        OPEN_DRAFT_STRATEGY_ACTION,
        strategies,
        memory,
        execute,
    )
    return strategy.name, evidence


def _main_under_lock() -> int:
    parser = argparse.ArgumentParser(description="启动剪映并打开指定草稿")
    parser.add_argument("draft", help="草稿名称或草稿目录")
    parser.add_argument("--restart", action="store_true", help="启动前关闭现有剪映进程")
    parser.add_argument("--timeout", type=int, default=60, help="等待剪映界面的秒数")
    args = parser.parse_args()

    try:
        draft_name, draft_path = resolve_draft(args.draft)
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 2
    executable = discover_jianying()
    if executable is None:
        print("找不到 JianyingPro.exe，请设置环境变量 JIANYING_EXE。", file=sys.stderr)
        return 3
    if args.restart:
        _restart_jianying()
    print(f"剪映适配子 Agent：{executable}")
    print(f"目标草稿：{draft_path}")
    try:
        strategy, evidence = open_draft(
            draft_name,
            draft_path,
            executable,
            max(5, args.timeout),
            restart_each_strategy=False,
        )
    except Exception as exc:
        print(f"剪映适配子 Agent 失败：{exc}", file=sys.stderr)
        return 4
    print(f"草稿已打开：{draft_name}；策略={strategy}")
    print(f"验证证据：{evidence}")
    editor = find_jianying_window(5)
    if editor is None:
        print("目标草稿已通过打开验证，但未找到可记录身份的剪映窗口。", file=sys.stderr)
        return 4
    from auto_exporter import remember_editor_draft

    remember_editor_draft(editor, draft_path)
    return 0


def main() -> int:
    if os.environ.get("LIVE_CLIP_JIANYING_LOCK_HELD") == "1":
        return _main_under_lock()
    timeout = float(os.environ.get("LIVE_CLIP_JIANYING_LOCK_TIMEOUT", "10"))
    try:
        with JianyingProcessLock(timeout):
            return _main_under_lock()
    except JianyingLockTimeout as exc:
        print(f"jianying_busy: {exc}", file=sys.stderr)
        return 14


if __name__ == "__main__":
    raise SystemExit(main())
