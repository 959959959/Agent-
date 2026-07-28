"""启动剪映并打开指定本地草稿，兼容多个 Windows 剪映版本。"""

from __future__ import annotations

import argparse
import os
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
    newest_first,
    pin_draft_on_home,
    profile_points,
    relative_point,
    restore_home_pin,
    select_profile,
    sync_draft_index,
    wait_for_draft_open,
)
from live_clip_agent.jianying_subagent import JianyingStrategyMemory, Strategy, run_strategies


DEFAULT_DRAFT_ROOT = Path(
    os.environ.get(
        "JIANYING_DRAFT_ROOT",
        USER_DATA / "Projects/com.lveditor.draft",
    )
)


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
        for native in Desktop(backend="win32").windows(visible_only=False):
            title = native.window_text() or ""
            rect = native.rectangle()
            if (
                ("剪映" in title or "Jianying" in title or "CapCut" in title)
                and rect.width() >= 700
                and rect.height() >= 500
            ):
                try:
                    if not native.is_visible():
                        native.restore()
                except Exception:
                    pass
                try:
                    candidates.append(desktop().window(handle=native.handle))
                except Exception:
                    candidates.append(native)
        if candidates:
            return max(candidates, key=lambda item: item.rectangle().width())
        time.sleep(0.5)
    return None


def editor_surface_evidence(window) -> dict[str, object]:
    """识别进入编辑器后的 Qt/Flutter 子表面；首页通常不暴露这些子窗口。"""
    surfaces = []
    host_surfaces = []
    editor_labels = []
    try:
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
        "editor_ui_verified": bool(editor_labels or surfaces),
    }


def wait_for_editor(draft_path: Path, timeout: int, since: float) -> dict[str, object]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        window = find_jianying_window(2)
        if window is not None:
            evidence = editor_surface_evidence(window)
            lock_verified = wait_for_draft_open(draft_path, 1, since)
            evidence.update(
                {
                    "lock_verified": lock_verified,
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
                )
            )
            if evidence["verified"]:
                return evidence
        time.sleep(0.5)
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


def click_latest_draft(window, executable: Path, draft_path: Path) -> bool:
    drafts = [item for item in DEFAULT_DRAFT_ROOT.iterdir() if item.is_dir()]
    ordered = newest_first(drafts)
    if not ordered or ordered[0].resolve() != draft_path.resolve():
        return False
    return click_first_draft(window, executable)


def click_first_draft(window, executable: Path, point=None) -> bool:
    profile = select_profile(executable)
    try:
        x, y = relative_point(window.rectangle(), point or profile.home_latest_draft)
        window.click_input(coords=(x - window.rectangle().left, y - window.rectangle().top), double=True)
        return True
    except Exception:
        return False


def _restart_jianying() -> None:
    subprocess.run(["taskkill", "/f", "/im", "JianyingPro.exe"], capture_output=True)
    time.sleep(1)


def open_draft(
    draft_name: str,
    draft_path: Path,
    executable: Path,
    timeout: int,
    *,
    restart_each_strategy: bool = False,
) -> tuple[str, dict[str, object]]:
    index_result = sync_draft_index(draft_path)
    health = draft_health(draft_path)
    memory = JianyingStrategyMemory(executable)
    deadline = time.monotonic() + max(5, timeout)
    strategies = [
        Strategy(
            "official_draft_path",
            "process_args",
            {"draft_from": "0", "draft_type": "0", "open_timestamp": True},
            "builtin",
            20,
        ),
        Strategy("uia_draft_card", "uia", {}, "builtin", 10),
        *[
            Strategy(
                f"pinned_home_card_{index}",
                "pinned_home",
                {"point": point},
                "builtin",
                15 - index,
            )
            for index, point in enumerate(profile_points(select_profile(executable), "home_latest_draft"))
        ],
        Strategy("latest_card_profile", "relative_profile", {}, "builtin", 0),
    ]

    def execute(strategy: Strategy) -> dict[str, object]:
        remaining = int(deadline - time.monotonic())
        if remaining <= 0:
            return {"verified": False, "reason": "open_budget_exhausted"}
        strategy_budget = max(5, min(20, remaining))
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
                if strategy.kind == "pinned_home":
                    pin_snapshot = pin_draft_on_home(draft_path)
                subprocess.Popen(
                    jianying_launch_command(executable), cwd=str(executable.parent)
                )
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
                if strategy.kind == "relative_profile" and not click_latest_draft(
                    window, executable, draft_path
                ):
                    return {"verified": False, "reason": "target_not_latest_or_click_failed"}
            remaining = max(1, int(deadline - time.monotonic()))
            evidence = wait_for_editor(
                draft_path,
                max(3, min(strategy_budget, remaining)),
                attempt_started,
            )
            evidence["index_sync"] = index_result
            evidence["draft_health"] = health
            return evidence
        finally:
            if pin_snapshot:
                restore_home_pin(pin_snapshot)

    strategy, evidence = run_strategies("open_draft", strategies, memory, execute)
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
