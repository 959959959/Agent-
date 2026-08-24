"""Run native file/folder dialogs in a short-lived process."""

from __future__ import annotations

import argparse
import os
import platform
import subprocess
from pathlib import Path


def initial_directory(initial: str) -> str:
    if not initial:
        return ""
    target = Path(initial).expanduser()
    if target.is_file():
        target = target.parent
    return str(target) if target.is_dir() else ""


def windows_dialog(mode: str, initial: str) -> str:
    """Show a native Windows picker without a hidden owner window."""
    initial = initial_directory(initial)
    if mode in {"video", "skill_zip"}:
        title = "选择直播视频" if mode == "video" else "选择 Skill ZIP"
        file_filter = (
            "视频文件|*.mp4;*.mov;*.mkv;*.m4v;*.avi;*.webm|所有文件|*.*"
            if mode == "video" else "Skill ZIP|*.zip|所有文件|*.*"
        )
        script = """
Add-Type -AssemblyName System.Windows.Forms
[System.Windows.Forms.Application]::EnableVisualStyles()
$dialog = New-Object System.Windows.Forms.OpenFileDialog
$dialog.Title = $env:LIVE_CLIP_DIALOG_TITLE
$dialog.Filter = $env:LIVE_CLIP_DIALOG_FILTER
$dialog.RestoreDirectory = $true
if ($env:LIVE_CLIP_DIALOG_INITIAL) { $dialog.InitialDirectory = $env:LIVE_CLIP_DIALOG_INITIAL }
if ($dialog.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { $dialog.FileName }
"""
    else:
        script = """
$shell = New-Object -ComObject Shell.Application
$initial = if ($env:LIVE_CLIP_DIALOG_INITIAL) { $env:LIVE_CLIP_DIALOG_INITIAL } else { 0 }
$folder = $shell.BrowseForFolder(0, '选择本地视频文件夹', 0x41, $initial)
if ($folder) { $folder.Self.Path }
"""
    env = os.environ.copy()
    env["LIVE_CLIP_DIALOG_INITIAL"] = initial
    if mode in {"video", "skill_zip"}:
        env["LIVE_CLIP_DIALOG_TITLE"] = title
        env["LIVE_CLIP_DIALOG_FILTER"] = file_filter
    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-STA", "-Command", script],
        capture_output=True,
        text=True,
        timeout=300,
        env=env,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or "Windows 文件选择器失败")
    return result.stdout.strip()


def tkinter_dialog(mode: str, initial: str) -> str:
    import tkinter as tk
    from tkinter import filedialog

    initial = initial_directory(initial)
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    root.update_idletasks()
    root.update()
    try:
        if mode in {"video", "skill_zip"}:
            return filedialog.askopenfilename(
                title="选择直播视频" if mode == "video" else "选择 Skill ZIP",
                initialdir=initial or None,
                parent=root,
                filetypes=[
                    ("视频文件", "*.mp4 *.mov *.mkv *.m4v *.avi *.webm"),
                    ("所有文件", "*.*"),
                ] if mode == "video" else [("Skill ZIP", "*.zip"), ("所有文件", "*.*")],
            )
        return filedialog.askdirectory(
            title="选择本地视频文件夹",
            initialdir=initial or None,
            mustexist=True,
            parent=root,
        )
    finally:
        root.destroy()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode", choices=("video", "folder", "skill_folder", "skill_zip"),
        metavar="{video,folder}",
    )
    parser.add_argument("--initial", default="")
    args = parser.parse_args()
    normalized_mode = "folder" if args.mode == "skill_folder" else args.mode
    value = windows_dialog(normalized_mode, args.initial) if platform.system() == "Windows" else tkinter_dialog(
        normalized_mode, args.initial
    )
    if value:
        print(value)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
