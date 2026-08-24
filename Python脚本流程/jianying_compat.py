"""剪映 Windows 桌面端多版本兼容工具。"""

from __future__ import annotations

import configparser
import hashlib
import json
import os
import re
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


USER_DATA = Path(
    os.environ.get(
        "JIANYING_USER_DATA",
        Path.home() / "AppData/Local/JianyingPro/User Data",
    )
)
_MODULE_ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent)).resolve()
_PACKAGED_PROFILE_ROOT = _MODULE_ROOT / "config/jianying_ui_profiles"
_SOURCE_PROFILE_ROOT = Path(__file__).resolve().parent.parent / "config/jianying_ui_profiles"
DEFAULT_PROFILE_ROOT = Path(
    os.environ.get(
        "LIVE_CLIP_JIANYING_UI_PROFILE_ROOT",
        _PACKAGED_PROFILE_ROOT
        if _PACKAGED_PROFILE_ROOT.is_dir()
        else _SOURCE_PROFILE_ROOT,
    )
).resolve()
DEFAULT_LEARNING_ROOT = Path(
    os.environ.get(
        "LIVE_CLIP_JIANYING_AGENT_DIR",
        Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local"))
        / "LiveClipAgent/jianying_adapter",
    )
)


@dataclass(frozen=True)
class JianyingProfile:
    name: str
    min_major: int
    max_major: int
    home_latest_draft: tuple[float, float]
    editor_export: tuple[float, float]
    dialog_name: tuple[float, float]
    dialog_path: tuple[float, float]
    dialog_export: tuple[float, float]
    home_latest_draft_candidates: tuple[tuple[float, float], ...] = ()
    editor_export_candidates: tuple[tuple[float, float], ...] = ()
    dialog_name_candidates: tuple[tuple[float, float], ...] = ()
    dialog_path_candidates: tuple[tuple[float, float], ...] = ()
    dialog_export_candidates: tuple[tuple[float, float], ...] = ()


def version_tuple(executable: Path) -> tuple[int, ...]:
    match = re.search(r"(\d+)\.(\d+)\.(\d+)(?:\.(\d+))?", str(executable))
    if not match:
        return ()
    return tuple(int(part) for part in match.groups() if part is not None)


def discover_jianying() -> Path | None:
    configured = os.environ.get("JIANYING_EXE")
    if configured and Path(configured).is_file():
        return Path(configured).resolve()
    apps = Path.home() / "AppData/Local/JianyingPro/Apps"
    candidates: list[tuple[float, tuple[int, ...], Path]] = []
    if apps.is_dir():
        for executable in apps.glob("*/JianyingPro.exe"):
            candidates.append((executable.stat().st_mtime, version_tuple(executable), executable))
        # Apps/JianyingPro.exe 是版本分发启动器（产品版本通常为 1.0.0），
        # 不能作为实际编辑器，否则 profile 会选错。
    fallback = Path.home() / "AppData/Local/JianyingPro/JianyingPro.exe"
    if fallback.is_file():
        candidates.append((fallback.stat().st_mtime, version_tuple(fallback), fallback))
    if not candidates:
        return None
    # 剪映支持安装新旧多个版本；实际使用版本通常是最近安装/更新的目录，
    # 不能简单选择版本号最大者（用户可能主动回退稳定版）。
    return max(candidates, key=lambda item: (item[0], item[1]))[2]


def jianying_launch_command(executable: Path, *arguments: str) -> list[str]:
    """Launch through the installed dispatcher so Jianying initializes CEF/QML.

    The installed launcher uses src3 for a normal 8.9 desktop start. Starting
    the versioned executable directly bypasses its shell-process setup.
    """
    launcher = executable.parent.parent / "JianyingPro.exe"
    if launcher.is_file():
        return [str(launcher), "--src3", *arguments]
    return [str(executable), *arguments]


def jianying_bootstrap_command(executable: Path) -> list[str]:
    """Cold-start Jianying's full home UI before forwarding draft arguments."""
    launcher = executable.parent.parent / "JianyingPro.exe"
    if launcher.is_file():
        return [str(launcher), "--src3"]
    return [str(executable)]


def _as_point(value: Any, default: tuple[float, float]) -> tuple[float, float]:
    if isinstance(value, list) and len(value) == 2:
        x, y = float(value[0]), float(value[1])
        if 0 <= x <= 1 and 0 <= y <= 1:
            return x, y
    return default


def _as_points(value: Any, primary: tuple[float, float]) -> tuple[tuple[float, float], ...]:
    result = [primary]
    if isinstance(value, list):
        for item in value:
            point = _as_point(item, (-1.0, -1.0))
            if point[0] >= 0 and point not in result:
                result.append(point)
    return tuple(result)


def load_profiles(root: Path = DEFAULT_PROFILE_ROOT) -> list[JianyingProfile]:
    profiles: list[JianyingProfile] = []
    for path in sorted(root.glob("*.json")) if root.is_dir() else []:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            points = data.get("points", {})
            primary = {
                "home_latest_draft": _as_point(points.get("home_latest_draft"), (0.18, 0.37)),
                "editor_export": _as_point(points.get("editor_export"), (0.945, 0.045)),
                "dialog_name": _as_point(points.get("dialog_name"), (0.50, 0.22)),
                "dialog_path": _as_point(points.get("dialog_path"), (0.50, 0.31)),
                "dialog_export": _as_point(points.get("dialog_export"), (0.83, 0.91)),
            }
            candidates = data.get("candidate_points", {})
            profiles.append(
                JianyingProfile(
                    name=str(data.get("name", path.stem)),
                    min_major=int(data.get("min_major", 0)),
                    max_major=int(data.get("max_major", 999)),
                    **primary,
                    home_latest_draft_candidates=_as_points(
                        candidates.get("home_latest_draft"), primary["home_latest_draft"]
                    ),
                    editor_export_candidates=_as_points(
                        candidates.get("editor_export"), primary["editor_export"]
                    ),
                    dialog_name_candidates=_as_points(
                        candidates.get("dialog_name"), primary["dialog_name"]
                    ),
                    dialog_path_candidates=_as_points(
                        candidates.get("dialog_path"), primary["dialog_path"]
                    ),
                    dialog_export_candidates=_as_points(
                        candidates.get("dialog_export"), primary["dialog_export"]
                    ),
                )
            )
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            continue
    if profiles:
        return profiles
    return [
        JianyingProfile(
            name="built-in-default",
            min_major=0,
            max_major=999,
            home_latest_draft=(0.18, 0.37),
            editor_export=(0.945, 0.045),
            dialog_name=(0.50, 0.22),
            dialog_path=(0.50, 0.31),
            dialog_export=(0.83, 0.91),
        )
    ]


def select_profile(executable: Path, root: Path = DEFAULT_PROFILE_ROOT) -> JianyingProfile:
    version = version_tuple(executable)
    major = version[0] if version else 0
    profiles = load_profiles(root)
    matching = [item for item in profiles if item.min_major <= major <= item.max_major]
    if matching:
        return min(matching, key=lambda item: item.max_major - item.min_major)
    return min(
        profiles,
        key=lambda item: min(abs(major - item.min_major), abs(major - item.max_major)),
    )


def profile_points(profile: JianyingProfile, field: str) -> tuple[tuple[float, float], ...]:
    candidates = getattr(profile, f"{field}_candidates", ())
    return candidates or (getattr(profile, field),)


def _read_ini(path: Path) -> configparser.ConfigParser:
    parser = configparser.ConfigParser(interpolation=None, strict=False)
    for encoding in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            parser.read_string(path.read_text(encoding=encoding, errors="strict"))
            return parser
        except (OSError, UnicodeError, configparser.Error):
            parser = configparser.ConfigParser(interpolation=None, strict=False)
    return parser


def export_shortcuts(user_data: Path = USER_DATA) -> list[str]:
    shortcuts = user_data / "Config/Shortcut"
    index_file = user_data / "Config/keymapSettings"
    profile_names = ["Custom1", "Custom2", "Custom3", "Premiere Pro", "Final Cut Pro X"]
    current = 0
    if index_file.is_file():
        parser = _read_ini(index_file)
        try:
            current = parser.getint("General", "currentKeymapIndex", fallback=0)
        except (ValueError, configparser.Error):
            current = 0
    ordered = profile_names[current : current + 1] + profile_names[:current] + profile_names[current + 1 :]
    result: list[str] = []
    combined = shortcuts / "combined.json"
    combined_data: dict[str, Any] = {}
    if combined.is_file():
        try:
            combined_data = json.loads(combined.read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            combined_data = {}
    for name in ordered:
        data = combined_data.get(name)
        if not isinstance(data, dict):
            path = shortcuts / f"{name}.json"
            if path.is_file():
                try:
                    data = json.loads(path.read_text(encoding="utf-8-sig"))
                except (OSError, UnicodeError, json.JSONDecodeError):
                    data = None
        keys = data.get("sequence", {}).get("exportVideo", []) if isinstance(data, dict) else []
        for key in keys:
            if isinstance(key, str) and key.strip() and key not in result:
                result.append(key.strip())
    # In current Jianying builds Ctrl+M means "Share draft" rather than
    # "Export video".  Keep the real video-export shortcut first even when
    # an older keymap file reports Ctrl+M for exportVideo, then retain other
    # configured candidates for version-specific layouts.
    ordered_result = ["Ctrl+E"]
    for shortcut in result:
        normalized = shortcut.replace(" ", "").casefold()
        if normalized == "ctrl+m":
            continue
        if shortcut not in ordered_result:
            ordered_result.append(shortcut)
    return ordered_result


def draft_lock_files(draft: Path) -> list[Path]:
    patterns = (".locked", "*.locked", "*.lock", "draft.lock")
    found: list[Path] = []
    for pattern in patterns:
        found.extend(path for path in draft.glob(pattern) if path.is_file())
    return sorted(set(found))


def wait_for_draft_open(draft: Path, timeout: int, since: float | None = None) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        locks = draft_lock_files(draft)
        if locks and (since is None or any(path.stat().st_mtime >= since for path in locks)):
            return True
        time.sleep(0.5)
    return False


def send_hotkey(shortcut: str) -> None:
    from pywinauto.keyboard import send_keys

    tokens = [item.strip().lower() for item in shortcut.split("+") if item.strip()]
    modifiers = {"ctrl": "^", "control": "^", "alt": "%", "shift": "+", "meta": "^"}
    prefix = "".join(modifiers[token] for token in tokens[:-1] if token in modifiers)
    key = tokens[-1] if tokens else ""
    special = {
        "enter": "{ENTER}",
        "return": "{ENTER}",
        "escape": "{ESC}",
        "esc": "{ESC}",
        "space": "{SPACE}",
    }
    send_keys(prefix + special.get(key, key), pause=0.05)


def relative_point(rect: Any, point: tuple[float, float]) -> tuple[int, int]:
    return (
        int(rect.left + rect.width() * point[0]),
        int(rect.top + rect.height() * point[1]),
    )


def newest_first(drafts: Iterable[Path]) -> list[Path]:
    def timestamp(path: Path) -> int:
        meta = path / "draft_meta_info.json"
        try:
            data = json.loads(meta.read_text(encoding="utf-8"))
            return int(data.get("tm_draft_modified") or data.get("tm_draft_create") or 0)
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            return int(path.stat().st_mtime_ns)

    return sorted(drafts, key=timestamp, reverse=True)


def read_json(path: Path, attempts: int = 10, delay: float = 0.1) -> dict[str, Any]:
    last_error: Exception | None = None
    for attempt in range(max(1, attempts)):
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            break
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            last_error = exc
            if attempt + 1 < attempts:
                time.sleep(delay)
    else:
        assert last_error is not None
        raise last_error
    if not isinstance(data, dict):
        raise ValueError(f"JSON 根节点不是对象：{path}")
    return data


class DraftWriteCompatibilityError(RuntimeError):
    """Raised before legacy plaintext writers can corrupt a sealed 8.9 draft."""


def _json_object_or_none(path: Path) -> dict[str, Any] | None:
    try:
        return read_json(path, attempts=1)
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError):
        return None


def draft_storage_format(draft: Path) -> dict[str, Any]:
    """Describe whether a draft can be safely edited by the legacy JSON pipeline.

    Jianying 8.9 migrates a project to a sealed/base64 primary content file. Its
    ``draft_info.json`` can remain readable, but it is only a load-side mirror and
    must not be copied over ``draft_content.json`` or ``template-2.tmp``.
    """
    draft = draft.resolve()
    primary = draft / "draft_content.json"
    content = _json_object_or_none(primary) if primary.is_file() else None
    info = _json_object_or_none(draft / "draft_info.json")
    meta = _json_object_or_none(draft / "draft_meta_info.json") or {}
    readable = content or info or {}
    content_version = str(readable.get("new_version", ""))
    meta_version = str(meta.get("draft_new_version", ""))

    def major(value: str) -> int:
        match = re.match(r"\s*(\d+)", value)
        return int(match.group(1)) if match else 0

    sealed_primary = primary.is_file() and content is None
    migrated_89 = sealed_primary or major(content_version) >= 100 or major(meta_version) >= 100
    return {
        "primary_plaintext": content is not None,
        "sealed_primary": sealed_primary,
        "content_version": content_version,
        "meta_version": meta_version,
        "migrated_89": migrated_89,
        "legacy_plaintext_writable": content is not None and not migrated_89,
    }


def load_legacy_writable_draft(draft: Path) -> dict[str, Any]:
    """Load a legacy plaintext draft, rejecting Jianying 8.9 native storage."""
    status = draft_storage_format(draft)
    if not status["legacy_plaintext_writable"]:
        if status["migrated_89"]:
            raise DraftWriteCompatibilityError(
                "目标草稿已是剪映 8.9 原生封装格式（主文件加密或版本 >= 100）；"
                "当前 5.9 明文写入器不能安全修改它，否则会导致编辑器白屏。"
                "请使用 8.9 原生写入适配器。"
            )
        raise DraftWriteCompatibilityError("目标草稿不是可写的明文剪映草稿")
    return read_json(draft / "draft_content.json")


def write_legacy_draft_files(draft: Path, content: dict[str, Any]) -> None:
    """Atomically update the three legacy mirrors after rechecking the gate."""
    load_legacy_writable_draft(draft)
    encoded = json.dumps(content, ensure_ascii=False, indent=4)
    for filename in ("draft_content.json", "draft_info.json", "template-2.tmp"):
        target = draft / filename
        temporary = target.with_name(target.name + ".liveclip.tmp")
        temporary.write_text(encoded, encoding="utf-8")
        temporary.replace(target)


def read_draft_content(draft: Path) -> dict[str, Any]:
    """Read content from plaintext or the backups retained after encryption."""
    errors: list[Exception] = []
    for name in ("draft_content.json", "draft_info.json", "draft_content.json.bak"):
        path = draft / name
        if not path.is_file():
            continue
        try:
            return read_json(path)
        except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as exc:
            errors.append(exc)
    backup_root = draft / ".backup"
    if backup_root.is_dir():
        for path in sorted(backup_root.glob("*.load.bak"), key=lambda item: item.stat().st_mtime, reverse=True):
            try:
                return read_json(path, attempts=1)
            except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as exc:
                errors.append(exc)
    if errors:
        raise errors[-1]
    raise FileNotFoundError(f"No readable draft content found: {draft}")


def read_draft_meta(draft: Path) -> dict[str, Any]:
    """Read metadata from the draft or its plaintext root-index entry."""
    try:
        return read_json(draft / "draft_meta_info.json")
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as direct_error:
        root_path = draft.parent / "root_meta_info.json"
        if root_path.is_file():
            root = read_json(root_path)
            normalized = draft.resolve().as_posix().rstrip("/").casefold()
            for item in root.get("all_draft_store", []):
                if not isinstance(item, dict):
                    continue
                fold = str(item.get("draft_fold_path", "")).replace("\\", "/").rstrip("/")
                if fold.casefold() == normalized:
                    return dict(item)
        raise direct_error


def draft_identity(draft: Path) -> dict[str, Any]:
    """读取草稿身份，并检查剪映根索引是否与 meta 身份一致。

    剪映原生草稿允许 draft_content.id 与 draft_meta_info.draft_id 不同；
    首页和工程入口使用的是 meta/root ID，不能强制把内容 ID 写入根索引。
    """
    draft = draft.resolve()
    meta = read_draft_meta(draft)
    try:
        content = read_draft_content(draft)
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError):
        # A fully sealed 8.9 project may expose no plaintext content mirror.
        # Home/index identity is still authoritative enough for open routing.
        content = {}
    draft_id = str(meta.get("draft_id", "")).strip()
    if not draft_id:
        raise ValueError(f"草稿缺少 draft_meta_info.draft_id：{draft}")
    content_id = str(content.get("id", "")).strip()
    config_id = (
        str((content.get("config") or {}).get("draft_id", "")).strip()
        if isinstance(content.get("config"), dict)
        else ""
    )
    root_path = draft.parent / "root_meta_info.json"
    indexed_id = ""
    indexed = False
    if root_path.is_file():
        root = read_json(root_path)
        for item in root.get("all_draft_store", []):
            if not isinstance(item, dict):
                continue
            fold = str(item.get("draft_fold_path", "")).replace("\\", "/").rstrip("/")
            if fold.casefold() == draft.as_posix().rstrip("/").casefold():
                indexed = True
                indexed_id = str(item.get("draft_id", ""))
                break
    return {
        "draft": str(draft),
        "draft_id": draft_id,
        "content_id": content_id,
        "config_id": config_id,
        "indexed": indexed,
        "indexed_id": indexed_id,
        "index_consistent": indexed and indexed_id == draft_id,
    }


def sync_draft_index(draft: Path) -> dict[str, Any]:
    """让 root_meta_info.json 与草稿真实 ID/元数据保持一致。

    剪映升级或流水线重写草稿后，根索引可能保留旧 ID。不同版本表现不一：
    有的只显示卡片，有的拒绝进入编辑器。这里只修改目标草稿对应的索引项。
    """
    draft = draft.resolve()
    identity = draft_identity(draft)
    meta = read_draft_meta(draft)
    root_path = draft.parent / "root_meta_info.json"
    root = read_json(root_path) if root_path.is_file() else {"all_draft_store": [], "draft_ids": 0}
    stores = root.setdefault("all_draft_store", [])
    if not isinstance(stores, list):
        raise ValueError(f"剪映草稿索引格式无效：{root_path}")
    normalized = draft.as_posix()
    item = next(
        (
            row
            for row in stores
            if isinstance(row, dict)
            and str(row.get("draft_fold_path", "")).replace("\\", "/").rstrip("/").casefold()
            == normalized.rstrip("/").casefold()
        ),
        None,
    )
    changed = False
    if item is None:
        item = {}
        stores.append(item)
        changed = True
    fields = {
        "cloud_draft_cover": False,
        "cloud_draft_sync": False,
        "draft_cloud_last_action_download": bool(meta.get("draft_cloud_last_action_download", False)),
        "draft_cloud_purchase_info": str(meta.get("draft_cloud_purchase_info", "")),
        "draft_cloud_template_id": str(meta.get("draft_cloud_template_id", "")),
        "draft_cloud_tutorial_info": str(meta.get("draft_cloud_tutorial_info", "")),
        "draft_cloud_videocut_purchase_info": str(meta.get("draft_cloud_videocut_purchase_info", "")),
        "draft_cover": f"{normalized}/draft_cover.jpg",
        "draft_fold_path": normalized,
        "draft_id": identity["draft_id"],
        "draft_is_ai_shorts": bool(meta.get("draft_is_ai_shorts", False)),
        "draft_is_cloud_temp_draft": False,
        "draft_is_invisible": bool(meta.get("draft_is_invisible", False)),
        "draft_is_web_article_video": bool(meta.get("draft_is_article_video_draft", False)),
        "draft_json_file": f"{normalized}/draft_content.json",
        "draft_name": str(meta.get("draft_name") or draft.name),
        "draft_new_version": str(meta.get("draft_new_version", "")),
        "draft_root_path": draft.parent.as_posix(),
        "draft_timeline_materials_size": int(meta.get("draft_timeline_materials_size_", 0) or 0),
        "draft_type": str(meta.get("draft_type", "")),
        "draft_web_article_video_enter_from": "",
        "streaming_edit_draft_ready": True,
        "tm_draft_cloud_completed": str(meta.get("tm_draft_cloud_completed", "")),
        "tm_draft_cloud_entry_id": int(meta.get("tm_draft_cloud_entry_id", 0) or 0),
        "tm_draft_cloud_modified": int(meta.get("tm_draft_cloud_modified", 0) or 0),
        "tm_draft_cloud_parent_entry_id": int(meta.get("tm_draft_cloud_parent_entry_id", 0) or 0),
        "tm_draft_cloud_space_id": int(meta.get("tm_draft_cloud_space_id", 0) or 0),
        "tm_draft_cloud_user_id": int(meta.get("tm_draft_cloud_user_id", 0) or 0),
        "tm_draft_create": int(meta.get("tm_draft_create", 0) or 0),
        "tm_draft_modified": int(meta.get("tm_draft_modified", 0) or 0),
        "tm_draft_removed": int(meta.get("tm_draft_removed", 0) or 0),
        "tm_duration": int(meta.get("tm_duration", 0) or 0),
    }
    for key, value in fields.items():
        if item.get(key) != value:
            item[key] = value
            changed = True
    root["draft_ids"] = len([row for row in stores if isinstance(row, dict)])
    root["root_path"] = draft.parent.as_posix()
    if changed:
        temporary = root_path.with_suffix(".json.liveclip.tmp")
        temporary.write_text(json.dumps(root, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        temporary.replace(root_path)
    result = draft_identity(draft)
    result["changed"] = changed
    return result


def executable_fingerprint(executable: Path) -> str:
    stat = executable.stat()
    raw = f"{executable.resolve()}|{stat.st_size}|{stat.st_mtime_ns}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def draft_health(draft: Path) -> dict[str, Any]:
    """提供给子 Agent 的只读草稿兼容性诊断。"""
    draft = draft.resolve()
    try:
        content = read_draft_content(draft)
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError):
        content = {}
    meta = read_draft_meta(draft)
    content_duration = int(content.get("duration", 0) or 0)
    meta_duration = int(meta.get("tm_duration", 0) or 0)
    return {
        "identity": draft_identity(draft),
        "content_version": str(content.get("new_version", "")),
        "app_version": str((content.get("config") or {}).get("app_version", ""))
        if isinstance(content.get("config"), dict)
        else "",
        "content_duration": content_duration,
        "meta_duration": meta_duration,
        "duration_consistent": not content_duration
        or not meta_duration
        or abs(content_duration - meta_duration) <= 100_000,
        "track_count": len(content.get("tracks", [])) if isinstance(content.get("tracks"), list) else 0,
    }


def pin_draft_on_home(draft: Path) -> dict[str, Any]:
    """临时让目标草稿出现在剪映当前根目录的首张卡片。

    剪映允许把草稿根目录改到其他磁盘；这种情况下默认目录中的草稿即使索引正确，
    首页策略也看不到。返回的快照必须交给 restore_home_pin 恢复。
    """
    draft = draft.resolve()
    sync_draft_index(draft)
    config_root = USER_DATA / "Config"
    global_setting = config_root / "globalSetting"
    root_meta = draft.parent / "root_meta_info.json"
    layout = config_root / "draftLayoutConfig.ini"
    files = [global_setting, root_meta, layout]
    snapshot = {
        "files": {
            str(path): path.read_bytes().hex() if path.is_file() else None
            for path in files
        }
    }

    if global_setting.is_file():
        raw = global_setting.read_text(encoding="utf-8-sig", errors="surrogateescape")
    else:
        raw = "[General]\n"
    replacement = f"currentCustomDraftPath={draft.parent.as_posix()}"
    if re.search(r"(?m)^currentCustomDraftPath=.*$", raw):
        raw = re.sub(r"(?m)^currentCustomDraftPath=.*$", replacement, raw)
    else:
        raw = raw.rstrip() + "\n" + replacement + "\n"
    global_setting.write_text(raw, encoding="utf-8", errors="surrogateescape")

    root = read_json(root_meta)
    stores = [row for row in root.get("all_draft_store", []) if isinstance(row, dict)]
    target = next(
        row
        for row in stores
        if str(row.get("draft_fold_path", "")).replace("\\", "/").rstrip("/").casefold()
        == draft.as_posix().rstrip("/").casefold()
    )
    max_modified = max((int(row.get("tm_draft_modified", 0) or 0) for row in stores), default=0)
    target["tm_draft_modified"] = max(max_modified + 1, int(time.time() * 1_000_000))
    root["all_draft_store"] = [target, *[row for row in stores if row is not target]]
    root["root_path"] = draft.parent.as_posix()
    root_meta.write_text(json.dumps(root, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    parser = _read_ini(layout) if layout.is_file() else configparser.ConfigParser(interpolation=None)
    if not parser.has_section("General"):
        parser.add_section("General")
    parser.set("General", draft_identity(draft)["draft_id"], "0")
    with layout.open("w", encoding="utf-8") as handle:
        parser.write(handle, space_around_delimiters=False)
    snapshot["draft"] = str(draft)
    return snapshot


def restore_home_pin(snapshot: dict[str, Any]) -> None:
    for value, encoded in snapshot.get("files", {}).items():
        path = Path(value)
        if encoded is None:
            if path.exists():
                path.unlink()
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(bytes.fromhex(encoded))
