"""Map Jianying flower-text and sound-effect assets into plaintext drafts."""

from __future__ import annotations

import copy
import json
import os
import shutil
import sqlite3
import urllib.error
import urllib.request
import uuid
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from jianying_compat import (
    DraftWriteCompatibilityError,
    load_legacy_writable_draft,
    write_legacy_draft_files,
)

from .bgm_library import (
    BgmLibraryError,
    DEFAULT_DRAFT_ROOT,
    DEFAULT_MUSIC_CACHE,
    _normalized_draft_name,
    _read_json,
    probe_audio_duration_us,
    resolve_music_draft,
)


AGENT_FLOWER_TRACK = "__liveclip_flower__"
AGENT_SFX_TRACK = "__sfx__"
DEFAULT_USER_DATA = Path(
    os.environ.get(
        "JIANYING_USER_DATA",
        Path.home() / "AppData/Local/JianyingPro/User Data",
    )
)
DEFAULT_ARTIST_EFFECT_CACHE = DEFAULT_USER_DATA / "Cache/artistEffect"
DEFAULT_RESOURCE_DB_ROOT = DEFAULT_USER_DATA / "Cache/ressdk_db"
DEFAULT_PERSISTENT_LIBRARY = DEFAULT_USER_DATA / "LiveClipAgent/asset_library"


class FlowerSfxLibraryError(BgmLibraryError):
    """Raised when the Jianying flower/SFX library cannot be mapped safely."""


@dataclass(frozen=True)
class MaterialEntry:
    rank: int
    material_id: str
    name: str
    category: str
    subcategory: str


@dataclass(frozen=True)
class FlowerStyle:
    number: int
    rank: int
    material_id: str
    name: str
    resource_dir: Path
    style: dict[str, Any]


@dataclass(frozen=True)
class SoundEffect:
    number: int
    rank: int
    material_id: str
    name: str
    path: Path
    duration_us: int
    verification: str


def extract_timeline_entries(key_value: dict, subcategory: str) -> list[MaterialEntry]:
    """Return unique assets actually placed on the library draft timeline."""
    entries: dict[str, MaterialEntry] = {}
    for raw in key_value.values():
        if not isinstance(raw, dict) or raw.get("materialSubcategory") != subcategory:
            continue
        if not str(raw.get("segmentId") or "").strip():
            continue
        material_id = str(raw.get("materialId") or "").strip()
        name = str(raw.get("materialName") or "").strip()
        try:
            rank = int(raw.get("rank"))
        except (TypeError, ValueError):
            continue
        if material_id and name:
            entries[material_id] = MaterialEntry(
                rank=rank,
                material_id=material_id,
                name=name,
                category=str(raw.get("materialCategory") or ""),
                subcategory=subcategory,
            )
    return sorted(entries.values(), key=lambda item: (item.rank, item.name))


def _absolute_texture_paths(value: Any, resource_dir: Path) -> Any:
    if isinstance(value, dict):
        result = {key: _absolute_texture_paths(item, resource_dir) for key, item in value.items()}
        path = result.get("path")
        if isinstance(path, str) and path and not Path(path).is_absolute():
            candidate = resource_dir / path
            if candidate.is_file():
                result["path"] = str(candidate).replace("\\", "/")
        return result
    if isinstance(value, list):
        return [_absolute_texture_paths(item, resource_dir) for item in value]
    return value


def discover_flower_styles(
    entries: list[MaterialEntry],
    artist_cache: Path = DEFAULT_ARTIST_EFFECT_CACHE,
    *,
    require_styles: bool = True,
) -> tuple[list[FlowerStyle], list[MaterialEntry]]:
    """Load editable TextStyle resources and report sticker-only flower assets."""
    styles: list[FlowerStyle] = []
    unsupported: list[MaterialEntry] = []
    for entry in entries:
        root = artist_cache / entry.material_id
        style_files = sorted(root.glob("*/effectStyle.json")) if root.is_dir() else []
        if len(style_files) != 1:
            unsupported.append(entry)
            continue
        style_file = style_files[0]
        style = _read_json(style_file)
        styles.append(
            FlowerStyle(
                number=len(styles) + 1,
                rank=entry.rank,
                material_id=entry.material_id,
                name=entry.name,
                resource_dir=style_file.parent.resolve(),
                style=_absolute_texture_paths(style, style_file.parent),
            )
        )
    if not styles and require_styles:
        raise FlowerSfxLibraryError("素材草稿中没有已下载的可编辑花字样式")
    return styles, unsupported


def _find_resource_records(material_ids: set[str], database_root: Path) -> dict[str, dict]:
    """Read Jianying's cached HTTP responses for official asset metadata."""
    found: dict[str, dict] = {}

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            common = value.get("common_attr")
            if isinstance(common, dict):
                material_id = str(common.get("id") or "")
                if material_id in material_ids:
                    record = dict(common)
                    audio = value.get("audio_effect")
                    if isinstance(audio, dict):
                        record["audio_effect"] = dict(audio)
                    found[material_id] = record
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    for database in sorted(database_root.glob("*/rp.db")) if database_root.is_dir() else []:
        try:
            connection = sqlite3.connect(f"file:{database.as_posix()}?mode=ro", uri=True)
            for material_id in material_ids - found.keys():
                rows = connection.execute(
                    "SELECT response_body FROM http_cache WHERE instr(response_body, ?) > 0",
                    (material_id,),
                )
                for (body,) in rows:
                    try:
                        walk(json.loads(body))
                    except (TypeError, json.JSONDecodeError):
                        continue
            connection.close()
        except (OSError, sqlite3.Error):
            continue
    return found


def _download_paths(download_config: dict, cache_dir: Path, created_ms: int, modified_ms: int) -> list[Path]:
    result: list[tuple[int, Path]] = []
    for raw in download_config.get("list", []):
        if not isinstance(raw, dict):
            continue
        try:
            timestamp = int(raw.get("date"))
        except (TypeError, ValueError):
            continue
        path = cache_dir / str(raw.get("path") or "")
        if created_ms <= timestamp <= modified_ms and path.suffix.casefold() == ".mp3" and path.is_file():
            result.append((timestamp, path.resolve()))
    return [path for _, path in sorted(result)]


def _load_sfx_manifest(persistent_dir: Path) -> dict[str, Any]:
    manifest_path = persistent_dir / "sound_effects.json"
    if not manifest_path.is_file():
        return {"schema_version": 1, "assets": {}}
    try:
        manifest = _read_json(manifest_path)
    except (OSError, json.JSONDecodeError):
        return {"schema_version": 1, "assets": {}}
    if not isinstance(manifest, dict) or not isinstance(manifest.get("assets"), dict):
        return {"schema_version": 1, "assets": {}}
    return manifest


def _write_sfx_manifest(persistent_dir: Path, manifest: dict[str, Any]) -> None:
    persistent_dir.mkdir(parents=True, exist_ok=True)
    target = persistent_dir / "sound_effects.json"
    temporary = persistent_dir / f".{target.name}.{uuid.uuid4().hex}.tmp"
    temporary.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(temporary, target)


def _entry_dict(entry: MaterialEntry) -> dict[str, Any]:
    return {
        "rank": entry.rank,
        "material_id": entry.material_id,
        "name": entry.name,
        "category": entry.category,
        "subcategory": entry.subcategory,
    }


def _entry_from_dict(value: Any) -> MaterialEntry | None:
    if not isinstance(value, dict):
        return None
    try:
        return MaterialEntry(
            rank=int(value["rank"]),
            material_id=str(value["material_id"]),
            name=str(value["name"]),
            category=str(value["category"]),
            subcategory=str(value["subcategory"]),
        )
    except (KeyError, TypeError, ValueError):
        return None


def _persist_library_catalog(
    draft_name: str | Path,
    flowers: list[FlowerStyle],
    unsupported: list[MaterialEntry],
    sfx_entries: list[MaterialEntry],
    persistent_dir: Path,
) -> None:
    flower_entries: list[MaterialEntry] = []
    for flower in flowers:
        destination = persistent_dir / "flowers" / flower.material_id / "resource"
        if flower.resource_dir.resolve() != destination.resolve():
            shutil.copytree(flower.resource_dir, destination, dirs_exist_ok=True)
        flower_entries.append(MaterialEntry(
            rank=flower.rank,
            material_id=flower.material_id,
            name=flower.name,
            category="text",
            subcategory="text_special_effect",
        ))
    catalog = {
        "schema_version": 1,
        "source_draft": str(draft_name),
        "flowers": [_entry_dict(item) for item in flower_entries],
        "unsupported_flowers": [_entry_dict(item) for item in unsupported],
        "sound_effects": [_entry_dict(item) for item in sfx_entries],
    }
    persistent_dir.mkdir(parents=True, exist_ok=True)
    target = persistent_dir / "flower_sfx_library.json"
    temporary = persistent_dir / f".{target.name}.{uuid.uuid4().hex}.tmp"
    temporary.write_text(json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, target)


def _load_library_catalog(
    persistent_dir: Path,
    draft_name: str | Path,
    *,
    flower_text_enabled: bool = True,
    sound_effects_enabled: bool = True,
) -> tuple[list[MaterialEntry], list[MaterialEntry], list[MaterialEntry]] | None:
    path = persistent_dir / "flower_sfx_library.json"
    if not path.is_file():
        return None
    try:
        catalog = _read_json(path)
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(catalog, dict):
        return None
    saved_name = Path(str(catalog.get("source_draft") or "")).name
    requested_name = Path(str(draft_name)).name
    if _normalized_draft_name(saved_name) != _normalized_draft_name(requested_name):
        return None

    def entries(key: str) -> list[MaterialEntry]:
        raw = catalog.get(key)
        if not isinstance(raw, list):
            return []
        return [entry for item in raw if (entry := _entry_from_dict(item)) is not None]

    flowers = entries("flowers")
    sound_effects = entries("sound_effects")
    if (flower_text_enabled and not flowers) or (sound_effects_enabled and not sound_effects):
        return None
    return flowers, sound_effects, entries("unsupported_flowers")


def _expected_duration_us(record: dict[str, Any]) -> int:
    audio = record.get("audio_effect")
    if not isinstance(audio, dict):
        return 0
    try:
        return int(audio.get("duration_ms") or 0) * 1000
    except (TypeError, ValueError):
        return 0


def _duration_matches(actual_us: int, expected_us: int) -> bool:
    return expected_us <= 0 or abs(actual_us - expected_us) <= 100_000


def _record_download_url(record: dict[str, Any]) -> str:
    download_info = record.get("download_info")
    if isinstance(download_info, dict):
        url = str(download_info.get("url") or "").strip()
        if url:
            return url
    item_urls = record.get("item_urls")
    if isinstance(item_urls, list):
        return next((str(item).strip() for item in item_urls if str(item).strip()), "")
    return ""


def _persist_sfx_file(
    entry: MaterialEntry,
    source: Path,
    duration_us: int,
    verification: str,
    persistent_dir: Path,
    manifest: dict[str, Any],
) -> Path:
    audio_dir = persistent_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    target = audio_dir / f"{entry.material_id}.mp3"
    if source.resolve() != target.resolve():
        temporary = audio_dir / f".{entry.material_id}.{uuid.uuid4().hex}.tmp"
        shutil.copy2(source, temporary)
        os.replace(temporary, target)
    manifest.setdefault("assets", {})[entry.material_id] = {
        "name": entry.name,
        "path": f"audio/{target.name}",
        "duration_us": duration_us,
        "verification": verification,
    }
    return target.resolve()


def _restore_manifest_sfx(
    entry: MaterialEntry,
    record: dict[str, Any],
    persistent_dir: Path,
    manifest: dict[str, Any],
    duration_probe: Callable[[Path], int],
) -> tuple[Path, int] | None:
    saved = manifest.get("assets", {}).get(entry.material_id)
    if not isinstance(saved, dict):
        return None
    relative = Path(str(saved.get("path") or ""))
    if relative.is_absolute() or ".." in relative.parts:
        return None
    path = (persistent_dir / relative).resolve()
    if not path.is_file():
        return None
    try:
        duration_us = duration_probe(path)
    except (OSError, RuntimeError, ValueError):
        return None
    if not _duration_matches(duration_us, _expected_duration_us(record)):
        return None
    return path, duration_us


def _download_official_sfx(
    entry: MaterialEntry,
    record: dict[str, Any],
    persistent_dir: Path,
    duration_probe: Callable[[Path], int],
) -> tuple[Path, int] | None:
    url = _record_download_url(record)
    expected_us = _expected_duration_us(record)
    if not url or expected_us <= 0:
        return None
    audio_dir = persistent_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    temporary = audio_dir / f".{entry.material_id}.{uuid.uuid4().hex}.download"
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "LiveClipAgent/1.0"})
        with urllib.request.urlopen(request, timeout=60) as response, temporary.open("wb") as output:
            shutil.copyfileobj(response, output)
        duration_us = duration_probe(temporary)
        if not _duration_matches(duration_us, expected_us):
            return None
        target = audio_dir / f"{entry.material_id}.mp3"
        os.replace(temporary, target)
        return target.resolve(), duration_us
    except (OSError, RuntimeError, ValueError, urllib.error.URLError):
        return None
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


def map_sound_effects(
    entries: list[MaterialEntry],
    records: dict[str, dict],
    download_config: dict,
    cache_dir: Path,
    created_ms: int,
    modified_ms: int,
    duration_probe: Callable[[Path], int] = probe_audio_duration_us,
    persistent_dir: Path | None = None,
) -> list[SoundEffect]:
    """Resolve SFX into a durable material-id library without guessing cache files."""
    persistent_dir = persistent_dir or (cache_dir / "liveclip_verified_sfx")
    manifest = _load_sfx_manifest(persistent_dir)
    session_downloads = _download_paths(
        download_config, cache_dir, created_ms, modified_ms
    )
    results: list[SoundEffect] = []
    used_paths: set[Path] = set()
    pending: list[tuple[MaterialEntry, dict]] = []
    for entry in entries:
        record = records.get(entry.material_id) or {}
        restored = _restore_manifest_sfx(
            entry, record, persistent_dir, manifest, duration_probe
        )
        if restored is not None:
            path, duration_us = restored
            results.append(SoundEffect(
                number=0, rank=entry.rank, material_id=entry.material_id, name=entry.name,
                path=path, duration_us=duration_us, verification="persistent_manifest",
            ))
            used_paths.add(path)
            continue
        if not record:
            warnings.warn(
                f"跳过音效“{entry.name}”：剪映资源数据库缺少元数据，且持久化素材不存在",
                RuntimeWarning,
            )
            continue
        md5 = str(record.get("md5") or "").strip().casefold()
        path = cache_dir / f"{md5}.mp3" if md5 else None
        if path is not None and path.is_file():
            resolved = path.resolve()
            duration_us = duration_probe(resolved)
            durable = _persist_sfx_file(
                entry, resolved, duration_us, "official_md5", persistent_dir, manifest
            )
            results.append(SoundEffect(
                number=0, rank=entry.rank, material_id=entry.material_id, name=entry.name,
                path=durable, duration_us=duration_us, verification="official_md5",
            ))
            used_paths.add(resolved)
        else:
            pending.append((entry, record))

    for entry, record in pending:
        expected_us = _expected_duration_us(record)
        if expected_us <= 0:
            warnings.warn(
                f"跳过音效“{entry.name}”：没有可验证的 MD5 或时长",
                RuntimeWarning,
            )
            continue

        downloaded = _download_official_sfx(
            entry, record, persistent_dir, duration_probe
        )
        if downloaded is not None:
            path, duration_us = downloaded
            _persist_sfx_file(
                entry, path, duration_us, "official_download_duration_100ms",
                persistent_dir, manifest,
            )
            results.append(SoundEffect(
                number=0, rank=entry.rank, material_id=entry.material_id, name=entry.name,
                path=path, duration_us=duration_us,
                verification="official_download_duration_100ms",
            ))
            continue

        matches: list[tuple[int, Path, int]] = []
        for path in session_downloads:
            if path in used_paths:
                continue
            duration_us = duration_probe(path)
            difference = abs(duration_us - expected_us)
            if difference <= 100_000:
                matches.append((difference, path, duration_us))
        if len(matches) != 1:
            warnings.warn(
                f"跳过音效“{entry.name}”：官方地址恢复失败，转码缓存也无法唯一确认"
                f"（候选 {len(matches)} 个）",
                RuntimeWarning,
            )
            continue
        _, path, duration_us = matches[0]
        used_paths.add(path)
        durable = _persist_sfx_file(
            entry, path, duration_us, "official_duration_100ms", persistent_dir, manifest
        )
        results.append(SoundEffect(
            number=0, rank=entry.rank, material_id=entry.material_id, name=entry.name,
            path=durable, duration_us=duration_us, verification="official_duration_100ms",
        ))

    _write_sfx_manifest(persistent_dir, manifest)
    if not results:
        raise FlowerSfxLibraryError("素材草稿中没有可验证的音效素材")
    results.sort(key=lambda item: (item.rank, item.name))
    return [
        SoundEffect(
            number=index + 1, rank=item.rank, material_id=item.material_id,
            name=item.name, path=item.path, duration_us=item.duration_us,
            verification=item.verification,
        )
        for index, item in enumerate(results)
    ]


def discover_flower_sfx_library(
    draft_name: str | Path = "7月28",
    draft_root: Path = DEFAULT_DRAFT_ROOT,
    cache_dir: Path = DEFAULT_MUSIC_CACHE,
    artist_cache: Path = DEFAULT_ARTIST_EFFECT_CACHE,
    database_root: Path = DEFAULT_RESOURCE_DB_ROOT,
    duration_probe: Callable[[Path], int] = probe_audio_duration_us,
    persistent_dir: Path = DEFAULT_PERSISTENT_LIBRARY,
    *,
    flower_text_enabled: bool = True,
    sound_effects_enabled: bool = True,
) -> tuple[list[FlowerStyle], list[SoundEffect], list[MaterialEntry]]:
    try:
        source_draft, metadata = resolve_music_draft(draft_name, draft_root)
    except BgmLibraryError:
        catalog = _load_library_catalog(
            persistent_dir,
            draft_name,
            flower_text_enabled=flower_text_enabled,
            sound_effects_enabled=sound_effects_enabled,
        )
        if catalog is None:
            raise
        flower_entries, sfx_entries, unsupported = catalog
        flowers, missing_persistent = discover_flower_styles(
            flower_entries,
            persistent_dir / "flowers",
            require_styles=flower_text_enabled,
        )
        unsupported = [*unsupported, *missing_persistent]
        sfx = (
            map_sound_effects(
                sfx_entries,
                {},
                {"list": []},
                cache_dir,
                0,
                0,
                duration_probe,
                persistent_dir,
            )
            if sound_effects_enabled
            else []
        )
        return flowers, sfx, unsupported
    key_value = _read_json(source_draft / "key_value.json")
    flower_entries = extract_timeline_entries(key_value, "text_special_effect")
    sfx_entries = extract_timeline_entries(key_value, "sound_effect")
    flowers, unsupported = discover_flower_styles(
        flower_entries,
        artist_cache,
        require_styles=flower_text_enabled,
    )
    records = (
        _find_resource_records({item.material_id for item in sfx_entries}, database_root)
        if sound_effects_enabled
        else {}
    )
    created_ms = int(metadata.get("tm_draft_create", 0)) // 1000
    modified_ms = int(metadata.get("tm_draft_modified", 0)) // 1000
    sfx = (
        map_sound_effects(
            sfx_entries,
            records,
            _read_json(cache_dir / "downLoadcfg"),
            cache_dir,
            created_ms,
            modified_ms,
            duration_probe,
            persistent_dir,
        )
        if sound_effects_enabled
        else []
    )
    _persist_library_catalog(
        draft_name, flowers, unsupported, sfx_entries, persistent_dir
    )
    durable_flower_entries = [MaterialEntry(
        rank=item.rank,
        material_id=item.material_id,
        name=item.name,
        category="text",
        subcategory="text_special_effect",
    ) for item in flowers]
    durable_flowers, missing_persistent = discover_flower_styles(
        durable_flower_entries,
        persistent_dir / "flowers",
        require_styles=flower_text_enabled,
    )
    return durable_flowers, sfx, [*unsupported, *missing_persistent]


def _first_index(categories: list[str], wanted: set[str], reverse: bool = False) -> int | None:
    indices = range(len(categories) - 1, -1, -1) if reverse else range(len(categories))
    return next((index for index in indices if categories[index] in wanted), None)


def select_positions(segment_count: int, categories: list[str]) -> list[int]:
    if segment_count <= 0:
        return []
    categories = categories[:segment_count]
    front = _first_index(categories, {"爆点", "展示衣服"})
    middle = _first_index(categories, {"金句"})
    back = _first_index(categories, {"价格", "展示衣服"}, reverse=True)
    candidates = [
        0 if front is None else front,
        segment_count // 2 if middle is None else middle,
        segment_count - 1 if back is None else back,
    ]
    result: list[int] = []
    for candidate in candidates:
        if candidate not in result:
            result.append(candidate)
            continue
        alternatives = list(range(candidate + 1, segment_count)) + list(range(candidate - 1, -1, -1))
        alternative = next((item for item in alternatives if item not in result), None)
        if alternative is not None:
            result.append(alternative)
    return result


def _flower_text(position: int, categories: list[str]) -> str:
    category = categories[position] if position < len(categories) else ""
    return {
        "爆点": "爆款推荐",
        "金句": "亮点来了",
        "价格": "限时福利",
        "展示衣服": "上身真好看",
    }.get(category, "重点来了")


def _flower_material(style: FlowerStyle, text: str, material_id: str) -> dict:
    rich_style = copy.deepcopy(style.style)
    rich_style["range"] = [0, len(text)]
    rich_style["size"] = 10.0
    return {
        "add_type": 1,
        "alignment": 1,
        "check_flag": 15,
        "content": json.dumps({"text": text, "styles": [rich_style]}, ensure_ascii=False),
        "font_size": 10.0,
        "global_alpha": 1.0,
        "id": material_id,
        "is_rich_text": True,
        "name": f"liveclip:{style.name}",
        "style_name": style.name,
        "text_alpha": 1.0,
        "text_effect_id": style.material_id,
        "text_effect_path": str(style.resource_dir).replace("\\", "/"),
        "text_size": 30,
        "type": "text",
        "use_effect_default_color": True,
        "liveclip_flower_verified": True,
    }


def _sound_material(effect: SoundEffect, material_id: str, local_path: Path) -> dict:
    return {
        "duration": effect.duration_us,
        "id": material_id,
        "local_material_id": material_id,
        "music_id": effect.material_id,
        "name": effect.name,
        "path": str(local_path).replace("\\", "/"),
        "resource_id": effect.material_id,
        "source_from": "jianying_cache",
        "source_platform": "jianying",
        "type": "sound",
    }


def apply_flower_sfx(
    draft_path: Path,
    flowers: list[FlowerStyle],
    sound_effects: list[SoundEffect],
    *,
    max_flower_texts: int | None = None,
    max_sound_effects: int | None = None,
    flower_text_enabled: bool = True,
    sound_effects_enabled: bool = True,
    remove_opening_flower_text: bool = False,
) -> list[dict[str, Any]]:
    """Replace Agent-owned flower/SFX tracks in a plaintext target draft."""
    try:
        draft = load_legacy_writable_draft(draft_path)
    except DraftWriteCompatibilityError as exc:
        raise FlowerSfxLibraryError(str(exc)) from exc

    old_tracks = [
        track for track in draft.get("tracks", [])
        if track.get("name") in {AGENT_FLOWER_TRACK, AGENT_SFX_TRACK}
    ]
    old_ids = {
        segment.get("material_id")
        for track in old_tracks
        for segment in track.get("segments", [])
        if segment.get("material_id")
    }
    draft["tracks"] = [
        track for track in draft.get("tracks", [])
        if track.get("name") not in {AGENT_FLOWER_TRACK, AGENT_SFX_TRACK}
    ]
    materials = draft.setdefault("materials", {})
    materials.setdefault("texts", [])
    materials.setdefault("audios", [])
    materials["texts"] = [item for item in materials["texts"] if item.get("id") not in old_ids]
    materials["audios"] = [item for item in materials["audios"] if item.get("id") not in old_ids]

    # Remove the legacy opening badge even when it came from an older template
    # rather than the current Agent-owned track.
    if remove_opening_flower_text:
        opening_ids = set()
        for material in materials["texts"]:
            content = material.get("content", "")
            if isinstance(content, dict):
                text = str(content.get("text", ""))
            else:
                try:
                    parsed = json.loads(str(content))
                    text = str(parsed.get("text", "")) if isinstance(parsed, dict) else str(content)
                except (TypeError, ValueError, json.JSONDecodeError):
                    text = str(content or "")
            compact = text.replace(" ", "").replace("\n", "").strip()
            if compact.startswith("\u7206\u6b3e\u63a8\u8350") or compact in {"\u7206\u6b3e", "\u63a8\u8350\u6307\u6570"}:
                opening_ids.add(str(material.get("id")))
        if opening_ids:
            draft["tracks"] = [
                track for track in draft.get("tracks", [])
                if not any(str(segment.get("material_id")) in opening_ids for segment in track.get("segments", []))
            ]
            materials["texts"] = [item for item in materials["texts"] if str(item.get("id")) not in opening_ids]

    if not flower_text_enabled and not sound_effects_enabled:
        write_legacy_draft_files(draft_path, draft)
        return []

    audio_tracks = [
        track for track in draft.get("tracks", [])
        if track.get("type") == "audio"
        and track.get("name") not in {"__liveclip_bgm__", AGENT_SFX_TRACK}
        and track.get("segments")
    ]
    if not audio_tracks:
        raise FlowerSfxLibraryError("目标草稿没有主音频轨道，无法定位花字")
    main_audio = max(audio_tracks, key=lambda track: len(track.get("segments", [])))
    segments = main_audio["segments"]
    metadata_path = draft_path / "step4_segments.json"
    categories: list[str] = []
    if metadata_path.is_file():
        try:
            segment_metadata = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
            categories = [str(item.get("category") or "") for item in segment_metadata if isinstance(item, dict)]
        except (OSError, json.JSONDecodeError):
            categories = []
    positions = select_positions(len(segments), categories)
    requested_counts = []
    if flower_text_enabled and max_flower_texts is not None:
        requested_counts.append(max(0, int(max_flower_texts)))
    if sound_effects_enabled and max_sound_effects is not None:
        requested_counts.append(max(0, int(max_sound_effects)))
    if requested_counts:
        positions = positions[: max(requested_counts)]
    if flower_text_enabled and not flowers:
        raise FlowerSfxLibraryError("花字素材库为空")
    if sound_effects_enabled and not sound_effects:
        raise FlowerSfxLibraryError("音效素材库为空")

    applied: list[dict[str, Any]] = []
    for index, position in enumerate(positions):
        target = segments[position].get("target_timerange") or {}
        start = int(target.get("start", 0))
        duration = min(int(target.get("duration", 0)), 2_000_000)
        if duration <= 0:
            continue
        text = _flower_text(position, categories)
        style = flowers[index % len(flowers)] if flower_text_enabled else None
        effect = sound_effects[index % len(sound_effects)] if sound_effects_enabled else None
        if style is not None and (max_flower_texts is None or index < int(max_flower_texts)):
            text_id = str(uuid.uuid4()).upper()
            materials["texts"].append(_flower_material(style, text, text_id))
            draft["tracks"].append({
                "attribute": 0, "flag": 0, "id": str(uuid.uuid4()).upper(),
                "is_main_track": False, "name": AGENT_FLOWER_TRACK,
                "segments": [{
                    "id": str(uuid.uuid4()).upper(), "material_id": text_id,
                    "target_timerange": {"duration": duration, "start": start},
                    "extra_material_refs": [],
                    "clip": {
                        "alpha": 1, "flip": {"horizontal": False, "vertical": False},
                        "rotation": 0, "scale": {"x": 1.0, "y": 1.0},
                        "transform": {"x": 0.0, "y": 0.28},
                    },
                    "visible": True,
                }],
                "type": "text",
            })

        if effect is not None and (max_sound_effects is None or index < int(max_sound_effects)):
            local_path = draft_path / f"liveclip_sfx_{effect.material_id}.mp3"
            if effect.path.resolve() != local_path.resolve():
                shutil.copy2(effect.path, local_path)
            audio_id = str(uuid.uuid4()).upper()
            materials["audios"].append(_sound_material(effect, audio_id, local_path))
            sfx_duration = min(effect.duration_us, duration)
            draft["tracks"].append({
                "attribute": 0, "flag": 0, "id": str(uuid.uuid4()).upper(),
                "is_main_track": False, "name": AGENT_SFX_TRACK,
                "segments": [{
                    "extra_material_refs": [], "id": str(uuid.uuid4()).upper(),
                    "material_id": audio_id,
                    "source_timerange": {"duration": sfx_duration, "start": 0},
                    "speed": 1.0,
                    "target_timerange": {"duration": sfx_duration, "start": start},
                    "visible": True, "volume": 0.177827941,
                }],
                "type": "audio",
            })
        applied.append({
            "segment": position,
            "text": text,
            "flower": style.name if style is not None else "disabled",
            "sound_effect": effect.name if effect is not None else "disabled",
        })

    write_legacy_draft_files(draft_path, draft)
    return applied


def verify_flower_sfx(draft: dict) -> dict[str, Any]:
    text_materials = {
        str(item.get("id")): item
        for item in (draft.get("materials") or {}).get("texts", [])
        if isinstance(item, dict) and item.get("id")
    }
    tracks = [track for track in draft.get("tracks", []) if track.get("name") == AGENT_FLOWER_TRACK]
    failures: list[str] = []
    for track in tracks:
        for segment in track.get("segments", []):
            material = text_materials.get(str(segment.get("material_id")), {})
            path = Path(str(material.get("text_effect_path") or ""))
            try:
                rich = json.loads(str(material.get("content") or ""))
            except json.JSONDecodeError:
                rich = {}
            clip = segment.get("clip") or {}
            scale = clip.get("scale") or {}
            if not material.get("text_effect_id") or not path.is_dir():
                failures.append("flower_effect_resource_missing")
            if not rich.get("styles"):
                failures.append("flower_rich_style_missing")
            if float(scale.get("x") or 0) < 0.8 or float(scale.get("y") or 0) < 0.8:
                failures.append("flower_scale_too_small")
    return {
        "flower_track_count": len(tracks),
        "failures": failures,
        "verified": bool(tracks) and not failures,
    }
