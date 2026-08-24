"""Use downloaded music from a Jianying draft as the Agent BGM library."""

from __future__ import annotations

import json
import hashlib
import os
import shutil
import sqlite3
import subprocess
import tempfile
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from jianying_compat import (
    DraftWriteCompatibilityError,
    load_legacy_writable_draft,
    write_legacy_draft_files,
)


AGENT_BGM_TRACK = "__liveclip_bgm__"
DEFAULT_DRAFT_ROOT = Path(
    os.environ.get(
        "JIANYING_DRAFT_ROOT",
        Path.home() / "AppData/Local/JianyingPro/User Data/Projects/com.lveditor.draft",
    )
)
DEFAULT_MUSIC_CACHE = Path(
    os.environ.get(
        "JIANYING_MUSIC_CACHE",
        Path.home() / "AppData/Local/JianyingPro/User Data/Cache/music",
    )
)
DEFAULT_RESOURCE_DB_ROOT = Path(
    os.environ.get(
        "JIANYING_RESOURCE_DB_ROOT",
        Path.home() / "AppData/Local/JianyingPro/User Data/Cache/ressdk_db",
    )
)


class BgmLibraryError(RuntimeError):
    """Raised when a Jianying music draft cannot be mapped safely."""


@dataclass(frozen=True)
class MusicEntry:
    rank: int
    material_id: str
    name: str


@dataclass(frozen=True)
class BgmCandidate:
    number: int
    rank: int
    material_id: str
    name: str
    path: Path
    duration_us: int
    content_md5: str = ""
    verification: str = "download_order"
    official_duration_us: int = 0


def _read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError as exc:
        raise BgmLibraryError(f"缺少剪映素材映射文件：{path}") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise BgmLibraryError(f"无法读取剪映素材映射文件：{path}（{exc}）") from exc
    if not isinstance(data, dict):
        raise BgmLibraryError(f"剪映素材映射文件格式无效：{path}")
    return data


def _normalized_draft_name(value: str) -> str:
    value = "".join(str(value).split()).casefold()
    return value[:-1] if value.endswith("日") else value


def resolve_music_draft(name_or_path: str | Path, draft_root: Path = DEFAULT_DRAFT_ROOT) -> tuple[Path, dict]:
    """Resolve a draft by folder path or display name from root_meta_info.json."""
    value = str(name_or_path).strip()
    direct = Path(value).expanduser()
    if direct.is_dir():
        resolved = direct.resolve()
    elif (draft_root / value).is_dir():
        resolved = (draft_root / value).resolve()
    else:
        resolved = None

    index = _read_json(draft_root / "root_meta_info.json")
    rows = [row for row in index.get("all_draft_store", []) if isinstance(row, dict)]
    if resolved is not None:
        for row in rows:
            folder = Path(str(row.get("draft_fold_path") or "")).resolve()
            if folder == resolved:
                return resolved, row
        raise BgmLibraryError(f"草稿未登记在剪映索引中：{resolved}")

    wanted = _normalized_draft_name(value)
    matches = [row for row in rows if _normalized_draft_name(row.get("draft_name", "")) == wanted]
    if len(matches) != 1:
        detail = "未找到" if not matches else "匹配到多个"
        raise BgmLibraryError(f"{detail}剪映 BGM 草稿“{value}”")
    row = matches[0]
    folder = Path(str(row.get("draft_fold_path") or ""))
    if not folder.is_dir():
        raise BgmLibraryError(f"剪映 BGM 草稿目录不存在：{folder}")
    return folder.resolve(), row


def extract_music_entries(key_value: dict) -> list[MusicEntry]:
    """Extract unique timeline music records in Jianying rank order."""
    by_material: dict[str, MusicEntry] = {}
    for raw in key_value.values():
        if not isinstance(raw, dict) or raw.get("materialCategory") != "audio":
            continue
        if raw.get("materialSubcategory") != "music":
            continue
        material_id = str(raw.get("materialId") or "").strip()
        name = str(raw.get("materialName") or "").strip()
        try:
            rank = int(raw.get("rank"))
        except (TypeError, ValueError):
            continue
        if material_id and name:
            current = by_material.get(material_id)
            entry = MusicEntry(rank=rank, material_id=material_id, name=name)
            if current is None or entry.rank < current.rank:
                by_material[material_id] = entry
    entries = sorted(by_material.values(), key=lambda item: (item.rank, item.name))
    if not entries:
        raise BgmLibraryError("素材草稿中没有可用的音乐记录")
    return entries


def probe_audio_duration_us(path: Path) -> int:
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(path),
        ],
        capture_output=True,
        text=True,
    )
    try:
        duration_us = int(float(result.stdout.strip()) * 1_000_000)
    except (TypeError, ValueError) as exc:
        raise BgmLibraryError(f"无法读取音乐时长：{path}") from exc
    if result.returncode or duration_us <= 0:
        raise BgmLibraryError(f"无法读取音乐时长：{path}")
    return duration_us


def file_md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def map_music_cache(
    entries: list[MusicEntry],
    download_config: dict,
    cache_dir: Path,
    created_ms: int,
    modified_ms: int,
    duration_probe: Callable[[Path], int] = probe_audio_duration_us,
) -> list[BgmCandidate]:
    """Map ranked draft music to MP3 downloads made during that draft session."""
    downloads: list[tuple[int, Path]] = []
    for raw in download_config.get("list", []):
        if not isinstance(raw, dict):
            continue
        try:
            downloaded_ms = int(raw.get("date"))
        except (TypeError, ValueError):
            continue
        path = cache_dir / str(raw.get("path") or "")
        if created_ms <= downloaded_ms <= modified_ms and path.suffix.casefold() == ".mp3":
            downloads.append((downloaded_ms, path))
    downloads.sort(key=lambda item: item[0])
    groups: list[list[tuple[int, Path]]] = []
    for download in downloads:
        if not groups or download[0] - groups[-1][-1][0] > 60_000:
            groups.append([download])
        else:
            groups[-1].append(download)
    matching_groups = [group for group in groups if len(group) == len(entries)]
    if len(matching_groups) != 1:
        raise BgmLibraryError(
            f"BGM 映射不安全：素材草稿有 {len(entries)} 首音乐，"
            f"但创建期间找到 {len(matching_groups)} 个对应的连续下载批次"
        )
    downloads = matching_groups[0]
    missing = [path for _, path in downloads if not path.is_file()]
    if missing:
        raise BgmLibraryError(f"剪映音乐缓存已不存在：{missing[0]}")
    return [
        BgmCandidate(
            number=index + 1,
            rank=entry.rank,
            material_id=entry.material_id,
            name=entry.name,
            path=download[1].resolve(),
            duration_us=duration_probe(download[1]),
            content_md5=file_md5(download[1]),
            verification="download_order",
        )
        for index, (entry, download) in enumerate(zip(entries, downloads))
    ]


def _music_records(material_ids: set[str], database_root: Path) -> dict[str, dict]:
    found: dict[str, dict] = {}

    def walk(value: object) -> None:
        if isinstance(value, dict):
            material_id = str(value.get("id") or "")
            if material_id in material_ids and value.get("preview_url"):
                found[material_id] = dict(value)
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    for database in sorted(database_root.glob("*/rp.db")) if database_root.is_dir() else []:
        try:
            connection = sqlite3.connect(f"file:{database.as_posix()}?mode=ro", uri=True)
            for (body,) in connection.execute("SELECT response_body FROM http_cache"):
                try:
                    outer = json.loads(body)
                    walk(outer)
                    response = outer.get("response") if isinstance(outer, dict) else None
                    if isinstance(response, str):
                        walk(json.loads(response))
                except (TypeError, json.JSONDecodeError):
                    continue
            connection.close()
        except (OSError, sqlite3.Error):
            continue
    return found


def map_music_cache_verified(
    entries: list[MusicEntry],
    download_config: dict,
    cache_dir: Path,
    created_ms: int,
    modified_ms: int,
    database_root: Path = DEFAULT_RESOURCE_DB_ROOT,
    duration_probe: Callable[[Path], int] = probe_audio_duration_us,
) -> list[BgmCandidate]:
    """Resolve music IDs from Jianying official preview bytes, never download order."""
    downloads = []
    for raw in download_config.get("list", []):
        if not isinstance(raw, dict):
            continue
        try:
            timestamp = int(raw.get("date"))
        except (TypeError, ValueError):
            continue
        path = cache_dir / str(raw.get("path") or "")
        if created_ms <= timestamp <= modified_ms and path.suffix.casefold() == ".mp3" and path.is_file():
            downloads.append(path.resolve())
    records = _music_records({entry.material_id for entry in entries}, database_root)
    durations = {path: duration_probe(path) for path in downloads}
    result: list[BgmCandidate] = []
    verified_cache = cache_dir / "liveclip_verified"
    for entry in entries:
        record = records.get(entry.material_id)
        if not record:
            # A stale favourite can disappear from the local resource database. Keep
            # the original rank and expose only songs whose identity is provable.
            continue
        official_us = int(record.get("duration") or 0) * 1_000_000
        if official_us <= 0:
            raise BgmLibraryError(f"剪映音乐缺少官方时长：{entry.name}")
        preview_url = str(record.get("preview_url") or "").strip()
        if preview_url:
            verified_cache.mkdir(parents=True, exist_ok=True)
            official_path = verified_cache / f"{entry.material_id}.m4a"
            if not official_path.is_file():
                descriptor, temporary_name = tempfile.mkstemp(
                    prefix=f"{entry.material_id}.", suffix=".download", dir=verified_cache
                )
                os.close(descriptor)
                temporary = Path(temporary_name)
                try:
                    urllib.request.urlretrieve(preview_url, temporary)
                    duration_probe(temporary)
                    temporary.replace(official_path)
                except (OSError, urllib.error.URLError) as exc:
                    temporary.unlink(missing_ok=True)
                    raise BgmLibraryError(f"下载剪映官方音乐失败：{entry.name}：{exc}") from exc
            official_md5 = file_md5(official_path)
            matches = [path for path in downloads if file_md5(path) == official_md5]
            path = matches[0] if len(matches) == 1 else official_path.resolve()
            verification = "official_preview_md5"
        else:
            matches = [
                path for path, duration in durations.items()
                if abs(duration - official_us) <= 1_500_000
            ]
            if len(matches) != 1:
                raise BgmLibraryError(
                    f"BGM“{entry.name}”缺少官方音频指纹且无法按时长唯一映射："
                    f"官方 {official_us / 1_000_000:.1f}s，候选 {len(matches)} 个"
                )
            path = matches[0]
            verification = "official_duration_1_5s"
        result.append(BgmCandidate(
            number=entry.rank + 1,
            rank=entry.rank,
            material_id=entry.material_id,
            name=entry.name,
            path=path,
            duration_us=durations.get(path) or duration_probe(path),
            content_md5=file_md5(path),
            verification=verification,
            official_duration_us=official_us,
        ))
    if not result:
        raise BgmLibraryError("剪映资源数据库中没有可验证的 BGM")
    return result


def discover_bgm_candidates(
    draft_name: str | Path,
    draft_root: Path = DEFAULT_DRAFT_ROOT,
    cache_dir: Path = DEFAULT_MUSIC_CACHE,
    database_root: Path = DEFAULT_RESOURCE_DB_ROOT,
    duration_probe: Callable[[Path], int] = probe_audio_duration_us,
) -> list[BgmCandidate]:
    source_draft, metadata = resolve_music_draft(draft_name, draft_root)
    entries = extract_music_entries(_read_json(source_draft / "key_value.json"))
    downloads = _read_json(cache_dir / "downLoadcfg")
    created_ms = int(metadata.get("tm_draft_create", 0)) // 1000
    modified_ms = int(metadata.get("tm_draft_modified", 0)) // 1000
    if created_ms <= 0 or modified_ms < created_ms:
        raise BgmLibraryError("剪映素材草稿缺少有效的创建/修改时间")
    return map_music_cache_verified(
        entries, downloads, cache_dir, created_ms, modified_ms, database_root, duration_probe
    )


def discover_local_bgm_candidates(
    cache_dir: Path = DEFAULT_MUSIC_CACHE,
    duration_probe: Callable[[Path], int] = probe_audio_duration_us,
) -> list[BgmCandidate]:
    """Return usable local BGM files when the favourite draft is stale.

    Jianying may keep the downloaded bytes after the music draft's metadata
    or resource database has been compacted.  Recovery must be able to use
    those bytes instead of replaying the same missing-file failure.  Prefer
    the verified cache (material-id named files), then fall back to ordinary
    downloaded MP3s with a stable deterministic order.
    """
    roots = [cache_dir / "liveclip_verified", cache_dir]
    paths: list[Path] = []
    for root in roots:
        if not root.is_dir():
            continue
        for path in sorted(root.iterdir(), key=lambda item: item.name.casefold()):
            if path.is_file() and path.suffix.casefold() in {".mp3", ".m4a", ".wav", ".aac"}:
                if path not in paths:
                    paths.append(path.resolve())
    candidates: list[BgmCandidate] = []
    short_candidates: list[BgmCandidate] = []
    for index, path in enumerate(paths[:64], start=1):
        try:
            duration = duration_probe(path)
            if duration <= 0:
                continue
            material_id = path.stem
            candidate = BgmCandidate(
                number=index,
                rank=index - 1,
                material_id=material_id,
                name=f"本地BGM-{index}",
                path=path,
                duration_us=duration,
                content_md5=file_md5(path),
                verification="local_cache_fallback",
            )
            (candidates if duration >= 20_000_000 else short_candidates).append(candidate)
        except (OSError, BgmLibraryError):
            continue
    if not candidates:
        candidates = short_candidates
    if not candidates:
        raise BgmLibraryError(f"本地 BGM 库没有可读取的音频：{cache_dir}")
    return candidates


def discover_bgm_candidates_with_fallback(
    library_draft: str | Path,
    *,
    cache_dir: Path = DEFAULT_MUSIC_CACHE,
    database_root: Path = DEFAULT_RESOURCE_DB_ROOT,
    duration_probe: Callable[[Path], int] = probe_audio_duration_us,
) -> tuple[list[BgmCandidate], str]:
    """Discover the configured library, then autonomously use local cache."""
    try:
        return discover_bgm_candidates(
            library_draft, cache_dir=cache_dir,
            database_root=database_root, duration_probe=duration_probe,
        ), "configured_library"
    except BgmLibraryError as first_error:
        candidates = discover_local_bgm_candidates(cache_dir, duration_probe)
        return candidates, f"local_cache_fallback:{first_error}"


def select_bgm(candidates: list[BgmCandidate], number: int = 3, name: str | None = None) -> BgmCandidate:
    if not candidates:
        raise BgmLibraryError("BGM 候选列表为空")
    if name and name.strip():
        wanted = " ".join(name.split()).casefold()
        exact = [item for item in candidates if " ".join(item.name.split()).casefold() == wanted]
        matches = exact or [item for item in candidates if wanted in " ".join(item.name.split()).casefold()]
        if len(matches) != 1:
            detail = "未找到" if not matches else "匹配到多个"
            raise BgmLibraryError(f"{detail} BGM“{name}”")
        return matches[0]
    # Old pipeline values remain accepted. The historical default 10 now picks jazz.
    legacy_aliases = {6: 1, 7: 2, 8: 3, 9: 4, 10: 3}
    selected_number = legacy_aliases.get(number, number)
    for item in candidates:
        if item.number == selected_number:
            return item
    raise BgmLibraryError(f"BGM 序号 {number} 无效，可选范围为 1-{len(candidates)}")


def timeline_duration(draft: dict) -> int:
    max_end = 0
    for track in draft.get("tracks", []):
        if track.get("name") in {AGENT_BGM_TRACK, "__sfx__"}:
            continue
        for segment in track.get("segments", []):
            target = segment.get("target_timerange") or {}
            max_end = max(max_end, int(target.get("start", 0)) + int(target.get("duration", 0)))
    return max_end


def _audio_material(candidate: BgmCandidate, material_id: str, local_path: Path) -> dict:
    return {
        "app_id": "", "category_id": "", "category_name": "", "check_flag": 0,
        "copyright_limit_type": "", "duration": candidate.duration_us,
        "effect_id": "", "formula_id": "", "id": material_id,
        "intensifies_path": "", "is_ai_clone_tone": False,
        "is_text_edit_overdub": False, "is_ugc": False,
        "local_material_id": material_id, "music_id": candidate.material_id,
        "name": candidate.name, "path": str(local_path).replace("\\", "/"),
        "query": "", "request_id": "", "resource_id": candidate.material_id,
        "search_id": "", "source_from": "jianying_cache", "source_platform": "jianying",
        "team_id": "", "text_id": "", "tone_category_id": "",
        "tone_category_name": "", "tone_effect_id": "", "tone_effect_name": "",
        "tone_platform": "", "tone_second_category_id": "",
        "tone_second_category_name": "", "tone_speaker": "", "tone_type": "",
        "type": "sound", "video_id": "", "wave_points": "",
    }


def apply_bgm_to_draft(draft_path: Path, candidate: BgmCandidate) -> int:
    """Copy a selected cache file into a plaintext draft and replace Agent BGM."""
    try:
        draft = load_legacy_writable_draft(draft_path)
    except DraftWriteCompatibilityError as exc:
        raise BgmLibraryError(str(exc)) from exc

    old_tracks = [track for track in draft.get("tracks", []) if track.get("name") == AGENT_BGM_TRACK]
    old_material_ids = {
        segment.get("material_id")
        for track in old_tracks
        for segment in track.get("segments", [])
        if segment.get("material_id")
    }
    draft["tracks"] = [track for track in draft.get("tracks", []) if track.get("name") != AGENT_BGM_TRACK]
    materials = draft.setdefault("materials", {}).setdefault("audios", [])
    draft["materials"]["audios"] = [item for item in materials if item.get("id") not in old_material_ids]

    total_duration = timeline_duration(draft)
    if total_duration <= 0:
        raise BgmLibraryError("目标草稿时间线为空，无法添加 BGM")
    use_duration = min(total_duration, candidate.duration_us)
    suffix = candidate.path.suffix if candidate.path.suffix else ".m4a"
    local_path = draft_path / f"liveclip_bgm_{candidate.material_id}{suffix}"
    if candidate.path.resolve() != local_path.resolve():
        shutil.copy2(candidate.path, local_path)
    source_md5 = candidate.content_md5 or file_md5(candidate.path)
    copied_md5 = file_md5(local_path)
    if copied_md5 != source_md5:
        raise BgmLibraryError(
            f"BGM 复制校验失败：素材 {candidate.material_id} 的音频指纹不一致"
        )
    material_id = str(uuid.uuid4()).upper()
    draft["materials"]["audios"].append(_audio_material(candidate, material_id, local_path))
    draft["tracks"].append({
        "attribute": 0,
        "flag": 0,
        "id": str(uuid.uuid4()).upper(),
        "is_default_name": False,
        "name": AGENT_BGM_TRACK,
        "segments": [{
            "caption_info": None, "cartoon": False, "clip": None,
            "common_keyframes": [], "enable_adjust": False,
            "enable_color_correct_adjust": False, "enable_color_curves": True,
            "enable_color_match_adjust": False, "enable_color_wheels": True,
            "enable_lut": False, "enable_smart_color_adjust": False,
            "extra_material_refs": [], "group_id": "", "hdr_settings": None,
            "id": str(uuid.uuid4()).upper(), "intensifies_audio": False,
            "is_placeholder": False, "is_tone_modify": False,
            "keyframe_refs": [], "last_nonzero_volume": 1,
            "material_id": material_id, "render_index": 0,
            "responsive_layout": {"enable": False, "horizontal_pos_layout": 0,
                                  "size_layout": 0, "target_follow": "",
                                  "vertical_pos_layout": 0},
            "reverse": False,
            "source_timerange": {"duration": use_duration, "start": 0},
            "speed": 1,
            "target_timerange": {"duration": use_duration, "start": 0},
            "template_id": "", "template_scene": "default",
            "track_attribute": 0, "track_render_index": 0,
            "uniform_scale": {"on": True, "value": 1.0},
            "visible": True, "volume": 0.177827941,
        }],
        "type": "audio",
    })
    draft["duration"] = total_duration
    draft.setdefault("liveclip_evidence", {})["bgm"] = {
        "material_id": candidate.material_id,
        "name": candidate.name,
        "source_path": str(candidate.path.resolve()),
        "local_path": str(local_path.resolve()),
        "content_md5": copied_md5,
        "duration_us": candidate.duration_us,
        "used_duration_us": use_duration,
        "verification": candidate.verification,
        "official_duration_us": candidate.official_duration_us,
    }
    write_legacy_draft_files(draft_path, draft)
    return use_duration


def repair_missing_bgm_files(
    draft_path: Path,
    cache_dir: Path = DEFAULT_MUSIC_CACHE,
) -> bool:
    """Repair native Jianying drafts by restoring missing BGM bytes in place.

    Version 8.9 native drafts are intentionally read-only to the legacy JSON
    writer.  Their track/material metadata is still auditable in
    ``draft_info.json``; if only the copied audio file disappeared, restoring
    that file is the safe mutation and avoids rewriting the native container.
    """
    info_path = draft_path / "draft_info.json"
    try:
        info = _read_json(info_path)
    except BgmLibraryError:
        return False
    materials = {
        str(item.get("id")): item
        for item in (info.get("materials") or {}).get("audios", [])
        if isinstance(item, dict) and item.get("id")
    }
    tracks = [track for track in info.get("tracks", []) if track.get("name") == AGENT_BGM_TRACK]
    repaired = False
    for track in tracks:
        for segment in track.get("segments", []):
            material = materials.get(str(segment.get("material_id")), {})
            target = Path(str(material.get("path") or ""))
            if not target or target.is_file():
                continue
            music_id = str(material.get("music_id") or material.get("resource_id") or "")
            expected_md5 = str(
                ((info.get("liveclip_evidence") or {}).get("bgm") or {}).get("content_md5") or ""
            ).lower()
            candidates = []
            verified = cache_dir / "liveclip_verified"
            if music_id:
                candidates.extend(verified.glob(f"{music_id}.*"))
            candidates.extend(cache_dir.glob("*.mp3"))
            candidates.extend(cache_dir.glob("*.m4a"))
            source = None
            for candidate in candidates:
                if not candidate.is_file():
                    continue
                if expected_md5 and file_md5(candidate).lower() == expected_md5:
                    source = candidate
                    break
                if not expected_md5 and music_id and candidate.stem == music_id:
                    source = candidate
                    break
            if source is None:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            repaired = True
    return repaired


def verify_bgm_mapping(draft: dict, draft_path: Path) -> dict:
    tracks = [track for track in draft.get("tracks", []) if track.get("name") == AGENT_BGM_TRACK]
    evidence = (draft.get("liveclip_evidence") or {}).get("bgm") or {}
    failures: list[str] = []
    if len(tracks) != 1 or len(tracks[0].get("segments", [])) != 1:
        failures.append("agent_bgm_track_not_unique")
    materials = {
        str(item.get("id")): item
        for item in (draft.get("materials") or {}).get("audios", [])
        if isinstance(item, dict) and item.get("id")
    }
    if tracks:
        segment = tracks[0].get("segments", [{}])[0]
        material = materials.get(str(segment.get("material_id")), {})
        # Jianying can rewrite the draft after export (especially 8.9 native
        # storage) and drop our auxiliary ``liveclip_evidence`` object while
        # preserving the actual BGM track/material.  The old verifier then
        # reported material_id_mismatch + local_audio_missing even though the
        # BGM was present and copied into the draft.  Recover the evidence from
        # the authoritative track/material in that case.  Keep a real mismatch
        # blocking when both sides are present, so an unrelated audio track is
        # never accepted as the requested BGM.
        material_music_id = str(material.get("music_id") or material.get("resource_id") or "")
        evidence_music_id = str(evidence.get("material_id") or "")
        recovered = not evidence_music_id and bool(material_music_id)
        expected_music_id = evidence_music_id or material_music_id
        if evidence_music_id and material_music_id and material_music_id != evidence_music_id:
            failures.append("material_id_mismatch")
        local = Path(str(material.get("path") or ""))
        if not local.is_file():
            failures.append("local_audio_missing")
        expected_md5 = str(evidence.get("content_md5") or "")
        if local.is_file() and not expected_md5:
            expected_md5 = file_md5(local)
            recovered = True
        elif local.is_file() and file_md5(local) != expected_md5:
            failures.append("audio_fingerprint_mismatch")
        if local.is_file() and draft_path.resolve() not in local.resolve().parents:
            failures.append("audio_not_copied_into_draft")
        if recovered and not failures:
            evidence = {
                **evidence,
                "material_id": expected_music_id,
                "name": material.get("name"),
                "content_md5": expected_md5,
                "verification": "draft_track_recovered",
            }
    return {
        "material_id": evidence.get("material_id"),
        "name": evidence.get("name"),
        "content_md5": evidence.get("content_md5"),
        "verification": evidence.get("verification"),
        "failures": failures,
        "verified": bool(evidence) and not failures,
    }
