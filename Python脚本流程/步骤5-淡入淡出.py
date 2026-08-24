"""步骤5：把可见的剪映原生淡入淡出绑定到每段主音频。

普通旧草稿保持200ms淡入淡出。步骤4生成的纯口播时间轴不含静音垫，
因此自动改用12ms防爆音淡化，既避免拼接点击声，也不会明显压低字头字尾。
步骤会把旧的烘焙音频引用恢复为原始 ``clip_*.mp3``，因此重复执行不会叠加淡化。

用法: python "步骤5-淡入淡出.py" <草稿路径>
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path


FADE_MS = 200
FADED_SUFFIX = "_fade200"
SPEECH_END_FADE_MS = 200
SPEECH_ONLY_FADE_MS = 12


def _probe_duration_seconds(path: Path) -> float:
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if result.returncode != 0 or not result.stdout.strip():
        raise RuntimeError(f"无法读取音频时长: {path.name}: {result.stderr.strip()}")
    return float(result.stdout.strip())


def _base_audio_name(name: str) -> str:
    path = Path(name)
    stem = path.stem
    if stem.endswith(FADED_SUFFIX):
        stem = stem[: -len(FADED_SUFFIX)]
    return f"{stem}{path.suffix or '.mp3'}"


def _draft_media_path(raw_path: str, output_name: str, output_file: Path) -> str:
    if "##_draftpath_placeholder" in raw_path and "##/" in raw_path:
        return f"{raw_path[:raw_path.index('##/') + 3]}{output_name}"
    return str(output_file)


def _bake_fade(source: Path, output: Path, fade_ms: int = FADE_MS) -> int:
    duration = _probe_duration_seconds(source)
    fade_seconds = min(fade_ms / 1000.0, duration / 2.0)
    fade_out_start = max(0.0, duration - fade_seconds)
    temp = output.with_name(f"{output.stem}.tmp{output.suffix}")
    filters = (
        f"afade=t=in:st=0:d={fade_seconds:.6f},"
        f"afade=t=out:st={fade_out_start:.6f}:d={fade_seconds:.6f}"
    )
    result = subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error", "-i", str(source),
            "-af", filters, "-codec:a", "libmp3lame", "-q:a", "2", str(temp),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if result.returncode != 0 or not temp.is_file():
        temp.unlink(missing_ok=True)
        raise RuntimeError(f"音频淡化渲染失败: {source.name}: {result.stderr.strip()}")
    temp.replace(output)
    return int(round(_probe_duration_seconds(output) * 1_000_000))


def _uid() -> str:
    return str(uuid.uuid4()).upper()


def _load_native_fade_ids(draft_path: Path) -> tuple[str, str]:
    override_path = draft_path / "step5_native_fade_task_override.json"
    standard_id = ""
    protected_id = ""
    if override_path.is_file():
        try:
            value = json.loads(override_path.read_text(encoding="utf-8-sig"))
            if value.get("scope") == "task_local_only":
                standard_id = str(value.get("native_fade_material_id") or "")
                protected_id = str(value.get("speech_end_fade_material_id") or "")
        except (OSError, UnicodeError, json.JSONDecodeError):
            pass
    return standard_id or _uid(), protected_id or _uid()


def add_fades(draft_path: str | Path) -> bool:
    draft_path = Path(draft_path)
    dc_path = draft_path / "draft_content.json"
    if not dc_path.is_file():
        raise FileNotFoundError(f"draft_content.json 不存在: {dc_path}")

    draft = json.loads(dc_path.read_text(encoding="utf-8"))
    materials = draft.setdefault("materials", {})
    audio_materials = {
        str(item.get("id")): item
        for item in materials.get("audios", [])
        if item.get("id")
    }
    audio_tracks = [
        track for track in draft.get("tracks", [])
        if track.get("type") == "audio"
        and not str(track.get("name") or "").startswith("__")
    ]
    # A completed draft also contains __sfx__ and __liveclip_bgm__ tracks.
    # Step 5 is safely resumable only when it binds fades to the primary
    # narration track and leaves those later-stage audio materials untouched.
    narration_track = next(
        (track for track in audio_tracks if not str(track.get("name") or "").strip()),
        audio_tracks[0] if audio_tracks else None,
    )
    audio_segments = list((narration_track or {}).get("segments", []))
    if not audio_segments:
        raise RuntimeError("草稿中没有可处理的音频片段")

    step4_segments_path = draft_path / "step4_segments.json"
    step4_segments = []
    if step4_segments_path.is_file():
        try:
            value = json.loads(step4_segments_path.read_text(encoding="utf-8-sig"))
            if isinstance(value, list):
                step4_segments = value
        except (OSError, UnicodeError, json.JSONDecodeError):
            step4_segments = []
    speech_only_mode = bool(
        len(step4_segments) == len(audio_segments)
        and step4_segments
        and all(bool(item.get("speech_only_timeline")) for item in step4_segments)
    )
    fade_ms = SPEECH_ONLY_FADE_MS if speech_only_mode else FADE_MS
    speech_end_fade_ms = SPEECH_ONLY_FADE_MS if speech_only_mode else SPEECH_END_FADE_MS

    # Restore original clip files if an older run baked a linear fade into
    # ``*_fade200.mp3``. Native fade metadata is visible and adjustable in
    # Jianying, while restoring the source prevents double attenuation.
    legacy_fade_ids = {
        str(item.get("id")) for item in materials.get("audio_fades", []) if item.get("id")
    }
    standard_fade_id, protected_fade_id = _load_native_fade_ids(draft_path)
    legacy_fade_ids.update({standard_fade_id, protected_fade_id})
    materials["audio_fades"] = [
        {
            "fade_in_duration": fade_ms * 1000,
            "fade_out_duration": fade_ms * 1000,
            "id": standard_fade_id,
            "type": "audio_fade",
        },
        {
            "fade_in_duration": fade_ms * 1000,
            "fade_out_duration": speech_end_fade_ms * 1000,
            "id": protected_fade_id,
            "type": "audio_fade",
        },
    ]

    restored: dict[str, dict[str, object]] = {}
    manifest_segments: list[dict[str, object]] = []
    for index, segment in enumerate(audio_segments):
        material_id = str(segment.get("material_id") or "")
        material = audio_materials.get(material_id)
        if material is None:
            raise RuntimeError(f"音频片段缺少素材引用: {material_id or '(empty)'}")
        if material_id not in restored:
            current_name = str(material.get("name") or Path(str(material.get("path") or "audio.mp3")).name)
            base_name = _base_audio_name(current_name)
            source = draft_path / base_name
            if not source.is_file():
                raise FileNotFoundError(f"找不到原始音频切片: {source}")
            duration_us = int(round(_probe_duration_seconds(source) * 1_000_000))
            material["name"] = base_name
            material["path"] = _draft_media_path(str(material.get("path") or ""), base_name, source)
            material["duration"] = duration_us
            restored[material_id] = {
                "source": base_name,
                "duration_us": duration_us,
            }
        info = restored[material_id]
        duration_us = int(info["duration_us"])
        fade_id = protected_fade_id if index == len(audio_segments) - 1 else standard_fade_id
        fade_in_ms = fade_ms
        fade_out_ms = speech_end_fade_ms if index == len(audio_segments) - 1 else fade_ms
        segment["extra_material_refs"] = [
            ref for ref in (segment.get("extra_material_refs") or [])
            if str(ref) not in legacy_fade_ids
        ] + [fade_id]
        for key in ("source_timerange", "target_timerange"):
            timerange = segment.get(key)
            if isinstance(timerange, dict):
                timerange["duration"] = duration_us
        manifest_segments.append({
            "index": index,
            "segment_id": segment.get("id"),
            "material_id": material_id,
            "source": info["source"],
            "fade_in_ms": min(fade_in_ms, duration_us // 2000),
            "fade_out_ms": min(fade_out_ms, duration_us // 2000),
            "fade_material_id": fade_id,
            "speech_end_protected": index == len(audio_segments) - 1,
            "duration_us": duration_us,
            "mode": "jianying_native",
        })

    # MP3 re-encoding can change duration by a few milliseconds. Reflow every
    # target range so there are no gaps, and keep the already reordered video
    # segments exactly aligned with the baked audio before step 6 optionally
    # replaces them with visual matches.
    cursor_us = 0
    audio_durations: list[int] = []
    for segment in audio_segments:
        duration_us = int(audio_materials[str(segment.get("material_id"))]["duration"])
        source_range = segment.setdefault("source_timerange", {})
        target_range = segment.setdefault("target_timerange", {})
        source_range["start"] = 0
        source_range["duration"] = duration_us
        target_range["start"] = cursor_us
        target_range["duration"] = duration_us
        audio_durations.append(duration_us)
        cursor_us += duration_us

    video_track = next(
        (track for track in draft.get("tracks", []) if track.get("type") == "video"), None
    )
    if video_track and len(video_track.get("segments", [])) == len(audio_segments):
        target_start_us = 0
        for segment, duration_us in zip(video_track["segments"], audio_durations):
            source_range = segment.get("source_timerange") or {}
            source_duration_us = max(1, int(source_range.get("duration", duration_us)))
            segment["target_timerange"] = {
                "start": target_start_us,
                "duration": duration_us,
            }
            segment["speed"] = source_duration_us / max(1, duration_us)
            target_start_us += duration_us
    draft["duration"] = cursor_us

    for filename in ("draft_content.json", "draft_info.json", "template-2.tmp"):
        (draft_path / filename).write_text(
            json.dumps(draft, ensure_ascii=False, indent=4), encoding="utf-8"
        )
    override = {
        "schema_version": 2,
        "scope": "task_local_only",
        "draft": draft_path.name,
        "native_fade_material_id": standard_fade_id,
        "speech_end_fade_material_id": protected_fade_id,
        "fade_in_ms": fade_ms,
        "fade_out_ms": fade_ms,
        "speech_end_fade_out_ms": speech_end_fade_ms,
        "speech_only_timeline": speech_only_mode,
        "audio_segment_ids": [str(item.get("id") or "") for item in audio_segments],
    }
    (draft_path / "step5_native_fade_task_override.json").write_text(
        json.dumps(override, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    manifest = {
        "schema_version": 2,
        "mode": "jianying_native",
        "ui_visible": True,
        "fade_in_ms": fade_ms,
        "fade_out_ms": fade_ms,
        "speech_end_fade_out_ms": speech_end_fade_ms,
        "speech_only_timeline": speech_only_mode,
        "segments": manifest_segments,
    }
    (draft_path / "step5_audio_fades.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("音频淡入淡出完成：")
    print(f"  已绑定到 {len(manifest_segments)} 个剪映原生音频片段")
    print(f"  普通片段: {fade_ms}ms 淡入 + {fade_ms}ms 淡出")
    print(f"  最终语音片段: {fade_ms}ms 淡入 + {speech_end_fade_ms}ms 保护淡出")
    if speech_only_mode:
        print("  纯口播模式: 无静音垫，仅保留12ms防爆音淡化")
    print("  模式: jianying_native（草稿界面可见）")
    return True


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    try:
        add_fades(sys.argv[1])
    except Exception as exc:
        print(f"步骤5失败: {exc}", file=sys.stderr)
        sys.exit(1)
