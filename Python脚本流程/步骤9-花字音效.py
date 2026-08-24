"""步骤 9：从“7月28日”剪映素材草稿映射花字和音效。"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from live_clip_agent.flower_sfx_library import (
    FlowerSfxLibraryError,
    apply_flower_sfx,
    discover_flower_sfx_library,
    verify_flower_sfx,
)


def configured_material_library_root() -> Path | None:
    if os.environ.get("LIVE_CLIP_USE_JIANYING_MATERIAL_DRAFT", "").strip().casefold() in {
        "1", "true", "yes", "on",
    }:
        return None
    configured = os.environ.get("LIVE_CLIP_MATERIAL_LIBRARY_ROOT", "").strip()
    if configured:
        path = Path(os.path.expandvars(configured)).expanduser()
        if not path.is_absolute() and getattr(sys, "frozen", False):
            path = Path(sys.executable).resolve().parent.parent / path
        return path.resolve()
    if getattr(sys, "frozen", False):
        bundled = Path(sys.executable).resolve().parent.parent / "Material_Library"
        if bundled.is_dir():
            return bundled
    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="从剪映素材草稿添加花字和音效")
    parser.add_argument("draft_path", nargs="?", help="目标剪映草稿目录")
    parser.add_argument(
        "--material-draft",
        default=os.environ.get("LIVE_CLIP_MATERIAL_DRAFT", "7月28"),
        help="剪映素材草稿名称或路径（默认：7月28）",
    )
    parser.add_argument("--list-library", action="store_true", help="列出花字和音效映射")
    return parser.parse_args()


def _packaging_policy() -> dict:
    """Read the skill packaging limits without making the step skill-specific."""
    skill_path = os.environ.get("LIVE_CLIP_SKILL", "")
    if not skill_path:
        return {}
    try:
        data = json.loads(Path(skill_path).read_text(encoding="utf-8"))
        rules = data.get("packaging_rules", {}) if isinstance(data, dict) else {}
        return rules if isinstance(rules, dict) else {}
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return {}


def _feature_enabled(policy: dict, flag_name: str, limit_name: str) -> bool:
    """Treat an explicit zero limit as a disabled feature."""
    if not bool(policy.get(flag_name, True)):
        return False
    limit = policy.get(limit_name)
    try:
        return limit is None or int(limit) > 0
    except (TypeError, ValueError):
        return True


def _optional_packaging_gap(exc: FlowerSfxLibraryError) -> bool:
    message = str(exc)
    return any(
        token in message
        for token in (
            "没有已下载的可编辑花字样式",
            "花字素材库为空",
            "没有可验证的音效素材",
            "音效素材库为空",
            "素材草稿中没有已下载的可编辑花字样式",
        )
    )


def main() -> int:
    args = parse_args()
    try:
        policy = _packaging_policy()
        flower_text_enabled = _feature_enabled(
            policy, "flower_text_enabled", "max_flower_texts"
        )
        sound_effects_enabled = _feature_enabled(
            policy, "sound_effects_enabled", "max_sound_effects"
        )
        material_root = configured_material_library_root()
        discovery_options = {}
        requested_flower_text = True if args.list_library else flower_text_enabled
        requested_sound_effects = True if args.list_library else sound_effects_enabled
        if material_root is not None:
            persistent = material_root / "FlowerSfx_Library"
            if not (persistent / "flower_sfx_library.json").is_file():
                raise FlowerSfxLibraryError(f"统一剪映本地素材库不完整：{persistent}")
            # Force the library module down its durable-catalog branch. This
            # deliberately avoids reading or modifying Jianying root_meta_info.
            offline = material_root / "_offline_no_jianying_index"
            discovery_options = {
                "draft_root": offline,
                "cache_dir": persistent,
                "artist_cache": persistent / "flowers",
                "database_root": offline,
                "persistent_dir": persistent,
            }
            # The current production skill disables editable flower text. When
            # listing, also respect catalogs that contain only sticker flowers.
            requested_flower_text = flower_text_enabled
            if args.list_library:
                try:
                    catalog = json.loads(
                        (persistent / "flower_sfx_library.json").read_text(encoding="utf-8-sig")
                    )
                    requested_flower_text = bool(catalog.get("flowers"))
                except (OSError, ValueError, json.JSONDecodeError, AttributeError):
                    requested_flower_text = False
            print(f"[统一剪映本地素材库] {material_root}", flush=True)
        flowers, sound_effects, unsupported = discover_flower_sfx_library(
            args.material_draft,
            flower_text_enabled=requested_flower_text,
            sound_effects_enabled=requested_sound_effects,
            **discovery_options,
        )
        if args.list_library:
            print(f"剪映花字+音效素材库：{args.material_draft}")
            print("可编辑花字：")
            for item in flowers:
                print(f"  {item.number}. {item.name} [{item.material_id}]")
            for item in unsupported:
                print(f"  - {item.name}：贴纸型花字，已登记但不用于可编辑文字")
            print("音效：")
            for item in sound_effects:
                print(
                    f"  {item.number}. {item.name} ({item.duration_us / 1_000_000:.2f}s, "
                    f"{item.verification})"
                )
            return 0
        if not args.draft_path:
            raise FlowerSfxLibraryError("添加花字和音效时必须提供目标草稿目录")
        applied = apply_flower_sfx(
            Path(args.draft_path), flowers, sound_effects,
            max_flower_texts=policy.get("max_flower_texts"),
            max_sound_effects=policy.get("max_sound_effects"),
            flower_text_enabled=flower_text_enabled,
            sound_effects_enabled=sound_effects_enabled,
            remove_opening_flower_text=bool(policy.get("remove_opening_flower_text", False)),
        )
        draft = json.loads((Path(args.draft_path) / "draft_content.json").read_text(encoding="utf-8-sig"))
        evidence = verify_flower_sfx(draft)
        if not flower_text_enabled:
            sfx_count = sum(
                1 for track in draft.get("tracks", []) if track.get("name") == "__sfx__"
            )
            evidence = {
                **evidence,
                # V1 forbids flower text; sound effects remain optional.  A
                # missing SFX library must not turn successful flower cleanup
                # into a false delivery failure.
                "verified": evidence.get("flower_track_count") == 0,
                "flower_disabled_by_skill": True,
                "sfx_track_count": sfx_count,
            }
        if not evidence["verified"]:
            raise FlowerSfxLibraryError(f"花字写入后未通过结构门禁：{evidence}")
        print("花字+音效添加完成：")
        for item in applied:
            print(
                f"  seg{item['segment']} {item['flower']} / {item['text']} + "
                f"{item['sound_effect']}"
            )
        return 0
    except FlowerSfxLibraryError as exc:
        if _optional_packaging_gap(exc):
            print(f"花字+音效素材缺失，自动跳过可选包装步骤：{exc}", file=sys.stderr)
            return 0
        print(f"花字+音效添加失败：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
