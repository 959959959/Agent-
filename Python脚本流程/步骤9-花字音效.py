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


def main() -> int:
    args = parse_args()
    try:
        flowers, sound_effects, unsupported = discover_flower_sfx_library(args.material_draft)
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
        applied = apply_flower_sfx(Path(args.draft_path), flowers, sound_effects)
        draft = json.loads((Path(args.draft_path) / "draft_content.json").read_text(encoding="utf-8-sig"))
        evidence = verify_flower_sfx(draft)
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
        print(f"花字+音效添加失败：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
