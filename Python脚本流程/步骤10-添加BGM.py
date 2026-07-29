"""步骤 10：从剪映素材草稿选择并添加 BGM。"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from live_clip_agent.bgm_library import (
    BgmLibraryError,
    apply_bgm_to_draft,
    discover_bgm_candidates,
    select_bgm,
    verify_bgm_mapping,
)


def add_bgm(
    draft_path: str | Path,
    bgm: int = 10,
    bgm_name: str | None = None,
    library_draft: str | Path = "7月28",
) -> bool:
    candidates = discover_bgm_candidates(library_draft)
    selected = select_bgm(candidates, bgm, bgm_name)
    used_duration = apply_bgm_to_draft(Path(draft_path), selected)
    print(f"BGM 已添加：{selected.number}. {selected.name}")
    print(f"  素材草稿：{library_draft}")
    print(f"  音量：-15dB (0.178)")
    print(f"  时长：{used_duration / 1_000_000:.1f}s")
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="从剪映素材草稿选择并添加 BGM")
    parser.add_argument("draft_path", nargs="?", help="目标剪映草稿目录")
    parser.add_argument(
        "--bgm", type=int, default=10,
        help="BGM 序号 1-4；0 表示关闭；旧值 6-10 继续兼容",
    )
    parser.add_argument("--bgm-name", help="按完整名称或唯一名称片段选择 BGM")
    parser.add_argument(
        "--bgm-draft",
        default=os.environ.get("LIVE_CLIP_BGM_DRAFT", "7月28"),
        help="作为音乐库的剪映草稿名称或路径（默认：7月28）",
    )
    parser.add_argument("--list-bgm", action="store_true", help="列出素材草稿中的可用音乐")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        candidates = discover_bgm_candidates(args.bgm_draft)
        if args.list_bgm:
            print(f"剪映 BGM 素材库：{args.bgm_draft}")
            for item in candidates:
                print(f"  {item.number}. {item.name} ({item.duration_us / 1_000_000:.1f}s)")
            return 0
        if args.bgm == 0:
            print("BGM 已关闭")
            return 0
        if not args.draft_path:
            raise BgmLibraryError("添加 BGM 时必须提供目标草稿目录")
        selected = select_bgm(candidates, args.bgm, args.bgm_name)
        used_duration = apply_bgm_to_draft(Path(args.draft_path), selected)
        draft = json.loads(
            (Path(args.draft_path) / "draft_content.json").read_text(encoding="utf-8-sig")
        )
        evidence = verify_bgm_mapping(draft, Path(args.draft_path))
        if not evidence["verified"]:
            raise BgmLibraryError(f"BGM 写入后未通过素材指纹门禁：{evidence}")
        print(f"BGM 已添加：{selected.number}. {selected.name}")
        print(f"  素材 ID：{selected.material_id}")
        print(f"  音频 MD5：{evidence['content_md5']}")
        print(f"  音量：-15dB (0.178)")
        print(f"  时长：{used_duration / 1_000_000:.1f}s")
        return 0
    except BgmLibraryError as exc:
        print(f"BGM 添加失败：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
