"""步骤 12：精确修改“字幕”轨道的字号、字体、描边和关键词高亮。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from jianying_compat import (
    DraftWriteCompatibilityError,
    load_legacy_writable_draft,
    write_legacy_draft_files,
)

from live_clip_agent.subtitle_style import (
    SubtitleStyleError,
    apply_subtitle_style,
    verify_subtitle_style,
)


def apply_style(draft_path: str | Path) -> int:
    root = Path(draft_path)
    draft = load_legacy_writable_draft(root)
    applied = apply_subtitle_style(draft)
    evidence = verify_subtitle_style(draft)
    if not evidence["verified"] or evidence["styled_count"] != applied:
        raise SubtitleStyleError(f"字幕样式写入后未通过结构门禁：{evidence}")
    write_legacy_draft_files(root, draft)
    print(f"已处理 {applied} 条字幕；字号与富文本样式门禁通过")
    return applied


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    try:
        apply_style(sys.argv[1])
        return 0
    except (
        OSError,
        ValueError,
        json.JSONDecodeError,
        SubtitleStyleError,
        DraftWriteCompatibilityError,
    ) as exc:
        print(f"字幕样式处理失败：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
