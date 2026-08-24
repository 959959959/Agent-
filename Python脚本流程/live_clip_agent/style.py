"""可追溯、非随机的样式包选择。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .contracts import ContractError, load_style_pack


def load_history(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ContractError("样式历史必须是数组")
    return data


def choose_style_pack(
    candidates: list[Path],
    task_id: str,
    history: list[dict[str, Any]],
    max_consecutive_same_pack: int = 1,
) -> tuple[Path, dict[str, Any]]:
    if not candidates:
        raise ContractError("没有可用样式包")
    loaded = [(path.resolve(), load_style_pack(path)) for path in candidates]
    recent_id = history[-1].get("style_pack_id") if history else None
    consecutive = 0
    for item in reversed(history):
        if item.get("style_pack_id") != recent_id:
            break
        consecutive += 1
    eligible = [
        item for item in loaded
        if not (item[1]["style_pack_id"] == recent_id and consecutive >= max_consecutive_same_pack)
    ]
    if not eligible:
        raise ContractError("所有样式包都被连续使用规则排除")
    ranked = sorted(
        eligible,
        key=lambda item: hashlib.sha256(f"{task_id}:{item[1]['style_pack_id']}".encode("utf-8")).hexdigest(),
    )
    return ranked[0]


def append_history(path: Path, record: dict[str, Any]) -> None:
    history = load_history(path)
    history.append(record)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
