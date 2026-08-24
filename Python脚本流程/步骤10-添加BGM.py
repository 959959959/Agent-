"""步骤 10：从剪映素材草稿选择并添加 BGM。"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from live_clip_agent.bgm_library import (
    BgmCandidate,
    BgmLibraryError,
    apply_bgm_to_draft,
    discover_bgm_candidates,
    discover_bgm_candidates_with_fallback,
    file_md5,
    probe_audio_duration_us,
    repair_missing_bgm_files,
    select_bgm,
    verify_bgm_mapping,
)


PORTABLE_BGM_MANIFEST = "bgm_library.json"
PORTABLE_BGM_EXTENSIONS = {".mp3", ".m4a", ".wav", ".aac", ".flac"}


def default_portable_bgm_library() -> Path | None:
    """Return the explicitly configured or bundled standalone BGM directory."""
    if os.environ.get("LIVE_CLIP_USE_JIANYING_MATERIAL_DRAFT", "").strip().casefold() in {
        "1", "true", "yes", "on",
    }:
        return None
    configured = os.environ.get("LIVE_CLIP_BGM_LIBRARY_DIR", "").strip()
    if configured:
        path = Path(os.path.expandvars(configured)).expanduser()
        if not path.is_absolute() and getattr(sys, "frozen", False):
            path = Path(sys.executable).resolve().parent.parent / path
        return path
    material_root = os.environ.get("LIVE_CLIP_MATERIAL_LIBRARY_ROOT", "").strip()
    if material_root:
        path = Path(os.path.expandvars(material_root)).expanduser()
        if not path.is_absolute() and getattr(sys, "frozen", False):
            path = Path(sys.executable).resolve().parent.parent / path
        return path / "BGM_Library"
    if getattr(sys, "frozen", False):
        package_root = Path(sys.executable).resolve().parent.parent
        for bundled in (
            package_root / "Material_Library" / "BGM_Library",
            package_root / "BGM_Library",
            package_root / "素材库" / "BGM本地库",
        ):
            if bundled.is_dir():
                return bundled
    return None


def discover_portable_bgm_candidates(library_dir: str | Path) -> list[BgmCandidate]:
    """Load BGM files from a standalone directory without any Jianying index."""
    root = Path(library_dir).expanduser().resolve()
    if not root.is_dir():
        raise BgmLibraryError(f"独立 BGM 本地库目录不存在：{root}")

    manifest_path = root / PORTABLE_BGM_MANIFEST
    rows: list[dict[str, object]] = []
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError) as exc:
            raise BgmLibraryError(f"无法读取独立 BGM 清单：{manifest_path}（{exc}）") from exc
        raw_rows = manifest.get("tracks", []) if isinstance(manifest, dict) else manifest
        if not isinstance(raw_rows, list):
            raise BgmLibraryError(f"独立 BGM 清单格式无效：{manifest_path}")
        rows = [row for row in raw_rows if isinstance(row, dict)]
    else:
        audio_files = sorted(
            (
                path for path in root.iterdir()
                if path.is_file() and path.suffix.casefold() in PORTABLE_BGM_EXTENSIONS
            ),
            key=lambda path: path.name.casefold(),
        )
        rows = [
            {"number": index, "name": path.stem, "file": path.name, "material_id": path.stem}
            for index, path in enumerate(audio_files, start=1)
        ]

    candidates: list[BgmCandidate] = []
    numbers: set[int] = set()
    for index, row in enumerate(rows, start=1):
        try:
            number = int(row.get("number", index))
        except (TypeError, ValueError) as exc:
            raise BgmLibraryError(f"独立 BGM 清单第 {index} 项序号无效") from exc
        if number <= 0 or number in numbers:
            raise BgmLibraryError(f"独立 BGM 清单序号重复或无效：{number}")
        raw_file = str(row.get("file") or "").strip()
        if not raw_file:
            raise BgmLibraryError(f"独立 BGM 清单第 {index} 项缺少 file")
        audio_path = (root / raw_file).resolve()
        if root != audio_path.parent and root not in audio_path.parents:
            raise BgmLibraryError(f"独立 BGM 文件不能位于本地库目录之外：{raw_file}")
        if not audio_path.is_file() or audio_path.suffix.casefold() not in PORTABLE_BGM_EXTENSIONS:
            raise BgmLibraryError(f"独立 BGM 音频不存在或格式不受支持：{audio_path}")
        name = str(row.get("name") or audio_path.stem).strip() or audio_path.stem
        material_id = str(row.get("material_id") or audio_path.stem).strip() or audio_path.stem
        candidates.append(BgmCandidate(
            number=number,
            rank=number - 1,
            material_id=material_id,
            name=name,
            path=audio_path,
            duration_us=probe_audio_duration_us(audio_path),
            content_md5=file_md5(audio_path),
            verification="portable_local_library",
        ))
        numbers.add(number)
    if not candidates:
        raise BgmLibraryError(f"独立 BGM 本地库中没有可用音频：{root}")
    return sorted(candidates, key=lambda item: item.number)


def configured_bgm_candidates(
    library_draft: str | Path,
    library_dir: str | Path | None = None,
    *,
    recovery: bool = False,
) -> tuple[list[BgmCandidate], str]:
    portable = Path(library_dir).expanduser() if library_dir else default_portable_bgm_library()
    if portable is not None:
        resolved = portable.resolve()
        return discover_portable_bgm_candidates(resolved), f"portable_local_library:{resolved}"
    if recovery:
        return discover_bgm_candidates_with_fallback(library_draft)
    return discover_bgm_candidates(library_draft), f"jianying_draft:{library_draft}"


def add_bgm(
    draft_path: str | Path,
    bgm: int = 10,
    bgm_name: str | None = None,
    library_draft: str | Path = "7月28",
) -> bool:
    candidates, _source = configured_bgm_candidates(library_draft, recovery=True)
    try:
        selected = select_bgm(candidates, bgm, bgm_name)
    except BgmLibraryError:
        # A recovered cache may expose fewer entries than the historical
        # 1-4 menu. Pick the first verified file rather than blocking export.
        selected = candidates[0]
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
    parser.add_argument(
        "--bgm-library-dir",
        default=None,
        help="独立 BGM 本地库目录；优先于剪映素材草稿和 LIVE_CLIP_BGM_LIBRARY_DIR",
    )
    parser.add_argument("--list-bgm", action="store_true", help="列出素材草稿中的可用音乐")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        recovery = os.environ.get("LIVE_CLIP_BGM_RECOVERY", "").strip().lower() in {
            "1", "true", "yes", "on"
        }
        candidates, source = configured_bgm_candidates(
            args.bgm_draft, args.bgm_library_dir, recovery=recovery
        )
        if source.startswith("portable_local_library:"):
            print(f"[BGM本地库] {source.split(':', 1)[1]}", flush=True)
        elif recovery:
            print(f"[BGM自主恢复] 已启用本地可用库：{source}", flush=True)
        if args.list_bgm:
            print(f"BGM 素材库：{source}")
            for item in candidates:
                print(f"  {item.number}. {item.name} ({item.duration_us / 1_000_000:.1f}s)")
            return 0
        if args.bgm == 0:
            print("BGM 已关闭")
            return 0
        if not args.draft_path:
            raise BgmLibraryError("添加 BGM 时必须提供目标草稿目录")
        try:
            selected = select_bgm(candidates, args.bgm, args.bgm_name)
        except BgmLibraryError:
            portable_default = (
                source.startswith("portable_local_library:")
                and args.bgm == 10
                and not (args.bgm_name or "").strip()
            )
            if not recovery and not portable_default:
                raise
            selected = candidates[0]
            label = "BGM本地库" if portable_default else "BGM自主恢复"
            print(f"[{label}] 默认序号不可用，改用 {selected.name}", flush=True)
        try:
            used_duration = apply_bgm_to_draft(Path(args.draft_path), selected)
        except BgmLibraryError:
            if not recovery or not repair_missing_bgm_files(Path(args.draft_path)):
                raise
            print("[BGM自主恢复] 原生草稿不可重写，已恢复缺失的本地 BGM 文件", flush=True)
            used_duration = 0
        try:
            draft = json.loads(
                (Path(args.draft_path) / "draft_content.json").read_text(encoding="utf-8-sig")
            )
        except (OSError, ValueError, json.JSONDecodeError):
            draft = json.loads(
                (Path(args.draft_path) / "draft_info.json").read_text(encoding="utf-8-sig")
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
