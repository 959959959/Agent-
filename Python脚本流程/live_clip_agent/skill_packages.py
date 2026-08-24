"""Discover installable Skill packages while retaining legacy JSON Skills."""

from __future__ import annotations

import json
import re
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from .contracts import ContractError, file_sha256, load_skill


def skill_command(skill_id: str) -> str:
    return "/" + re.sub(r"[^a-z0-9-]+", "-", skill_id.lower().replace("_", "-")).strip("-")


EXECUTABLE_SUFFIXES = {".py", ".pyw", ".exe", ".dll", ".bat", ".cmd", ".ps1", ".sh", ".js", ".vbs"}


def discover_skill_packages(
    root: Path,
    legacy_root: Path,
    installed_root: Path | None = None,
    states: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    states = states or {}
    package_roots = [(installed_root, "installed"), (root, "package")]
    for package_root, kind in package_roots:
        if not package_root or not package_root.is_dir():
            continue
        for folder in sorted(item for item in package_root.iterdir() if item.is_dir()):
            config = folder / "skill.json"
            markdown = folder / "SKILL.md"
            if not config.is_file() or not markdown.is_file():
                continue
            try:
                data = load_skill(config)
            except ContractError:
                continue
            if data["skill_id"] in seen:
                continue
            seen.add(data["skill_id"])
            result.append(_skill_record(data, config, markdown, kind, states.get(data["skill_id"], {})))
    if legacy_root.is_dir():
        for config in sorted(legacy_root.glob("*.json")):
            try:
                data = load_skill(config)
            except ContractError:
                continue
            if data["skill_id"] in seen:
                continue
            result.append(_skill_record(data, config, None, "legacy", states.get(data["skill_id"], {})))
    return result


def _skill_record(
    data: dict[str, Any], config: Path, markdown: Path | None, kind: str, state: dict[str, Any]
) -> dict[str, Any]:
    description = data.get("description") or data.get("live_type", "")
    if markdown:
        lines = [line.strip() for line in markdown.read_text(encoding="utf-8").splitlines() if line.strip()]
        paragraph = next((line for line in lines if not line.startswith("#")), "")
        description = paragraph or description
    return {
        "id": data["skill_id"],
        "command": str(data.get("command") or skill_command(data["skill_id"])),
        "name": data["name"],
        "version": data["version"],
        "description": description,
        "path": str(config.resolve()),
        "markdown_path": str(markdown.resolve()) if markdown else None,
        "kind": kind,
        "sha256": file_sha256(config),
        "enabled": bool(state.get("enabled", True)),
        "use_count": int(state.get("use_count", 0)),
        "capabilities": list(data.get("capabilities") or [
            "asr", "segment_classification", "jianying_draft", "export"
        ]),
        "trigger_keywords": list(data.get("trigger_keywords") or _trigger_keywords(data)),
        "required_categories": [item["label"] for item in data["categories"] if item.get("required")],
        "duration": data["duration"],
    }


def _trigger_keywords(data: dict[str, Any]) -> list[str]:
    result: list[str] = []
    for category in data.get("categories", []):
        for keyword in category.get("keywords", []):
            word = str(keyword).strip()
            if word and word not in result:
                result.append(word)
    return result[:20]


def skill_markdown(path: str | Path) -> str:
    source = Path(path).expanduser().resolve()
    if not source.is_file() or source.name != "SKILL.md":
        raise ValueError("Skill Markdown 不存在")
    return source.read_text(encoding="utf-8")


def _package_folder(root: Path) -> Path:
    if (root / "skill.json").is_file() and (root / "SKILL.md").is_file():
        return root
    candidates = [
        item for item in root.iterdir()
        if item.is_dir() and (item / "skill.json").is_file() and (item / "SKILL.md").is_file()
    ]
    if len(candidates) != 1:
        raise ContractError("Skill 包必须在根目录或唯一一级目录中包含 skill.json 和 SKILL.md")
    return candidates[0]


def validate_skill_package(folder: Path) -> dict[str, Any]:
    package = _package_folder(folder.resolve())
    for path in package.rglob("*"):
        if path.is_file() and path.suffix.lower() in EXECUTABLE_SUFFIXES:
            raise ContractError(f"Skill 包禁止携带可执行脚本：{path.relative_to(package)}")
    data = load_skill(package / "skill.json")
    references = data.get("references", [])
    if references and not isinstance(references, list):
        raise ContractError("Skill.references 必须是数组")
    for reference in references:
        candidate = (package / str(reference)).resolve()
        if package not in candidate.parents or not candidate.is_file():
            raise ContractError(f"Skill 引用了不存在或越界的资源：{reference}")
    return {"folder": package, "data": data}


def install_skill_package(source: Path, destination_root: Path, existing_ids: set[str]) -> dict[str, Any]:
    source = source.expanduser().resolve()
    destination_root.mkdir(parents=True, exist_ok=True)
    temporary: tempfile.TemporaryDirectory[str] | None = None
    try:
        if source.is_file() and source.suffix.lower() == ".zip":
            temporary = tempfile.TemporaryDirectory(prefix="live-clip-skill-")
            extraction_root = Path(temporary.name).resolve()
            with zipfile.ZipFile(source) as archive:
                for member in archive.infolist():
                    target = (extraction_root / member.filename).resolve()
                    if extraction_root != target and extraction_root not in target.parents:
                        raise ContractError(f"ZIP 包含目录穿越路径：{member.filename}")
                archive.extractall(extraction_root)
            package_info = validate_skill_package(extraction_root)
        elif source.is_dir():
            package_info = validate_skill_package(source)
        else:
            raise ContractError("请选择 Skill 文件夹或 ZIP 文件")
        data = package_info["data"]
        if data["skill_id"] in existing_ids:
            raise ContractError(f"Skill ID 已存在：{data['skill_id']}")
        folder_name = re.sub(r"[^a-z0-9-]+", "-", data["skill_id"].lower().replace("_", "-")).strip("-")
        destination = destination_root / (folder_name or "skill")
        if destination.exists():
            raise ContractError(f"Skill 目录已存在：{destination.name}")
        shutil.copytree(package_info["folder"], destination)
        return {"skill_id": data["skill_id"], "path": destination}
    finally:
        if temporary is not None:
            temporary.cleanup()
