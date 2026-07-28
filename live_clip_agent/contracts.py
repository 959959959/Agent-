"""Skill、样式包、素材清单和任务锁定的轻量数据契约。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


class ContractError(ValueError):
    pass


def read_json(path: str | Path) -> dict[str, Any]:
    source = Path(path).expanduser().resolve()
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ContractError(f"配置文件不存在：{source}") from exc
    except json.JSONDecodeError as exc:
        raise ContractError(f"配置不是合法 JSON：{source}: {exc}") from exc
    if not isinstance(data, dict):
        raise ContractError(f"配置顶层必须是对象：{source}")
    return data


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _require(data: dict[str, Any], fields: tuple[str, ...], label: str) -> None:
    missing = [field for field in fields if data.get(field) in (None, "", [])]
    if missing:
        raise ContractError(f"{label} 缺少必填字段：{', '.join(missing)}")


def load_skill(path: str | Path) -> dict[str, Any]:
    data = read_json(path)
    _require(
        data,
        (
            "schema_version",
            "skill_id",
            "name",
            "version",
            "live_type",
            "duration",
            "categories",
            "quality_gates",
            "failure_policy",
        ),
        "Skill",
    )
    duration = data["duration"]
    if not isinstance(duration, dict):
        raise ContractError("Skill.duration 必须是对象")
    _require(duration, ("min_seconds", "target_seconds", "max_seconds"), "Skill.duration")
    if not duration["min_seconds"] <= duration["target_seconds"] <= duration["max_seconds"]:
        raise ContractError("Skill 时长必须满足 min <= target <= max")
    categories = data["categories"]
    if not isinstance(categories, list) or not categories:
        raise ContractError("Skill.categories 必须是非空数组")
    seen: set[str] = set()
    for category in categories:
        if not isinstance(category, dict):
            raise ContractError("Skill.categories 每项必须是对象")
        _require(category, ("id", "label", "order", "keywords", "max_count"), "Skill.category")
        if category["id"] in seen:
            raise ContractError(f"Skill 分类 ID 重复：{category['id']}")
        seen.add(category["id"])
        if not isinstance(category["keywords"], list):
            raise ContractError(f"Skill 分类 {category['id']} 的 keywords 必须是数组")
    policy = data["failure_policy"]
    if not isinstance(policy, dict) or not 0 <= int(policy.get("max_recut_rounds", -1)) <= 3:
        raise ContractError("Skill.failure_policy.max_recut_rounds 必须在 0 到 3 之间")
    if policy.get("allow_random_fallback") is not False:
        raise ContractError("正式 Skill 必须明确禁止随机片段兜底")
    return data


def load_style_pack(path: str | Path) -> dict[str, Any]:
    data = read_json(path)
    _require(data, ("schema_version", "style_pack_id", "name", "version", "packaging"), "样式包")
    packaging = data["packaging"]
    if not isinstance(packaging, list):
        raise ContractError("样式包 packaging 必须是数组")
    for item in packaging:
        if not isinstance(item, dict):
            raise ContractError("样式包 packaging 每项必须是对象")
        _require(item, ("semantic_role",), "包装语义")
    return data


MODEL_ROLES = (
    "supervisor",
    "asr_refine",
    "segment_classification",
    "vision_match",
    "subtitle_refine",
    "quality_review",
)


def load_model_profile(path: str | Path) -> dict[str, Any]:
    """Load a task-lockable model profile without resolving any secret values."""
    data = read_json(path)
    _require(data, ("schema_version", "profile_id", "name", "supervisor", "steps"), "模型 Profile")
    supervisor = data["supervisor"]
    if not isinstance(supervisor, dict):
        raise ContractError("模型 Profile.supervisor 必须是对象")
    _require(supervisor, ("provider", "model"), "模型 Profile.supervisor")
    steps = data["steps"]
    if not isinstance(steps, dict):
        raise ContractError("模型 Profile.steps 必须是对象")
    unknown = set(steps) - set(MODEL_ROLES[1:])
    if unknown:
        raise ContractError(f"模型 Profile 包含未知步骤角色：{', '.join(sorted(unknown))}")
    for role, spec in steps.items():
        if not isinstance(spec, dict):
            raise ContractError(f"模型 Profile.steps.{role} 必须是对象")
        if spec.get("mode") == "follow_supervisor":
            continue
        _require(spec, ("provider", "model"), f"模型 Profile.steps.{role}")
    return data


def resolved_model_versions(profile: dict[str, Any]) -> dict[str, str]:
    """Return the concrete provider/model assignment recorded in a task snapshot."""
    supervisor = profile["supervisor"]
    result = {
        "supervisor": f"{supervisor['provider']}:{supervisor['model']}",
        "asr": "whisperx-configured",
    }
    for role in MODEL_ROLES[1:]:
        spec = profile.get("steps", {}).get(role, {"mode": "follow_supervisor"})
        if spec.get("mode") == "follow_supervisor":
            spec = supervisor
        result[role] = f"{spec['provider']}:{spec['model']}"
    return result


def load_manifest(path: str | Path, base_dir: str | Path | None = None) -> dict[str, Any]:
    data = read_json(path)
    _require(data, ("schema_version", "manifest_id", "version"), "Manifest")
    if "assets" not in data:
        raise ContractError("Manifest 缺少必填字段：assets")
    assets = data["assets"]
    if not isinstance(assets, list):
        raise ContractError("Manifest.assets 必须是数组")
    root = Path(base_dir).resolve() if base_dir else Path(path).resolve().parent
    for asset in assets:
        if not isinstance(asset, dict):
            raise ContractError("Manifest.assets 每项必须是对象")
        _require(asset, ("asset_id", "kind", "license", "sha256"), "素材")
        license_data = asset["license"]
        if not isinstance(license_data, dict) or license_data.get("status") != "approved":
            raise ContractError(f"素材未获批准，禁止生产：{asset['asset_id']}")
        local_path = asset.get("local_path")
        if local_path:
            candidate = (root / local_path).resolve()
            if not candidate.is_file():
                raise ContractError(f"素材文件不存在：{candidate}")
            expected = str(asset["sha256"]).lower()
            if expected and expected != file_sha256(candidate):
                raise ContractError(f"素材哈希不匹配：{asset['asset_id']}")
    return data


def lock_versions(
    skill_path: str | Path,
    style_pack_path: str | Path,
    manifest_path: str | Path,
    adapter_version: str,
    model_versions: dict[str, str],
) -> dict[str, Any]:
    skill = load_skill(skill_path)
    style_pack = load_style_pack(style_pack_path)
    manifest = load_manifest(manifest_path)
    return {
        "skill": {"id": skill["skill_id"], "version": skill["version"], "sha256": file_sha256(skill_path)},
        "style_pack": {
            "id": style_pack["style_pack_id"],
            "version": style_pack["version"],
            "sha256": file_sha256(style_pack_path),
        },
        "manifest": {
            "id": manifest["manifest_id"],
            "version": manifest["version"],
            "sha256": file_sha256(manifest_path),
        },
        "adapter": {"version": adapter_version},
        "models": dict(sorted(model_versions.items())),
    }
