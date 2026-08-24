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


def _number(value: Any, label: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ContractError(f"{label} 必须是数字") from exc
    if result <= 0:
        raise ContractError(f"{label} 必须大于 0")
    return result


def _validate_fashion_live_v1(data: dict[str, Any]) -> None:
    """Protect the approved V1 product contract from configuration drift."""
    required_sections = (
        "output", "output_modes", "content_policy", "visual_policy",
        "human_review", "packaging_rules", "quality_gates",
    )
    _require(data, required_sections, "fashion_live_v1")

    output = data["output"]
    if not isinstance(output, dict) or int(output.get("final_videos_per_task", 0)) != 1:
        raise ContractError("fashion_live_v1 每个任务必须只生成一条最终成片")

    duration = data["duration"]
    target_range = duration.get("target_range_seconds")
    if not isinstance(target_range, dict):
        raise ContractError("fashion_live_v1 缺少目标时长区间")
    approved_duration = (
        _number(duration.get("min_seconds"), "Skill.duration.min_seconds"),
        _number(duration.get("target_seconds"), "Skill.duration.target_seconds"),
        _number(duration.get("max_seconds"), "Skill.duration.max_seconds"),
        _number(target_range.get("min"), "Skill.duration.target_range_seconds.min"),
        _number(target_range.get("max"), "Skill.duration.target_range_seconds.max"),
        _number(duration.get("review_below_seconds"), "Skill.duration.review_below_seconds"),
    )
    if approved_duration != (8.0, 12.0, 60.0, 10.0, 16.0, 8.0):
        raise ContractError("fashion_live_v1 时长必须不少于 8 秒、目标 10-16 秒、上限 60 秒")
    if duration.get("allow_short_when_required_content_complete") is not False:
        raise ContractError("fashion_live_v1 禁止不足 8 秒的内容绕过最低时长门禁")

    modes = data["output_modes"]
    if not isinstance(modes, dict) or set(modes.get("allowed") or []) != {
        "single_product", "outfit_bundle"
    }:
        raise ContractError("fashion_live_v1 只允许单商品和穿搭组合模式")
    outfit = modes.get("outfit_bundle")
    if not isinstance(outfit, dict) or int(outfit.get("max_items", 0)) != 3:
        raise ContractError("fashion_live_v1 穿搭组合最多允许 3 个商品")
    for field in ("require_each_item_spoken", "require_each_item_visible", "allow_full_outfit_visual"):
        if outfit.get(field) is not True:
            raise ContractError(f"fashion_live_v1.output_modes.outfit_bundle.{field} 必须启用")
    if outfit.get("allow_unrelated_items") is not False:
        raise ContractError("fashion_live_v1 禁止无关商品进入同一穿搭组合")

    content = data["content_policy"]
    if not isinstance(content, dict) or content.get("strategy") != "audio_first_live_refinement":
        raise ContractError("fashion_live_v1 必须使用音频优先直播精剪策略")
    if content.get("priority") != ["product_detail", "quote", "price", "cta"]:
        raise ContractError("fashion_live_v1 内容优先级必须为商品细节、金句、价格、CTA")
    if content.get("preserve_intra_item_semantic_order") is not True:
        raise ContractError("fashion_live_v1 必须保持商品讲解内部语义顺序")
    if content.get("allow_discarded_content_top_up") is not False:
        raise ContractError("fashion_live_v1 禁止用已丢弃内容补时长")

    visual = data["visual_policy"]
    expected_visual = {
        "product_identity_gate": "required",
        "display_validity_gate": "required",
        "unknown_identity_action": "review",
        "conflict_identity_action": "block",
        "detail_alignment": "ranking_only",
        "allow_same_product_visual_reuse": True,
    }
    if not isinstance(visual, dict) or any(visual.get(key) != value for key, value in expected_visual.items()):
        raise ContractError("fashion_live_v1 商品身份、展示有效性或细节排序策略不符合 V1 基线")

    review_policy = data.get("review_policy")
    policy_mode = str(review_policy.get("mode") or "calibration") if isinstance(review_policy, dict) else "calibration"
    review = data["human_review"]
    if not isinstance(review, dict):
        raise ContractError("fashion_live_v1.human_review 必须是对象")
    if review.get("required") is not True and policy_mode not in {"selective", "automatic"}:
        raise ContractError("fashion_live_v1 在 calibration 模式必须经过人工确认")
    if review.get("stage") != "before_draft_export" or review.get("immutable_snapshot") is not True:
        raise ContractError("fashion_live_v1 人工确认必须发生在草稿导出前并保存不可变快照")

    if review_policy is not None:
        if not isinstance(review_policy, dict):
            raise ContractError("fashion_live_v1.review_policy 必须是对象")
        mode = review_policy.get("mode")
        if mode not in {"calibration", "selective", "automatic"}:
            raise ContractError("review_policy.mode 必须是 calibration、selective 或 automatic")
        try:
            auto_threshold = float(review_policy.get("auto_continue_threshold"))
            review_threshold = float(review_policy.get("review_threshold"))
            audit_rate = float(review_policy.get("audit_sample_rate"))
            max_auto_share = float(review_policy.get("max_auto_share"))
        except (TypeError, ValueError) as exc:
            raise ContractError("review_policy 阈值必须是数字") from exc
        if not 0 <= review_threshold <= auto_threshold <= 1:
            raise ContractError("review_policy 必须满足 0 <= review_threshold <= auto_continue_threshold <= 1")
        if not 0 <= audit_rate <= 1 or not 0 <= max_auto_share <= 1:
            raise ContractError("review_policy 抽检率和自动比例必须在 0 到 1 之间")
        for field in ("min_feedback_samples", "min_samples_per_scenario", "critical_error_tolerance"):
            try:
                if int(review_policy.get(field)) < 0:
                    raise ValueError
            except (TypeError, ValueError) as exc:
                raise ContractError(f"review_policy.{field} 必须是非负整数") from exc
        if review_policy.get("fallback_mode") not in {"calibration", "selective"}:
            raise ContractError("review_policy.fallback_mode 必须是 calibration 或 selective")

    packaging = data["packaging_rules"]
    required_features = set(packaging.get("required_features") or []) if isinstance(packaging, dict) else set()
    if required_features != {"subtitle", "bgm", "transition"}:
        raise ContractError("fashion_live_v1 必须要求字幕、BGM 和转场")
    if (
        packaging.get("flower_text_enabled") is not False
        or int(packaging.get("max_flower_texts", -1)) != 0
        or packaging.get("remove_opening_flower_text") is not True
    ):
        raise ContractError("fashion_live_v1 必须禁用并清理花字")

    gates = data["quality_gates"]
    expected_gates = {
        "require_product_identity": True,
        "unknown_product_action": "review",
        "require_valid_product_display": True,
        "detail_alignment_mode": "ranking_only",
        "forbid_flower_text": True,
        "require_vertical_video": True,
        "source_uniqueness_scope": "audio",
    }
    if not isinstance(gates, dict) or any(gates.get(key) != value for key, value in expected_gates.items()):
        raise ContractError("fashion_live_v1 质量门禁不符合 V1 基线")
    require_human_review = gates.get("require_human_review")
    if not isinstance(require_human_review, bool):
        raise ContractError("fashion_live_v1.quality_gates.require_human_review 必须是布尔值")
    if policy_mode == "calibration" and require_human_review is not True:
        raise ContractError("fashion_live_v1 calibration 模式必须要求人工确认")
    if set(gates.get("required_packaging_evidence") or []) != required_features:
        raise ContractError("fashion_live_v1 包装证据必须覆盖字幕、BGM 和转场")


def _validate_fashion_live_minimum_viability(data: dict[str, Any]) -> None:
    """Lock the production duration rule while relaxed quality gates evolve."""
    duration = data["duration"]
    target_range = duration.get("target_range_seconds")
    if not isinstance(target_range, dict):
        raise ContractError("fashion_live_minimum_viability 缺少目标时长区间")
    minimum = _number(duration.get("min_seconds"), "Skill.duration.min_seconds")
    target = _number(duration.get("target_seconds"), "Skill.duration.target_seconds")
    maximum = _number(duration.get("max_seconds"), "Skill.duration.max_seconds")
    target_min = _number(target_range.get("min"), "Skill.duration.target_range_seconds.min")
    target_max = _number(target_range.get("max"), "Skill.duration.target_range_seconds.max")
    review_below = _number(
        duration.get("review_below_seconds"), "Skill.duration.review_below_seconds"
    )
    short_minimum = _number(
        duration.get("short_min_seconds"), "Skill.duration.short_min_seconds"
    )
    content_policy = data.get("content_policy")
    logic_complete_over_duration = bool(
        isinstance(content_policy, dict)
        and content_policy.get("logic_complete_over_duration") is True
    )
    if logic_complete_over_duration:
        if (
            minimum != 8.0
            or review_below != 8.0
            or short_minimum != 8.0
            or target < minimum
            or target_min < minimum
            or target_max < target
            or maximum < target_max
        ):
            raise ContractError(
                "fashion_live_minimum_viability 必须以 8 秒为硬下限，并允许逻辑完整内容超过目标时长"
            )
    elif (
        minimum, target, maximum, target_min, target_max, review_below, short_minimum
    ) != (8.0, 12.0, 60.0, 10.0, 16.0, 8.0, 8.0):
        raise ContractError(
            "fashion_live_minimum_viability 时长必须不少于 8 秒、目标 10-16 秒、上限 60 秒"
        )
    if duration.get("allow_short_when_required_content_complete") is not False:
        raise ContractError("fashion_live_minimum_viability 禁止不足 8 秒的正式成片")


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
    minimum = _number(duration["min_seconds"], "Skill.duration.min_seconds")
    target = _number(duration["target_seconds"], "Skill.duration.target_seconds")
    maximum = _number(duration["max_seconds"], "Skill.duration.max_seconds")
    if not minimum <= target <= maximum:
        raise ContractError("Skill 时长必须满足 min <= target <= max")
    target_range = duration.get("target_range_seconds")
    if target_range is not None:
        if not isinstance(target_range, dict):
            raise ContractError("Skill.duration.target_range_seconds 必须是对象")
        _require(target_range, ("min", "max"), "Skill.duration.target_range_seconds")
        target_min = _number(target_range["min"], "Skill.duration.target_range_seconds.min")
        target_max = _number(target_range["max"], "Skill.duration.target_range_seconds.max")
        if not minimum <= target_min <= target <= target_max <= maximum:
            raise ContractError("Skill 目标时长区间必须位于可接受时长内并包含 target_seconds")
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
    if data.get("contract_profile") == "fashion_live_v1":
        _validate_fashion_live_v1(data)
    elif data.get("contract_profile") == "fashion_live_minimum_viability":
        _validate_fashion_live_minimum_viability(data)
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
