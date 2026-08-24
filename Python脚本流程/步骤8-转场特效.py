"""
步骤8：转场特效
- 保留草稿已有转场素材（用户添加的不覆盖）
- 按源跳变选2处添加转场
- 转场时长直接从素材的duration复制

用法: python "步骤8-转场特效.py" <草稿路径>
"""
import json, os, sys, uuid, shutil, random
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent

FLASH_BLACK_RESOURCE_ID = "6724239388189921806"
FLASH_BLACK_EFFECT_ID = "321493"
FLASH_BLACK_NAME = "闪黑"
FLASH_BLACK_DURATION_US = 500_000
LEGACY_FLASH_TRACK_NAME = "__liveclip_flash_black__"
LEGACY_FLASH_FILE_NAME = "liveclip_flash_black.mp4"


def _transition_policy() -> dict:
    skill_path = os.environ.get('LIVE_CLIP_SKILL', '')
    if not skill_path:
        # Step 6 can be run standalone from the desktop client. Keep the
        # approved fashion default instead of silently dropping transitions
        # when the parent process did not export LIVE_CLIP_SKILL.
        return {
            'transition_style': 'flash_black',
            'flash_black_duration_ms': 500,
            'flash_black_only_on_product_switch': True,
        }
    try:
        with open(skill_path, 'r', encoding='utf-8') as f:
            skill = json.load(f)
        rules = skill.get('packaging_rules', {}) if isinstance(skill, dict) else {}
        # Accept a full Skill snapshot and a style-pack file when step 8 is
        # run independently for diagnostics or a targeted draft rebuild.
        if not rules and isinstance(skill, dict):
            workflow = skill.get('workflow', {})
            overrides = workflow.get('skill_overrides', {}) if isinstance(workflow, dict) else {}
            rules = overrides.get('packaging_rules', {}) if isinstance(overrides, dict) else {}
        result = dict(rules) if isinstance(rules, dict) else {}
        experience = skill.get('experience_policy', {}) if isinstance(skill, dict) else {}
        flow = experience.get('flow', {}) if isinstance(experience, dict) else {}
        if isinstance(flow, dict) and flow:
            result['_experience_flow'] = flow
            # A paired sample may teach a transition style, but an explicit
            # Skill packaging rule always wins.
            if not result.get('transition_style') and flow.get('transition_style'):
                result['transition_style'] = flow['transition_style']
        return result
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return {
            'transition_style': 'flash_black',
            'flash_black_duration_ms': 500,
            'flash_black_only_on_product_switch': True,
        }


def _flash_duration_ms(policy: dict) -> int:
    try:
        # 500ms is the current production floor. This also upgrades immutable
        # 200ms Skill snapshots when an older completed task is regenerated.
        return max(500, min(2000, int(policy.get('flash_black_duration_ms', 500))))
    except (TypeError, ValueError):
        return 500


def _is_source_change(previous: dict, current: dict, tolerance_us: int = 50_000) -> bool:
    """Return whether two adjacent timeline clips come from different source shots."""
    previous_material = str(previous.get('material_id') or '')
    current_material = str(current.get('material_id') or '')
    if previous_material and current_material and previous_material != current_material:
        return True
    previous_source = previous.get('source_timerange') or {}
    current_source = current.get('source_timerange') or {}
    previous_end = int(previous_source.get('start', 0)) + int(previous_source.get('duration', 0))
    current_start = int(current_source.get('start', 0))
    return abs(current_start - previous_end) > max(0, int(tolerance_us))


def _source_change_indices(segs: list[dict]) -> list[int]:
    return [
        index for index in range(1, len(segs))
        if _is_source_change(segs[index - 1], segs[index])
    ]


def _segment_product_key(segment: dict) -> str:
    """Return only a product identity strong enough to justify a transition."""
    sources = [segment]
    for field in ("extra_info", "meta"):
        value = segment.get(field)
        if isinstance(value, dict):
            sources.append(value)
    for source in sources:
        requested = str(
            source.get("liveclip_requested_product_id")
            or source.get("requested_product_id")
            or source.get("product_id")
            or ""
        ).strip()
        if requested and requested.lower() not in {"unknown", "none", "null"}:
            return f"requested:{requested}"
    for source in sources:
        decision = str(
            source.get("liveclip_product_identity_decision")
            or source.get("product_identity_decision")
            or ""
        ).strip().lower()
        observed = str(
            source.get("liveclip_observed_product_id")
            or source.get("observed_product_id")
            or ""
        ).strip()
        if decision == "pass" and observed:
            return f"observed:{observed}"
    return ""


def _product_switch_indices(segs: list[dict]) -> list[int]:
    result = []
    for index in range(1, len(segs)):
        previous = _segment_product_key(segs[index - 1])
        current = _segment_product_key(segs[index])
        if previous and current and previous != current:
            result.append(index)
    return result


def _apply_alternating_mirror(segs: list[dict]) -> int:
    """Alternate horizontal mirroring after every discontinuous source cut.

    The first shot is kept in its natural orientation. Continuous pieces of
    the same source retain the previous orientation, so only real material
    changes create the visual mirror contrast requested by the style.
    """
    if not segs:
        return 0
    mirrored_changes = 0
    horizontal = False
    for index, segment in enumerate(segs):
        if index and _is_source_change(segs[index - 1], segment):
            horizontal = not horizontal
            mirrored_changes += 1
        clip = segment.setdefault('clip', {})
        flip = clip.setdefault('flip', {})
        flip['horizontal'] = horizontal
        flip.setdefault('vertical', False)
    return mirrored_changes


def _segment_flow_kind(segment: dict) -> str:
    """Recover the narrated content kind preserved by the earlier steps."""
    sources = [segment]
    for key in ("meta", "extra_info", "clip"):
        value = segment.get(key)
        if isinstance(value, dict):
            sources.append(value)
    for source in sources:
        for key in ("audio_content_kind", "content_kind", "category_id"):
            value = str(source.get(key) or "").strip()
            if value:
                return value
        structure = source.get("structure")
        if isinstance(structure, list) and structure:
            value = str(structure[0] or "").strip()
            if value:
                return value
    return ""


def _flow_transition_score(
    segs: list[dict], index: int, experience_flow: dict | None,
) -> float:
    if not isinstance(experience_flow, dict) or not (0 < index < len(segs)):
        return 0.0
    counts = experience_flow.get("preferred_content_kind_transitions") or {}
    if not isinstance(counts, dict) or not counts:
        return 0.0
    previous = _segment_flow_kind(segs[index - 1])
    current = _segment_flow_kind(segs[index])
    if not previous or not current:
        return 0.0
    total = sum(max(0, int(value or 0)) for value in counts.values()) or 1
    return max(0, int(counts.get(f"{previous}->{current}", 0) or 0)) / total


def _select_flash_indices(
    segs: list[dict], max_count: int, every_source_change: bool = False,
    experience_flow: dict | None = None,
    only_product_switch: bool = False,
) -> list[int]:
    if only_product_switch:
        return _product_switch_indices(segs)[:max(0, int(max_count))]
    if every_source_change:
        # This explicit style rule means every real material boundary; it is
        # intentionally not truncated by the legacy max-transition setting.
        return _source_change_indices(segs)
    ranked_indices = []
    for index in range(1, len(segs)):
        previous_source = segs[index - 1].get('source_timerange') or {}
        current_source = segs[index].get('source_timerange') or {}
        previous_end = int(previous_source.get('start', 0)) + int(previous_source.get('duration', 0))
        jump = abs(int(current_source.get('start', 0)) - previous_end)
        ranked_indices.append((_flow_transition_score(segs, index, experience_flow), jump, index))
    selected = [
        index for _flow, _jump, index in sorted(
            ranked_indices, key=lambda item: (-item[0], -item[1], item[2])
        )
    ][:max(0, int(max_count))]
    return sorted(selected)


def _remove_legacy_flash_overlays(dp: Path, draft: dict) -> bool:
    """Remove the old generated-black-video implementation completely."""
    old_tracks = [
        track for track in draft.get('tracks', [])
        if track.get('name') == LEGACY_FLASH_TRACK_NAME
    ]
    old_video_ids = {
        str(segment.get('material_id'))
        for track in old_tracks
        for segment in track.get('segments', [])
        if segment.get('material_id')
    }
    draft['tracks'] = [
        track for track in draft.get('tracks', [])
        if track.get('name') != LEGACY_FLASH_TRACK_NAME
    ]
    videos = draft.setdefault('materials', {}).setdefault('videos', [])
    draft['materials']['videos'] = [
        material for material in videos
        if str(material.get('id')) not in old_video_ids
        and Path(str(material.get('path') or material.get('name') or '')).name != LEGACY_FLASH_FILE_NAME
    ]
    legacy_file = dp / LEGACY_FLASH_FILE_NAME
    if legacy_file.is_file():
        legacy_file.unlink()
    return bool(old_tracks or old_video_ids)


def _is_flash_black_material(material: dict) -> bool:
    return (
        str(material.get('resource_id') or '') == FLASH_BLACK_RESOURCE_ID
        or str(material.get('name') or '').strip() == FLASH_BLACK_NAME
    )


def _clear_flash_black_transitions(draft: dict) -> None:
    """Make native flash-black application idempotent without touching other transitions."""
    transitions = draft.setdefault('materials', {}).setdefault('transitions', [])
    flash_ids = {
        str(material.get('id')) for material in transitions
        if _is_flash_black_material(material)
    }
    draft['materials']['transitions'] = [
        material for material in transitions if not _is_flash_black_material(material)
    ]
    for track in draft.get('tracks', []):
        for segment in track.get('segments', []):
            refs = segment.get('extra_material_refs')
            if isinstance(refs, list):
                segment['extra_material_refs'] = [
                    ref for ref in refs if str(ref) not in flash_ids
                ]
            transition = segment.get('transition')
            if isinstance(transition, dict) and (
                str(transition.get('id')) in flash_ids
                or str(transition.get('name') or '').strip() == FLASH_BLACK_NAME
            ):
                segment.pop('transition', None)


def _native_flash_black_material(duration_us: int = FLASH_BLACK_DURATION_US) -> dict:
    """Build Jianying's native flash transition at the configured duration."""
    return {
        'category_id': '',
        'category_name': '',
        'duration': max(100_000, min(2_000_000, int(duration_us))),
        'effect_id': FLASH_BLACK_EFFECT_ID,
        'id': str(uuid.uuid4()).upper(),
        'is_overlap': False,
        'name': FLASH_BLACK_NAME,
        'platform': 'all',
        'resource_id': FLASH_BLACK_RESOURCE_ID,
        'type': 'transition',
    }


def _add_native_flash_black(
    draft: dict,
    segs: list[dict],
    max_count: int = 2,
    every_source_change: bool = False,
    duration_us: int = FLASH_BLACK_DURATION_US,
    experience_flow: dict | None = None,
    only_product_switch: bool = False,
) -> int:
    """Attach Jianying native transitions to the preceding clip at each selected join."""
    _clear_flash_black_transitions(draft)
    selected_indices = _select_flash_indices(
        segs, max_count, every_source_change, experience_flow, only_product_switch
    )
    transitions = draft.setdefault('materials', {}).setdefault('transitions', [])
    for index in selected_indices:
        material = _native_flash_black_material(duration_us)
        transitions.append(material)
        previous = segs[index - 1]
        refs = previous.get('extra_material_refs')
        if not isinstance(refs, list):
            refs = []
        refs.append(material['id'])
        previous['extra_material_refs'] = refs
    return len(selected_indices)

def add_transitions(draft_path):
    dp = Path(draft_path)
    with open(dp / 'draft_content.json', 'r', encoding='utf-8') as f:
        draft = json.load(f)

    # ---------- 读取转场素材 ----------
    # 优先用草稿已有的转场（用户可能已添加其他效果）
    # 不够再从模板文件补充
    existing = draft['materials'].get('transitions', [])
    
    tmpl_path = SCRIPT_DIR / 'transitions_template.json'
    if tmpl_path.exists():
        with open(tmpl_path, 'r', encoding='utf-8') as f:
            tmpl = json.load(f)
    else:
        tmpl = {'transitions': []}
    
    # 强制用模板文件（用户最新添加的转场效果）
    if tmpl.get('transitions'):
        trans_mats = [dict(t) for t in tmpl['transitions']]
        for t in trans_mats:
            t['id'] = str(uuid.uuid4()).upper()
    else:
        trans_mats = [dict(t) for t in existing]
    
    draft['materials']['transitions'] = trans_mats

    policy = _transition_policy()
    flash_count = 0
    transition_style = str(policy.get('transition_style', '')).lower()
    requested_names = [str(item) for item in (policy.get('transition_names') or []) if str(item)]
    max_transitions = max(0, int(policy.get('max_transitions', 2)))
    every_source_change = bool(policy.get('flash_black_on_every_source_change', False))
    only_product_switch = bool(policy.get('flash_black_only_on_product_switch', True))
    mirror_on_source_change = bool(policy.get('mirror_on_source_change', False))
    flash_duration_ms = _flash_duration_ms(policy)
    experience_flow = policy.get('_experience_flow') if isinstance(policy, dict) else {}
    plan_video_track = next((
        track for track in draft.get('tracks', [])
        if track.get('type') == 'video' and track.get('name') != LEGACY_FLASH_TRACK_NAME
    ), None)
    video_segments = list((plan_video_track or {}).get('segments', []))
    # Persist the decision that drives the delivery gate.  A flash transition
    # is required only when the selected visual clips switch product identity;
    # a single continuous/same-product run is explicitly a valid no-transition
    # delivery, not a failed packaging step.
    expected_transition_indices = (
        _product_switch_indices(video_segments)
        if only_product_switch
        else (_source_change_indices(video_segments) if every_source_change else [])
    )
    draft['liveclip_transition_plan'] = {
        'schema_version': 1,
        'policy': 'product_switch_only' if only_product_switch else (
            'every_source_change' if every_source_change else 'bounded'
        ),
        'required_transition_count': len(expected_transition_indices),
        'required_indices': expected_transition_indices,
        'reason': (
            'transition required for cross-product visual switch'
            if expected_transition_indices
            else 'no cross-product visual switch; transition intentionally waived'
        ),
    }
    if transition_style == 'flash_black' or (
        transition_style == 'manual_feedback_pair' and not trans_mats
    ):
        removed_legacy_overlay = _remove_legacy_flash_overlays(dp, draft)
        main_video_track = next((
            track for track in draft.get('tracks', [])
            if track.get('type') == 'video' and track.get('name') != LEGACY_FLASH_TRACK_NAME
        ), None)
        video_segments = list((main_video_track or {}).get('segments', []))
        mirror_count = _apply_alternating_mirror(video_segments) if mirror_on_source_change else 0
        flash_count = _add_native_flash_black(
            draft, video_segments,
            max_count=max_transitions,
            every_source_change=every_source_change,
            duration_us=flash_duration_ms * 1000,
            experience_flow=experience_flow,
            only_product_switch=only_product_switch,
        )
        print(f'剪映原生闪黑转场: {flash_count} 处, 时长 {flash_duration_ms / 1000:.2f}s')
        if removed_legacy_overlay:
            print('已移除旧的自制黑色视频轨道和素材')
        if mirror_on_source_change:
            print(f'不同源片段交替镜像: {mirror_count} 处')

    # A flash-black style is self-contained. Even if an old/template native
    # transition material exists in the draft, do not stack it on the same
    # boundary and make the configured transition look heavier than requested.
    native_trans_mats = trans_mats if transition_style not in {'flash_black', 'manual_feedback_pair'} else []

    if not native_trans_mats and not flash_count:
        print('无转场素材可用')
        # The product-switch policy may intentionally select zero joins. Save
        # the cleared state so stale flash-black transitions from an earlier
        # run cannot survive in the draft.
        with open(dp / 'draft_content.json', 'w', encoding='utf-8') as f:
            json.dump(draft, f, ensure_ascii=False, indent=4)
        for fn in ['draft_info.json', 'template-2.tmp']:
            shutil.copy2(dp / 'draft_content.json', dp / fn)
        return

    if native_trans_mats:
        transition_duration_us = native_trans_mats[0]['duration']
        print(f'转场素材: {len(native_trans_mats)} 个, 时长: {transition_duration_us}us ({transition_duration_us/1000000:.2f}s)')

    # ---------- 选位：按源跳变选2处 ----------
    segs = [t['segments'] for t in draft['tracks'] if t['type'] == 'video' and t.get('name') != LEGACY_FLASH_TRACK_NAME][0]
    if len(segs) < 2:
        print('视频段不足2个')
        return

    MIN_JUMP_US = 1000000        # 跳变 < 1s 不算不连续
    MIN_SEG_GAP = 0              # 至少隔1段才能加另一个转场
    MAX_TRANSITIONS = max_transitions

    jumps = []
    if native_trans_mats:
        for i in range(1, len(segs)):
            prev = segs[i - 1]['source_timerange']
            curr = segs[i]['source_timerange']
            prev_end = prev['start'] + prev['duration']
            jump = abs(curr['start'] - prev_end)
            target_pos = (segs[i - 1].get('target_timerange', {}) or {}).get('start', 0) + \
                         (segs[i - 1].get('target_timerange', {}) or {}).get('duration', 0)
            jumps.append({
                'seg_idx': i,
                'jump_us': jump,
                'target_pos_us': target_pos,
                'flow_score': _flow_transition_score(segs, i, experience_flow),
            })

    # 筛掉 < 1s 的连续段，按跳幅降序
    valid = [j for j in jumps if j['jump_us'] >= MIN_JUMP_US]
    valid.sort(key=lambda j: (j.get('flow_score', 0.0), j['jump_us']), reverse=True)

    selected = []
    for j in valid:
        if len(selected) >= MAX_TRANSITIONS:
            break
        # 检查是否与已选转场在连续段上（不能一和二加了二和三也加）
        too_close = any(abs(j['seg_idx'] - s['seg_idx']) <= MIN_SEG_GAP for s in selected)
        if not too_close:
            selected.append(j)

    # ---------- 加转场 ----------
    added = 0
    preferred_materials = [
        material for requested_name in requested_names
        for material in native_trans_mats
        if requested_name in str(material.get('name', ''))
    ]
    available_materials = preferred_materials or native_trans_mats
    for transition_number, j in enumerate(selected if native_trans_mats else []):
        ti = transition_number % len(available_materials)
        tm = available_materials[ti]
        i = j['seg_idx']
        
        segs[i - 1]['transition'] = {'id': tm['id'], 'name': tm.get('name', '')}
        
        refs = segs[i - 1].get('extra_material_refs', [])
        if not isinstance(refs, list):
            refs = []
        if tm['id'] not in refs:
            refs.append(tm['id'])
        segs[i - 1]['extra_material_refs'] = refs
        
        print(f'  seg[{i-1}]->seg[{i}]: +{tm.get("name","?" )} (跳幅{j["jump_us"]/1000000:.1f}s)')
        added += 1

    # ---------- 保存 ----------
    with open(dp / 'draft_content.json', 'w', encoding='utf-8') as f:
        json.dump(draft, f, ensure_ascii=False, indent=4)
    for fn in ['draft_info.json', 'template-2.tmp']:
        shutil.copy2(dp / 'draft_content.json', dp / fn)

    scope = (
        '仅明确不同商品切点'
        if only_product_switch
        else ('全部不同源切点' if every_source_change else f'最多{MAX_TRANSITIONS}处')
    )
    print(f'\n添加了 {added + flash_count} 处转场 ({scope})')

if __name__ == '__main__':
    add_transitions(sys.argv[1])
