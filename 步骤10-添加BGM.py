"""
步骤10：添加BGM — 从草稿模板挑选BGM，音量-15dB，自动匹配画面/音频时长
用法: python "步骤10-添加BGM.py" <草稿路径> [--bgm 3|4|5]
"""

import json, sys, uuid, shutil, copy, argparse
from pathlib import Path

TEMPLATE = Path(r'C:\Users\JT\AppData\Local\JianyingPro\User Data\Projects\com.lveditor.draft\草稿')


def uid():
    return str(uuid.uuid4()).upper()


def get_timeline_duration(draft):
    """计算实际时间线总长（仅视频/主音频轨道，不含BGM/音效）"""
    max_end = 0
    for t in draft.get('tracks', []):
        # 跳过BGM轨道（1段长音频）和音效轨道
        if t['type'] == 'audio' and len(t.get('segments',[])) == 1 and t.get('name','') != '__sfx__':
            continue
        if t.get('name','') == '__sfx__':
            continue
        for seg in t.get('segments', []):
            tr = seg.get('target_timerange', {})
            end = tr.get('start', 0) + tr.get('duration', 0)
            if end > max_end:
                max_end = end
    return max_end


def add_bgm(draft_path, bgm_track_idx=4):
    """
    bgm_track_idx: 模板中的轨道索引（0-based）
      6 → 水仙
      7 → Shadowed Whisper
      8 → Skipping Pebbles（vlog BGM）
      9 → 慵懒穿搭分享
     10 → 时尚惬意驰放Positive Dream（默认）
    """
    dp = Path(draft_path)
    with open(dp / 'draft_content.json', 'r', encoding='utf-8') as f:
        draft = json.load(f)
    with open(TEMPLATE / 'draft_content.json', 'r', encoding='utf-8') as f:
        tmpl = json.load(f)

    # 验证轨道索引
    if bgm_track_idx < 0 or bgm_track_idx >= len(tmpl['tracks']):
        print(f'BGM 轨道索引 {bgm_track_idx} 越界，回退到默认 4')
        bgm_track_idx = 4

    bgm_track = tmpl['tracks'][bgm_track_idx]
    bgm_seg = bgm_track['segments'][0]
    bgm_mat_id = bgm_seg['material_id']

    # 查找对应音频素材
    bgm_audio = None
    for a in tmpl['materials']['audios']:
        if a['id'] == bgm_mat_id:
            bgm_audio = copy.deepcopy(a)
            break

    if not bgm_audio:
        print('未找到 BGM 素材')
        return False

    bgm_audio['id'] = uid()
    bgm_audio['local_material_id'] = bgm_audio['id']
    draft['materials']['audios'].append(bgm_audio)

    # ── 计算实际时间线总长（从轨道计算，不是 draft.duration）──
    total_dur = get_timeline_duration(draft)
    bgm_dur = bgm_audio.get('duration', total_dur)
    use_dur = min(total_dur, bgm_dur)

    # BGM 名字
    bgm_names = {6: '水仙', 7: 'Shadowed Whisper', 8: 'Skipping Pebbles', 9: '慵懒穿搭分享', 10: '时尚惬意驰放Positive Dreamy'}
    bgm_name = bgm_names.get(bgm_track_idx, f'轨道{bgm_track_idx}')

    print(f'BGM 轨道索引: {bgm_track_idx} ({bgm_name})')
    print(f'时间线总长: {total_dur/1000000:.1f}s')
    print(f'BGM 原长:   {bgm_dur/1000000:.1f}s')
    print(f'实际使用:   {use_dur/1000000:.1f}s')

    # 创建 BGM segment
    bgm_seg_new = {
        "caption_info": None, "cartoon": False, "clip": None,
        "common_keyframes": [], "enable_adjust": False,
        "enable_color_correct_adjust": False, "enable_color_curves": True,
        "enable_color_match_adjust": False, "enable_color_wheels": True,
        "enable_lut": False, "enable_smart_color_adjust": False,
        "extra_material_refs": [], "group_id": "", "hdr_settings": None,
        "id": uid(), "intensifies_audio": False,
        "is_placeholder": False, "is_tone_modify": False,
        "keyframe_refs": [], "last_nonzero_volume": 1,
        "material_id": bgm_audio['id'], "render_index": 0,
        "responsive_layout": {
            "enable": False, "horizontal_pos_layout": 0,
            "size_layout": 0, "target_follow": "",
            "vertical_pos_layout": 0
        },
        "reverse": False,
        "source_timerange": {"duration": use_dur, "start": 0},  # 只截取N秒，不变速
        "speed": 1,
        "target_timerange": {"duration": use_dur, "start": 0},
        "template_id": "", "template_scene": "default",
        "track_attribute": 0, "track_render_index": 0,
        "uniform_scale": {"on": True, "value": 1.0},
        "visible": True, "volume": 0.177827941  # -15dB
    }

    # 添加到新轨道
    draft['tracks'].append({
        "attribute": 0, "flag": 0, "id": uid(),
        "is_default_name": True, "name": "",
        "segments": [bgm_seg_new], "type": "audio"
    })

    # 同步 draft.duration
    draft['duration'] = total_dur

    # 写回
    with open(dp / 'draft_content.json', 'w', encoding='utf-8') as f:
        json.dump(draft, f, ensure_ascii=False, indent=4)
    for fn in ['draft_info.json', 'template-2.tmp']:
        shutil.copy2(dp / 'draft_content.json', dp / fn)
    for fn in dp.iterdir():
        if fn.suffix in ['.bak', '.backup'] or fn.name == '.backup':
            fn.unlink() if fn.is_file() else shutil.rmtree(fn, ignore_errors=True)

    print(f'BGM 已添加: {bgm_name}')
    print(f'  音量: -15dB (0.178)')
    print(f'  时长: {use_dur/1000000:.1f}s (与画面/音频一致)')

    return True


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='添加 BGM')
    parser.add_argument('draft_path', help='草稿目录路径')
    parser.add_argument('--bgm', type=int, default=10, choices=[6, 7, 8, 9, 10],
                        help='BGM轨道索引: 6=水仙, 7=Shadowed Whisper, 8=Skipping Pebbles, 9=慵懒穿搭分享, 10=Positive Dreamy(默认)')
    args = parser.parse_args()
    success = add_bgm(args.draft_path, args.bgm)
    sys.exit(0 if success else 1)
