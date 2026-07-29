# -*- coding: utf-8 -*-
"""
草稿画面导入 v1.0
用途：从一个草稿复制指定索引的画面片段到另一个草稿的视频轨道末尾
用法：
    python 草稿画面导入.py <目标草稿路径> <源草稿路径> <片段索引>
示例：
    python 草稿画面导入.py "C:\...\draft\17" "C:\...\draft\6" 2
"""
import json, os, sys, uuid, shutil, subprocess

def gen_id():
    return str(uuid.uuid4()).upper()

def main():
    if len(sys.argv) < 4:
        print("用法: python 草稿画面导入.py <目标草稿路径> <源草稿路径> <片段索引>")
        return 1

    dst_draft = sys.argv[1].rstrip('\\').rstrip('/')
    src_draft = sys.argv[2].rstrip('\\').rstrip('/')
    seg_idx = int(sys.argv[3])

    # Read both drafts
    with open(dst_draft + r'\draft_content.json', 'rb') as f:
        dst = json.load(f)
    with open(src_draft + r'\draft_content.json', 'rb') as f:
        src = json.load(f)

    # 1. Find video tracks
    src_video = [t for t in src['tracks'] if t['type'] == 'video'][0]
    src_video['segments'].sort(key=lambda s: s['target_timerange']['start'])

    if seg_idx >= len(src_video['segments']):
        print(f"错误: 片段索引{seg_idx}超出范围(最大{len(src_video['segments'])-1})")
        return 1

    # 2. Get source segment and its material
    src_seg = src_video['segments'][seg_idx]
    src_mid = src_seg['material_id']
    src_tgt = src_seg['target_timerange']
    src_src = src_seg['source_timerange']

    src_mat = None
    for m in src['materials']['videos']:
        if m['id'] == src_mid:
            src_mat = m
            break

    if src_mat is None:
        print("错误: 找不到对应的视频素材")
        return 1

    src_start_s = src_src['start'] / 1e6
    src_dur_s = src_src['duration'] / 1e6

    print(f"复制画面[{seg_idx}]:")
    print(f"  源位置: {src_start_s:.2f}s-{src_start_s+src_dur_s:.2f}s ({src_dur_s:.1f}s)")
    print(f"  素材类型: {src_mat.get('type', '?')}")

    # 3. Resolve source video file path
    raw_path = src_mat.get('path', '')
    if raw_path.startswith('##_draftpath_placeholder'):
        rel_path = raw_path.split('/', 1)[1]
        src_video_path = os.path.join(src_draft, rel_path)
    elif os.path.exists(raw_path):
        src_video_path = raw_path
    else:
        src_video_path = os.path.join(src_draft, os.path.basename(raw_path))

    if not os.path.exists(src_video_path):
        print(f"错误: 找不到源视频文件: {src_video_path}")
        return 1

    # 4. Extract video segment using ffmpeg
    dst_name = f"d6_seg{seg_idx}_{int(src_start_s)}_{int(src_start_s+src_dur_s)}.mp4"
    dst_path = os.path.join(dst_draft, dst_name)

    subprocess.run(['ffmpeg', '-y', '-ss', str(src_start_s), '-i', src_video_path,
                    '-t', str(src_dur_s), '-c:v', 'libx264', '-an', dst_path],
                   capture_output=True)

    r = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
                       '-of', 'csv=p=0', dst_path], capture_output=True, text=True)
    actual_dur_s = float(r.stdout.strip())
    file_size = os.path.getsize(dst_path)
    print(f"  提取文件: {dst_name} ({actual_dur_s:.1f}s, {file_size/1024:.0f}KB)")

    # 5. Add video material to destination (copy full structure from source)
    new_mid = gen_id()
    new_mat = src_mat.copy()
    new_mat['id'] = new_mid
    new_mat['path'] = dst_path
    new_mat['duration'] = src_src['duration']  # use original source duration
    # Clear fields that reference source location
    for key in ['local_material_id', 'material_id', 'origin_material_id', 'local_id']:
        if key in new_mat:
            new_mat[key] = ''
    dst['materials']['videos'].append(new_mat)

    # 6. Find destination video track
    dst_video = [t for t in dst['tracks'] if t['type'] == 'video'][0]

    # 7. Calculate insertion position (end of last segment)
    last_seg = dst_video['segments'][-1]
    insert_start = last_seg['target_timerange']['start'] + last_seg['target_timerange']['duration']
    insert_dur = int(actual_dur_s * 1e6)
    print(f"  插入位置: {insert_start/1e6:.2f}s (时长: {actual_dur_s:.1f}s)")

    # 8. Create new segment from source segment template
    new_seg = src_seg.copy()
    new_seg['id'] = gen_id()
    new_seg['material_id'] = new_mid
    new_seg['target_timerange'] = {"start": insert_start, "duration": insert_dur}
    new_seg['source_timerange'] = {"start": 0, "duration": insert_dur}
    dst_video['segments'].append(new_seg)

    total_dur = dst_video['segments'][-1]['target_timerange']['start'] + dst_video['segments'][-1]['target_timerange']['duration']

    # 9. Save to all 3 files
    for fname in ['draft_content.json', 'draft_info.json']:
        with open(dst_draft + '\\' + fname, 'w', encoding='utf-8') as f:
            json.dump(dst, f, ensure_ascii=False)

    tmp_path = dst_draft + r'\template-2.tmp'
    with open(tmp_path, 'r', encoding='utf-8') as f:
        tmp = json.load(f)
    tmp['tracks'] = dst['tracks']
    tmp['materials'] = dst['materials']
    with open(tmp_path, 'w', encoding='utf-8') as f:
        json.dump(tmp, f, ensure_ascii=False)

    # Clean .bak
    for fn in os.listdir(dst_draft):
        if fn.endswith('.bak') or fn.endswith('.backup'):
            try: os.remove(os.path.join(dst_draft, fn))
            except: pass

    print(f"\n完成! 草稿画面导入成功")
    print(f"  视频段数: {len(dst_video['segments'])}")
    print(f"  总时长: {total_dur/1e6:.1f}s")
    return 0

if __name__ == '__main__':
    sys.exit(main())
