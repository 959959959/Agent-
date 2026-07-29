# -*- coding: utf-8 -*-
"""
草稿音频导入 v1.0
用途：从一个草稿复制指定索引的音频clip到另一个草稿的音频轨道末尾
用法：
    python 草稿音频导入.py <目标草稿路径> <源草稿路径> <clip索引>
示例：
    python 草稿音频导入.py "C:\...\draft\17" "C:\...\draft\6" 4
"""
import json, os, sys, uuid, shutil, subprocess

def gen_id():
    return str(uuid.uuid4()).upper()

def main():
    if len(sys.argv) < 4:
        print("用法: python 草稿音频导入.py <目标草稿路径> <源草稿路径> <clip索引>")
        return 1

    dst_draft = sys.argv[1].rstrip('\\').rstrip('/')
    src_draft = sys.argv[2].rstrip('\\').rstrip('/')
    clip_idx = int(sys.argv[3])

    # Read both drafts
    with open(dst_draft + r'\draft_content.json', 'rb') as f:
        dst = json.load(f)
    with open(src_draft + r'\draft_content.json', 'rb') as f:
        src = json.load(f)

    # 1. Find audio tracks
    src_audio = [t for t in src['tracks'] if t['type'] == 'audio' and len(t['segments']) > 2]
    if not src_audio:
        print("错误: 源草稿没有找到音频轨道")
        return 1
    src_track = src_audio[0]

    if clip_idx >= len(src_track['segments']):
        print(f"错误: clip索引{clip_idx}超出范围(最大{len(src_track['segments'])-1})")
        return 1

    # 2. Get source segment and its material
    src_seg = src_track['segments'][clip_idx]
    src_mid = src_seg['material_id']

    src_mat = None
    for m in src['materials']['audios']:
        if m['id'] == src_mid:
            src_mat = m
            break

    if src_mat is None:
        print("错误: 找不到对应的音频素材")
        return 1

    # 3. Determine clip filename
    clip_name = f"clip_{clip_idx:02d}"
    if 'name' in src_mat:
        clip_name = src_mat['name']
    elif 'path' in src_mat:
        clip_name = src_mat['path'].split('/')[-1].split('\\')[-1]

    # If clip_name already has an extension, keep it; otherwise add .mp3
    if not clip_name.endswith('.mp3') and not clip_name.endswith('.wav'):
        # Extract extension from path
        ext = src_mat.get('path', '').split('.')[-1]
        if ext and len(ext) < 5:
            clip_name += '.' + ext
        else:
            clip_name += '.mp3'

    print(f"复制clip[{clip_idx}]: {clip_name}")
    print(f"  源素材类型: {src_mat.get('type', '?')}")

    # 4. Copy the audio file from source to destination
    # Try to find the actual file path
    src_path = None
    raw_path = src_mat.get('path', '')
    if raw_path.startswith('##_draftpath_placeholder'):
        # Placeholder path - file is in the draft folder
        placeholder_prefix = raw_path.split('/')[0]
        relative_path = raw_path.replace(placeholder_prefix + '/', '')
        src_path = os.path.join(src_draft, relative_path)
    elif os.path.exists(raw_path):
        src_path = raw_path
    else:
        # Try as relative to source draft
        src_path = os.path.join(src_draft, os.path.basename(raw_path))

    if not os.path.exists(src_path):
        print(f"错误: 找不到源音频文件: {src_path}")
        return 1

    dst_path = os.path.join(dst_draft, clip_name)

    # If source and destination are the same, use a temp copy
    if src_path == dst_path:
        clip_name = f"clip_{clip_idx:02d}_copy.mp3"
        dst_path = os.path.join(dst_draft, clip_name)
        print(f"  同文件名，重命名为: {clip_name}")

    shutil.copy2(src_path, dst_path)
    file_size = os.path.getsize(dst_path)
    print(f"  文件: {file_size/1024:.0f}KB")

    # Get duration
    r = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
                       '-of', 'csv=p=0', dst_path], capture_output=True, text=True)
    dur_s = float(r.stdout.strip())
    dur_us = int(dur_s * 1e6)
    print(f"  时长: {dur_s:.1f}s")

    # 5. Add material to destination (copy full structure from source)
    new_mid = gen_id()
    new_mat = src_mat.copy()
    new_mat['id'] = new_mid
    new_mat['path'] = dst_path
    dst['materials']['audios'].append(new_mat)

    # 6. Find destination audio track
    dst_track = [t for t in dst['tracks'] if t['type'] == 'audio'][0]

    # 7. Calculate insertion position (end of last segment)
    last_seg = dst_track['segments'][-1]
    insert_start = last_seg['target_timerange']['start'] + last_seg['target_timerange']['duration']
    print(f"  插入位置: {insert_start/1e6:.2f}s")

    # 8. Create new segment from source segment template
    new_seg = src_seg.copy()
    new_seg['id'] = gen_id()
    new_seg['material_id'] = new_mid
    new_seg['target_timerange'] = {"start": insert_start, "duration": dur_us}
    new_seg['source_timerange'] = {"start": 0, "duration": dur_us}
    dst_track['segments'].append(new_seg)

    total_dur = dst_track['segments'][-1]['target_timerange']['start'] + dst_track['segments'][-1]['target_timerange']['duration']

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

    print(f"\n完成! 草稿音频导入成功")
    print(f"  总时长: {total_dur/1e6:.1f}s")
    print(f"  音频段数: {len(dst_track['segments'])}")
    return 0

if __name__ == '__main__':
    sys.exit(main())
