# 字幕注入脚本 - 将字幕.txt写入草稿JSON
import json, sys, uuid, shutil, os
from pathlib import Path

from subtitle_geometry import subtitle_normalized_position

dp = Path(sys.argv[1])

# Load draft
dc = dp / 'draft_content.json'
with open(dc, 'r', encoding='utf-8') as f:
    draft = json.load(f)

# Load subtitles
subs = []
with open(dp / '字幕.txt', 'r', encoding='utf-8-sig') as f:
    for line in f:
        parts = line.strip().rsplit(' ', 2)
        if len(parts) == 3:
            text, start, end = parts
            subs.append((text, int(start), int(end)))

print(f'加载 {len(subs)} 条字幕')
if not subs:
    raise SystemExit('字幕注入失败：字幕.txt 没有有效字幕，已阻止写入空字幕轨道')

# Remove existing subtitle track and materials
sub_track_idx = None
old_text_ids = set()
for i, track in enumerate(draft['tracks']):
    if track['type'] == 'text' and track.get('name', '') == '字幕':
        sub_track_idx = i
        old_text_ids = {
            seg.get('material_id', '')
            for seg in track.get('segments', [])
            if seg.get('material_id')
        }
        break

if sub_track_idx is not None:
    print(f'删除旧字幕轨道 #{sub_track_idx}')
    del draft['tracks'][sub_track_idx]

# 只清理刚删除的旧字幕素材，不碰水印、花字或其他文字轨道。
mats = draft['materials']
for key in ['texts', 'material_animations', 'text_templates']:
    if key in mats:
        mats[key] = [m for m in mats[key] if m['id'] not in old_text_ids]

# Create subtitle materials and segments
text_materials = mats.get('texts', [])
text_segments = []

# Jianying stores text transforms normalized by the canvas dimensions. The
# shared helper converts the requested panel position x=0, y=-700 pixels.
subtitle_transform = subtitle_normalized_position(draft)

for text, start_ms, end_ms in subs:
    duration = end_ms - start_ms
    if duration <= 0:
        continue

    mat_id = str(uuid.uuid4()).upper()
    text_materials.append({
        'id': mat_id,
        'type': 'text',
        'content': text,
        'font': 'default',
        # Keep the configured subtitle size even if the later rich-text style
        # pass has not yet materialized.
        'font_size': 10.0,
        'font_path': 'C:/Windows/Fonts/msyh.ttc',
        'color': [1.0, 1.0, 1.0, 1.0],
        'bold': True,
        'alignment': 1,
        'text_style': 'normal'
    })

    seg_id = str(uuid.uuid4()).upper()
    text_segments.append({
        'id': seg_id,
        'material_id': mat_id,
        'target_timerange': {'start': start_ms * 1000, 'duration': duration * 1000},
        'extra_material_refs': [],
        'transform': dict(subtitle_transform),
        # Jianying 8+ persists text transforms under clip.transform. Keep the
        # legacy field as well so older draft versions remain compatible.
        'clip': {
            'flip': {'horizontal': False, 'vertical': False},
            'transform': {'x': subtitle_transform['x'], 'y': subtitle_transform['y']},
        },
    })

# Create subtitle track
sub_track = {
    'id': str(uuid.uuid4()).upper(),
    'type': 'text',
    'name': '字幕',
    'segments': text_segments,
    'is_muted': False,
    'attribute': 0
}
draft['tracks'].append(sub_track)
mats['texts'] = text_materials

print(f'添加 {len(text_segments)} 条字幕到轨道')

# Save - write three files
def save_json(path, data):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=4)

save_json(dc, draft)
save_json(dp / 'draft_info.json', draft)
save_json(dp / 'template-2.tmp', draft)
# Backup
shutil.copy2(dc, str(dc) + '.bak')
print('字幕注入完成！')
