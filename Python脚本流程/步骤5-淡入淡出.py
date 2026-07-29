"""
步骤5：音频淡入淡出 — 给每段音频加200ms淡入淡出
用法: python "步骤5-淡入淡出.py" <草稿路径>
"""

import json, sys, os, uuid, shutil, subprocess, time
from pathlib import Path

def uid(): return str(uuid.uuid4()).upper()

def add_fades(draft_path):
    draft_path = Path(draft_path)
    dc_path = draft_path / 'draft_content.json'

    if not dc_path.exists():
        print('draft_content.json 不存在')
        return

    with open(dc_path, 'r', encoding='utf-8') as f:
        draft = json.load(f)

    # Create 1 audio fade material
    fade_id = uid()
    fade = {
        "fade_in_duration": 200000,   # 200ms fade in
        "fade_out_duration": 200000,  # 200ms fade out
        "fade_type": 0,
        "id": fade_id,
        "type": "audio_fade"
    }
    draft['materials']['audio_fades'] = [fade]

    # Add fade ref to every audio segment
    fade_count = 0
    for t in draft['tracks']:
        if t['type'] == 'audio':
            for s in t['segments']:
                refs = s.get('extra_material_refs', [])
                if not isinstance(refs, list):
                    refs = []
                if fade_id not in refs:
                    refs.append(fade_id)
                s['extra_material_refs'] = refs
                fade_count += 1

    # Write
    with open(dc_path, 'w', encoding='utf-8') as f:
        json.dump(draft, f, ensure_ascii=False, indent=4)

    for fn in ['draft_info.json', 'template-2.tmp']:
        shutil.copy2(dc_path, draft_path / fn)

    for fn in os.listdir(draft_path):
        if fn.endswith('.bak') or fn == '.backup':
            fp = os.path.join(draft_path, fn)
            os.remove(fp) if os.path.isfile(fp) else shutil.rmtree(fp, ignore_errors=True)

    print(f'添加淡入淡出完成！')
    print(f'  200ms淡入 + 200ms淡出')
    print(f'  已应用到 {fade_count} 个音频片段')

    if not os.environ.get('JIANJI_NO_OPEN_DRAFT'):
        open_py = os.path.join(os.path.dirname(__file__), 'open_draft.py')
        subprocess.run([sys.executable, open_py, str(draft_path)])

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    add_fades(sys.argv[1])
