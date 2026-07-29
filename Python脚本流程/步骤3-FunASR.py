"""
步骤3-FunASR精准识别 — 用FunASR paraformer-zh识别音频文本+时间戳
比faster-whisper中文更准，比千问更稳定（每次结果一致）
用法: python "步骤3-FunASR.py" <草稿路径>
"""
import json, sys, os, re
from pathlib import Path

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'

def do_asr(draft_path):
    dp = Path(draft_path)
    audio_path = dp / 'audio.mp3'
    if not audio_path.exists():
        for f in dp.iterdir():
            if f.suffix in ['.mp3', '.aac', '.wav'] and 'audio' in f.stem.lower():
                audio_path = f
                break
        else:
            print('未找到音频文件'); return False

    from funasr import AutoModel
    print('加载 FunASR paraformer-zh...')
    model = AutoModel(model='paraformer-zh', 
                      vad_model='fsmn-vad',
                      punc_model='ct-punc',
                      disable_update=True)

    print(f'识别: {audio_path.name}...')
    result = model.generate(input=str(audio_path), batch_size_s=300, sentence_timestamps=True)
    r = result[0]

    full_text = r['text'].replace(' ', '')
    timestamps = r['timestamp']
    print(f'文本: {full_text[:60]}...')
    print(f'时间戳: {len(timestamps)} 个字')

    # 按标点符号分组为句子
    sentences = []
    current_text = ''
    current_start = 0
    for i, (start, end) in enumerate(timestamps):
        char = full_text[i] if i < len(full_text) else ''
        if not current_text:
            current_start = start
        current_text += char

        if char in '。？！.!?' or i == len(timestamps) - 1:
            sentences.append({
                'text': current_text.strip(),
                'start': int(current_start),
                'end': int(end)
            })
            current_text = ''

    if not sentences:
        sentences.append({
            'text': full_text,
            'start': int(timestamps[0][0]),
            'end': int(timestamps[-1][1])
        })

    print(f'\n=== {len(sentences)} 句话 ===')
    for s in sentences:
        d = s['end'] - s['start']
        print(f'  [{s["start"]/1000:.2f}s-{s["end"]/1000:.2f}s] ({d}ms) {s["text"][:50]}')

    result_data = {
        'words': [{'text': full_text[i], 'start': int(t[0]), 'end': int(t[1])} for i, t in enumerate(timestamps)],
        'sentences': sentences
    }

    json_path = dp / 'asr_result.json'
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(result_data, f, ensure_ascii=False, indent=2)
    print(f'\n已保存: {json_path}')
    return True

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print(__doc__); sys.exit(1)
    do_asr(sys.argv[1])
