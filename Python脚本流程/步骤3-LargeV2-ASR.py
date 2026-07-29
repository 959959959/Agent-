"""
步骤3-LargeV2-ASR — 用faster-whisper large-v2获取精准逐字时间戳
文本不如FunASR准，但时间戳最准
用法: python "步骤3-LargeV2-ASR.py" <草稿路径>
"""
import json, sys, os
from pathlib import Path

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

def do_asr(draft_path):
    dp = Path(draft_path)
    audio_path = dp / 'audio.mp3'
    if not audio_path.exists():
        for f in dp.iterdir():
            if f.suffix in ['.mp3', '.aac', '.wav'] and 'audio' in f.stem.lower():
                audio_path = f; break
        else:
            print('未找到音频文件'); return False

    from faster_whisper import WhisperModel
    print('加载 large-v2...')
    model = WhisperModel('large-v2', device='cpu', compute_type='float32',
                         download_root=str(os.path.expanduser('~/.cache/huggingface/hub')))
    print(f'识别: {audio_path.name}...')
    segments, info = model.transcribe(str(audio_path), language='zh', beam_size=5, word_timestamps=True)

    words = []
    for seg in segments:
        if seg.words:
            for w in seg.words:
                words.append({'text': w.word.strip(), 'start': int(w.start * 1000), 'end': int(w.end * 1000)})
        else:
            words.append({'text': seg.text.strip(), 'start': int(seg.start * 1000), 'end': int(seg.end * 1000)})

    text = ''.join(w['text'] for w in words)
    print(f'识别完成: {len(words)}个词')
    print(f'文本: {text[:80]}...')

    result = {'words': words, 'sentences': [{'text': text, 'start': words[0]['start'], 'end': words[-1]['end']}]}
    json_path = dp / 'asr_result.json'
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f'已保存: {json_path}')
    return True

if __name__ == '__main__':
    if len(sys.argv) < 2: print(__doc__); sys.exit(1)
    do_asr(sys.argv[1])
