"""
步骤3-WhisperX-ASR — 用 WhisperX 加载模型获取精准逐字时间戳
WhisperX 是 faster-whisper 的增强封装，自带 VAD 分句
用法: python "步骤3-WhisperX-ASR.py" <草稿路径>
       python "步骤3-WhisperX-ASR.py" <草稿路径> --model large-v2
       python "步骤3-WhisperX-ASR.py" <草稿路径> --model large-v3

输出: 草稿目录下生成 asr_result.json
  - words: 逐字时间戳 (ms)
  - sentences: 分句文本 (VAD 自动切割)
"""
import json, sys, os, time
from pathlib import Path

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'


def do_asr(draft_path: str, model_name: str = 'large-v2'):
    dp = Path(draft_path)
    audio_path = dp / 'audio.mp3'
    if not audio_path.exists():
        for f in dp.iterdir():
            if f.suffix in ['.mp3', '.aac', '.wav'] and 'audio' in f.stem.lower():
                audio_path = f
                break
        else:
            print('未找到音频文件')
            return False

    import whisperx

    print(f'WhisperX 加载 {model_name} (CPU)...')
    t0 = time.time()
    model = whisperx.load_model(
        model_name, device='cpu', compute_type='float32',
        language='zh', threads=4
    )
    print(f'模型加载耗时: {time.time() - t0:.1f}s')

    print(f'音频: {audio_path.name}')
    audio = whisperx.load_audio(str(audio_path))

    # 用底层 faster-whisper 模型获取逐字时间戳
    print('逐字时间戳 ASR...')
    t0 = time.time()
    segments, info = model.model.transcribe(
        str(audio_path), language='zh',
        beam_size=5, word_timestamps=True
    )
    print(f'识别耗时: {time.time() - t0:.1f}s')

    # 收集逐字时间戳
    words = []
    sentences = []
    for seg in segments:
        seg_text = seg.text.strip()
        seg_start_ms = int(seg.start * 1000)
        seg_end_ms = int(seg.end * 1000)
        sentences.append({'text': seg_text, 'start': seg_start_ms, 'end': seg_end_ms})

        if seg.words:
            for w in seg.words:
                word_text = w.word.strip()
                if word_text:
                    words.append({
                        'text': word_text,
                        'start': int(w.start * 1000),
                        'end': int(w.end * 1000)
                    })
        else:
            # 无逐字时间戳时回退到整句
            words.append({'text': seg_text, 'start': seg_start_ms, 'end': seg_end_ms})

    full_text = ''.join(w['text'] for w in words)
    print(f'识别完成: {len(words)}个词, {len(sentences)}个句子')
    print(f'文本: {full_text[:100]}...')

    result = {'words': words, 'sentences': sentences}
    json_path = dp / 'asr_result.json'
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f'已保存: {json_path}')
    return True


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    model_name = 'large-v2'
    args = sys.argv[1:]
    if '--model' in args:
        idx = args.index('--model')
        if idx + 1 < len(args):
            model_name = args[idx + 1]
            args = args[:idx] + args[idx + 2:]

    draft_path = args[0] if len(args) >= 1 else None
    if not draft_path:
        print(__doc__)
        sys.exit(1)

    do_asr(draft_path.replace('\\', '/'), model_name)
