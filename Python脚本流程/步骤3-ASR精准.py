"""
步骤3（WhisperX large-v3 精准版）：WhisperX large-v3 + 字级对齐 + 自然断句
- 使用 WhisperX large-v3 模型做高精度逐字识别+字级对齐
- 基于自然停顿（≥500ms）做句子拆分，确保每句话说完
- 不再依赖千问 ASR 做时间戳（时间戳全程由 WhisperX 提供）

用法: python "步骤3-ASR精准.py" <草稿路径>
"""

import json, sys, os, subprocess, time
from pathlib import Path


def build_sentences(word_segs, min_gap_ms=500, min_sentence_chars=4):
    """
    基于词间停顿做自然断句。
    - min_gap_ms: 词间停顿 ≥ 此值则断句
    - min_sentence_chars: 最短句子字符数（太短就合并到上一句）
    """
    if not word_segs:
        return []

    # 第一遍：按停顿 > min_gap_ms 断句
    raw_sentences = []
    cur_words = []
    sent_start = word_segs[0][1]

    for i, (w, ws, we) in enumerate(word_segs):
        cur_words.append((w, ws, we))
        if i < len(word_segs) - 1:
            gap = word_segs[i + 1][1] - we
        else:
            gap = 99999  # 最后一句强制结束

        if gap >= min_gap_ms:
            text = ''.join(w[0] for w in cur_words).strip()
            if text:
                raw_sentences.append({
                    'text': text,
                    'start': sent_start,
                    'end': cur_words[-1][2],
                })
            cur_words = []
            if i < len(word_segs) - 1:
                sent_start = word_segs[i + 1][1]

    # 第二遍：合并太短的句子到前一句
    if not raw_sentences:
        return []

    merged = [raw_sentences[0]]
    for s in raw_sentences[1:]:
        if len(s['text']) < min_sentence_chars and merged:
            # 合并到前一句
            prev = merged[-1]
            prev['text'] = prev['text'] + s['text']
            prev['end'] = s['end']
        else:
            merged.append(s)

    # 第三遍：如果某句仍然太短但后面有长句，合并到后句
    final = []
    i = 0
    while i < len(merged):
        if (len(merged[i]['text']) < min_sentence_chars
                and i + 1 < len(merged)
                and len(merged[i + 1]['text']) >= min_sentence_chars):
            # 合并当前短句到下一句
            merged[i + 1]['text'] = merged[i]['text'] + merged[i + 1]['text']
            merged[i + 1]['start'] = merged[i]['start']
            i += 1
            continue
        final.append(merged[i])
        i += 1

    return final


def do_asr(draft_path):
    draft_path = Path(draft_path)
    if not draft_path.exists():
        print(f'草稿目录不存在: {draft_path}')
        return False

    audio_path = draft_path / 'audio.mp3'
    if not audio_path.exists():
        for f in draft_path.iterdir():
            if f.suffix in ['.mp3', '.aac', '.wav'] and 'audio' in f.stem.lower():
                audio_path = f
                break
        else:
            print('未找到音频文件 (audio.mp3)')
            return False

    size_kb = audio_path.stat().st_size / 1024
    print(f'音频: {audio_path.name} ({size_kb:.0f}KB)')

    # 设置 HF 镜像
    os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

    import whisperx

    print('加载 WhisperX large-v3 模型...')
    device = 'cpu'
    model = whisperx.load_model('large-v3', device=device, compute_type='int8')

    print('逐字时间戳识别...')
    result = model.transcribe(str(audio_path), batch_size=4, language='zh')

    # 收集逐字结果
    word_segs = []
    for seg in result.get('segments', []):
        words = seg.get('words', [])
        if words:
            for w in words:
                txt = w.get('word', '').strip()
                if txt:
                    word_segs.append((txt, int(w['start'] * 1000), int(w['end'] * 1000)))
        else:
            txt = seg.get('text', '').strip()
            if txt:
                word_segs.append((txt, int(seg['start'] * 1000), int(seg['end'] * 1000)))

    # 字级对齐提高精度
    print('字级对齐中...')
    try:
        align_model, metadata = whisperx.load_align_model(language_code='zh', device=device)
        result = whisperx.align(result['segments'], align_model, metadata, str(audio_path), device=device)
        word_segs = []
        for seg in result.get('segments', []):
            for w in seg.get('words', []):
                txt = w.get('word', '').strip()
                if txt:
                    word_segs.append((txt, int(w['start'] * 1000), int(w['end'] * 1000)))
    except Exception as e:
        print(f'  字级对齐跳过: {e}')

    if not word_segs:
        print('WhisperX 未识别到文字')
        return False

    print(f'逐字识别: {len(word_segs)} 个词')

    # ── 自然断句（≥500ms 停顿，≥4字最低句长）──
    sentences = build_sentences(word_segs, min_gap_ms=500, min_sentence_chars=4)

    print(f'自然断句: {len(sentences)} 句话')

    # ── 保存 ──
    result = {
        'words': [{'text': w, 'start': ws, 'end': we} for w, ws, we in word_segs],
        'sentences': sentences,
    }
    json_path = draft_path / 'asr_result.json'
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    txt_path = draft_path / 'asr_result.txt'
    with open(txt_path, 'w', encoding='utf-8') as f:
        for s in sentences:
            f.write(f"{s['text']} {s['start']} {s['end']}\n")

    print(f'\n=== 逐句时间线 ===')
    for s in sentences:
        dur = (s['end'] - s['start']) / 1000
        print(f'  [{s["start"]/1000:>6.2f}s - {s["end"]/1000:>6.2f}s] ({dur:.1f}s) {s["text"]}')

    total = sum(s['end'] - s['start'] for s in sentences) / 1000
    print(f'\n总时长: {total:.1f}s')
    print(f'已保存: {json_path}')
    print(f'已保存: {txt_path}')
    # 自动打开剪映草稿验证
    open_py = os.path.join(os.path.dirname(__file__), 'open_draft.py')
    print('\n正在打开剪映验证...')
    subprocess.run([sys.executable, open_py, str(draft_path), '--restart'])
    print(f'已打开草稿「{os.path.basename(str(draft_path))}」请查看')
    return True


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    success = do_asr(sys.argv[1])
    sys.exit(0 if success else 1)

