# 步骤3适配版：faster-whisper + Qwen文本匹配
import json, sys, os, re, time, base64, subprocess
from pathlib import Path

def clean_text(t):
    return re.sub(r'[\u3000\u3001\u3002\uff0c\uff0e\uff1f\uff01\uff1b\uff1a\u201c\u201d\u2018\u2019\u300c\u300d\uff08\uff09,.!?;:\x27\[\]\(\)\u2026]', '', t)

def do_asr(draft_path):
    dp = Path(draft_path)
    audio_path = dp / 'audio.mp3'
    if not audio_path.exists():
        print('audio.mp3 not found, run step2 first'); return False

    os.environ['HF_HOME'] = 'D:\\.cache\\huggingface2'
    os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

    # Step 1: faster-whisper word timestamps
    print('Loading faster-whisper large-v3 (int8)...')
    from faster_whisper import WhisperModel
    model = WhisperModel('large-v3', device='cpu', compute_type='int8',
                         download_root='D:\\.cache\\huggingface2\\hub')

    print(f'Transcribing: {audio_path.name}...')
    segments, info = model.transcribe(str(audio_path), language='zh', beam_size=5, word_timestamps=True)

    words = []
    for seg in segments:
        if seg.words:
            for w in seg.words:
                txt = w.word.strip()
                if txt: words.append({'text': txt, 'start': int(w.start * 1000), 'end': int(w.end * 1000)})
        else:
            txt = seg.text.strip()
            if txt: words.append({'text': txt, 'start': int(seg.start * 1000), 'end': int(seg.end * 1000)})

    print(f'  faster-whisper: {len(words)} words')
    if not words: print('No words transcribed'); return False
    wx_text = ''.join(clean_text(w['text']) for w in words)

    # Step 2: Qwen full audio ASR
    print('Calling Qwen ASR...')
    with open(str(audio_path), 'rb') as f:
        b64 = base64.b64encode(f.read()).decode('ascii')

    from dashscope import MultiModalConversation
    from live_clip_agent.dashscope_runtime import dashscope_request_options
    from live_clip_agent.model_runtime import role_model
    resp = MultiModalConversation.call(
        model=role_model('asr_refine', 'qwen3.5-omni-flash'),
        messages=[{'role': 'user', 'content': [
            {'audio': f'data:audio/mp3;base64,{b64}'},
            {'text': '请完整听写这段音频，返回逐句JSON格式，包含每句话的起止时间戳(秒)。格式：[{"text": "句子", "start": 秒, "end": 秒}]'}
        ]}],
        result_format='message',
        **dashscope_request_options(),
    )

    if resp.status_code != 200:
        print(f'Qwen ASR failed: {resp.status_code}'); return False

    text = resp.output.choices[0].message.content[0]['text']
    json_text = text.strip()
    if '`json' in json_text: json_text = json_text.split('`json')[1].split('`')[0].strip()
    elif '`' in json_text: json_text = json_text.split('`')[1].split('`')[0].strip()

    try:
        qwen_sentences = json.loads(json_text)
    except:
        print(f'Failed to parse Qwen JSON: {json_text[:200]}'); return False
    print(f'  Qwen: {len(qwen_sentences)} sentences')

    # Step 3: Build char-to-word mapping
    wx_char_to_word = []
    for wi, w in enumerate(words):
        ct = clean_text(w['text'])
        for _ in ct: wx_char_to_word.append(wi)
    if not wx_char_to_word: return False

    word_char_start = []
    _cpos = 0
    for w in words:
        word_char_start.append(_cpos)
        _cpos += len(clean_text(w['text']))

    # Step 4: Coarse-to-fine alignment
    matched = []
    TAIL_LEN, HEAD_LEN, SEARCH_PAD = 6, 6, 40
    total_wx_chars = len(wx_text)

    for qi, qs in enumerate(qwen_sentences):
        qs_text = qs['text'].strip()
        qs_clean = clean_text(qs_text)
        if not qs_clean: continue

        qwen_start_ms = int(qs['start'] * 1000) if qs.get('start') is not None else None
        qwen_end_ms = int(qs['end'] * 1000) if qs.get('end') is not None else None

        # Proportional positioning
        qwen_chars_before = sum(len(clean_text(qwen_sentences[i]['text']))
                                for i in range(qi) if clean_text(qwen_sentences[i]['text']))
        qs_len = len(qs_clean)
        total_qwen = sum(len(clean_text(s['text'])) for s in qwen_sentences if clean_text(s['text']))

        if total_qwen == 0: continue
        ratio_start = qwen_chars_before / total_qwen
        ratio_end = min((qwen_chars_before + qs_len) / total_qwen, 1.0)

        coarse_start_wi = wx_char_to_word[min(int(ratio_start * total_wx_chars), len(wx_char_to_word) - 1)]
        coarse_end_wi = wx_char_to_word[min(int(ratio_end * total_wx_chars) - 1, len(wx_char_to_word) - 1)]

        # Qwen timestamp refinement
        if qwen_start_ms is not None and qwen_end_ms is not None:
            qwen_coarse_start = coarse_start_wi
            for wi2 in range(len(words)):
                if words[wi2]['start'] <= qwen_start_ms: qwen_coarse_start = wi2
                else: break
            qwen_coarse_end = len(words) - 1
            for wi2 in range(len(words) - 1, -1, -1):
                if words[wi2]['start'] <= qwen_end_ms: qwen_coarse_end = wi2; break

            qwen_range = qwen_coarse_end - qwen_coarse_start
            prop_range = coarse_end_wi - coarse_start_wi
            if qwen_range >= 1 and abs(qwen_range - prop_range) < max(prop_range * 2, 5):
                coarse_start_wi = min(coarse_start_wi, qwen_coarse_start)
                coarse_end_wi = max(coarse_end_wi, qwen_coarse_end)
                prev_end = matched[-1]['word_end'] if matched else 0
                coarse_start_wi = max(coarse_start_wi, prev_end)
                if coarse_end_wi < coarse_start_wi: coarse_end_wi = coarse_start_wi

        start_wi, end_wi = coarse_start_wi, coarse_end_wi
        cs_char = word_char_start[min(coarse_start_wi, len(word_char_start) - 1)]
        ce_char = word_char_start[min(coarse_end_wi, len(word_char_start) - 1)] if coarse_end_wi < len(word_char_start) else total_wx_chars

        # Head matching
        for k in range(min(HEAD_LEN, len(qs_clean)), 2, -1):
            head = qs_clean[:k]
            lo, hi = max(0, cs_char - SEARCH_PAD), min(total_wx_chars, cs_char + SEARCH_PAD)
            idx = wx_text.find(head, lo, hi)
            if idx != -1: start_wi = wx_char_to_word[min(idx, len(wx_char_to_word) - 1)]; break

        # Tail matching
        for k in range(min(TAIL_LEN, len(qs_clean)), 2, -1):
            tail = qs_clean[-k:]
            lo, hi = max(0, ce_char - SEARCH_PAD), min(total_wx_chars, ce_char + SEARCH_PAD)
            idx = wx_text.rfind(tail, lo, hi)
            if idx != -1: end_wi = wx_char_to_word[min(idx + len(tail) - 1, len(wx_char_to_word) - 1)]; break

        if matched and start_wi < matched[-1]['word_end']: start_wi = matched[-1]['word_end']
        if end_wi < start_wi: end_wi = start_wi
        start_wi = max(0, min(start_wi, len(words) - 1))
        end_wi = max(0, min(end_wi, len(words) - 1))
        start_ms = words[start_wi]['start']
        if matched and start_ms < matched[-1]['end']: start_ms = matched[-1]['end']
        end_ms = words[end_wi]['end']
        if end_ms <= start_ms: end_wi = min(end_wi + 1, len(words) - 1); end_ms = words[end_wi]['end']

        matched.append({'text': qs_text, 'start': start_ms, 'end': end_ms, 'word_start': start_wi, 'word_end': end_wi + 1})

    # Save
    result = {'words': words, 'sentences': matched}
    with open(dp / 'asr_result.json', 'w', encoding='utf-8') as f: json.dump(result, f, ensure_ascii=False, indent=2)
    with open(dp / 'asr_result.txt', 'w', encoding='utf-8') as f:
        for s in matched: f.write(f"{s['text']} {s['start']} {s['end']}\n")

    print(f'\nDone! {len(matched)} sentences')
    for s in matched: print(f'  [{s["start"]/1000:>6.2f}s-{s["end"]/1000:>6.2f}s] {s["text"][:60]}')
    return True

if __name__ == '__main__':
    if len(sys.argv) < 2: print(__doc__); sys.exit(1)
    sys.exit(0 if do_asr(sys.argv[1]) else 1)
