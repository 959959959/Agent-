"""
步骤3：Faster-Whisper字级时间戳 + Qwen文本 + 文本匹配对齐
=================================================
适用于语速极快、无停顿的带货视频。
不用停顿分句，不用时间对齐，用文本内容匹配来对齐句子边界。

用法: python "步骤3-文本匹配ASR.py" <草稿路径>

依赖:
  - Faster-Whisper large-v3（自动查找本地模型，缺失时自动下载）
  - 千问 qwen3.5-omni-flash（API）
  
设置:
  $env:HF_HOME = "D:/.cache/huggingface"
  $env:DASHSCOPE_API_KEY = "sk-..."
"""
import json, sys, os, re, time, base64, subprocess
from pathlib import Path

from live_clip_agent.asr_pipeline import normalize_asr_result, speech_chunks


MODEL_NAME = 'large-v3'
MODEL_REPO_DIR = 'models--Systran--faster-whisper-large-v3'
MODEL_REQUIRED_FILES = ('model.bin', 'config.json', 'tokenizer.json')


def model_cache_roots():
    """返回可能的 Hugging Face hub 缓存目录，按优先级去重。"""
    roots = []
    hf_home = os.environ.get('HF_HOME')
    if hf_home:
        roots.append(Path(hf_home).expanduser() / 'hub')
    roots.extend([
        Path.home() / '.cache/huggingface/hub',
        Path('D:/.cache/huggingface/hub'),
    ])

    result = []
    seen = set()
    for root in roots:
        key = str(root.resolve()) if root.exists() else str(root.absolute())
        if key not in seen:
            seen.add(key)
            result.append(root)
    return result


def is_complete_model(path):
    return path.is_dir() and all((path / name).is_file() for name in MODEL_REQUIRED_FILES)


def find_local_model():
    """查找完整的 large-v3 快照，忽略残缺或未完成的下载。"""
    candidates = []
    for root in model_cache_roots():
        snapshots = root / MODEL_REPO_DIR / 'snapshots'
        if snapshots.is_dir():
            candidates.extend(path for path in snapshots.iterdir() if is_complete_model(path))
    if not candidates:
        return None
    return max(candidates, key=lambda path: (path / 'model.bin').stat().st_mtime)


def get_or_download_model():
    """本地模型优先；缺失时由 faster-whisper 下载完整模型。"""
    model_dir = find_local_model()
    if model_dir is not None:
        print(f'Using local model: {model_dir}')
        return model_dir

    from faster_whisper.utils import download_model

    cache_root = model_cache_roots()[0]
    cache_root.mkdir(parents=True, exist_ok=True)
    print(f'Local {MODEL_NAME} model not found; downloading to {cache_root}...')
    try:
        downloaded = Path(download_model(MODEL_NAME, cache_dir=str(cache_root)))
    except Exception as exc:
        print(f'Model download failed: {exc}')
        return None
    if not is_complete_model(downloaded):
        print(f'Downloaded model is incomplete: {downloaded}')
        return None
    print(f'Model download complete: {downloaded}')
    return downloaded


def preferred_device():
    """GPU-only policy: never silently run video transcription on CPU."""
    from live_clip_agent.gpu_runtime import verify_gpu_runtime

    verify_gpu_runtime()
    print('GPU ASR ready: CUDA + cuDNN + CTranslate2 (float16)')
    return 'cuda', 'float16'


def load_whisper_model(model_dir):
    """Load Faster-Whisper with the mandatory GPU-only policy."""
    from faster_whisper import WhisperModel

    device, compute_type = preferred_device()
    print(f'ASR device: {device}, compute_type: {compute_type}')
    try:
        return WhisperModel(str(model_dir), device=device, compute_type=compute_type)
    except Exception as exc:
        raise RuntimeError(
            f'GPU Faster-Whisper 初始化失败：{exc}。本客户端已禁用 CPU 降级；'
            '请确认 CUDA 12、cuDNN 9 和 NVIDIA 驱动可用。'
        ) from exc


def clean_text(t):
    """Remove punctuation for text matching"""
    return re.sub(r'[\u3000\u3001\u3002\uff0c\uff0e\uff1f\uff01\uff1b\uff1a\u201c\u201d\u2018\u2019\u300c\u300d\uff08\uff09,.!?;:\'\[\]\(\)\u2026]', '', t)


def _parse_json_array(text):
    raw = str(text).strip()
    start, end = raw.find('['), raw.rfind(']')
    if start < 0 or end <= start:
        raise ValueError('响应中没有 JSON 数组')
    rows = json.loads(raw[start:end + 1])
    if not isinstance(rows, list):
        raise ValueError('响应 JSON 顶层不是数组')
    return rows


def qwen_transcribe_chunked(audio_path, duration_ms, hotwords=None):
    """Upload bounded overlapping chunks instead of a multi-hour source file."""
    from dashscope import MultiModalConversation
    from live_clip_agent.model_runtime import role_model

    hotword_values = []
    for key in ('brand_names', 'product_names', 'models', 'price_terms'):
        hotword_values.extend(str(item) for item in (hotwords or {}).get(key, []))
    prompt_suffix = f" 本场热词：{'、'.join(hotword_values)}。" if hotword_values else ''
    merged = []
    chunk_dir = audio_path.parent / '_asr_chunks'
    chunk_dir.mkdir(parents=True, exist_ok=True)
    try:
        chunks = speech_chunks(duration_ms, target_ms=60_000, min_ms=30_000, max_ms=90_000, overlap_ms=1_500)
        print(f'Calling Qwen ASR in {len(chunks)} bounded chunks...')
        for index, chunk in enumerate(chunks):
            chunk_path = chunk_dir / f'chunk_{index:05d}.mp3'
            result = subprocess.run([
                'ffmpeg', '-y', '-ss', f"{chunk['start_ms'] / 1000:.3f}", '-i', str(audio_path),
                '-t', f"{(chunk['end_ms'] - chunk['start_ms']) / 1000:.3f}",
                '-acodec', 'libmp3lame', '-q:a', '4', str(chunk_path),
                '-hide_banner', '-loglevel', 'error',
            ], capture_output=True)
            if result.returncode or not chunk_path.is_file():
                raise RuntimeError(f'ASR 分块提取失败：{index + 1}/{len(chunks)}')
            encoded = base64.b64encode(chunk_path.read_bytes()).decode('ascii')
            response = MultiModalConversation.call(
                model=role_model('asr_refine', 'qwen3.5-omni-flash'),
                messages=[{'role': 'user', 'content': [
                    {'audio': f'data:audio/mp3;base64,{encoded}'},
                    {'text': '请完整听写此音频块，只返回逐句JSON数组，时间戳为相对此音频块的秒数。格式：[{' +
                             '"text":"句子","start":0.0,"end":1.0}]。不要猜测听不清的商品、金额或型号。' + prompt_suffix},
                ]}],
                result_format='message',
            )
            if response.status_code != 200:
                raise RuntimeError(f'Qwen ASR 分块失败：{index + 1}/{len(chunks)}，状态 {response.status_code}')
            content = response.output.choices[0].message.content
            text = content[0].get('text', '') if isinstance(content, list) else str(content)
            for row in _parse_json_array(text):
                sentence = str(row.get('text', '')).strip()
                if not sentence:
                    continue
                absolute_start = int(float(row.get('start', 0)) * 1000) + chunk['start_ms']
                absolute_end = int(float(row.get('end', 0)) * 1000) + chunk['start_ms']
                if absolute_end <= absolute_start:
                    continue
                duplicate = next((item for item in reversed(merged[-3:]) if clean_text(item['text']) == clean_text(sentence) and absolute_start < item['end'] + 1_500), None)
                if duplicate:
                    duplicate['end'] = max(duplicate['end'], absolute_end)
                    continue
                if merged and absolute_start < merged[-1]['end']:
                    absolute_start = merged[-1]['end']
                if absolute_end > absolute_start:
                    merged.append({'text': sentence, 'start': absolute_start, 'end': absolute_end})
            print(f"  Qwen chunk {index + 1}/{len(chunks)} complete")
    finally:
        import shutil
        shutil.rmtree(chunk_dir, ignore_errors=True)
    return merged


def do_asr(draft_path):
    dp = Path(draft_path)
    audio_path = dp / 'audio.mp3'
    if not audio_path.exists():
        print('audio.mp3 not found, run step2 first')
        return False

    os.environ['HF_HOME'] = os.environ.get(
        'HF_HOME', str(Path.home() / '.cache/huggingface')
    )
    os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
    
    # ── Step 1: Faster-Whisper word timestamps ──
    # Python 3.14 下 WhisperX/torchaudio 会强制走 TorchCodec，容易因 DLL
    # 兼容性失败。Faster-Whisper 使用同一个 large-v3 模型并能直接输出逐字时间戳。
    print('Loading Faster-Whisper large-v3...')
    model_dir = get_or_download_model()
    if model_dir is None:
        return False
    model = load_whisper_model(model_dir)

    print('Transcribing with word timestamps...')
    segments, _ = model.transcribe(
        str(audio_path), language='zh', beam_size=5, word_timestamps=True
    )

    words = []
    for seg in segments:
        seg_words = seg.words or []
        for w in seg_words:
            txt = (w.word or '').strip()
            if txt:
                words.append({
                    'text': txt,
                    'start': int(w.start * 1000),
                    'end': int(w.end * 1000),
                    'confidence': float(w.probability) if getattr(w, 'probability', None) is not None else None,
                })

    if not words:
        print('Faster-Whisper returned no word timestamps')
        return False
    
    print(f'  Faster-Whisper: {len(words)} words')
    wx_text = ''.join(clean_text(w['text']) for w in words)
    
    # ── Step 2: bounded Qwen refinement ──
    hotwords_path = dp / 'hotwords.json'
    hotwords = json.loads(hotwords_path.read_text(encoding='utf-8')) if hotwords_path.is_file() else {}
    try:
        qwen_sentences = qwen_transcribe_chunked(audio_path, max(word['end'] for word in words), hotwords)
    except Exception as exc:
        print(f'Qwen ASR failed: {exc}')
        return False
    
    print(f'  Qwen: {len(qwen_sentences)} sentences')
    
    # ── Step 3: Build full text for matching ──
    qwen_full_clean = clean_text(''.join(s['text'] for s in qwen_sentences))
    
    # Build char-to-word mapping for WhisperX
    wx_char_to_word = []
    for wi, w in enumerate(words):
        ct = clean_text(w['text'])
        for _ in ct:
            wx_char_to_word.append(wi)
    
    if not wx_char_to_word:
        print('No char mapping available')
        return False
    
    # ── Step 4: Coarse-to-fine alignment ──
    # Phase A: Qwen timestamps → coarse word range in WhisperX
    # Phase B: Head/tail text matching → precise word boundaries
    matched = []
    TAIL_LEN = 6    # last N chars for tail matching
    HEAD_LEN = 6    # first N chars for head matching
    SEARCH_PAD = 40 # ±chars around coarse position

    # Pre-compute word → char position mapping (word index → start char in wx_text)
    word_char_start = []
    _cpos = 0
    for w in words:
        word_char_start.append(_cpos)
        _cpos += len(clean_text(w['text']))
    
    # Pre-compute total Qwen chars for proportional alignment
    qwen_full_chars = sum(len(clean_text(qs['text'])) for qs in qwen_sentences)

    for qi, qs in enumerate(qwen_sentences):
        qs_text = qs['text']
        qs_clean = clean_text(qs_text)
        if not qs_clean:
            continue

        # ── Phase A: Character-proportional coarse positioning (ignoring Qwen timestamps) ──
        # Use character ratio of this sentence to total Qwen text
        remaining_qwen_chars = sum(len(clean_text(qs2['text'])) for qs2 in qwen_sentences[qi:])
        remaining_words = len(words) - (matched[-1]['word_end'] if matched else 0)
        
        if remaining_qwen_chars > 0 and remaining_words > 0:
            this_qwen_chars = len(qs_clean)
            prop = this_qwen_chars / remaining_qwen_chars
            use_words = max(1, int(round(remaining_words * prop)))
            coarse_start_wi = matched[-1]['word_end'] if matched else 0
            coarse_end_wi = min(coarse_start_wi + use_words - 1, len(words) - 1)
            if coarse_end_wi < coarse_start_wi:
                coarse_end_wi = coarse_start_wi
        else:
            coarse_start_wi = 0
            coarse_end_wi = len(words) - 1
        
        # Also compute Qwen-timestamp-based range for comparison
        qwen_start_ms = int(qs.get('start', 0))
        qwen_end_ms = int(qs.get('end', 0))
        qwen_coarse_start = 0
        for wi, w in enumerate(words):
            if w['end'] >= qwen_start_ms:
                qwen_coarse_start = wi
                break
        qwen_coarse_end = len(words) - 1
        for wi in range(len(words) - 1, -1, -1):
            if words[wi]['start'] <= qwen_end_ms:
                qwen_coarse_end = wi
                break
        
        # If Qwen range is plausible (non-zero, similar size to proportional), use it
        qwen_range = qwen_coarse_end - qwen_coarse_start
        prop_range = coarse_end_wi - coarse_start_wi
        if qwen_range >= 1 and abs(qwen_range - prop_range) < max(prop_range * 2, 5):
            # Qwen range is similar to proportional, use the merged bounds
            coarse_start_wi = min(coarse_start_wi, qwen_coarse_start)
            coarse_end_wi = max(coarse_end_wi, qwen_coarse_end)
            # Clamp to available range
            prev_end = matched[-1]['word_end'] if matched else 0
            coarse_start_wi = max(coarse_start_wi, prev_end)
            if coarse_end_wi < coarse_start_wi:
                coarse_end_wi = coarse_start_wi

        start_wi = coarse_start_wi
        end_wi = coarse_end_wi

        # ── Phase B: Fine positioning via head/tail text matching ──
        # Coarse char positions in wx_text
        cs_char = word_char_start[min(coarse_start_wi, len(word_char_start) - 1)]
        ce_char = word_char_start[min(coarse_end_wi, len(word_char_start) - 1)]

        # Tail: search last N chars of sentence in wx_text near coarse end
        for k in range(min(TAIL_LEN, len(qs_clean)), 2, -1):
            tail = qs_clean[-k:]
            lo = max(0, ce_char - SEARCH_PAD)
            hi = min(len(wx_text), ce_char + SEARCH_PAD)
            idx = wx_text.rfind(tail, lo, hi)
            if idx != -1:
                end_wi = wx_char_to_word[min(idx + len(tail) - 1, len(wx_char_to_word) - 1)]
                break

        # Head: search first N chars of sentence in wx_text near coarse start
        for k in range(min(HEAD_LEN, len(qs_clean)), 2, -1):
            head = qs_clean[:k]
            lo = max(0, cs_char - SEARCH_PAD)
            hi = min(len(wx_text), cs_char + SEARCH_PAD)
            idx = wx_text.find(head, lo, hi)
            if idx != -1:
                start_wi = wx_char_to_word[min(idx, len(wx_char_to_word) - 1)]
                break

        # Diagnostic: show when fine-tuning actually changed the boundary
        if start_wi != coarse_start_wi or end_wi != coarse_end_wi:
            print(f'  Fine-tune S{qi}: start {coarse_start_wi}→{start_wi}, end {coarse_end_wi}→{end_wi} | "{qs_clean[-6:]}"')

        # Ensure non-overlapping with previous sentence
        if matched and start_wi < matched[-1]['word_end']:
            start_wi = matched[-1]['word_end']
        if end_wi < start_wi:
            end_wi = start_wi

        # Get precise timestamps from word boundaries (with bounds safety)
        start_wi = max(0, min(start_wi, len(words) - 1))
        end_wi = max(0, min(end_wi, len(words) - 1))
        start_ms = words[start_wi]['start']
        if matched and start_ms < matched[-1]['end']:
            start_ms = matched[-1]['end']
        end_ms = words[end_wi]['end']
        if end_ms <= start_ms:
            end_wi = min(end_wi + 1, len(words) - 1)
            end_ms = words[end_wi]['end']

        matched.append({
            'text': qs_text,
            'start': start_ms,
            'end': end_ms,
            'word_start': start_wi,
            'word_end': end_wi + 1
        })
    
    # ── Step 5: Save ──
    result = {'words': words, 'sentences': matched}
    result_v2 = normalize_asr_result(result, hotwords)
    
    with open(dp / 'asr_result.json', 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    with open(dp / 'asr_result_v2.json', 'w', encoding='utf-8') as f:
        json.dump(result_v2, f, ensure_ascii=False, indent=2)
    
    with open(dp / 'asr_result.txt', 'w', encoding='utf-8') as f:
        for s in matched:
            f.write(f"{s['text']} {s['start']} {s['end']}\n")
    
    print(f'\nDone! {len(matched)} sentences with WhisperX word-level precision')
    for s in matched:
        print(f'  [{s["start"]/1000:>6.2f}s-{s["end"]/1000:>6.2f}s] {s["text"][:50]}')
    
    if not os.environ.get('JIANJI_NO_OPEN_DRAFT'):
        open_py = os.path.join(os.path.dirname(__file__), 'open_draft.py')
        subprocess.run([sys.executable, open_py, str(dp)])
    return True


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    sys.exit(0 if do_asr(sys.argv[1]) else 1)


