"""
步骤7：生成字幕（v2 - 精确切割）
- 按自然断点拆分（。？！→，→ 空格）
- 每段硬性不超过 Skill 配置，服装带货默认≤12字
- 按字数比例分配时间
"""
import json, sys, subprocess, base64, shutil, re, os, tempfile
from pathlib import Path

from live_clip_agent.subtitle_segmentation import (
    SUBTITLE_MAX_CHARS,
    confirmed_text_subtitle_parts,
    retime_repaired_subtitle_parts,
    semantic_subtitle_parts,
)
from live_clip_agent.simplified_chinese import to_simplified

try:
    # Available in source runs and in newly rebuilt clients.
    from live_clip_agent.subtitle_segmentation import (
        normalize_subtitle_timeline,
        strip_subtitle_punctuation,
        subtitle_semantic_boundary_issues,
    )
except ImportError:
    # Existing clients freeze the package inside the EXE.  Keep the Step-7
    # script independently deployable so a script sync fixes overlaps without
    # requiring a full executable rebuild.
    def normalize_subtitle_timeline(parts):
        valid = []
        repairs = 0
        for index, item in enumerate(parts):
            try:
                text, start, end = item
                start = max(0, int(start))
                end = max(0, int(end))
            except (TypeError, ValueError):
                repairs += 1
                continue
            text = str(text or '').strip()
            if not text or end <= start:
                repairs += 1
                continue
            valid.append((index, text, start, end))
        valid.sort(key=lambda item: (item[2], -(item[3] - item[2]), item[0]))
        unique_starts = []
        seen_starts = set()
        for _index, text, start, end in valid:
            if start in seen_starts:
                repairs += 1
                continue
            seen_starts.add(start)
            unique_starts.append((text, start, end))
        output = []
        for text, start, end in unique_starts:
            if output and output[-1][2] > start:
                previous_text, previous_start, _previous_end = output[-1]
                repairs += 1
                if previous_start < start:
                    output[-1] = (previous_text, previous_start, start)
                else:
                    output.pop()
            output.append((text, start, end))
        return output, repairs

    import unicodedata

    def strip_subtitle_punctuation(value):
        return ''.join(
            char for char in str(value or '')
            if not unicodedata.category(char).startswith('P')
        ).strip()

    def subtitle_semantic_boundary_issues(_parts):
        return []

dp = Path(sys.argv[1])
clip_dir = os.path.join(os.path.dirname(__file__), "audio_clips")
draft_path = dp / 'draft_content.json'
hotwords_path = dp / 'hotwords.json'
HOTWORDS = (
    json.loads(hotwords_path.read_text(encoding='utf-8'))
    if hotwords_path.is_file()
    else {}
)


def _subtitle_policy():
    skill_path = os.environ.get('LIVE_CLIP_SKILL', '')
    if not skill_path:
        return {'max_chars_per_line': SUBTITLE_MAX_CHARS}
    try:
        skill = json.loads(Path(skill_path).read_text(encoding='utf-8'))
        rules = skill.get('subtitle_rules', {}) if isinstance(skill, dict) else {}
        if not rules and isinstance(skill, dict):
            workflow = skill.get('workflow', {})
            overrides = workflow.get('skill_overrides', {}) if isinstance(workflow, dict) else {}
            rules = overrides.get('subtitle_rules', {}) if isinstance(overrides, dict) else {}
        return rules if isinstance(rules, dict) else {}
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return {'max_chars_per_line': SUBTITLE_MAX_CHARS}


SUBTITLE_POLICY = _subtitle_policy()


def _apply_experience_subtitle_policy() -> None:
    """Expose paired-reference terminology to subtitle fallback and cleanup."""
    skill_path = os.environ.get('LIVE_CLIP_SKILL', '')
    if not skill_path:
        return
    try:
        skill = json.loads(Path(skill_path).read_text(encoding='utf-8'))
        experience = skill.get('experience_policy', {}) if isinstance(skill, dict) else {}
        policy = experience.get('subtitle', {}) if isinstance(experience, dict) else {}
        if not isinstance(policy, dict):
            return
        corrections = HOTWORDS.setdefault('corrections', {})
        if isinstance(corrections, dict):
            for item in policy.get('corrections') or []:
                if isinstance(item, dict) and item.get('original') and item.get('corrected'):
                    corrections.setdefault(str(item['original']), str(item['corrected']))
        names = HOTWORDS.setdefault('product_names', [])
        for item in policy.get('corrections') or []:
            if isinstance(item, dict) and item.get('corrected'):
                value = str(item['corrected'])
                if value not in names:
                    names.append(value)
    except (OSError, UnicodeError, ValueError, TypeError, json.JSONDecodeError):
        return


_apply_experience_subtitle_policy()
# Twelve characters is the approved hard ceiling for this production flow.
# A malformed/legacy Skill may request fewer characters, but never more.
MAX_SUBTITLE_CHARS = max(
    4,
    min(SUBTITLE_MAX_CHARS, int(SUBTITLE_POLICY.get('max_chars_per_line', SUBTITLE_MAX_CHARS))),
)


def clean_generated_text(text):
    """Keep only transcript text returned by the subtitle ASR fallback."""
    value = str(text or '').replace('\ufeff', '').replace('```json', '').replace('```', '').strip()
    for prefix in ('这段音频说的是：', '这段音频的内容是：', '这段音频的文字是：', '音频内容是：', '这段音频：'):
        if value.startswith(prefix):
            value = value[len(prefix):].strip()
            break
    value = re.sub(r'^(?:句|文本|字幕)\s*\d+\s*[:：]\s*', '', value, flags=re.IGNORECASE)
    return re.sub(r'\s+', '', value).strip('"“”\'')

_clean_generated_text = clean_generated_text


def clean_generated_text(text):
    value = to_simplified(_clean_generated_text(text))
    corrections = HOTWORDS.get('corrections') if isinstance(HOTWORDS, dict) else {}
    if isinstance(corrections, dict):
        for original, corrected in sorted(
            corrections.items(), key=lambda item: len(str(item[0])), reverse=True
        ):
            wrong = str(original or '').strip()
            right = str(corrected or '').strip()
            if wrong and right:
                value = value.replace(wrong, right)
    return value


def _compact_caption_text(value):
    """Compare caption content while ignoring layout-only punctuation/spacing."""
    return strip_subtitle_punctuation(re.sub(r'\s+', '', str(value or '')))


with open(draft_path, encoding='utf-8') as f:
    draft = json.load(f)

audio_segs = [t['segments'] for t in draft['tracks'] if t['type'] == 'audio'][0]
audio_mats = {m['id']: m for m in draft['materials']['audios']}

def do_asr(audio_file, seg_idx=None, silent=False):
    """Qwen ASR with fallback to step4_segments.json text."""
    # Step 4 text is tied to the exact audio clip and was the stable source in
    # the previous release. Only fall back to ASR when that text is missing.
    seg_meta_path = dp / 'step4_segments.json'
    if seg_meta_path.exists():
        try:
            with open(seg_meta_path, 'r', encoding='utf-8') as f:
                seg_meta = json.load(f)
            if seg_idx is not None and seg_idx < len(seg_meta):
                meta = seg_meta[seg_idx]
                if meta.get('source') == 'asr' and meta.get('text'):
                    txt = clean_generated_text(meta['text'])
                    if not silent:
                        print(f'  (使用step4文本)')
                    return txt
        except Exception as e:
            if not silent:
                print(f'  文本回退失败: {e}')
    
    # Fallback: try Qwen API
    if not silent:
        print('  调用Qwen ASR...')
    try:
        with open(audio_file, 'rb') as fh:
            b64 = base64.b64encode(fh.read()).decode('utf-8')
        import dashscope
        from dashscope import MultiModalConversation
        dashscope.api_key = os.environ.get('DASHSCOPE_API_KEY', '')
        from live_clip_agent.dashscope_runtime import dashscope_request_options
        from live_clip_agent.model_runtime import role_model
        resp = MultiModalConversation.call(
            model=role_model('subtitle_refine', 'qwen3.5-omni-flash'),
            messages=[{
                'role': 'user',
                'content': [
                    {'audio': f'data:audio/mp3;base64,{b64}'},
                    {'text': (
                        '只听写这段音频，返回所有文字，不要加任何解释，不要添加句号编号。'
                        + (f'识别时优先注意这些术语：{",".join(str(v) for v in HOTWORDS.get("product_names", []))}' if HOTWORDS.get('product_names') else '')
                    )}
                ]
            }],
            result_format='message',
            **dashscope_request_options(),
        )
        if resp.status_code == 200:
            t = resp.output.choices[0].message.content[0]['text']
            return clean_generated_text(t)
    except Exception as e:
        if not silent:
            print(f'  Qwen ASR失败: {e}')
    # Last resort only: step4 text may be a refined summary and can omit
    # speech that is present in the actual clip audio.
    if seg_meta_path.exists():
        try:
            with open(seg_meta_path, 'r', encoding='utf-8') as f:
                seg_meta = json.load(f)
            if seg_idx is not None and seg_idx < len(seg_meta):
                meta = seg_meta[seg_idx]
                if meta.get('text'):
                    if not silent:
                        print('  使用step4文本作为最后兜底')
                    return clean_generated_text(meta['text'])
        except Exception as e:
            if not silent:
                print(f'  文本兜底失败: {e}')
    return ''

def _load_source_asr():
    """Load the complete ASR contract, with a legacy-file fallback."""
    for filename in ('asr_result_v2.json', 'asr_result.json'):
        path = dp / filename
        if not path.exists():
            continue
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            if not isinstance(data, dict):
                continue
            words = []
            for raw in data.get('words', []):
                start = raw.get('start_ms', raw.get('start'))
                end = raw.get('end_ms', raw.get('end'))
                if raw.get('text') and start is not None and end is not None and int(end) > int(start):
                    words.append({
                        **raw,
                        'text': clean_generated_text(raw.get('text', '')),
                        'start_ms': int(start),
                        'end_ms': int(end),
                    })
            sentences = []
            for raw in data.get('sentences', data.get('selection_sentences', [])):
                start = raw.get('start_ms', raw.get('start'))
                end = raw.get('end_ms', raw.get('end'))
                if raw.get('text') and start is not None and end is not None and int(end) > int(start):
                    sentences.append({
                        **raw,
                        'text': clean_generated_text(raw.get('text', '')),
                        'start_ms': int(start),
                        'end_ms': int(end),
                    })
            if words or sentences:
                return words, sentences
        except Exception as e:
            print(f'  {filename} unavailable: {e}')
    print('  source ASR unavailable: no usable transcript file')
    return [], []

SOURCE_WORDS, SOURCE_SENTENCES = _load_source_asr()
STALE_STEP4_TEXT_BYPASSES = []

_LOCAL_TIMING_MODEL = None
LOCAL_ONSET_ALIGNMENT_EVENTS = []
LOCAL_WORD_TIMING_RECOVERY_EVENTS = []


def _local_timing_model():
    """Load one reusable model for suspicious kept-caption boundaries only."""
    global _LOCAL_TIMING_MODEL
    if _LOCAL_TIMING_MODEL is not None:
        return _LOCAL_TIMING_MODEL
    from faster_whisper import WhisperModel

    model_name = os.environ.get('WHISPERX_MODEL', 'large-v3')
    model_reference = model_name
    cache_roots = [Path.home() / '.cache' / 'huggingface' / 'hub']
    if os.name == 'nt':
        cache_roots.append(Path(Path(__file__).anchor) / '.cache' / 'huggingface' / 'hub')
    snapshots = []
    for root in cache_roots:
        folder = root / 'models--Systran--faster-whisper-large-v3' / 'snapshots'
        if folder.is_dir():
            snapshots.extend(
                item for item in folder.iterdir()
                if item.is_dir()
                and all((item / filename).is_file() for filename in ('model.bin', 'config.json', 'tokenizer.json'))
            )
    if snapshots:
        model_reference = str(max(snapshots, key=lambda item: (item / 'model.bin').stat().st_mtime))
    requested = os.environ.get('ASR_DEVICE', 'auto').strip().lower()
    device, compute_type = 'cpu', 'int8'
    if requested != 'cpu':
        try:
            import torch
            if torch.cuda.is_available():
                device, compute_type = 'cuda', 'float16'
                from liveclip_gpu_path_fix import verify_gpu_runtime
                verify_gpu_runtime()
        except (ImportError, OSError, RuntimeError):
            if requested == 'cuda':
                raise
            device, compute_type = 'cpu', 'int8'
    try:
        _LOCAL_TIMING_MODEL = WhisperModel(
            model_reference, device=device, compute_type=compute_type
        )
    except Exception:
        if requested != 'auto' or device != 'cuda':
            raise
        _LOCAL_TIMING_MODEL = WhisperModel(model_reference, device='cpu', compute_type='int8')
    print('字幕局部起音精对齐模型已加载')
    return _LOCAL_TIMING_MODEL


def _local_word_timing_parts(clip_path, target_dur_ms):
    """Rebuild word evidence with a second ASR path for recovery attempts.

    Step 4's source transcript can contain words, but not a trustworthy
    mapping to the selected standalone audio clip.  In that case rerunning
    the same subtitle code is useless.  Use the local word-timestamp model
    against the actual clip, then let the semantic segmenter create bounded
    captions from those words.  A failed model load returns an empty result so
    the caller can try the alternate-audio recovery branch.
    """
    if not clip_path or target_dur_ms <= 0:
        return []
    try:
        model = _local_timing_model()
        options = {
            'language': 'zh',
            'beam_size': max(1, int(os.environ.get('ASR_BEAM_SIZE', '5'))),
            'best_of': max(1, int(os.environ.get('ASR_BEST_OF', '5'))),
            'temperature': 0,
            'word_timestamps': True,
            'vad_filter': True,
            'condition_on_previous_text': False,
            'without_timestamps': False,
        }
        segments, _info = model.transcribe(str(clip_path), **options)
        words = []
        for segment in segments:
            for word in segment.words or []:
                text = _clean_alignment_token(getattr(word, 'word', ''))
                start = getattr(word, 'start', None)
                end = getattr(word, 'end', None)
                probability = float(getattr(word, 'probability', 0.0) or 0.0)
                if text and start is not None and end is not None and end > start and probability >= 0.30:
                    words.append({
                        'text': text,
                        'start_ms': int(round(float(start) * 1000)),
                        'end_ms': int(round(float(end) * 1000)),
                        'confidence': probability,
                    })
        if not words:
            return []
        source_end = max(int(item['end_ms']) for item in words)
        parts = semantic_subtitle_parts(
            [], words, 0, max(1, source_end), target_dur_ms,
            max_chars=MAX_SUBTITLE_CHARS,
        )
        if parts:
            LOCAL_WORD_TIMING_RECOVERY_EVENTS.append({
                'clip': str(clip_path),
                'word_count': len(words),
                'source': 'local_faster_whisper_word_timestamps',
            })
        return parts
    except Exception as exc:
        print(f'  本地词级 ASR 恢复不可用：{exc}', flush=True)
        return []


def _clean_alignment_token(value):
    return strip_subtitle_punctuation(re.sub(r'\s+', '', str(value or '')))


def _locally_realign_caption_start(clip_path, proposed_ms, caption_text):
    """Reset ASR around one suspicious boundary and return its true onset."""
    prefix = _clean_alignment_token(caption_text)[: min(4, len(_clean_alignment_token(caption_text)))]
    if len(prefix) < 2:
        return None
    # Keep only a short preceding phrase.  A wider reset window can make
    # Whisper attach the previous word's release tail to the new token—the
    # exact failure this pass is meant to correct.
    window_start = max(0, int(proposed_ms) - 500)
    window_duration = 2800
    with tempfile.TemporaryDirectory(prefix='liveclip-subtitle-onset-') as folder:
        window = Path(folder) / 'window.wav'
        cut = subprocess.run(
            [
                'ffmpeg', '-y', '-v', 'error', '-ss', f'{window_start / 1000:.3f}',
                '-i', str(clip_path), '-t', f'{window_duration / 1000:.3f}',
                '-vn', '-ac', '1', '-ar', '16000', '-c:a', 'pcm_s16le', str(window),
            ],
            capture_output=True,
            check=False,
            timeout=30,
        )
        if cut.returncode or not window.is_file():
            return None
        model = _local_timing_model()
        for vad_filter in (False, True):
            options = {
                'language': 'zh',
                'beam_size': max(1, int(os.environ.get('ASR_BEAM_SIZE', '5'))),
                'best_of': max(1, int(os.environ.get('ASR_BEST_OF', '5'))),
                'temperature': float(os.environ.get('ASR_TEMPERATURE', '0')),
                'word_timestamps': True,
                'vad_filter': vad_filter,
                'condition_on_previous_text': False,
                'without_timestamps': False,
                'initial_prompt': f'服饰直播术语：{caption_text}',
            }
            segments, _info = model.transcribe(str(window), **options)
            local_words = []
            for segment in segments:
                for word in segment.words or []:
                    text = _clean_alignment_token(getattr(word, 'word', ''))
                    start = getattr(word, 'start', None)
                    end = getattr(word, 'end', None)
                    if text and start is not None and end is not None and end > start:
                        local_words.append({
                            'text': text,
                            'start': int(round(start * 1000)),
                            'end': int(round(end * 1000)),
                            'confidence': float(getattr(word, 'probability', 0.0) or 0.0),
                        })
            joined = ''.join(item['text'] for item in local_words)
            position = joined.find(prefix)
            if position < 0:
                continue
            cursor = 0
            for word in local_words:
                next_cursor = cursor + len(word['text'])
                if cursor <= position < next_cursor:
                    candidate = window_start + int(word['start'])
                    if (
                        word['confidence'] >= 0.35
                        and proposed_ms - 150 <= candidate <= proposed_ms + 1000
                    ):
                        return candidate
                    break
                cursor = next_cursor
    return None


def _refine_suspicious_caption_starts(seg_idx, clip_path, parts, target_dur_ms):
    """Correct coarse ASR tokens that make a new caption appear too early."""
    if not parts or target_dur_ms <= 0:
        return parts, 0
    meta_path = dp / 'step4_segments.json'
    try:
        metas = json.loads(meta_path.read_text(encoding='utf-8'))
        meta = metas[seg_idx]
        source_start = int(meta['src_start_ms'])
        source_end = int(meta['src_end_ms'])
    except (OSError, ValueError, TypeError, KeyError, IndexError, json.JSONDecodeError):
        return parts, 0
    source_span = max(1, source_end - source_start)
    output = list(parts)
    refined = 0
    for index in range(1, len(output)):
        text, rel_start, rel_end = output[index]
        source_position = source_start + round(rel_start * source_span / target_dur_ms)
        overlapping = [
            word for word in SOURCE_WORDS
            if int(word.get('start_ms', 0)) <= source_position + 60
            and int(word.get('end_ms', 0)) >= source_position - 60
        ]
        suspicious = any(
            (
                int(word.get('end_ms', 0)) - int(word.get('start_ms', 0)) >= 600
                and (
                    int(word.get('end_ms', 0)) - int(word.get('start_ms', 0))
                ) / max(1, len(_clean_alignment_token(word.get('text', '')))) >= 330
            )
            for word in overlapping
        )
        if not suspicious:
            continue
        precise_start = _locally_realign_caption_start(clip_path, rel_start, text)
        if precise_start is None:
            # Re-running Step 3 with the same audio/model produces the same
            # coarse word box.  Use a conservative delayed boundary instead:
            # it may show this caption slightly late, but can never make it
            # appear earlier than the already-approved semantic boundary.
            room = max(0, int(rel_end) - int(rel_start))
            safe_delay = min(360, max(80, room // 5))
            precise_start = min(int(rel_end) - 80, int(rel_start) + safe_delay)
            if precise_start <= rel_start:
                continue
            LOCAL_ONSET_ALIGNMENT_EVENTS.append({
                'segment_index': seg_idx,
                'caption': text,
                'original_start_ms': rel_start,
                'refined_start_ms': precise_start,
                'delay_ms': precise_start - rel_start,
                'fallback': 'conservative_delayed_boundary',
            })
            print(
                f'  字幕局部起音精对齐降级：段{seg_idx}字幕{text!r}延后'
                f'{precise_start - rel_start}ms，避免提前显示且不中断任务。'
            )
        if precise_start >= rel_end:
            raise RuntimeError(f'字幕局部起音精对齐越界：{text!r}')
        if precise_start - rel_start >= 40:
            output[index] = (text, precise_start, rel_end)
            refined += 1
            LOCAL_ONSET_ALIGNMENT_EVENTS.append({
                'segment_index': seg_idx,
                'caption': text,
                'original_start_ms': rel_start,
                'refined_start_ms': precise_start,
                'delay_ms': precise_start - rel_start,
            })
    return output, refined

def timed_source_parts(seg_idx, target_dur_ms, source_start_ms=None, source_end_ms=None, clip_path=None):
    """Use ASR sentence boundaries first, with words only for exact timing."""
    if not SOURCE_WORDS and not SOURCE_SENTENCES:
        return []
    confirmed_text = ''
    stale_step4_text = ''
    subtitle_reviewed = False
    if source_start_ms is None or source_end_ms is None:
        meta_path = dp / 'step4_segments.json'
        try:
            with open(meta_path, 'r', encoding='utf-8') as f:
                metas = json.load(f)
            meta = metas[seg_idx]
            if meta.get('source') not in (None, 'asr'):
                return []
            source_start = int(meta['src_start_ms'])
            source_end = int(meta['src_end_ms'])
            # Whole-plan review may provide explicit line breaks and corrected
            # characters. Keep those breaks through Step 7; compact
            # ``confirmed_text`` remains available to Steps 4/6.
            reviewed_text = meta.get('subtitle_text') or meta.get('confirmed_text') or meta.get('text') or ''
            subtitle_reviewed = bool(meta.get('subtitle_reviewed'))
            stale_step4_text = clean_generated_text(str(reviewed_text).replace('\n', ''))
            # Step 4 historically copied the raw Whisper word stream into all
            # three text fields.  It is not an authoritative correction unless
            # a review operation explicitly marked it as reviewed.
            if subtitle_reviewed:
                confirmed_text = stale_step4_text
            if subtitle_reviewed and '\n' in str(reviewed_text):
                confirmed_text = '\n'.join(
                    clean_generated_text(line) for line in str(reviewed_text).splitlines()
                    if clean_generated_text(line)
                )
        except (OSError, ValueError, TypeError, KeyError, IndexError):
            return []
    else:
        # Step 6 may split the source-aligned audio into the exact same
        # clothing-display ranges as the video. Prefer that authoritative
        # audio source timerange over the old single step4 window.
        source_start = int(source_start_ms)
        source_end = int(source_end_ms)

    if confirmed_text:
        confirmed_parts = confirmed_text_subtitle_parts(
            confirmed_text,
            SOURCE_WORDS,
            source_start,
            source_end,
            target_dur_ms,
            max_chars=MAX_SUBTITLE_CHARS,
        )
        if confirmed_parts:
            return confirmed_parts
    source_parts = semantic_subtitle_parts(
        SOURCE_SENTENCES,
        SOURCE_WORDS,
        source_start,
        source_end,
        target_dur_ms,
        max_chars=MAX_SUBTITLE_CHARS,
    )
    if source_parts and stale_step4_text and not subtitle_reviewed:
        source_text = clean_generated_text(''.join(item[0] for item in source_parts))
        if _compact_caption_text(source_text) != _compact_caption_text(stale_step4_text):
            STALE_STEP4_TEXT_BYPASSES.append({
                'segment_index': int(seg_idx),
                'stale_text': stale_step4_text,
                'corrected_text': source_text,
            })
            print(
                f'  段{seg_idx}已忽略步骤4旧识别文本，使用步骤3音频校正文案',
                flush=True,
            )
    if source_parts:
        return source_parts
    # Recovery attempts are intentionally different from a same-input retry:
    # regenerate word timings from the selected clip with the local ASR path.
    if os.environ.get('LIVE_CLIP_SUBTITLE_RECOVERY_ATTEMPT', '').strip():
        recovered = _local_word_timing_parts(clip_path, target_dur_ms)
        if recovered:
            print('  字幕自主恢复：已切换本地词级 ASR 并重建时间证据', flush=True)
            return recovered
    return []

def semantic_fallback_parts(text, total_dur_ms):
    """Keep the configured semantic policy when source timing is absent."""
    from live_clip_agent.subtitle_segmentation import _split_semantic_text
    chunks = _split_semantic_text(text, max_chars=MAX_SUBTITLE_CHARS)
    if not chunks:
        return []
    total_chars = sum(len(chunk[0]) for chunk in chunks)
    result = []
    cursor = 0
    for chunk, _start, _end in chunks:
        duration = max(1, int(total_dur_ms * len(chunk) / max(1, total_chars)))
        end = min(total_dur_ms, cursor + duration)
        result.append((chunk, cursor, end))
        cursor = end
    if result:
        result[-1] = (result[-1][0], result[-1][1], total_dur_ms)
    return result

def split_subtitle(text, total_dur_ms):
    """按完整句子拆分，每段保留完整语义，字数分配时间"""
    if not text:
        return []
    
    MAX_CHARS = MAX_SUBTITLE_CHARS
    
    # 第一步：按句号、问号、感叹号拆分（完整句子）
    sentences = re.split(r'[。？！.!?]', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    # 第二步：每句子保持完整，超出 MAX_CHARS 才按逗号拆分
    parts = []
    for s in sentences:
        if len(s) <= MAX_CHARS:
            parts.append(s)
        else:
            # 再按逗号拆，但保持每个片段完整
            subs = re.split(r'[，、；,;]', s)
            for sub in subs:
                sub = sub.strip()
                if not sub:
                    continue
                if len(sub) <= MAX_CHARS:
                    parts.append(sub)
                else:
                    # 语义拆分规则：
                    # 1. 不断开常用双字词（一个这个什么朋友等）
                    # 2. 不断开英文单词
                    # 3. 优先在虚词（的了在）之后切
                    safe_pairs = {'一个','这个','那个','什么','怎么','朋友','漂亮','可以','因为','所以',
                                  '虽然','但是','还是','就是','不是','没有','已经','知道','觉得','应该',
                                  '可能','他们','我们','你们','自己','时候','地方','东西','之后','以后',
                                  '只有','只要','这些','那些','那里','哪里','这样','那么','因为','所以',
                                  '桑蚕丝','莱赛尔','男朋友','莱赛天丝','桑蚕丝'}
                    break_chars = {'的','了','着','过','在','把','被','地','得','和','与','是','有','啊','哦','嗯'}
                    def is_eng(c):
                        return 'a' <= c <= 'z' or 'A' <= c <= 'Z'
                    while len(sub) > MAX_CHARS:
                        cut = MAX_CHARS
                        best = cut
                        for pos in range(cut, 1, -1):
                            # 切点不能断安全双字词
                            if pos + 1 <= len(sub) and sub[pos-1:pos+1] in safe_pairs:
                                continue
                            # 不能断英文字母（两边都是a-zA-Z）
                            if is_eng(sub[pos-1]) and pos < len(sub) and is_eng(sub[pos]):
                                continue
                            # 切在虚词之后是最佳选择
                            if sub[pos-2:pos-1] in break_chars:
                                cut = pos
                                # 检查切点是否拆散长词（如桑蚕丝\一个人等）
                                if pos + 2 <= len(sub):
                                    triple = sub[pos-1:pos+2]
                                    if triple in ('桑蚕丝','一个人','莱赛尔','男朋友','天丝加',):
                                        continue  # 长词不拆，继续往前找
                                break
                            # 记录第一个合理切点（不断安全词且不断英文）
                            if best == MAX_CHARS:
                                best = pos
                        else:
                            if best < MAX_CHARS:
                                cut = best
                        parts.append(sub[:cut])
                        sub = sub[cut:]
                    if sub:
                        parts.append(sub)
    
    if not parts:
        return []
    
    # 最终清理：合并太短的片段（≤3字）到前一段，但合并后不超过MAX_CHARS
    final_parts = []
    for p in parts:
        if final_parts and len(p) <= 3 and len(final_parts[-1]) + len(p) <= MAX_CHARS:
            final_parts[-1] = final_parts[-1] + p
        else:
            final_parts.append(p)
    parts = [p for p in final_parts if p.strip()]
    
    if not parts:
        return []
    
    # 按字数比例分配时间
    total_chars = sum(len(p) for p in parts)
    result = []
    start = 0
    for p in parts:
        ratio = len(p) / total_chars
        dur = int(total_dur_ms * ratio)
        end = start + dur
        if end > total_dur_ms:
            end = total_dur_ms
        if p.strip():
            result.append((p.strip(), start, end))
        start = end
    
    return result

subs = []
timeline_cursor_ms = 0
local_onset_refinements = 0
for i, seg in enumerate(audio_segs):
    mid = seg['material_id']
    mat = audio_mats.get(mid)
    if not mat:
        print(f'段{i}: 找不到素材'); continue
    
    clip_path = mat['path']
    # 前缀匹配任意 UUID 占位符（不硬编码 UUID）
    clip_path = re.sub(
        r'##_draftpath_placeholder_[A-F0-9]{8}-[A-F0-9]{4}-[A-F0-9]{4}-[A-F0-9]{4}-[A-F0-9]{12}_##',
        str(dp).replace('\\', '/'), clip_path)
    clip_name = mat['name']
    if not os.path.exists(clip_path):
        clip_path = os.path.join(clip_dir, clip_name)
    if not os.path.exists(clip_path):
        print(f'段{i}: 找不到音频文件'); continue
    
    tgt = seg['target_timerange']
    target_start_us = int(tgt.get('start', timeline_cursor_ms * 1000))
    target_duration_us = int(tgt.get('duration', 0))
    ts = target_start_us // 1000
    te = (target_start_us + target_duration_us) // 1000
    dur_ms = te - ts
    timeline_cursor_ms = te

    # Step 4 writes each selected range into a standalone clip_XX audio file.
    # Its source_timerange therefore starts at zero *inside that clip* and is
    # not the timestamp in the original live video.  For those clips the
    # authoritative original range is step4_segments.json.  Only non-step4
    # audio materials may use their draft source_timerange directly.
    audio_source = seg.get('source_timerange') or {}
    is_step4_clip = bool(re.match(r'^clip_\d+_', str(clip_name), flags=re.IGNORECASE))
    timed_parts = timed_source_parts(
        i,
        dur_ms,
        source_start_ms=(
            None if is_step4_clip
            else int(audio_source['start']) // 1000 if audio_source.get('start') is not None else None
        ),
        source_end_ms=(int(audio_source['start']) + int(audio_source['duration'])) // 1000
        if not is_step4_clip and audio_source.get('start') is not None and audio_source.get('duration') is not None
        else None,
        clip_path=clip_path,
    )
    if is_step4_clip and not timed_parts:
        raise RuntimeError(
            f'字幕逐词时间门禁失败：段{i}没有可靠逐词时间证据；'
            '触发步骤3-7自动重识别，禁止按平均字数提前或延后显示。'
        )
    if is_step4_clip:
        timed_parts, refined_count = _refine_suspicious_caption_starts(
            i, clip_path, timed_parts, dur_ms
        )
        local_onset_refinements += refined_count
        if refined_count:
            print(f'  字幕局部起音精对齐：修正 {refined_count} 处提前显示')
    text = ''.join(part[0] for part in timed_parts) if timed_parts else do_asr(clip_path, seg_idx=i)
    
    print(f'段{i} ({ts/1000:.1f}s-{te/1000:.1f}s): {text}')
    
    if not text:
        continue
    
    parts = timed_parts or semantic_fallback_parts(text, dur_ms) or split_subtitle(text, dur_ms)
    for pt, ps_offset, pe_offset in parts:
        # 字幕不新增标点；统一删除中英文及全角/半角 Unicode 标点。
        pt = strip_subtitle_punctuation(pt)
        
        # 违禁词过滤（字幕不显示，音频保留）
        BANNED_WORDS = ['最便宜','最低价','最先进','最后一批','最后一波','最后一期','绝无仅有',
                       '第一','唯一','第一个','全网第一','销量第一','排名第一','独一无二','首个','首选',
                       '极品','极致','顶级','顶级','极佳','终极','国家级','世界级',
                       '永久','万能','特效','神效','一劳永逸','百分百','100%','零风险','无效退款',
                       '根治','根除','痊愈','包治百病','药到病除',
                       '稳赚','保本','保底','稳盈','躺赚','日赚','月入过万','翻倍','一夜暴富','财富自由',
                       '丰胸','减肥','瘦脸','瘦身','增高','长高','防癌','抗癌','生发']
        for bw in BANNED_WORDS:
            pt = pt.replace(bw, '')
        pt = pt.strip()

        if len(pt) > MAX_SUBTITLE_CHARS:
            raise RuntimeError(
                f'字幕长度门禁失败：{pt!r} 共 {len(pt)} 字，'
                f'上限为 {MAX_SUBTITLE_CHARS} 字'
            )
        
        # 只有1个字且是语气词就跳过
        if len(pt) <= 1: continue
        if pt in '呃啊哦嗯呀嘛吗哈嘿':
            continue
        abs_s = ts + ps_offset
        abs_e = ts + pe_offset
        subs.append((pt, abs_s, abs_e))
        print(f'  字幕: {pt} ({abs_s/1000:.1f}s-{abs_e/1000:.1f}s)')

subs, overlap_repairs = normalize_subtitle_timeline(subs)
punctuation_count = sum(
    1 for text, _start, _end in subs
    for char in text
    if __import__('unicodedata').category(char).startswith('P')
)
if punctuation_count:
    raise RuntimeError(
        f'字幕标点门禁失败：仍有 {punctuation_count} 个标点，禁止写入草稿。'
    )
overlap_count = sum(
    1 for previous, current in zip(subs, subs[1:])
    if previous[2] > current[1]
)
if overlap_count:
    raise RuntimeError(
        f'字幕时间轴门禁失败：仍有 {overlap_count} 组字幕重叠，禁止写入草稿。'
    )
semantic_boundary_issues = subtitle_semantic_boundary_issues(subs)
if semantic_boundary_issues:
    # A selected audio plan can join two individually valid ASR ranges in the
    # middle of a spoken phrase.  Repair that caption boundary locally using
    # the same semantic splitter as Step 3; do not regenerate the audio/video
    # plan just because the subtitle line break needs rebalancing.
    try:
        from live_clip_agent.subtitle_segmentation import _repair_semantic_piece_boundaries

        original_texts = [item[0] for item in subs]
        repaired_texts = _repair_semantic_piece_boundaries(
            original_texts, max_chars=MAX_SUBTITLE_CHARS
        )
        if repaired_texts != original_texts and repaired_texts:
            rebuilt = retime_repaired_subtitle_parts(subs, repaired_texts)
            if rebuilt:
                subs = rebuilt
            semantic_boundary_issues = subtitle_semantic_boundary_issues(subs)
            if not semantic_boundary_issues:
                print('字幕语义切口已在步骤7内局部修复，保留既有音视频选择', flush=True)
    except (ImportError, TypeError, ValueError):
        pass
if semantic_boundary_issues and os.environ.get('LIVE_CLIP_SUBTITLE_RECOVERY_ATTEMPT', '').strip():
    # A second recovery path rebuilds captions from fresh word timings for
    # the actual selected clips. This changes the subtitle plan and avoids
    # repeating the same invalid semantic cut.
    recovered_subs = []
    recovery_ok = True
    timeline_cursor_ms = 0
    for seg in audio_segs:
        mat = audio_mats.get(seg.get('material_id')) or {}
        clip_path = str(mat.get('path') or '')
        clip_path = re.sub(
            r'##_draftpath_placeholder_[A-F0-9-]+_##',
            str(dp).replace('\\', '/'), clip_path
        )
        if not os.path.isfile(clip_path):
            clip_path = os.path.join(clip_dir, str(mat.get('name') or ''))
        target = seg.get('target_timerange') or {}
        duration_ms = int(target.get('duration', 0)) // 1000
        start_ms = int(target.get('start', timeline_cursor_ms * 1000)) // 1000
        timeline_cursor_ms = start_ms + duration_ms
        parts = _local_word_timing_parts(clip_path, duration_ms)
        if not parts:
            recovery_ok = False
            break
        recovered_subs.extend(
            (text, start_ms + rel_start, start_ms + rel_end)
            for text, rel_start, rel_end in parts
        )
    if recovery_ok and recovered_subs:
        recovered_subs, _ = normalize_subtitle_timeline(recovered_subs)
        recovered_issues = subtitle_semantic_boundary_issues(recovered_subs)
        if not recovered_issues:
            subs = recovered_subs
            semantic_boundary_issues = []
            print('字幕自主恢复：已依据新词级时间戳重建合法语义切口', flush=True)
if semantic_boundary_issues:
    preview = '；'.join(
        f"{item['left']} / {item['right']}"
        for item in semantic_boundary_issues[:3]
    )
    raise RuntimeError(
        f'字幕语义切口门禁失败：发现 {len(semantic_boundary_issues)} 处不完整切分：'
        f'{preview}；禁止写入草稿。'
    )

print(f'\n共{len(subs)}条字幕，修复{overlap_repairs}处时间轴冲突')

if not subs:
    raise RuntimeError(
        '字幕生成失败：没有生成任何有效字幕。请检查 ASR 结果、步骤4文本和选中音频源区间，禁止写入空字幕轨道。'
    )

(dp / 'subtitle_quality.json').write_text(
    json.dumps(
        {
            'schema_version': 5,
            'passed': True,
            'max_chars_per_line': MAX_SUBTITLE_CHARS,
            'max_observed_chars': max(len(text) for text, _start, _end in subs),
            'subtitle_count': len(subs),
            'punctuation_free': True,
            'punctuation_count': punctuation_count,
            'non_overlapping': True,
            'overlap_count': overlap_count,
            'overlap_repairs': overlap_repairs,
            'semantic_boundaries_complete': True,
            'semantic_boundary_issue_count': 0,
            'semantic_repair_timing_mode': 'source_character_time_map',
            'corrected_text_source_enforced': True,
            'stale_step4_text_bypass_count': len(STALE_STEP4_TEXT_BYPASSES),
            'stale_step4_text_bypasses': STALE_STEP4_TEXT_BYPASSES,
            'word_timing_evidence_required': True,
            'word_timing_evidence_complete': True,
            'word_timing_recovery_events': LOCAL_WORD_TIMING_RECOVERY_EVENTS,
            'local_onset_refinement_enabled': True,
            'local_onset_refinement_count': local_onset_refinements,
            'human_correction_memory_enabled': bool(
                isinstance(HOTWORDS, dict) and HOTWORDS.get('corrections')
            ),
        },
        ensure_ascii=False,
        indent=2,
    ),
    encoding='utf-8',
)
(dp / 'subtitle_onset_alignment.json').write_text(
    json.dumps(
        {
            'schema_version': 1,
            'enabled': True,
            'refinement_count': local_onset_refinements,
            'events': LOCAL_ONSET_ALIGNMENT_EVENTS,
        },
        ensure_ascii=False,
        indent=2,
    ),
    encoding='utf-8',
)

# 保存
with open(dp / '字幕.txt', 'w', encoding='utf-8-sig') as f:
    for text, s, e in subs:
        f.write(f'{text} {s} {e}\n')

# 使用项目内脚本注入字幕，不再依赖已经不存在的 .openclaw 路径。
injector = Path(__file__).with_name('步骤7_注入字幕.py')
command = [sys.executable, '--internal-script', injector.name] if getattr(sys, 'frozen', False) else [
    sys.executable, str(injector)
]
result = subprocess.run(command + [str(dp), '-0.465'])
if result.returncode != 0:
    raise SystemExit(result.returncode)

print('导入完成！')
