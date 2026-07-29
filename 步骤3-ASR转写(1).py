"""
步骤3：ASR转写 - WhisperX large-v3 逐字时间戳 + Qwen 错别字校正

工作流程：
1. 使用 WhisperX large-v3 模型进行高精度语音识别 + 字级对齐
2. 基于自然停顿(≥500ms)做句子拆分
3. 使用 Qwen (千问) 校正文本中的错别字
4. 输出 asr_result.json（含逐字时间戳 + 校正后句子）

用法:
  python "步骤3-ASR转写.py" <草稿路径>

示例:
  python "步骤3-ASR转写.py" "C:/Users/JT/AppData/Local/JianyingPro/User Data/Projects/com.lveditor.draft/1_2"

输出:
  - asr_result.json   (words: 逐字时间戳, sentences: 校正后句子)
  - asr_result.txt    (纯文本: 句子内容 开始毫秒 结束毫秒)

依赖:
  - whisperx >= 3.8
  - dashscope (千问SDK)
  - HuggingFace 镜像: hf-mirror.com
"""

import json, sys, os, subprocess, time, re
from pathlib import Path


def build_sentences(word_segs, min_gap_ms=500, min_sentence_chars=4):
    """基于词间停顿做自然断句"""
    if not word_segs:
        return []

    raw_sentences = []
    cur_words = []
    sent_start = word_segs[0][1]

    for i, (w, ws, we) in enumerate(word_segs):
        cur_words.append((w, ws, we))
        gap = word_segs[i + 1][1] - we if i < len(word_segs) - 1 else 99999
        if gap >= min_gap_ms:
            text = ''.join(w[0] for w in cur_words).strip()
            if text:
                raw_sentences.append({'text': text, 'start': sent_start, 'end': cur_words[-1][2]})
            cur_words = []
            if i < len(word_segs) - 1:
                sent_start = word_segs[i + 1][1]

    if not raw_sentences:
        return []

    # 合并太短的句子
    merged = [raw_sentences[0]]
    for s in raw_sentences[1:]:
        if len(s['text']) < min_sentence_chars and merged:
            prev = merged[-1]
            prev['text'] = prev['text'] + s['text']
            prev['end'] = s['end']
        else:
            merged.append(s)

    # 向前合并短句
    final = []
    i = 0
    while i < len(merged):
        if len(merged[i]['text']) < min_sentence_chars and i + 1 < len(merged) and len(merged[i + 1]['text']) >= min_sentence_chars:
            merged[i + 1]['text'] = merged[i]['text'] + merged[i + 1]['text']
            merged[i + 1]['start'] = merged[i]['start']
            i += 1
            continue
        final.append(merged[i])
        i += 1
    return final


def qwen_correct(sentences):
    """使用 Qwen 校正文本错别字"""
    import dashscope
    from dashscope import Generation

    dashscope.api_key = os.environ.get('DASHSCOPE_API_KEY', '')

    lines = '\n'.join(f'句{i+1}: {s["text"]}' for i, s in enumerate(sentences))
    prompt = f"""你是一个ASR文本校正专家。请纠正以下中文语音识别文本中的错别字。

这是一条女装/服饰直播视频，涉及专业术语：
"雕花工艺"、"刺绣"、"早秋新款"、"棉"、"面料"、"纹理"、"上架"、"链接"
口语表达如"拍/上链接"、"多少单"、"多少钱"

规则：
1. 仅修正错别字和不通顺的地方
2. 保持口语风格和分句结构
3. 注意易混淆字：在/再、的/地/得、上/让、工/公/功、动/东/中

{lines}

只返回以下JSON：{{"corrected": ["句1修正后文本", "句2修正后文本", ...]}}
不要其他文字。"""

    print('  Qwen 校正文本...')
    resp = Generation.call(
        model='qwen-turbo',
        messages=[{'role': 'user', 'content': prompt}],
        result_format='message',
        temperature=0.1
    )

    if resp.status_code != 200:
        print(f'  Qwen调用失败: {resp}')
        return sentences

    result_text = resp.output.choices[0].message.content
    json_match = re.search(r'\{[\s\S]*\}', result_text)
    if not json_match:
        print(f'  未解析到JSON，保持原文')
        return sentences

    try:
        result = json.loads(json_match.group())
        corrected = result.get('corrected', [])
        if corrected and len(corrected) == len(sentences):
            for i, new_text in enumerate(corrected):
                if new_text.strip():
                    sentences[i]['text'] = new_text.strip()
            print(f'  Qwen校正完成: 修改{sum(1 for i,s in enumerate(sentences) if s["text"]!=corrected[i].strip())}处')
        else:
            print(f'  格式不匹配，保持原文')
    except Exception as e:
        print(f'  解析异常: {e}，保持原文')

    return sentences


def do_asr(draft_path):
    draft_path = Path(draft_path)
    if not draft_path.exists():
        print(f'草稿目录不存在: {draft_path}')
        return False

    # 找到音频文件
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
    os.environ['CURL_CA_BUNDLE'] = ''
    os.environ['REQUESTS_CA_BUNDLE'] = ''
    # 使用Windows证书存储（python-certifi-win32）

    import whisperx

    print('加载 WhisperX large-v3 模型...')
    model = whisperx.load_model('large-v3', device='cpu', compute_type='int8')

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

    # 字级对齐
    print('字级对齐中...')
    try:
        align_model, metadata = whisperx.load_align_model(language_code='zh', device='cpu')
        result = whisperx.align(result['segments'], align_model, metadata, str(audio_path), device='cpu')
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

    # 自然断句（按500ms停顿做第一次切分）
    sentences = build_sentences(word_segs, min_gap_ms=500, min_sentence_chars=4)
    print(f'自然断句: {len(sentences)} 句话')

    # 二级断句：长句按语义关键词再切分（WhisperX对齐后词间无空隔）
    SPLIT_MARKERS = [
        '有没有', '要不要', '能不能', '好不好', '是不是',
        '来看到吗', '再给你们', '来我告诉',
    ]

    def sub_split_semantic(sentences, max_chars=30):
        """对长句做语义断句：按关键词拆分为短句"""
        final = []
        for s in sentences:
            text = s['text']
            if len(text) <= max_chars:
                final.append(s)
                continue
            # 按关键词切分
            segs = []
            remaining = text
            while remaining:
                # 找最近的关键词
                best_pos = -1
                best_marker = None
                for marker in SPLIT_MARKERS:
                    pos = remaining.find(marker, 1)  # skip pos 0 to avoid infinite loop
                    if 0 < pos < len(remaining):
                        if best_pos == -1 or pos < best_pos:
                            best_pos = pos
                            best_marker = marker
                if best_pos > 0 and best_marker:
                    # 取关键词前后的合理范围
                    end = best_pos + len(best_marker) + 20
                    if end > len(remaining):
                        end = len(remaining)
                    # 确保切出来的不超max_chars太多
                    if best_pos + 20 > len(remaining):
                        segs.append(remaining)
                        remaining = ''
                    else:
                        segs.append(remaining[:end])
                        remaining = remaining[end:]
                else:
                    # 没有关键词，按max_chars硬切
                    if len(remaining) > max_chars:
                        segs.append(remaining[:max_chars])
                        remaining = remaining[max_chars:]
                    else:
                        segs.append(remaining)
                        remaining = ''
            # 按字符比例分配时间
            if len(segs) > 1:
                total_ms = s['end'] - s['start']
                total_chars = len(text)
                ms_per_char = total_ms / total_chars if total_chars > 0 else 0
                c_start = s['start']
                for seg_text in segs:
                    seg_text = seg_text.strip()
                    if len(seg_text) >= 4:
                        seg_dur = int(len(seg_text) * ms_per_char)
                        final.append({'text': seg_text, 'start': c_start, 'end': c_start + seg_dur})
                        c_start += seg_dur
            else:
                final.append(s)
        return final

    sentences = sub_split_semantic(sentences, max_chars=30)
    print(f'二级断句后: {len(sentences)} 句话')

    # Qwen 校正错别字
    sentences = qwen_correct(sentences)

    # ── Qwen AI自然分句 ──
    # 将所有校正后的句子拼接，让Qwen按语义重新分割
    full_text = ''.join(s['text'] for s in sentences)
    if len(full_text) > 5:
        try:
            import dashscope
            from dashscope import Generation
            dashscope.api_key = os.environ.get('DASHSCOPE_API_KEY', '')
            prompt = f'''请把以下文本按语义自然分割成短句。
要求：
1. 在语义自然停顿处分割
2. 不要从词语中间切开
3. 保留原文所有字，不增不减不修改
4. 每句用|隔开
5. 只输出|分隔的句子，不要其他文字

文本：{full_text}'''
            resp = Generation.call(
                model='qwen-turbo',
                messages=[{'role': 'user', 'content': prompt}],
                result_format='message',
                temperature=0.1
            )
            if resp.status_code == 200:
                result_text = resp.output.choices[0].message.content
                new_parts = [p.strip() for p in result_text.split('|') if p.strip()]
                if new_parts and len(new_parts) >= len(sentences) // 2:
                    # 按字符比例把原始sentence时间戳映射到新分句
                    total_ms = sentences[-1]['end'] - sentences[0]['start']
                    total_chars = sum(len(p) for p in new_parts)
                    if total_chars > 0:
                        ms_per_char = total_ms / total_chars
                        c_start = sentences[0]['start']
                        new_sentences = []
                        for part in new_parts:
                            if len(part) >= 2:
                                seg_dur = int(len(part) * ms_per_char)
                                new_sentences.append({'text': part, 'start': c_start, 'end': c_start + seg_dur})
                                c_start += seg_dur
                        # 确保最后一个句子的end不超出
                        if new_sentences:
                            new_sentences[-1]['end'] = sentences[-1]['end']
                            print(f'  Qwen AI分句: {len(sentences)}句 -> {len(new_sentences)}句')
                            sentences = new_sentences
        except Exception as e:
            print(f'  Qwen AI分句失败: {e}')

    # ── 内容分析（价格过滤 + 可保留判断）──
    import re
    PRICE_PATTERNS = [
        (r'\d+块', '价格:XX块'),
        (r'\d+元', '价格:XX元'),
        (r'(?<!千)(?<!万)几十', '价格:几十'),
        (r'(?<!千)(?<!万)几百', '价格:几百'),
        (r'上车', '引导词:上车'),
        (r'上链接', '引导词:上链接'),
        (r'多少钱', '引导词:多少钱'),
    ]
    MIN_KEEP_MS = 1000  # < 1秒跳过

    def analyse_sentence(s):
        """分析一句话：检查价格、时长等规则，返回分析结果"""
        dur = s['end'] - s['start']
        text = s['text']
        skip_reasons = []
        # 时长过滤
        if dur < MIN_KEEP_MS:
            skip_reasons.append('时长<' + str(MIN_KEEP_MS) + 'ms')
        # 价格过滤
        for pattern, reason in PRICE_PATTERNS:
            if re.search(pattern, text):
                skip_reasons.append(reason)
        return {
            'text': text,
            'start': s['start'],
            'end': s['end'],
            'dur_ms': dur,
            'skip': len(skip_reasons) > 0,
            'skip_reasons': skip_reasons,
        }

    analysis = [analyse_sentence(s) for s in sentences]

    # 保存结果（含分析）
    result = {
        'words': [{'text': w, 'start': ws, 'end': we} for w, ws, we in word_segs],
        'sentences': [{
            'text': s['text'],
            'start': s['start'],
            'end': s['end'],
        } for s in sentences],
        'analysis': [{
            'text': a['text'],
            'start': a['start'],
            'end': a['end'],
            'dur_ms': a['dur_ms'],
            'skip': a['skip'],
            'skip_reasons': a['skip_reasons'],
        } for a in analysis],
    }

    # 统计
    keep_count = sum(1 for a in analysis if not a['skip'])
    skip_count = sum(1 for a in analysis if a['skip'])

    json_path = draft_path / 'asr_result.json'
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    txt_path = draft_path / 'asr_result.txt'
    with open(txt_path, 'w', encoding='utf-8') as f:
        for s in sentences:
            f.write(f"{s['text']} {s['start']} {s['end']}\n")

    print(f'\n{"="*60}')
    print(f'[ASR 内容分析报告]')
    print(f'{"="*60}')
    print(f'总识别: {len(sentences)} 句话 | 保留: {keep_count} | 过滤: {skip_count}')
    print()
    for a in analysis:
        dur_s = a['dur_ms'] / 1000
        if a['skip']:
            reasons = ' | '.join(a['skip_reasons'])
            print(f'[X] [{a["start"]/1000:>6.2f}s - {a["end"]/1000:>6.2f}s] ({dur_s:.1f}s)')
            print(f'   原因: {reasons}')
            print(f'   内容: {a["text"][:80]}')
        else:
            print(f'[OK] [{a["start"]/1000:>6.2f}s - {a["end"]/1000:>6.2f}s] ({dur_s:.1f}s)')
            print(f'   内容: {a["text"][:80]}')
        print()
    print(f'{"="*60}')
    print(f'[提示] 以上标记供步骤4(切割排序)参考')
    print(f'{"="*60}')

    print(f'\n已保存: {json_path}')
    print(f'已保存: {txt_path}')

    # 自动打开剪映草稿编辑界面
    draft_name = os.path.basename(str(draft_path))
    jy_path = r'C:\Users\JT\Desktop\剪映5.9Windows\JianyingPro\5.9.0.11632\JianyingPro.exe'
    script_dir = Path(__file__).resolve().parent
    open_py = script_dir / 'open_draft.py'

    print('\n正在打开剪映验证...')
    subprocess.run(['taskkill', '/f', '/im', 'JianyingPro.exe'], capture_output=True, text=True)
    time.sleep(1)
    subprocess.Popen([jy_path], shell=True)
    time.sleep(20)
    if open_py.exists():
        subprocess.run(['python', str(open_py), draft_name], capture_output=True, text=True)
        print(f'已打开草稿「{draft_name}」编辑界面，请查看')
    else:
        print(f'剪映已启动，请手动打开草稿「{draft_name}」')
    return True


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    success = do_asr(sys.argv[1])
    sys.exit(0 if success else 1)
