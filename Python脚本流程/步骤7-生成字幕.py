"""
步骤7：生成字幕（v2 - 精确切割）
- 按自然断点拆分（。？！→，→ 空格）
- 每段≤15字
- 按字数比例分配时间
"""
import json, sys, subprocess, base64, shutil, re, os
from pathlib import Path

dp = Path(sys.argv[1])
clip_dir = os.path.join(os.path.dirname(__file__), "audio_clips")
draft_path = dp / 'draft_content.json'

with open(draft_path, encoding='utf-8') as f:
    draft = json.load(f)

audio_segs = [t['segments'] for t in draft['tracks'] if t['type'] == 'audio'][0]
audio_mats = {m['id']: m for m in draft['materials']['audios']}

def do_asr(audio_file, seg_idx=None, silent=False):
    """Qwen ASR with fallback to step4_segments.json text."""
    # Try fallback from step4_segments.json first (avoids Qwen API)
    seg_meta_path = dp / 'step4_segments.json'
    if seg_meta_path.exists():
        try:
            with open(seg_meta_path, 'r', encoding='utf-8') as f:
                seg_meta = json.load(f)
            if seg_idx is not None and seg_idx < len(seg_meta):
                meta = seg_meta[seg_idx]
                if meta.get('source') == 'asr' and meta.get('text'):
                    txt = meta['text']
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
        from live_clip_agent.model_runtime import role_model
        resp = MultiModalConversation.call(
            model=role_model('subtitle_refine', 'qwen3.5-omni-flash'),
            messages=[{
                'role': 'user',
                'content': [
                    {'audio': f'data:audio/mp3;base64,{b64}'},
                    {'text': '只听写这段音频，返回所有文字，不要加任何解释'}
                ]
            }],
            result_format='message'
        )
        if resp.status_code == 200:
            t = resp.output.choices[0].message.content[0]['text']
            for p in ['这段音频说的是：', '这段音频的内容是：', '这段音频的文字是：', '音频内容是：', '这段音频：']:
                if t.startswith(p):
                    t = t[len(p):]
            return t.strip().strip('"').strip('\u201c')
    except Exception as e:
        if not silent:
            print(f'  Qwen ASR失败: {e}')
    return ''

def split_subtitle(text, total_dur_ms):
    """按完整句子拆分，每段保留完整语义，字数分配时间"""
    if not text:
        return []
    
    MAX_CHARS = 15
    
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
    
    text = do_asr(clip_path, seg_idx=i)
    tgt = seg['target_timerange']
    ts = tgt['start'] // 1000
    te = (tgt['start'] + tgt['duration']) // 1000
    dur_ms = te - ts
    
    print(f'段{i} ({ts/1000:.1f}s-{te/1000:.1f}s): {text}')
    
    if not text:
        continue
    
    parts = split_subtitle(text, dur_ms)
    for pt, ps_offset, pe_offset in parts:
        # 去标点
        pt = re.sub(r'[，。？！、；：""''「」（），.!?;:\'\[\]\(\)]', '', pt).strip()
        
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
        
        # 只有1个字且是语气词就跳过
        if len(pt) <= 1: continue
        if pt in '呃啊哦嗯呀嘛吗哈嘿':
            continue
        abs_s = ts + ps_offset
        abs_e = ts + pe_offset
        subs.append((pt, abs_s, abs_e))
        print(f'  字幕: {pt} ({abs_s/1000:.1f}s-{abs_e/1000:.1f}s)')

print(f'\n共{len(subs)}条字幕')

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
