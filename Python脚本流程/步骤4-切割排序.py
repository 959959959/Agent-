"""步骤4：按 Skill 分类、选择并重排内容片段。"""

import json, sys, os, uuid, subprocess, shutil, re, copy, time
from pathlib import Path

from live_clip_agent.contracts import ContractError, load_skill
from live_clip_agent.selector import classify_with_qwen, select_segments
from live_clip_agent.analysis_pipeline import analyze_for_selection

def uid(): return str(uuid.uuid4()).upper()

def classify_sentences(sentences, dashscope_key, max_retries=2):
    import dashscope
    from dashscope import Generation
    dashscope.api_key = dashscope_key
    numbered = [f"{i} | {s['text']}" for i, s in enumerate(sentences)]
    prompt = f"""请将以下每句话分类到 5 个范畴之一：

【范畴定义 — 按视频顺序排列】
- 爆点（第1段，最多2条）：品质背书、稀缺感、原版供应链、复刻工艺、品牌历史、做了多少年
- 痛点（第2段，最多1条）：价格落差、稀缺焦虑、品质对比、限量版太贵、买不起
- 展示衣服（第3段，最多4条）：面料、制衣工艺、版型、细节、材质描述、刺绣、做工
- 金句（第4段，最多1条）：名人名言、价值观输出、认同感、品质金句、人生道理（可选，不够15s才加）
- 价格（第5段，最多1条）：当前推荐商品的真实上车价、具体价格数字，最好以"上链接"或"上车"结尾
- 废话：不属于以上任何范畴，丢弃

【重要说明】
- "原版工艺/复刻工艺/做了X年"属于"爆点"；普通"面料工艺/做工工艺"属于"展示衣服"
- "版型/做工/面料/刺绣/冰丝/材质/细节"统一归"展示衣服"
- 只有明确提到具体价格金额（如xxx元/xxx块钱/开个xxx）才是"价格"
- 价格类优先选带"上链接""上车""开个"的句子

【句子列表】
{chr(10).join(numbered)}

请严格按以下格式输出，每行一条，不要添加任何解释：
句子ID|范畴"""

    for attempt in range(max_retries + 1):
        try:
            from live_clip_agent.model_runtime import role_model
            resp = Generation.call(model=role_model('segment_classification', 'qwen-plus'), messages=[{'role': 'user', 'content': prompt}], result_format='message')
            if resp.status_code != 200:
                print(f' 分类API失败 (尝试 {attempt+1}): {resp.status_code}')
                if attempt < max_retries: continue
                return None
            text = resp.output.choices[0].message.content.strip()
            classifications = []
            for line in text.split('\n'):
                line = line.strip()
                if not line: continue
                m = re.match(r'^(\d+)\s*[|:\u3000]\s*(.+?)\s*[\u2713\u2714]*\s*$', line)
                if m:
                    idx, cat_raw = int(m.group(1)), m.group(2).strip()
                    for vc in ['爆点', '痛点', '展示衣服', '金句', '价格', '废话']:
                        if vc in cat_raw: classifications.append((idx, vc)); break
                    else:
                        if '爆' in cat_raw and '点' in cat_raw: classifications.append((idx, '爆点'))
                        elif '痛' in cat_raw: classifications.append((idx, '痛点'))
                        elif '展示' in cat_raw or '衣服' in cat_raw or '服装' in cat_raw: classifications.append((idx, '展示衣服'))
                        elif '金句' in cat_raw or '金' in cat_raw: classifications.append((idx, '金句'))
                        elif '价格' in cat_raw or '价' in cat_raw: classifications.append((idx, '价格'))
                        else: classifications.append((idx, '废话'))
            if len(classifications) >= len(sentences) * 0.7:
                # 修正：爆点中带衣服细节改判展示衣服
                corrected = []
                for idx, cat in classifications:
                    if cat == '爆点':
                        t = sentences[idx]['text']
                        dkw = ['面料','冰丝','刺绣','版型','材质','细节','工艺','做工','走线',
                               '剪裁','设计','手感','质感','柔软','透气','西服','套装','大版',
                               'boyfriend','男朋友','衣服','上衣','裙子','裤子','T恤','马甲','衬衫']
                        if any(k in t for k in dkw):
                            corrected.append((idx, '展示衣服'))
                            continue
                    if cat == '废话':
                        t = sentences[idx]['text']
                        if '太美' in t or '太漂亮' in t:
                            corrected.append((idx, '爆点'))
                            continue
                    if cat == '爆点':
                        t = sentences[idx]['text']
                        if any(k in t for k in ['南沙港','中检仓','仓库','货源','终点站','工厂']):
                            corrected.append((idx, '废话'))
                            continue
                    corrected.append((idx, cat))
                classifications = corrected
                print(f' AI分类成功: {len(classifications)}/{len(sentences)} 条')
                return classifications
            else:
                print(f' 分类不完整 ({len(classifications)}/{len(sentences)}), 重试...')
                if attempt < max_retries: continue
        except Exception as e:
            print(f' 分类异常 (尝试 {attempt+1}): {e}')
            if attempt < max_retries: continue
    return None

def fallback_classify(sentences):
    cls = []
    for i, s in enumerate(sentences):
        t = s['text']; cat = '废话'
        if any(k in t for k in ['面料','冰丝','刺绣','版型','材质','细节','工艺','做工','走线','剪裁','设计','手感','质感','柔软','透气']): cat = '展示衣服'
        elif any(k in t for k in ['复购','真本事','品质不错','相当不错','才是','才是真']): cat = '金句'
        elif any(k in t for k in ['开个','块钱','就行','上车','上链接','只要','只需','元','块']): cat = '价格'
        elif any(k in t for k in ['限量','三万多','买不起','太贵','几千','几万','差距','不值']): cat = '痛点'
        elif any(k in t for k in ['原版','供应链','复刻','定制','独有','大师']): cat = '爆点'
        # 太美改为爆点
        if '太美' in t or '太漂亮' in t:
            if cat == '废话' or cat == '价格':
                cat = '爆点'
        # 南沙港/中检仓/仓库/货源类 -> 废话
        if any(k in t for k in ['南沙港','中检仓','仓库','货源','终点站','工厂']):
            cat = '废话'
        cls.append((i, cat))
    return cls

def get_audio_duration_ms(fp):
    try:
        r = subprocess.run(['ffprobe', '-v', 'quiet', '-show_entries', 'format=duration', '-of', 'csv=p=0', str(fp)], capture_output=True, text=True, timeout=10)
        return int(float(r.stdout.strip()) * 1000) if r.stdout.strip() else 0
    except: return 0

def categorize_price_sentences(grouped, sentences):
    price_idxs = grouped.get('价格', [])
    if not price_idxs: return
    best = [idx for idx in price_idxs if idx < len(sentences) and sentences[idx]['text'].rstrip('。！？.!?， ').endswith(('上链接','上车'))]
    other = [idx for idx in price_idxs if idx < len(sentences) and idx not in best]
    chosen = best[:1] if best else other[:1]
    grouped['价格'] = chosen
    if best: print(f' 价格: 优先选 "{sentences[chosen[0]]["text"][:30]}"')
    if best and other: print(f' 价格: 丢弃 {len(other)} 条非"上链接/上车"')



FALLBACK_BAODIAN_KW = ['做了','多年','品质','保证','正品','原创','独家','源头','实力','专业','口碑','信任','老牌','历史','背书','十几年','几十年','一直','坚持','专注']
FALLBACK_JINJU_KW = ['人生','道理','认同','生活','选择','值得','相信','坚持','努力','喜欢','态度','价值观','感悟','体会','品味','格调','优雅','自信','气质','高级','好看','时尚','品质','需要','实用','耐穿','经典','百搭','舒服','自在','大方','魅力','动人','好搭']

def smart_fallback_from_discarded(discarded, sentences, category):
    """从被丢弃的废话句子中按内容匹配最佳候选"""
    keywords = FALLBACK_BAODIAN_KW if category == '爆点' else FALLBACK_JINJU_KW
    scored = []
    for idx in discarded:
        if idx >= len(sentences): continue
        t = sentences[idx]['text']
        score = sum(1 for k in keywords if k in t)
        if score > 0:
            scored.append((score, idx))
    scored.sort(key=lambda x: -x[0])
    if scored:
        best_idx = scored[0][1]
        print(f' {category}: 从原视频内容匹配到 "{sentences[best_idx]["text"][:40]}" (匹配{scored[0][0]}个关键词)')
        return best_idx
    return None

def enforce_limits_and_fallback(grouped, sentences, asr_source_audio, pre_duration_ms=0, discarded=None):
    """旧命令兼容路径只做确定性限制，不再使用外部或随机兜底。"""
    categorize_price_sentences(grouped, sentences)
    for cat in ['爆点','展示衣服','金句']:
        mx = {'爆点': 1, '展示衣服': 20, '金句': 1}.get(cat, 99)
        cur = grouped[cat]
        if len(cur) > mx:
            grouped[cat] = cur[:mx]
            print(f' {cat}: 超出上限 {mx}，丢弃 {len(cur)-mx} 条 -> 保留 {len(grouped[cat])} 条')
        if cat == '爆点' and len(grouped[cat]) == 0:
            if discarded is not None:
                best_idx = smart_fallback_from_discarded(discarded, sentences, '爆点')
                if best_idx is not None:
                    grouped[cat] = [best_idx]
                    try: discarded.remove(best_idx)
                    except: pass
                    continue
    # 金句判定：移到排序后用实际总时长，这里不处理
    return grouped

def build_ordered_segments(grouped, sentences):
    order = ['爆点','展示衣服','金句']
    ordered = []
    for cat in order:
        for idx in grouped.get(cat, []):
            if idx >= len(sentences): continue
            s = sentences[idx]
            ordered.append({'category': cat, 'text': s['text'], 'src_start_ms': s['start'], 'src_end_ms': s['end'], 'src_dur_ms': s['end'] - s['start'], 'source': 'asr', 'file': None})
        for fp in grouped.get(f'_{cat}_fallback', []):
            dur_ms = get_audio_duration_ms(fp)
            ordered.append({'category': cat, 'text': f'[素材库] {fp.stem}', 'src_start_ms': 0, 'src_end_ms': dur_ms, 'src_dur_ms': dur_ms, 'source': 'file', 'file': str(fp)})
    return ordered

def main(dp_str):
    dp = Path(dp_str)
    dc_path = dp / 'draft_content.json'
    asr_path = dp / 'asr_result.json'
    audio_src = dp / 'audio.mp3'
    if not dc_path.exists() or not asr_path.exists() or not audio_src.exists():
        print('缺少必要文件'); return False

    with open(dc_path, encoding='utf-8') as f: draft = json.load(f)
    with open(asr_path, encoding='utf-8') as f: asr = json.load(f)
    sentences = asr.get('sentences', [])
    if not sentences: print('ASR 空'); return False

    # 铁律15：过滤 <1s 的段
    before = len(sentences)
    sentences = [s for s in sentences if (s['end'] - s['start']) >= 1000]
    after = len(sentences)
    if before != after:
        print(f'过滤 <1s 段: {before} -> {after}（丢弃 {before-after} 条）')
    if not sentences: print('ASR 过滤后为空'); return False

    skill_path = os.environ.get('LIVE_CLIP_SKILL', '')
    if skill_path:
        try:
            skill = load_skill(skill_path)
            vision_path = dp / 'vision_events.json'
            hotwords_path = dp / 'hotwords.json'
            vision = json.loads(vision_path.read_text(encoding='utf-8')) if vision_path.is_file() else None
            hotwords = json.loads(hotwords_path.read_text(encoding='utf-8')) if hotwords_path.is_file() else None
            source_video = next((path for path in dp.iterdir() if path.is_file() and path.suffix.lower() in ('.mp4', '.mkv', '.mov', '.avi', '.flv') and path.name.lower() != 'video_only.mp4'), None)
            if source_video is None:
                fallback_video = dp / 'video_only.mp4'
                source_video = fallback_video if fallback_video.is_file() else None
            selected, artifacts = analyze_for_selection(
                asr, skill, dp, vision=vision, hotwords=hotwords,
                classifier=classify_with_qwen, video=source_video,
                feedback_db=dp.parent / 'live_clip_knowledge.db', session_id=dp.name,
            )
        except ContractError as exc:
            print(f'Skill 选片失败：{exc}')
            return False
        segs = [
            {
                **item,
                'src_dur_ms': item['src_end_ms'] - item['src_start_ms'],
                'source': 'asr',
                'file': None,
            }
            for item in selected
        ]
        print(f'\nSkill {skill["skill_id"]}@{skill["version"]} 选出 {len(segs)} 段')
    else:
        key = os.environ.get('DASHSCOPE_API_KEY', '')
        cls = classify_sentences(sentences, key) if key else fallback_classify(sentences)
        if not cls:
            cls = fallback_classify(sentences)

        cat_order = ['爆点','展示衣服','金句']
        grouped = {c: [] for c in cat_order}
        discarded = []
        for idx, cat in cls:
            if idx >= len(sentences): continue
            (grouped[cat] if cat in grouped else discarded).append(idx)

        print('\n分类结果:')
        for cat in cat_order:
            print(f' 【{cat}】: {len(grouped[cat])}')
            for idx in grouped[cat]:
                s = sentences[idx]
                print(f'   {idx}: {s["text"][:40]} ({s["end"]-s["start"]:.0f}ms)')

        grouped = enforce_limits_and_fallback(grouped, sentences, str(audio_src), discarded=discarded)
        segs = build_ordered_segments(grouped, sentences)

        # 旧命令只允许从原直播内容确定性补齐，无法补齐时后续直接失败。
        if segs:
            actual_dur_ms = sum(s['src_dur_ms'] for s in segs)
            has_jinju = any(s['category'] == '金句' for s in segs)
            if actual_dur_ms / 1000 < 15 and not has_jinju:
                best_idx = smart_fallback_from_discarded(discarded, sentences, '金句')
                if best_idx is not None:
                    s = sentences[best_idx]
                    segs.append({'category': '金句', 'text': s['text'], 'src_start_ms': s['start'], 'src_end_ms': s['end'], 'src_dur_ms': s['end'] - s['start'], 'source': 'asr', 'file': None})

    if not segs: print('无可用段落'); return False
    print(f'\n排序结果 ({len(segs)} 段, {sum(s["src_dur_ms"] for s in segs)/1000:.1f}s):')
    for i, seg in enumerate(segs):
        print(f'  {i}: [{seg["category"]}] {seg["text"][:35]} ({seg["src_dur_ms"]/1000:.1f}s)')

    # ffmpeg 切割
    for old in dp.iterdir():
        if old.suffix == '.mp3' and old.name.startswith('clip_'): old.unlink()

    draft_placeholder = ''
    for v in draft.get('materials', {}).get('videos', []):
        p = v.get('path', '')
        if '##_draftpath_placeholder' in p:
            draft_placeholder = p[:p.index('##/') + 3]
            break

    new_tracks = [t for t in draft['tracks'] if t['type'] == 'video']
    new_audio_mats = [a for a in draft.get('materials', {}).get('audios', []) if a.get('name') != 'audio.mp3']
    audio_track = {"type": "audio", "flag": 0, "is_main_track": False, "attribute": 0, "id": uid(), "segments": []}
    tl_us = 0

    actual_durations = []
    for si, seg in enumerate(segs):
        clip_name = f"clip_{si:02d}_{seg['category']}.mp3"
        clip_file = dp / clip_name

        if seg.get('source') == 'file' and seg.get('file'):
            shutil.copy2(seg['file'], clip_file)
            actual_dur_us = seg['src_dur_ms'] * 1000
        else:
            src_s = seg['src_start_ms'] / 1000.0
            dur_s = seg['src_dur_ms'] / 1000.0
            result = subprocess.run(['ffmpeg', '-y', '-ss', f'{src_s:.3f}', '-i', str(audio_src), '-t', f'{dur_s:.3f}', '-c', 'copy', str(clip_file)], capture_output=True, text=True)
            if result.returncode != 0:
                subprocess.run(['ffmpeg', '-y', '-ss', f'{src_s:.3f}', '-i', str(audio_src), '-t', f'{dur_s:.3f}', '-acodec', 'libmp3lame', '-q:a', '2', str(clip_file)], capture_output=True, text=True)
            r = subprocess.run(['ffprobe', '-v', 'quiet', '-show_entries', 'format=duration', '-of', 'csv=p=0', str(clip_file)], capture_output=True, text=True)
            actual_dur_s = float(r.stdout.strip()) if r.stdout.strip() else dur_s
            actual_dur_us = int(actual_dur_s * 1000000)

        actual_durations.append(actual_dur_us)
        mat_id = uid()
        new_audio_mats.append({
            "id": mat_id, "duration": actual_dur_us, "name": clip_name,
            "path": f"{draft_placeholder}{clip_name}" if draft_placeholder else str(clip_file),
            "type": "sound"
        })
        audio_track['segments'].append({
            "id": uid(), "material_id": mat_id,
            "target_timerange": {"duration": actual_dur_us, "start": tl_us},
            "source_timerange": {"duration": actual_dur_us, "start": 0},
            "speed": 1, "volume": 1, "visible": True,
            "extra_material_refs": []
        })
        print(f'  [{tl_us/1000000:.1f}s] [{seg["source"]}] {seg["category"]} ({actual_dur_us/1000000:.1f}s)')
        tl_us += actual_dur_us

    new_tracks.append(audio_track)
    draft['tracks'] = new_tracks
    draft['materials']['audios'] = new_audio_mats
    draft['duration'] = tl_us
    for v in draft.get('materials', {}).get('videos', []): v['duration'] = tl_us

    for fn in ['draft_content.json', 'draft_info.json', 'template-2.tmp']:
        with open(dp / fn, 'w', encoding='utf-8') as f: json.dump(draft, f, ensure_ascii=False, indent=4)
    for fn in dp.iterdir():
        if fn.suffix in ['.bak', '.backup'] or fn.name == '.backup':
            fn.unlink() if fn.is_file() else shutil.rmtree(fn, ignore_errors=True)

    evidence_fields = ('candidate_id', 'structure', 'content_score', 'hook_score', 'visual_score', 'subtitle_confidence', 'product_id', 'risk_flags', 'selection_reason', 'score_breakdown', 'visual_events')
    seg_meta = []
    for i, s in enumerate(segs):
        item = {'index': i, 'category': s['category'], 'src_start_ms': s['src_start_ms'], 'src_end_ms': s['src_end_ms'], 'src_dur_ms': int(actual_durations[i] / 1000) if i < len(actual_durations) else s['src_dur_ms'], 'source': s.get('source','asr'), 'text': s['text'][:80]}
        item.update({field: s[field] for field in evidence_fields if field in s})
        seg_meta.append(item)
    with open(dp / 'step4_segments.json', 'w', encoding='utf-8') as f: json.dump(seg_meta, f, ensure_ascii=False, indent=2)

    print(f'\n切割排序完成！总长: {tl_us/1000000:.1f}s')

    if not os.environ.get('JIANJI_NO_OPEN_DRAFT'):
        open_py = os.path.join(os.path.dirname(__file__), 'open_draft.py')
        subprocess.run([sys.executable, open_py, str(dp)])
    return True

if __name__ == '__main__':
    if len(sys.argv) < 2: print(__doc__); sys.exit(1)
    success = main(sys.argv[1])
    sys.exit(0 if success else 1)
