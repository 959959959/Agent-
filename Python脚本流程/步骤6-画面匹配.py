#!/usr/bin/env python3
"""
步骤6：画面构图与验证 — 保持原始音画同步，不跨时间段替换画面

核心逻辑（铁律）：
1. ffmpeg fps=1 一次提取全视频帧（1s间隔）
2. 千问逐帧判断：展示中/丢掉/其他商品/开盒/空手
3. 结果缓存到 _frame_full_cache.json，下次直接加载不重扫
4. 每段分配不同源位置，绝不重叠
5. 最多1段重复+水平镜像

用法: python "步骤6-画面匹配.py" <草稿路径>
"""

import json, sys, os, uuid, shutil, base64, subprocess, time, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
from pathlib import Path

def uid():
    return str(uuid.uuid4()).upper()

def find_source_video(draft_path):
    for fname in os.listdir(draft_path):
        fpl = fname.lower()
        if any(fpl.endswith(ext) for ext in ('.mp4', '.mkv', '.mov', '.avi', '.flv')):
            fp = os.path.join(str(draft_path), fname)
            if os.path.isfile(fp) and os.path.getsize(fp) > 1024:
                if not fpl.endswith('video_only.mp4'):
                    return fp
    for fname in os.listdir(draft_path):
        if fname.lower().endswith(('.mp4', '.mkv')):
            return os.path.join(str(draft_path), fname)
    return None

def check_frame_action(frame_path, api_available=True):
    """千问检查单帧动作。返回字符串如 打盒/拿衣服 | 剪标签 | 举起来展示 | 放下/丢"""
    if not api_available:
        return '未知'
    try:
        from dashscope import MultiModalConversation
        with open(frame_path, 'rb') as f:
            img_b64 = base64.b64encode(f.read()).decode('utf-8')
        from live_clip_agent.model_runtime import role_model
        response = MultiModalConversation.call(
            model=role_model('vision_match', 'qwen-vl-plus'),
            messages=[{
                'role': 'user',
                'content': [
                    {'image': 'data:image/png;base64,' + img_b64},
                    {'text': '主播的动作是什么？只回答以下一种：'
                             '打盒/拿衣服=打开盒子从袋子里拿衣服, '
                             '剪标签=剪吊牌撕标签拆包装, '
                             '举起来展示=手举着衣服裙子展示细节, '
                             '放下/丢=放下或丢掉衣服'}
                ]
            }],
            result_format='message'
        )
        if hasattr(response, 'status_code') and response.status_code == 200:
            c = response.output.choices[0].message.content
            txt = c[0]['text'] if isinstance(c, list) and len(c)>0 and isinstance(c[0], dict) else str(c)
            for kw in ['打盒/拿衣服', '剪标签', '举起来展示', '放下/丢']:
                if kw in txt:
                    return kw
        return '未知'
    except Exception as e:
        print(f"  VL分析异常: {e}")
        return '未知'

def extract_frames(video_path, start_ms, dur_ms, output_dir, prefix):
    start_s = start_ms / 1000.0
    dur_s = max(dur_ms / 1000.0, 0.3)
    fp = os.path.join(output_dir, prefix + '_%04d.png')
    cmd = ['ffmpeg', '-y', '-ss', str(round(start_s, 3)), '-i', video_path,
           '-t', str(round(dur_s, 3)), '-vf', 'fps=1', '-q:v', '2',
           '-hide_banner', '-loglevel', 'error', fp]
    subprocess.run(cmd, capture_output=True)
    frames = sorted([os.path.join(output_dir, f) for f in os.listdir(output_dir)
                     if f.startswith(prefix) and f.endswith('.png')])
    return frames

def get_frame_actions(src_video, draft_path, api_available):
    """获取全视频帧动作数据 (0.5s间隔)。缓存到文件避免重复扫描。"""
    cache_path = os.path.join(draft_path, '_frame_full_cache.json')
    if os.path.exists(cache_path):
        with open(cache_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    if not api_available:
        return {}

    print('首次全视频扫描 1s 间隔 (结果将缓存)...')
    frame_dir = os.path.join(draft_path, '_frame_s4')
    if os.path.exists(frame_dir):
        shutil.rmtree(frame_dir, ignore_errors=True)
    os.makedirs(frame_dir)

    # 一次提取：fps=1 = 0.5s间隔
    subprocess.run(['ffmpeg', '-y', '-i', src_video, '-vf', 'fps=1',
                    '-q:v', '2', '-hide_banner', '-loglevel', 'error',
                    os.path.join(frame_dir, 'f_%04d.png')],
                   capture_output=True)

    import glob
    frames = sorted(glob.glob(os.path.join(frame_dir, '*.png')))
    print('  帧数:', len(frames))

    actions = {}
    for i, fp in enumerate(frames):
        # 帧编号 = 时间戳 (ms)
        fname = os.path.basename(fp)
        fnum = int(fname.split('_')[1].split('.')[0])
        ms = max(0, (fnum - 1) * 1000)  # ffmpeg 序号从 1 开始，fps=1

        key = str(ms)
        with open(fp, 'rb') as f:
            img_b64 = base64.b64encode(f.read()).decode('utf-8')
        from dashscope import MultiModalConversation
        from live_clip_agent.model_runtime import role_model
        resp = MultiModalConversation.call(
            model=role_model('vision_match', 'qwen-vl-plus'),
            messages=[{'role':'user','content':[
                {'image':'data:image/png;base64,'+img_b64},
                {'text':'只看画面，主播有没有举起/展示这件衣服？详细判断：展示中(手举着/拿着展示衣服), 丢掉(放下/丢下衣服), 其他商品(出现其他商品/其他品类), 开盒(在打开包装盒), 空手(没拿衣服/空手比划)。只回答其中一个：展示中, 丢掉, 其他商品, 开盒, 空手'}
            ]}],
            result_format='message'
        )
        txt = ''
        if hasattr(resp, 'status_code') and resp.status_code == 200:
            c = resp.output.choices[0].message.content
            txt = c[0]['text'] if isinstance(c, list) and len(c)>0 and isinstance(c[0], dict) else str(c)
        actions[key] = txt
        sec = format(ms/1000, '.2f')
        print('  ' + sec + 's: ' + txt + ' (' + str(i+1) + '/' + str(len(frames)) + ')')

    # 缓存中间结果
    with open(cache_path, 'w', encoding='utf-8') as f:
        json.dump(actions, f, ensure_ascii=False)
    print('缓存已保存到 _frame_full_cache.json')

    # 清理
    if os.path.exists(frame_dir):
        shutil.rmtree(frame_dir, ignore_errors=True)
    return actions

def match_video(draft_path):
    draft_path = Path(draft_path)
    dc_path = draft_path / 'draft_content.json'
    seg_meta_path = draft_path / 'step4_segments.json'
    if not dc_path.exists():
        print('draft_content.json 不存在'); return
    if not seg_meta_path.exists():
        print('step4_segments.json 不存在'); return

    src_video = find_source_video(draft_path)
    if not src_video:
        print('未找到源视频'); return
    print('源视频:', os.path.basename(src_video))

    # 获取视频文件实际时长
    def get_video_dur(path):
        r = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
                            '-of', 'csv=p=0', path], capture_output=True, text=True)
        try: return float(r.stdout.strip())
        except: return 0
    video_file_dur_s = get_video_dur(src_video)
    video_file_dur_us = int(video_file_dur_s * 1e6) if video_file_dur_s > 0 else 22000000
    print('视频文件时长:', video_file_dur_s, 's')

    with open(dc_path, 'r', encoding='utf-8') as f:
        draft = json.load(f)
    with open(seg_meta_path, 'r', encoding='utf-8') as f:
        seg_meta = json.load(f)

    audio_track = None
    for t in draft['tracks']:
        if t['type'] == 'audio':
            audio_track = t; break
    if not audio_track or not audio_track['segments']:
        print('未找到音频段'); return

    asegs = audio_track['segments']
    video_id = draft['materials']['videos'][0]['id']

    # Visual evidence is produced before selection by live_clip_agent.vision_analysis.
    # This post-selection step only preserves source sync and framing.
    api_available = False
    print('选片后画面处理：复用前置视觉证据，不再重复扫描云端模型')

    # ---------------------------------------------------------------
    # Phase 1: 获取帧动作数据（缓存或扫描）
    # ---------------------------------------------------------------
    frame_actions = get_frame_actions(src_video, str(draft_path), api_available)

    # 实际视频分析秒数
    total_secs = int(video_file_dur_s) + 1
    # 帧缓存 key 是毫秒 (0,1000,2000...)。
    def frame_at_sec(s):
        """查秒s对应的帧动作，自动匹配最近毫秒key"""
        for ms in [s * 1000]:
            a = frame_actions.get(str(ms), '')
            if a:
                return a
        return ''

    # 显示
    def short_action(a):
        a = a[:6] if len(a) > 6 else a
        return a if a else '?'
    print('\n帧动作分布:')
    for row_start in range(0, total_secs, 5):
        row_end = min(row_start + 5, total_secs)
        line = '  ' + str(row_start) + '-' + str(row_end-1) + 's: '
        line += ' '.join(short_action(frame_at_sec(s)) for s in range(row_start, row_end))
        print(line)

    # 分类函数（对应Qwen响应：展示中, 丢掉, 其他商品, 开盒, 空手）
    def classify_sec(s):
        a = frame_at_sec(s)
        if '开盒' in a or '打盒' in a or '拿衣服' in a:
            return 'opening'
        if '剪标签' in a or '剪吊牌' in a or '撕标签' in a:
            return 'tagcut'
        if '展示' in a or '举' in a or 'display' in a.lower():
            return 'display'
        if '丢掉' in a or '放下' in a or '丢' in a or '空手' in a:
            return 'closing'
        return 'other'

    # 找纯展示秒（不含tagcut/opening/closing）
    pure_display = [s for s in range(0, total_secs) if classify_sec(s) == 'display']
    print('\n  纯展示秒:', pure_display)

    # 找最长连续纯展示区
    best_start = best_end = None
    cur_s = cur_e = None
    for s in range(0, total_secs):
        if s in pure_display:
            if cur_s is None: cur_s = s
            cur_e = s + 1
        else:
            if cur_s is not None and cur_e is not None:
                if best_start is None or (cur_e - cur_s) > (best_end - best_start):
                    best_start, best_end = cur_s, cur_e
            cur_s = cur_e = None
    if cur_s is not None and cur_e is not None:
        if best_start is None or (cur_e - cur_s) > (best_end - best_start):
            best_start, best_end = cur_s, cur_e

    if best_start is not None:
        print('  最长纯展示区:', str(best_start) + 's-' + str(best_end) +
              's (长' + str(best_end - best_start) + 's)')
        pure_zone = list(range(best_start, best_end))
    else:
        # 使用可用秒，但不超过视频时长
        max_sec = max(total_secs - 2, 1)
        print('  未找到纯展示区，使用0-' + str(max_sec) + 's')
        pure_zone = list(range(0, max_sec))

    # ---------------------------------------------------------------
    # Phase 2: 分配画面（每段不同位置，避免重复）
    # ---------------------------------------------------------------
    print('\nPhase 2: 画面分配...')

    def get_src_seconds(src_start_ms, src_dur_ms):
        """返回源位置覆盖的所有秒"""
        s = int(src_start_ms / 1000)
        e = int((src_start_ms + src_dur_ms) / 1000)
        return list(range(s, min(e + 1, total_secs)))

    def is_acceptable(secs):
        """整段是否合法（不含tagcut/other）"""
        classes = [classify_sec(s) for s in secs]
        has_tagcut = 'tagcut' in classes
        has_other = 'other' in classes
        return 'display' in classes and not has_tagcut and not has_other

    # 收集每段信息
    seg_info = []
    for i in range(len(asegs)):
        meta = seg_meta[i] if i < len(seg_meta) else {}
        audio_dur = asegs[i]['target_timerange']['duration']
        src_start_ms = meta.get('src_start_ms', 0)
        src_dur_ms = meta.get('src_dur_ms', 0)
        if src_dur_ms <= 0:
            src_dur_ms = int(audio_dur / 1000)
        secs = get_src_seconds(src_start_ms, src_dur_ms)
        ok = is_acceptable(secs)
        seg_info.append({
            'idx': i, 'cat': meta.get('category', '?'),
            'src_start_ms': src_start_ms, 'src_dur_ms': src_dur_ms,
            'audio_dur': audio_dur, 'acceptable': ok,
            'secs': secs, 'classes': list(set([classify_sec(s) for s in secs]))
        })

    # 分配源位置（尽量保留可用的，重定向不可用段到纯展示区中不同位置）
    # 先确定哪些段用原位置，哪些需要重定向
    allocated = {}  # allocated_segments = {idx: start_ms}
    used_seconds = set()  # 已使用的秒

    # 第1轮：保留可接受的段（优先权按画面匹配规则）
    # 规则：
    # - seg0（第一段）必须用 开盒/拿衣服 画面
    # - 中间段必须用 展示中 画面
    # - 最后一段（最后一个seg）可用 丢掉/空手 或 展示中
    priority = {'展示衣服': 0, '价格': 1, '爆点': 2, '金句': 3}
    
    # 强制规则：确定哪些类型必须用于开头/结尾
    def classify_sec_full(sec_set):
        if not sec_set: return 'unknown'
        classes = [classify_sec(s) for s in sec_set]
        if 'opening' in classes: return 'opening'
        if 'closing' in classes: return 'closing'
        if 'tagcut' in classes: return 'tagcut'
        if 'display' in classes: return 'display'
        return 'unknown'
    
    total_segs_count = len(seg_info)
    sorted_indices = sorted(range(len(seg_info)),
                           key=lambda i: (priority.get(seg_info[i]['cat'], 99),
                                         seg_info[i]['idx']))

    for idx in sorted_indices:
        si = seg_info[idx]
        if si['acceptable']:
            # 检查这段的秒是否已被使用
            si_secs = si['secs']
            overlap = set(si_secs) & used_seconds
            if not overlap:
                allocated[idx] = si['src_start_ms']
                used_seconds.update(si_secs)
                print('  seg' + str(idx) + ' [' + si['cat'] + '] ✅ 保留@' +
                      str(si['src_start_ms']) + 'ms')
            else:
                print('  seg' + str(idx) + ' [' + si['cat'] +
                      '] ⚠ 原位置与已分配段重叠 -> 需重定向')

    # 第2轮：重定向不可用/重叠的段 + 强制开头/结尾规则
    # 强制规则：
    # - seg0必须用opening（开盒/拿衣服）
    # - seg{last}必须用closing（丢掉）或display（展示中）
    # - 中间段必须用display（展示中）
    last_idx = len(seg_info) - 1
    first_cat = seg_info[0]['cat']
    last_cat = seg_info[last_idx]['cat']
    
    # 先分配受规则约束的段
    # 规则段按优先级排序
    rule_order = [last_idx, 0]  # 先处理最后一段（closing），再处理第一段（opening）
    for rule_idx in rule_order:
        if rule_idx in allocated:
            si = seg_info[rule_idx]
            if rule_idx == 0:
                cl = classify_sec_full(set(si['secs']))
                if cl != 'opening':
                    del allocated[rule_idx]
            elif rule_idx == last_idx:
                cl = classify_sec_full(set(si['secs']))
                if cl not in ('closing', 'display'):
                    del allocated[rule_idx]

    # 回退后重新计算 used_seconds，统一使用 si['secs']
    used_seconds = set()
    for idx in allocated:
        for s in seg_info[idx]['secs']:
            used_seconds.add(s)
    
    # 按规则段优先处理
    unallocated = [i for i in range(len(seg_info)) if i not in allocated]
    unallocated.sort(reverse=True)

    for idx in unallocated:
        si = seg_info[idx]
        audio_dur = si['audio_dur']
        audio_secs = int(audio_dur / 1000000) + 1

        # 根据段位置选择可用帧类型
        # 注意：pure_zone只有display类型，opening/closing要从全局帧找
        all_seconds = list(range(0, total_secs))
        if idx == 0:
            # seg0只允许开盒/拿衣服（从全局找）
            usable = [s for s in all_seconds if classify_sec(s) == 'opening' and s not in used_seconds]
            if not usable:
                usable = [s for s in pure_zone if s not in used_seconds]
        elif idx == last_idx:
            # 最后一段允许丢掉/空手 或 展示中
            usable = [s for s in all_seconds if classify_sec(s) in ('closing', 'display') and s not in used_seconds]
            if not usable:
                usable = [s for s in pure_zone if s not in used_seconds]
        else:
            # 中间段只允许展示中
            usable = [s for s in pure_zone if s not in used_seconds]
        
        available = usable if usable else [s for s in pure_zone if s not in used_seconds]
        
        # 找连续块
        blocks = []
        cur = []
        for s in available:
            if not cur or s == cur[-1] + 1:
                cur.append(s)
            else:
                if len(cur) > 0:
                    blocks.append((cur[0], cur[-1], len(cur)))
                cur = [s]
        if len(cur) > 0:
            blocks.append((cur[0], cur[-1], len(cur)))

        # 找到刚好能装下 audio_secs 的最短块
        best_block = None
        for b in blocks:
            if b[2] >= audio_secs:
                if best_block is None or b[2] < best_block[2]:
                    best_block = b

        if best_block is None:
            # 没有足够长度，用最长的
            if blocks:
                best_block = max(blocks, key=lambda b: b[2])
            elif pure_zone:
                # 全被占用了，允许重复（最多1段）
                reuse_s = min(used_seconds) if used_seconds else pure_zone[0]
                best_block = (reuse_s, reuse_s + min(audio_secs - 1, len(pure_zone) - 1), audio_secs)
            else:
                best_block = (12, 12 + audio_secs, audio_secs)

        new_start_sec = best_block[0]
        new_start_ms = new_start_sec * 1000
        new_dur_secs = min(audio_secs, best_block[2])
        new_dur_us = new_dur_secs * 1000000

        # 检查是否重复
        new_secs = set(range(new_start_sec, new_start_sec + new_dur_secs))
        is_repeat = bool(new_secs & used_seconds)

        allocated[idx] = new_start_ms
        used_seconds.update(new_secs)
        print('  seg' + str(idx) + ' [' + si['cat'] +
              '] -> redirect ' + str(new_start_sec) + 's-' +
              str(new_start_sec + new_dur_secs) + 's' +
              (' [重复+镜像]' if is_repeat else ''))

    # ---------------------------------------------------------------
    # Phase 3: 构建视频段
    # ---------------------------------------------------------------
    video_segs = []
    target_start = 0
    repeat_added = False

    for i in range(len(asegs)):
        si = seg_info[i]
        start_ms = allocated[i]
        audio_dur_us = si['audio_dur']  # 目标时长（微秒）

        # ⚡ 铁律：source_timerange.duration 必须 == target_timerange.duration
        # 不动倍速，宁重复也不拉伸
        src_start_us = int(start_ms * 1000)
        src_dur_us = audio_dur_us
        src_end_us = src_start_us + src_dur_us

        # 检查是否超出视频时长，超出则回退start保持duration不变
        flip_h = False
        if src_end_us > video_file_dur_us:
            src_start_us = max(0, video_file_dur_us - audio_dur_us)
            flip_h = True
            print('    -> seg' + str(i) + ' 超出视频，回退start+镜像')

        # 检查是否精确重复（相同毫秒值）
        is_exact_repeat = False
        for j in range(i):
            if allocated.get(j) is not None:
                old_start = int(allocated[j] * 1000)
                if old_start == src_start_us:
                    is_exact_repeat = True
                    break

        if is_exact_repeat and not repeat_added:
            flip_h = True
            repeat_added = True
            print('    -> seg' + str(i) + ' 加水平镜像（重复段）')

        sid = uid()
        seg_data = {
            "caption_info": None, "cartoon": None,
            "clip": {"alpha": 1, "flip": {"horizontal": flip_h, "vertical": False},
                     "rotation": 0, "scale": {"x": 1, "y": 1}, "transform": {"x": 0, "y": 0}},
            "common_keyframes": [], "enable_adjust": False,
            "enable_color_correct_adjust": False, "enable_color_curves": False,
            "enable_color_match_adjust": False, "enable_color_wheels": False,
            "enable_lut": False, "enable_smart_color_adjust": False,
            "extra_material_refs": [], "group_id": "", "hdr_settings": "",
            "id": sid, "intensifies_audio": None,
            "is_placeholder": False, "is_tone_modify": False,
            "keyframe_refs": [], "last_nonzero_volume": 1,
            "material_id": video_id, "render_index": 0,
            "responsive_layout": 0, "reverse": False,
            "source_timerange": {"duration": src_dur_us, "start": src_start_us},
            "speed": 1.0,
            "target_timerange": {"duration": audio_dur_us, "start": target_start},
            "template_id": "", "template_scene": "",
            "track_attribute": 1, "track_render_index": 0,
            "uniform_scale": 1, "visible": True, "volume": 1
        }
        video_segs.append(seg_data)

        src_e = (src_start_us + src_dur_us) / 1e6
        tgt_s = target_start / 1e6
        tgt_e = (target_start + audio_dur_us) / 1e6
        eq = 'OK' if abs(src_dur_us - audio_dur_us) < 100 else 'SPEEDCHANGE'
        print('    tgt[' + format(tgt_s, '.2f') + 's-' + format(tgt_e, '.2f') +
              's] <- src[' + format(src_start_us / 1e6, '.3f') + 's-' +
              format(src_e, '.3f') + 's] dur_eq=' + eq +
              (' [mirror]' if flip_h else ''))

        target_start += audio_dur_us

    # ===== 安全防护：写前校验 + 写前备份 =====
    # 写前校验：确保video_segs数量匹配音频段数
    if len(video_segs) < len(asegs):
        print('\n⚠️ 严重错误：video_segs({}) < asegs({})，终止写入防止数据丢失！'.format(len(video_segs), len(asegs)))
        print('   请检查千问API调用是否正常，或清理_frame_full_cache.json后重试')
        sys.exit(1)

    # 写前备份
    bak_path = str(dc_path) + '.bak'
    shutil.copy2(str(dc_path), bak_path)
    print('已备份: ' + bak_path)

    # 更新草稿
    draft['tracks'][0]['segments'] = video_segs
    draft['duration'] = target_start


    # FIX: 视频源强制对齐音频原始ASR位置（音频在哪画面在哪）
    s4_path = draft_path / 'step4_segments.json'
    if s4_path.exists():
        with open(s4_path, 'r', encoding='utf-8') as f:
            seg4 = json.load(f)
        for i, vs in enumerate(video_segs):
            if i < len(seg4):
                vs['source_timerange'] = {
                    'start': seg4[i]['src_start_ms'] * 1000,
                    'duration': seg4[i]['src_dur_ms'] * 1000
                }
        print('  视频源已对齐音频ASR位置')

    # 保存更新后的草稿；不要复用上面的 step4 文件读取句柄。
    with open(dc_path, 'w', encoding='utf-8') as f:
        json.dump(draft, f, ensure_ascii=False, indent=4)
    for fn in ['draft_info.json', 'template-2.tmp']:
        shutil.copy2(dc_path, draft_path / fn)

    print('\n画面匹配完成！')
    print('  视频段:', len(video_segs))
    print('  重复段:', '1段(水平镜像)' if repeat_added else '无')

    if not os.environ.get('JIANJI_NO_OPEN_DRAFT'):
        open_py = os.path.join(os.path.dirname(__file__), 'open_draft.py')
        subprocess.run([sys.executable, open_py, str(draft_path)])

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    match_video(sys.argv[1])

