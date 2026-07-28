"""
步骤：修改文字样式 — 蓝色字体+黑色描边+关键词标黄
用法: python "apply_font_style.py" <草稿路径>
"""
import json, sys, os, shutil, copy
from pathlib import Path

FONT_PATH = 'C:/Users/JT/AppData/Local/JianyingPro/User Data/Cache/effect/1654203/50957d5102cb4f2ea1459e140826eb0c/HelloFont ID JiangHuTi.ttf'
FONT_ID = '7080097079397192228'
FONT_LIST = [{'category_id':'favoured','category_name':'我的收藏','effect_id':FONT_ID,'file_uri':'','id':'9342442C-5214-4f90-87C0-FE6B41367998','path':FONT_PATH}]

YELLOW = [1, 0.87, 0]
WHITE = [1, 1, 1]
STROKE = [{'content': {'solid': {'color': [0, 0, 0]}}, 'width': 0.08}]

YELLOW_KEYWORDS = [
    # 价格数字（完整数字词，不含单个数字避免误匹配）
    '一百', '二百', '三百', '四百', '五百', '六百', '七百', '八百', '九百',
    '一千', '两千', '三千', '四千', '五千', '六千', '七千', '八千', '九千', '一万',
    '十一', '十二', '十三', '十四', '十五', '十六', '十七', '十八', '十九',
    '二十', '三十', '四十', '五十', '六十', '七十', '八十', '九十',
    '百一', '百二', '百三', '百四', '百五', '百六', '百七', '百八', '百九',
    '九十九', '九千五', '四千八', '百分百',
    '三零', '七零',
    '零',
    # 材质关键词
    '苎麻', '花纤', '天丝', '亚麻', '莱赛尔', '莱塞尔',
    '面料', '棉', '丝绒', '真丝', '桑蚕丝', '羊绒', '澳毛', '羊毛',
    '材质', '超细', '仿彩纱布',
    # 品质关键词
    '工艺', '供应链', '做工', '品质', '亮剑', '重工', '版型',
]

def highlight_text(text):
    n = len(text)
    if n == 0: return []
    is_yellow = [False] * n
    for kw in YELLOW_KEYWORDS:
        idx = 0
        while True:
            pos = text.find(kw, idx)
            if pos == -1: break
            for i in range(pos, pos + len(kw)):
                if i < n: is_yellow[i] = True
            idx = pos + 1
    styles = []
    i = 0
    while i < n:
        color = YELLOW if is_yellow[i] else WHITE
        start = i
        while i < n and (is_yellow[i] == (color == YELLOW)):
            i += 1
        styles.append({
            'fill': {'content': {'solid': {'color': color}}},
            'font': {'path': FONT_PATH, 'id': FONT_ID},
            'strokes': copy.deepcopy(STROKE),
            'size': 10.0 if color == YELLOW else 8.0,
            'range': [start, i]
        })
    if not styles:
        styles.append({
            'fill': {'content': {'solid': {'color': WHITE}}},
            'font': {'path': FONT_PATH, 'id': FONT_ID},
            'strokes': copy.deepcopy(STROKE),
            'size': 8.0,
            'range': [0, n]
        })
    return styles

def apply_style(draft_path):
    dp = Path(draft_path)
    with open(dp/'draft_content.json','r',encoding='utf-8') as f:
        draft = json.load(f)

    # 字幕texts：花字模板和含水印的跳过
    texts = draft['materials']['texts']
    HZ_NAMES = {'种草','推荐指数','爆款','简洁又百搭','日常穿搭','福利来袭','立即下单','强推'}
    
    subtitle_texts = []
    for tx in texts:
        c = tx.get('content', '')
        txt = ''
        if isinstance(c, str) and c.startswith('{'):
            try: txt = json.loads(c).get('text', '')
            except: pass
        elif isinstance(c, dict):
            txt = c.get('text', '')
        # 字幕：不含boss（水印），不是花字模板名
        clean_txt = txt.strip().replace(chr(10),'').replace(chr(13),'')
        if 'boss' not in txt.lower() and 'BOSS' not in txt and clean_txt not in HZ_NAMES:
            subtitle_texts.append(tx)
    applied = 0
    for tx in subtitle_texts:
        c = tx.get('content', '')
        txt = ''
        if isinstance(c, str) and c.startswith('{'):
            try: txt = json.loads(c).get('text', '')
            except: pass
        elif isinstance(c, dict):
            txt = c.get('text', '')
        if not txt:
            continue

        styles = highlight_text(txt)
        tx['content'] = json.dumps({'text': txt, 'styles': styles}, ensure_ascii=False)
        tx['text_color'] = '#ffde00'
        tx['border_color'] = '#000000'
        tx['border_width'] = 0.08
        tx['border_alpha'] = 1.0
        tx['text_size'] = 30
        tx['font_size'] = 10.0
        tx['font_path'] = FONT_PATH
        tx['font_resource_id'] = FONT_ID
        tx['fonts'] = copy.deepcopy(FONT_LIST)
        tx['check_flag'] = 15
        tx['is_rich_text'] = True
        tx['text_alpha'] = 1.0
        tx['global_alpha'] = 1.0
        tx['add_type'] = 1

        yellows = [txt[s['range'][0]:s['range'][1]] for s in styles if s['fill']['content']['solid']['color'] == YELLOW]
        print(f'  [{txt[:20]}...] -> yellow: {yellows}')
        applied += 1

    with open(dp/'draft_content.json','w',encoding='utf-8') as f:
        json.dump(draft, f, ensure_ascii=False, indent=4)
    for fn in ['draft_info.json','template-2.tmp']:
        shutil.copy2(dp/'draft_content.json', dp/fn)
    for fn in dp.iterdir():
        if fn.suffix in ['.bak','.backup'] or fn.name == '.backup':
            fn.unlink() if fn.is_file() else shutil.rmtree(fn, ignore_errors=True)

    print(f'\n已处理 {applied} 条字幕')

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    apply_style(sys.argv[1])
