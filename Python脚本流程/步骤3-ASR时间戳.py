"""
步骤3：读取文本找时间戳 - 使用千问ASR获取逐句时间戳
用法: python "步骤3-ASR时间戳.py" <草稿路径>

输出: 草稿目录下生成
  - asr_result.json  (逐句JSON)
  - asr_result.txt   (纯文本)
"""

import json, sys, os, base64, re, subprocess, time
from pathlib import Path

def do_asr(draft_path):
    # Find audio.mp3 in draft
    audio_path = os.path.join(draft_path, 'audio.mp3')
    if not os.path.exists(audio_path):
        # Try other audio formats
        for ext in ['.mp3', '.aac', '.wav', '.m4a']:
            for f in os.listdir(draft_path):
                if f.endswith(ext) and 'audio' in f.lower():
                    audio_path = os.path.join(draft_path, f)
                    break
            else:
                continue
            break
        else:
            print(f'未在草稿中找到音频文件 (audio.mp3)')
            return False

    print(f'音频文件: {audio_path}')

    with open(audio_path, 'rb') as f:
        audio_data = f.read()

    audio_b64 = base64.b64encode(audio_data).decode('utf-8')

    import dashscope
    from dashscope import MultiModalConversation
    from live_clip_agent.dashscope_runtime import dashscope_request_options
    from live_clip_agent.model_runtime import role_model
    dashscope.api_key = os.environ.get('DASHSCOPE_API_KEY', '')

    audio_uri = f"data:audio/mp3;base64,{audio_b64}"

    messages = [{
        "role": "user",
        "content": [
            {"audio": audio_uri},
            {"text": "请完整听写这段音频，返回逐句JSON格式，包含每句话的起止时间戳(毫秒)。"
                     "要求：1) 每个字都要识别，不能漏字 2) 按自然断句拆分 3) "
                     "格式：[{\"text\": \"句子内容\", \"start\": 开始毫秒, \"end\": 结束毫秒}]"}
        ]
    }]

    model = role_model('asr_refine', 'qwen3.5-omni-flash')
    print(f'正在调用千问ASR ({model})...')
    resp = MultiModalConversation.call(
        model=model,
        messages=messages,
        result_format='message',
        **dashscope_request_options(),
    )

    if resp.status_code != 200:
        print(f'ASR失败: code={getattr(resp,"code","N/A")}, msg={getattr(resp,"message","N/A")}')
        return False

    text = resp.output.choices[0].message.content[0]['text']
    print('\n=== ASR 结果 ===')
    print(text)

    # Try to parse the JSON and save both formats
    try:
        # Extract JSON from response (might be wrapped in markdown code block)
        json_text = text.strip()
        if '```json' in json_text:
            json_text = json_text.split('```json')[1].split('```')[0].strip()
        elif '```' in json_text:
            json_text = json_text.split('```')[1].split('```')[0].strip()

        segments = json.loads(json_text)
        # Save as JSON
        json_path = os.path.join(draft_path, 'asr_result.json')
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(segments, f, ensure_ascii=False, indent=2)
        print(f'\nJSON已保存: {json_path}')

        # Save as readable text
        txt_path = os.path.join(draft_path, 'asr_result.txt')
        with open(txt_path, 'w', encoding='utf-8') as f:
            for seg in segments:
                start_ms = seg.get('start', 0)
                end_ms = seg.get('end', 0)
                txt = seg.get('text', '')
                f.write(f'{txt} {start_ms} {end_ms}\n')
        print(f'文本已保存: {txt_path}')

        # Print summary
        total_dur = segments[-1]['end'] - segments[0]['start'] if segments else 0
        print(f'\n识别到 {len(segments)} 句话，总时长 {total_dur}ms ({total_dur/1000:.1f}s)')
        for seg in segments:
            s = seg.get('start', 0) / 1000
            e = seg.get('end', 0) / 1000
            print(f'  [{s:.1f}s-{e:.1f}s] {seg.get("text", "")}')

    except Exception as e:
        print(f'\n解析JSON失败: {e}')
        # Save raw text anyway
        txt_path = os.path.join(draft_path, 'asr_result.txt')
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write(text)
        print(f'原始结果已保存: {txt_path}')

    # 自动打开剪映草稿验证
    open_py = os.path.join(os.path.dirname(__file__), 'open_draft.py')
    print('\n正在打开剪映验证...')
    subprocess.run([sys.executable, open_py, str(draft_path), '--restart'])
    print(f'已打开草稿「{os.path.basename(draft_path)}」请查看')
    return True

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    do_asr(sys.argv[1])

