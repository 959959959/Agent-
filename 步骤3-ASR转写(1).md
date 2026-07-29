# 步骤3：ASR转写（WhisperX large-v3 + Qwen 校正）

对草稿中的音频做语音识别，获取逐字时间戳并校正错别字。

## 工作流程

```
音频(audio.mp3) → WhisperX large-v3(逐字时间戳) → 字级对齐 → 自然断句 → Qwen校正错别字 → asr_result.json
```

## 用法

```powershell
python "步骤3-ASR转写.py" "<草稿路径>"
```

**示例：**
```powershell
python "步骤3-ASR转写.py" "C:\Users\JT\AppData\Local\JianyingPro\User Data\Projects\com.lveditor.draft\1_2"
```

## 执行流程

1. 关闭剪映（文件锁保护）
2. 运行脚本
3. 脚本自动完成：

| 阶段 | 工具 | 输出 |
|------|------|------|
| 语音识别 | WhisperX large-v3 | 逐字时间戳（毫秒级） |
| 字级对齐 | WhisperX align_model | 每字精准定位 |
| 自然断句 | 基于≥500ms停顿 | 自然分句 |
| 文本校正 | Qwen (千问turbo) | 修正错别字 |

## 输出文件

| 文件 | 格式 | 说明 |
|------|------|------|
| `asr_result.json` | JSON | `words[]`: 逐字时间戳, `sentences[]`: 校正后分句 |
| `asr_result.txt` | 文本 | `句子内容 开始毫秒 结束毫秒`（每行一句） |

### asr_result.json 结构

```json
{
  "words": [
    {"text": "你", "start": 271, "end": 411},
    {"text": "们", "start": 411, "end": 511},
    ...
  ],
  "sentences": [
    {"text": "你们都是拍得很快早秋新款...", "start": 271, "end": 16242},
    ...
  ]
}
```

## ✅ 步骤完成验证

每个步骤完成后，**必须打开草稿展示给用户看**：

```powershell
taskkill /f /im JianyingPro.exe 2>$null
Start-Process "C:\Users\JT\Desktop\剪映5.9Windows\JianyingPro\5.9.0.11632\JianyingPro.exe"
# 等待 ~20 秒加载
python scripts/open_draft.py <草稿名称>
```

截图发给用户，确认无误再继续下一步。

## 依赖

- Python: `whisperx>=3.8` + `dashscope`
- 模型: large-v3（首次自动下载，HF镜像 hf-mirror.com）
- 草稿中必须有 `audio.mp3`
- 需 DashScope API Key（环境变量 DASHSCOPE_API_KEY）
