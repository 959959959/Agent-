# 步骤3：读取文本找时间戳（ASR）

对草稿中的音频做语音识别，获取每句话的精确起止时间戳。

## 两种工具

| 工具 | 脚本 | 特点 |
|------|------|------|
| **千问ASR**（云端） | `步骤3-ASR时间戳.py` | 联网，精度一般，需API Key |
| **Faster-Whisper**（本地，精准） | `步骤3-ASR精准.py` | **推荐**，本地离线，逐字时间戳，精度高 |

## 推荐用法（精准版）

```powershell
python "自动化\步骤3-ASR精准.py" "<草稿路径>"
```

**示例：**
```powershell
python "自动化\步骤3-ASR精准.py" "C:\Users\JT\AppData\Local\JianyingPro\User Data\Projects\com.lveditor.draft\002_5X3138K"
```

## 执行流程

1. 关闭剪映
2. 运行脚本
3. 脚本自动：
   - 找到 `audio.mp3`
   - 加载 faster-whisper base 模型
   - 逐字识别，按标点合并为句子
   - 输出精确时间戳（毫秒）

## 输出文件

| 文件 | 格式 | 说明 |
|------|------|------|
| `asr_result.json` | JSON | `{words: [...], sentences: [{text, start, end}]}` |
| `asr_result.txt` | 文本 | `句子内容 开始毫秒 结束毫秒` |

## ✅ 步骤完成验证

每个步骤完成后，**必须打开草稿展示给用户看**：

```powershell
taskkill /f /im JianyingPro.exe 2>$null
Start-Process "C:\Users\JT\Desktop\剪映5.9Windows\JianyingPro\5.9.0.11632\JianyingPro.exe"
# 等待 ~20 秒加载
python scripts/open_draft.py <草稿名称>
# 截图展示给用户确认
```

截图发给用户，确认无误再继续下一步。

## 依赖

- Python: `faster-whisper` 包
- 模型: base（首次自动下载，HF镜像 hf-mirror.com）
- 草稿中必须有 `audio.mp3`
