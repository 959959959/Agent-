# 步骤3：ASR 精准识别（large-v3 版）

使用 **WhisperX large-v3** 模型做高精度逐字识别+字级对齐，VAD 过滤静音段，自然停顿断句。

**不再依赖千问 ASR 做时间戳或文本识别**，全程由 WhisperX 提供精确毫秒级时间戳。

## 用法

```powershell
python "工作流1.0\自动化\步骤3-ASR精准.py" "<草稿路径>"
```

## 完整流程

### 第 1 步：加载 large-v3 模型

使用 faster-whisper `large-v3` 模型（int8 量化），比原来的 `base` 模型精度大幅提升。

### 第 2 步：VAD + 逐字时间戳

- `vad_filter=True` 自动过滤静音段，避免空白被误识别
- `min_silence_duration_ms=500` — 500ms 以上停顿才判定为静音
- `speech_pad_ms=200` — 语音段前后各留 200ms 余量
- `word_timestamps=True` — 每个词都有精确的起止时间戳

### 第 3 步：自然断句

基于词间停顿做句子拆分：
- **断句阈值** `≥500ms`：词间停顿超过 500ms 则断句
- **最短句长** `≥4 字`：太短的句子自动合并到前一句或后一句
- **三遍合并**：① 停顿断句 → ② 短句前向合并 → ③ 短句后向合并

### 第 4 步：输出

生成 `asr_result.json` 和 `asr_result.txt`，包含每个句子：
- `text`：完整句子内容
- `start` / `end`：精确起止时间戳（毫秒）

## 与旧版相比

| 对比项 | 旧版 (base) | 新版 (large-v3) |
|--------|------------|-----------------|
| 模型 | faster-whisper base | faster-whisper large-v3 |
| 识别精度 | 一般，易漏词 | 大幅提升 |
| 时间戳来源 | 千问ASR（不可靠） | whisper（原生） |
| VAD过滤 | 无 | ✅ 500ms静音过滤 |
| 断句方式 | 300ms间隙 | 500ms停顿 + 三遍合并 |
| 话没说完 | 经常截断 | 自然停顿保证完整 |

## 前提

- 步骤2 已完成（`audio.mp3` 存在）
- Python 已安装 `faster-whisper` 包
- 首次运行会自动下载 large-v3 模型（约 3GB）

## 输出文件

```
{草稿目录}/
├── asr_result.json   # JSON格式，含逐词和逐句时间戳
└── asr_result.txt    # 纯文本格式，供后续步骤使用
```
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

