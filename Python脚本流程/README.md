# Agent-
带货直播切片Agent自动剪辑工作流

## 智能画面分析路径

候选音频仍由 WhisperX/faster-whisper 的词级时间戳和现有语义选择器负责。视觉阶段默认先在候选时间范围内调用 PySceneDetect 生成镜头边界，再对每个镜头抽取最多 3 张按时间排序的画面，交给 Qwen3-VL 进行连续镜头判断。镜头事件会写入 `vision.json`，并继续沿用候选排序、人工确认和剪映草稿导出契约。

视觉阶段有安全回退：缺少 PySceneDetect、镜头检测失败或镜头级模型调用失败时，会退回候选窗口/单帧分析，并在 `risk_flags` 中保留原因，不会静默把不确定画面当成通过。

可调环境变量：

- `LIVE_CLIP_VISION_SEQUENCE=0`：暂时关闭镜头级多帧分析，使用旧单帧路径。
- `LIVE_CLIP_SCENE_DETECTION=0`：关闭 PySceneDetect，使用候选窗口作为视觉边界。
- `LIVE_CLIP_VISION_FRAMES_PER_SCENE`：每个镜头抽帧数，范围 1–3，默认 3。
- `LIVE_CLIP_VISION_MAX_FRAMES`：整条任务视觉抽帧上限，`0` 表示不设上限。
- `LIVE_CLIP_SCENE_THRESHOLD`、`LIVE_CLIP_SCENE_MIN_MS`：镜头检测灵敏度和最短镜头长度。

## 全自动字幕增强

步骤 3 默认保留 faster-whisper/WhisperX 的逐词时间戳，并使用 FunASR
`paraformer-zh + fsmn-vad + ct-punc` 进行独立中文复核。两路识别分歧、低置信度、
异常重复以及金额、尺码、链接等商业事实会自动截取原音频交给字幕音频模型复听。
音频复听结果具有最高优先级，后续纯文本纠错不会再次改写。步骤 7 继续依据校正后的
文本、逐词时间戳和标点/语义信号生成最终字幕断句。

自动质检写入任务目录的 `subtitle_qc.json`。默认严格模式下，未能通过音频复听解决的
高风险文字会中止字幕生成，避免把疑似错误字幕写入剪映草稿，全程不会等待人工审核。

可调环境变量：

- `ASR_SECONDARY_ENGINE=funasr`：二次识别器；设为 `off` 可关闭。
- `ASR_SECONDARY_MODEL=paraformer-zh`：FunASR 中文模型。
- `ASR_SECONDARY_DEVICE=cpu`：二次识别设备，默认 CPU，避免与主 ASR 抢占显存。
- `ASR_SECONDARY_DISAGREEMENT=0.78`：双 ASR 文本相似度低于该值时自动复听。
- `ASR_VERIFY_AUDIO=1`、`ASR_VERIFY_THRESHOLD=0.88`：开启音频复听及置信度阈值。
- `ASR_VERIFY_MAX_SEGMENTS=80`：单任务最多自动复听的字幕片段数。
- `ASR_SUBTITLE_QC_STRICT=1`：存在未解决高风险字幕时阻止继续生成。
