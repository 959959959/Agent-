# 步骤3：ASR转写

自动剪辑步骤3负责生成逐词时间戳、自然断句、Qwen错别字校正以及供步骤4使用的过滤结果。

```powershell
python "步骤3-ASR转写.py" "<剪映草稿目录>"
```

## 输出接口

- `asr_result.json`：完整的 `words`、`sentences`、过滤后的 `selection_sentences` 和 `analysis`。
- `asr_result_v2.json`：Agent标准化接口，只包含允许进入选片流程的句子。
- `asr_result.txt`：完整逐句文本及毫秒时间戳。
- `_step3_whisperx_words.json`：按音频 SHA-256 和 WhisperX 模型锁定的逐词缓存；Qwen 暂时失败后重试不会重新转写。

句子边界始终落在真实逐词时间戳上，不再按字符比例分配时间。价格、购买引导和短于1秒的句子保留在完整转写及分析记录中，但不会进入步骤4。

语义断句会先生成最多 14 个汉字的安全候选单元，再由千问保留或合并边界。
模型合并后的单句默认不得超过 5.5 秒或 28 个汉字；超限时只会在安全候选
边界处重新拆开。直播互动、感谢、小爱心和重复口头填充会尽量与卖点、面料、
价格及商品展示分开，使步骤4可以单独删除废话，同时所有边界仍吸附到真实逐词时间戳。

服装直播 Skill 还会在“感谢大家、小爱心、可以吗、没什么没什么、是不是”
等互动/填充短语前后建立逐词边界；这些短语可在步骤4独立分类为 discard。

## 运行时兼容

- Python 3.10–3.13：`whisperx==3.8.6` + `torch==2.8.0`，使用 WhisperX large-v3 和强制对齐。
- Python 3.14：官方 WhisperX 尚不支持，自动使用 `faster-whisper==1.2.1` 的逐词时间戳兼容路径。
- `dashscope==1.26.4`：可选，用 Qwen 做错别字校正和低置信度音频复核；未配置 `DASHSCOPE_API_KEY` 时保留本地 ASR，不会阻断字幕生成。

`qwen3.5/3.6/3.7-plus`、`qwen3.5/3.6/3.7-flash`、VL 和 Omni 模型会自动使用 DashScope `multimodal-generation` 接口；`qwen-plus` 等纯文本模型继续使用 `text-generation` 接口。同一模型 Profile、参数和错误连续出现时，步骤级 Agent 会停止重复调用，桌面 Agent 也不会再次嵌套恢复同一检查点。

千问语义断句默认开启。模型根据卖点、话题变化和完整语义返回逐词边界，脚本只接受覆盖全部词、严格递增且每句至少1秒的边界，并把每句首尾吸附到原始 ASR 逐词时间戳；模型失败、返回无效边界或产生短碎片时自动回退本地停顿断句。需要临时关闭时设置：

```powershell
$env:ASR_SEMANTIC_SEGMENT="0"
```

模型默认从 Hugging Face 官方源读取；如部署环境需要镜像，可在启动客户端前自行设置 `HF_ENDPOINT`。

脚本不启动剪映，也不打开草稿。最终是否打开剪映由自动流程的 `--open-final` 参数统一控制。

## 准确率配置

建议在草稿目录写入 `hotwords.json`，把品牌、面料、型号和固定说法放进 `product_names` 或 `terms`。步骤3会把这些词作为识别提示，且步骤7会继续使用同一份热词。

```json
{"product_names":["品牌名","冰丝防晒衣"],"terms":["莱赛尔","雕花工艺"],"corrections":{"冰丝防晒一":"冰丝防晒衣"}}
```

默认解码参数已偏向准确率：`large-v3`、`beam_size=5`、`best_of=5`、`temperature=0`、VAD 和逐词时间戳。可按机器调整：

```powershell
$env:ASR_DEVICE="auto"             # auto/cuda/cpu
$env:ASR_BEAM_SIZE="5"
$env:ASR_VAD_MIN_SILENCE_MS="350"
```

如果仍有错字，开启低置信度音频复核。它只重新听置信度低于 `0.72` 的片段，金额、数字和型号不一致时会拒绝覆盖，避免“校正模型”凭空改写：

```powershell
$env:ASR_VERIFY_AUDIO="1"
$env:ASR_VERIFY_THRESHOLD="0.72"
python "步骤3-ASR转写.py" "<剪映草稿目录>"
```

复核需要 `DASHSCOPE_API_KEY` 和本机可执行的 `ffmpeg`；未开启或调用失败时，流程仍使用本地 ASR 结果。修改识别参数后应删除草稿目录中的 `_step3_whisperx_words.json`，或让缓存版本自动失效后重新识别。
