"""分析本地视频并生成 Markdown 和 JSON 报告。

本模块独立于剪映草稿流程，只读取源视频。它复用项目现有的 FFmpeg、
Faster-Whisper 和 DashScope 配置，适合分析已经下载到本地的抖音视频。

用法：
  python "视频分析报告.py" "D:\\视频\\样例.mp4"
  python "视频分析报告.py" "D:\\视频\\样例.mp4" --no-api
  python "视频分析报告.py" "D:\\视频\\样例.mp4" --skip-asr
"""

from __future__ import annotations

import argparse
import base64
import importlib.util
import json
import math
import os
import re
import shutil
import site
import subprocess
import sys
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
ASR_HELPER = ROOT / "步骤3-ASR转写.py"
VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".flv", ".webm", ".m4v"}
CUDA_DLL_HANDLES: list[Any] = []


def configure_cuda_dll_directories() -> list[str]:
    """让 pip 安装的 NVIDIA CUDA DLL 可被 CTranslate2 在 Windows 上发现。"""
    if os.name != "nt":
        return []
    candidates: list[Path] = []
    for root in [Path(path) for path in site.getsitepackages()]:
        candidates.extend(
            [
                root / "nvidia" / "cublas" / "bin",
                root / "nvidia" / "cuda_runtime" / "bin",
                root / "nvidia" / "cudnn" / "bin",
                root / "ctranslate2",
            ]
        )
    added = []
    for directory in candidates:
        if not directory.is_dir():
            continue
        value = str(directory)
        if value not in os.environ.get("PATH", "").split(os.pathsep):
            os.environ["PATH"] = value + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            CUDA_DLL_HANDLES.append(os.add_dll_directory(value))
        added.append(value)
    return added


def run_command(args: list[str], timeout: int | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def ensure_command(name: str) -> None:
    if shutil.which(name) is None:
        raise RuntimeError(f"缺少命令：{name}")


def parse_fraction(value: str | None) -> float:
    if not value or value in {"0/0", "N/A"}:
        return 0.0
    if "/" in value:
        numerator, denominator = value.split("/", 1)
        try:
            return float(numerator) / float(denominator) if float(denominator) else 0.0
        except ValueError:
            return 0.0
    try:
        return float(value)
    except ValueError:
        return 0.0


def probe_video(video_path: Path) -> dict[str, Any]:
    result = run_command(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-of",
            "json",
            str(video_path),
        ]
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe 读取失败：{result.stderr.strip()}")
    payload = json.loads(result.stdout)
    streams = payload.get("streams", [])
    video_stream = next((item for item in streams if item.get("codec_type") == "video"), {})
    audio_stream = next((item for item in streams if item.get("codec_type") == "audio"), {})
    format_info = payload.get("format", {})

    duration = float(format_info.get("duration") or video_stream.get("duration") or 0)
    width = int(video_stream.get("width") or 0)
    height = int(video_stream.get("height") or 0)
    fps = parse_fraction(video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate"))
    bitrate = int(format_info.get("bit_rate") or 0)
    size_bytes = int(format_info.get("size") or video_path.stat().st_size)

    if width and height:
        ratio = width / height
        if ratio < 0.8:
            orientation = "竖屏"
        elif ratio > 1.25:
            orientation = "横屏"
        else:
            orientation = "方形/近方形"
    else:
        orientation = "未知"

    return {
        "filename": video_path.name,
        "path": str(video_path),
        "duration_seconds": round(duration, 3),
        "width": width,
        "height": height,
        "resolution": f"{width}x{height}" if width and height else "未知",
        "orientation": orientation,
        "fps": round(fps, 3),
        "video_codec": video_stream.get("codec_name") or "未知",
        "audio_codec": audio_stream.get("codec_name") or "无音轨",
        "has_audio": bool(audio_stream),
        "bitrate_kbps": round(bitrate / 1000, 1) if bitrate else 0,
        "size_mb": round(size_bytes / 1024 / 1024, 2),
    }


def extract_audio(video_path: Path, output_path: Path) -> bool:
    result = run_command(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(video_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-codec:a",
            "libmp3lame",
            "-q:a",
            "4",
            "-hide_banner",
            "-loglevel",
            "error",
            str(output_path),
        ]
    )
    return result.returncode == 0 and output_path.is_file() and output_path.stat().st_size > 0


def load_asr_helper() -> Any:
    if not ASR_HELPER.is_file():
        raise RuntimeError(f"缺少现有 ASR 模块：{ASR_HELPER}")
    spec = importlib.util.spec_from_file_location("existing_asr_helper", ASR_HELPER)
    if spec is None or spec.loader is None:
        raise RuntimeError("无法加载现有 ASR 模块")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def select_asr_device(requested: str) -> tuple[str, str]:
    if requested == "cpu":
        return "cpu", "int8"
    configure_cuda_dll_directories()
    try:
        import ctranslate2

        cuda_available = ctranslate2.get_cuda_device_count() > 0
    except Exception:
        cuda_available = False
    if requested == "cuda" and not cuda_available:
        raise RuntimeError("CTranslate2 未检测到 CUDA 设备")
    if cuda_available:
        return "cuda", "float16"
    return "cpu", "int8"


def load_report_whisper_model(model_dir: Path, requested_device: str) -> tuple[Any, str]:
    from faster_whisper import WhisperModel

    device, compute_type = select_asr_device(requested_device)
    print(f"ASR device: {device}, compute_type: {compute_type}")
    try:
        return WhisperModel(str(model_dir), device=device, compute_type=compute_type), device
    except Exception as exc:
        if requested_device != "auto" or device != "cuda":
            raise
        print(f"CUDA 模型初始化失败，自动回退 CPU：{exc}")
        return WhisperModel(str(model_dir), device="cpu", compute_type="int8"), "cpu"


def transcribe_audio(
    audio_path: Path,
    allow_download: bool,
    requested_device: str,
    speed: str,
) -> dict[str, Any]:
    helper = load_asr_helper()
    model_dir = helper.find_local_model()
    if model_dir is None:
        if not allow_download:
            raise RuntimeError("未找到本地 large-v3 模型；使用 --allow-model-download 可允许下载")
        model_dir = helper.get_or_download_model()
    if model_dir is None:
        raise RuntimeError("Faster-Whisper 模型不可用")

    model, actual_device = load_report_whisper_model(model_dir, requested_device)

    def create_segments(current_model: Any, current_device: str) -> tuple[Any, Any, int]:
        if speed == "accurate":
            segments, transcription_info = current_model.transcribe(
                str(audio_path),
                language="zh",
                beam_size=5,
                word_timestamps=True,
                vad_filter=True,
                log_progress=True,
            )
            return segments, transcription_info, 1

        from faster_whisper import BatchedInferencePipeline

        current_batch_size = 12 if speed == "fast" and current_device == "cuda" else 8
        if current_device == "cpu":
            current_batch_size = 2
        pipeline = BatchedInferencePipeline(model=current_model)
        segments, transcription_info = pipeline.transcribe(
            str(audio_path),
            language="zh",
            beam_size=1 if speed == "fast" else 5,
            word_timestamps=True,
            without_timestamps=False,
            vad_filter=True,
            batch_size=current_batch_size,
            condition_on_previous_text=speed != "fast",
            log_progress=True,
        )
        return segments, transcription_info, current_batch_size

    segments_iter, info, batch_size = create_segments(model, actual_device)

    sentences: list[dict[str, Any]] = []
    words: list[dict[str, Any]] = []
    def collect_segments() -> None:
        for segment in segments_iter:
            text = (segment.text or "").strip()
            if text:
                sentences.append(
                    {
                        "text": text,
                        "start": round(float(segment.start), 3),
                        "end": round(float(segment.end), 3),
                    }
                )
            for word in segment.words or []:
                word_text = (word.word or "").strip()
                if word_text:
                    words.append(
                        {
                            "text": word_text,
                            "start": round(float(word.start), 3),
                            "end": round(float(word.end), 3),
                            "probability": round(float(word.probability or 0), 4),
                        }
                    )

    try:
        collect_segments()
    except RuntimeError as exc:
        cuda_runtime_error = actual_device == "cuda" and any(
            marker in str(exc).lower() for marker in ("cublas", "cudnn", "cuda")
        )
        if requested_device != "auto" or not cuda_runtime_error:
            raise
        print(f"CUDA 推理运行库不可用，自动回退 CPU：{exc}")
        from faster_whisper import WhisperModel

        sentences.clear()
        words.clear()
        model = WhisperModel(str(model_dir), device="cpu", compute_type="int8")
        actual_device = "cpu"
        segments_iter, info, batch_size = create_segments(model, actual_device)
        collect_segments()

    full_text = "".join(item["text"] for item in sentences)
    language = getattr(info, "language", "zh")
    language_probability = float(getattr(info, "language_probability", 0) or 0)
    return {
        "engine": "faster-whisper",
        "device": actual_device,
        "speed_mode": speed,
        "batch_size": batch_size,
        "language": language,
        "language_probability": round(language_probability, 4),
        "text": full_text,
        "sentences": sentences,
        "words": words,
    }


def sample_timestamps(duration: float, count: int) -> list[float]:
    if duration <= 0 or count <= 0:
        return []
    if duration <= count:
        return [round(min(duration * 0.95, index + 0.5), 3) for index in range(max(1, math.ceil(duration)))]
    margin = min(0.5, duration * 0.03)
    usable = max(duration - margin * 2, 0)
    return [round(margin + usable * (index + 0.5) / count, 3) for index in range(count)]


def extract_sample_frames(video_path: Path, duration: float, frame_dir: Path, count: int) -> list[dict[str, Any]]:
    frame_dir.mkdir(parents=True, exist_ok=True)
    for old_frame in frame_dir.glob("frame_*.jpg"):
        old_frame.unlink()
    frames: list[dict[str, Any]] = []
    for index, timestamp in enumerate(sample_timestamps(duration, count), start=1):
        output_path = frame_dir / f"frame_{index:02d}_{timestamp:.2f}s.jpg"
        result = run_command(
            [
                "ffmpeg",
                "-y",
                "-ss",
                str(timestamp),
                "-i",
                str(video_path),
                "-frames:v",
                "1",
                "-vf",
                "scale='min(720,iw)':-2",
                "-q:v",
                "3",
                "-hide_banner",
                "-loglevel",
                "error",
                str(output_path),
            ]
        )
        if result.returncode == 0 and output_path.is_file():
            frames.append({"timestamp": timestamp, "path": str(output_path)})
    return frames


def detect_scene_changes(video_path: Path) -> list[float]:
    result = run_command(
        [
            "ffmpeg",
            "-hide_banner",
            "-i",
            str(video_path),
            "-filter:v",
            "select='gt(scene,0.35)',showinfo",
            "-an",
            "-f",
            "null",
            "NUL" if os.name == "nt" else "/dev/null",
        ]
    )
    values = re.findall(r"pts_time:([0-9.]+)", result.stderr)
    return sorted({round(float(value), 3) for value in values})


def analyze_silence(video_path: Path, duration: float) -> dict[str, Any]:
    result = run_command(
        [
            "ffmpeg",
            "-hide_banner",
            "-i",
            str(video_path),
            "-af",
            "silencedetect=noise=-35dB:d=0.4",
            "-f",
            "null",
            "NUL" if os.name == "nt" else "/dev/null",
        ]
    )
    starts = [float(value) for value in re.findall(r"silence_start: ([0-9.]+)", result.stderr)]
    ends = [float(value) for value in re.findall(r"silence_end: ([0-9.]+)", result.stderr)]
    intervals: list[dict[str, float]] = []
    for index, start in enumerate(starts):
        end = ends[index] if index < len(ends) else duration
        if end > start:
            intervals.append(
                {"start": round(start, 3), "end": round(end, 3), "duration": round(end - start, 3)}
            )
    silence_seconds = sum(item["duration"] for item in intervals)
    return {
        "intervals": intervals,
        "silence_seconds": round(silence_seconds, 3),
        "silence_ratio": round(silence_seconds / duration, 4) if duration else 0,
    }


def extract_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", cleaned, re.S | re.I)
    if fenced:
        cleaned = fenced.group(1).strip()
    try:
        value = json.loads(cleaned)
        if isinstance(value, dict):
            return value
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        value = json.loads(cleaned[start : end + 1])
        if isinstance(value, dict):
            return value
    raise ValueError("模型返回内容不是有效 JSON 对象")


def response_text(response: Any) -> str:
    if getattr(response, "status_code", None) != 200:
        message = getattr(response, "message", "")
        raise RuntimeError(f"DashScope API 调用失败：{getattr(response, 'status_code', '未知')} {message}")
    content = response.output.choices[0].message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("text"):
                parts.append(str(item["text"]))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return str(content)


def analyze_frames_with_qwen(frames: list[dict[str, Any]]) -> dict[str, Any]:
    import dashscope
    from dashscope import MultiModalConversation
    from live_clip_agent.dashscope_runtime import dashscope_request_options
    from live_clip_agent.model_runtime import role_model

    dashscope.api_key = os.environ.get("DASHSCOPE_API_KEY", "")
    content: list[dict[str, str]] = []
    for frame in frames:
        raw = Path(frame["path"]).read_bytes()
        content.append({"text": f"时间点 {frame['timestamp']:.2f} 秒"})
        content.append({"image": "data:image/jpeg;base64," + base64.b64encode(raw).decode("ascii")})
    content.append(
        {
            "text": (
                "这些图片按视频时间顺序抽取。请只根据可见画面分析，不要虚构播放数据。"
                "输出一个 JSON 对象，字段为：summary(画面概述字符串)、video_type(视频类型)、"
                "subjects(主要人物或物品数组)、scenes(场景数组)、visual_strengths(优点数组)、"
                "visual_issues(问题数组)、timeline(数组，每项含 timestamp 数字和 description 字符串)、"
                "presentation_score(0到100整数)。只输出 JSON。"
            )
        }
    )
    response = MultiModalConversation.call(
        model=role_model("vision_match", "qwen-vl-plus"),
        messages=[{"role": "user", "content": content}],
        result_format="message",
        **dashscope_request_options(),
    )
    return extract_json_object(response_text(response))


def classify_content_signals(text: str) -> dict[str, list[str]]:
    keyword_groups = {
        "hook": ["注意", "千万", "一定", "今天", "为什么", "你知道", "别再", "看这里", "太美", "绝了"],
        "pain_point": ["太贵", "买不起", "显胖", "难看", "麻烦", "担心", "问题", "痛点", "踩雷"],
        "benefit": ["显瘦", "舒服", "透气", "柔软", "好看", "方便", "耐用", "品质", "效果", "省"],
        "detail": ["面料", "材质", "做工", "细节", "版型", "工艺", "设计", "尺寸", "颜色"],
        "trust": ["原版", "正品", "供应链", "工厂", "品牌", "多年", "认证", "实测", "亲测"],
        "price": ["元", "块钱", "价格", "优惠", "便宜", "到手", "券后", "开个"],
        "cta": ["上车", "上链接", "点击", "下单", "购买", "关注", "评论", "收藏", "直播间", "橱窗"],
    }
    return {name: [keyword for keyword in keywords if keyword in text] for name, keywords in keyword_groups.items()}


def first_seconds_text(transcript: dict[str, Any], seconds: float = 3.0) -> str:
    words = transcript.get("words") or []
    if words:
        return "".join(item["text"] for item in words if float(item.get("start", 0)) < seconds)
    sentences = transcript.get("sentences") or []
    return "".join(item["text"] for item in sentences if float(item.get("start", 0)) < seconds)


def calculate_metrics(
    metadata: dict[str, Any],
    transcript: dict[str, Any],
    scene_changes: list[float],
    silence: dict[str, Any],
) -> dict[str, Any]:
    duration = float(metadata.get("duration_seconds") or 0)
    text = transcript.get("text") or ""
    chinese_chars = len(re.findall(r"[\u4e00-\u9fff]", text))
    spoken_seconds = max(duration - float(silence.get("silence_seconds") or 0), 0)
    shot_count = len(scene_changes) + 1 if duration else 0
    return {
        "transcript_characters": chinese_chars,
        "characters_per_second": round(chinese_chars / spoken_seconds, 2) if spoken_seconds else 0,
        "sentence_count": len(transcript.get("sentences") or []),
        "word_count": len(transcript.get("words") or []),
        "first_3s_text": first_seconds_text(transcript),
        "scene_change_count": len(scene_changes),
        "estimated_shot_count": shot_count,
        "average_shot_seconds": round(duration / shot_count, 2) if shot_count else 0,
        "scene_change_timestamps": scene_changes,
        "silence_seconds": silence.get("silence_seconds", 0),
        "silence_ratio": silence.get("silence_ratio", 0),
    }


def clamp_score(value: float) -> int:
    return max(0, min(100, int(round(value))))


def normalize_analysis(candidate: dict[str, Any], fallback: dict[str, Any]) -> dict[str, Any]:
    result = dict(fallback)
    for key in ("mode", "summary", "video_type", "hook_analysis"):
        value = candidate.get(key)
        if isinstance(value, str) and value.strip():
            result[key] = value.strip()

    for key in ("content_structure", "strengths", "issues", "recommendations"):
        value = candidate.get(key)
        if isinstance(value, list):
            result[key] = [str(item).strip() for item in value if str(item).strip()]

    for key in ("content_signals", "visual_analysis"):
        value = candidate.get(key)
        if isinstance(value, dict):
            result[key] = value

    for key in ("executive_decision", "rewrite_blueprint"):
        value = candidate.get(key)
        if isinstance(value, dict):
            result[key] = {str(name): item for name, item in value.items()}

    for key in (
        "process_map",
        "priority_actions",
        "execution_plan",
        "acceptance_criteria",
        "release_flow",
        "schedule",
        "first_tasks",
    ):
        value = candidate.get(key)
        if isinstance(value, list):
            if key in ("release_flow", "first_tasks"):
                result[key] = [str(item).strip() for item in value if str(item).strip()]
            else:
                result[key] = [item for item in value if isinstance(item, dict)]

    value = candidate.get("version_plan")
    if isinstance(value, dict):
        result["version_plan"] = value

    fallback_scores = fallback.get("scores", {})
    candidate_scores = candidate.get("scores", {})
    normalized_scores = {}
    for key in ("overall", "hook", "content", "visual", "pacing", "conversion"):
        value = candidate_scores.get(key, fallback_scores.get(key, 50))
        try:
            normalized_scores[key] = clamp_score(float(value))
        except (TypeError, ValueError):
            normalized_scores[key] = int(fallback_scores.get(key, 50))
    result["scores"] = normalized_scores
    return result


def sanitize_execution_analysis(analysis: dict[str, Any], duration: float, transcript_text: str) -> dict[str, Any]:
    phase_names = {
        "Hook & Core Thesis": "开场钩子与核心主张",
        "Methodology Breakdown": "方法论框架拆解",
        "Deep Dive: Skill & Agent Design": "Skill 与 Agent 设计深挖",
        "Setup Demo: Configuration": "配置实操",
        "Live Walkthrough: Demand → Design": "需求到设计实操",
        "Design → Dev Planning": "设计到开发计划",
        "Dev Execution & Iteration": "开发执行与迭代",
        "Demo: Real-World Output": "真实产出演示",
        "Closing & CTA": "总结与行动引导",
    }
    stage_names = {
        "Pre-production": "前期准备",
        "Editing": "剪辑执行",
        "Review & QA": "审片与质检",
        "Publishing": "发布准备",
    }

    def clean_text(value: Any) -> Any:
        if not isinstance(value, str):
            return value
        text = re.sub(r"https?://\S+|www\.\S+|[\w.-]+\.(?:club|com|cn|net)(?:/\S*)?", "待确认链接", value)
        text = re.sub(r"\d+\s*[x×]\s*\d+\s*px", "尺寸按版式确认", text, flags=re.I)
        if duration >= 600:
            text = text.replace("短视频画面变化可能不足", "长视频画面变化与信息节点衔接不足")
            text = text.replace("短视频传播规律", "长视频观看节奏与章节推进规律")
            text = text.replace("每5–8s强制切镜", "按信息节点增加画面变化，不机械规定固定秒数")
            text = text.replace("单镜头≤8秒", "讲解画面需随信息节点变化")
            text = text.replace("远超短视频黄金节奏（3-8秒）", "缺少与章节和信息节点匹配的画面变化")
        text = text.replace("尺寸尺寸按版式确认", "尺寸按版式确认")
        text = re.sub(
            r"(?:覆盖修正|字幕覆盖修正|修正)[^；。]*Prada Spec Builder[^；。]*Preda Spec Builder[^；。]*",
            "主讲人确认需求收集Skill的正式名称后，全片统一字幕和文档写法",
            text,
            flags=re.I,
        )
        text = re.sub(
            r"[‘']?Preda Spec Builder[’']?(?:是否全文修正|（需求逼问引擎）)?",
            "需求收集Skill正式名称",
            text,
            flags=re.I,
        )
        text = re.sub(
            r"[‘']?Prada Spec Builder[’']?名称错误（应为[‘'][^）]+[’']或[‘'][^）]+[’']）",
            "需求收集Skill的名称在ASR中出现多种识别结果，正式拼写待主讲人确认",
            text,
            flags=re.I,
        )
        text = text.replace("编导核对全部术语拼写（Preda/Go/Face/自进化）", "编导与主讲人确认全部术语正式写法（需求收集Skill、Go、Face、自进化）")
        text = re.sub(
            r"归档([^；。\n]*)至[A-Za-z]:\\[^；。\n]+",
            r"归档\1至项目约定目录（路径待确认）",
            text,
        )
        text = re.sub(
            r"同步更新内部知识库[^；。\n]*",
            "如团队存在内部知识库，由负责人确认名称和版本后更新",
            text,
        )
        text = re.sub(
            r"发布后72小时[^；。\n]*(?:15%|3%)[^；。\n]*",
            "发布后按运营约定周期回填真实数据，并在确认业务阈值后决定下一版本",
            text,
        )
        return text

    def mark_external_asset(value: Any) -> Any:
        text = clean_text(value)
        if not isinstance(text, str):
            return text
        has_external = any(token in text.lower() for token in ("二维码", "扫码", "logo", "待确认链接"))
        if has_external and not text.startswith("【可选实验"):
            return "【可选实验，需运营提供素材】如需增加外部引流入口，先由运营确认品牌素材和有效链接，再设计结尾呈现。"
        return text

    def remove_out_of_range_times(value: Any, start: float, end: float) -> Any:
        text = clean_text(value)
        if not isinstance(text, str):
            return text
        references = [float(match) for match in re.findall(r"(?<!:)(?<!\d)(\d+(?:\.\d+)?)s", text)]
        if any(reference < start or reference > end for reference in references):
            return re.sub(r"(?<!:)(?<!\d)\d+(?:\.\d+)?s(?:起)?", "对应内容首次出现时", text)
        return text

    process_map = analysis.get("process_map") or []
    cleaned_process = []
    previous_end = 0.0
    for item in sorted(process_map, key=lambda value: float(value.get("start") or 0)):
        try:
            start = max(previous_end, float(item.get("start") or previous_end))
            end = min(duration, float(item.get("end") or start))
        except (TypeError, ValueError):
            continue
        if end <= start:
            continue
        cleaned = dict(item)
        cleaned["start"] = round(start, 3)
        cleaned["end"] = round(end, 3)
        cleaned["phase"] = phase_names.get(str(cleaned.get("phase", "")), clean_text(cleaned.get("phase", "")))
        for key in ("purpose", "content", "viewer_takeaway", "issue"):
            cleaned[key] = remove_out_of_range_times(cleaned.get(key, ""), start, end)
        cleaned["action"] = mark_external_asset(remove_out_of_range_times(cleaned.get("action", ""), start, end))
        cleaned_process.append(cleaned)
        previous_end = end
    analysis["process_map"] = cleaned_process

    for item in analysis.get("priority_actions") or []:
        for key in ("timestamp", "reason", "owner", "effort"):
            item[key] = clean_text(item.get(key, ""))
        combined = " ".join(str(item.get(key, "")) for key in ("action", "acceptance"))
        external_asset = any(token in combined.lower() for token in ("二维码", "扫码", "logo", "http", "www.", ".club", ".com"))
        if external_asset:
            item["dependency"] = "需运营确认是否提供品牌素材、链接或二维码；未提供时不得擅自制作。"
            item["action"] = mark_external_asset(item.get("action", ""))
            item["acceptance"] = mark_external_asset(item.get("acceptance", ""))
        else:
            item["action"] = clean_text(item.get("action", ""))
            item["acceptance"] = clean_text(item.get("acceptance", ""))

    for item in analysis.get("execution_plan") or []:
        item["stage"] = stage_names.get(str(item.get("stage", "")), clean_text(item.get("stage", "")))
        item["deliverable"] = mark_external_asset(item.get("deliverable", ""))
        item["acceptance"] = mark_external_asset(item.get("acceptance", ""))
        if isinstance(item.get("tasks"), list):
            item["tasks"] = [mark_external_asset(task) for task in item["tasks"]]

    for item in analysis.get("acceptance_criteria") or []:
        for key in ("category", "criterion", "target", "evidence"):
            item[key] = mark_external_asset(item.get(key, ""))

    for item in analysis.get("schedule") or []:
        for key in ("period", "work", "deliverable", "owner"):
            item[key] = mark_external_asset(item.get(key, ""))

    if isinstance(analysis.get("release_flow"), list):
        analysis["release_flow"] = [mark_external_asset(value) for value in analysis["release_flow"]]
    if isinstance(analysis.get("first_tasks"), list):
        analysis["first_tasks"] = [mark_external_asset(value) for value in analysis["first_tasks"]][:5]
    if isinstance(analysis.get("version_plan"), dict):
        for key, value in list(analysis["version_plan"].items()):
            analysis["version_plan"][key] = mark_external_asset(value)
        analysis["version_plan"].update(
            {
                "naming": "视频名_主版本.功能版本.修复版本_状态",
                "baseline": "V0_原始基线版",
                "review": "V1.0_review_审片版",
                "final": "V1.0_final_正式发布版",
                "iteration": "发布后由运营按约定周期回填真实平台数据，确认指标口径和阈值后再制定下一版本。",
            }
        )

    for container_key in ("executive_decision", "rewrite_blueprint"):
        container = analysis.get(container_key)
        if isinstance(container, dict):
            for key, value in list(container.items()):
                cleaned_value = clean_text(value)
                if container_key == "rewrite_blueprint" and key == "visual_plan" and isinstance(cleaned_value, str):
                    cleaned_value = cleaned_value.replace("；结尾必有浮动二维码", "；结尾保留清晰的单一行动引导")
                    container[key] = cleaned_value
                else:
                    container[key] = mark_external_asset(cleaned_value)

    for key in ("summary", "hook_analysis"):
        analysis[key] = clean_text(analysis.get(key, ""))
    for key in ("strengths", "issues", "recommendations", "content_structure"):
        if isinstance(analysis.get(key), list):
            analysis[key] = [clean_text(value) for value in analysis[key]]
    return analysis


def build_transcript_windows(transcript: dict[str, Any], window_seconds: int = 180) -> list[dict[str, Any]]:
    sentences = transcript.get("sentences") or []
    if not sentences:
        return []
    windows: dict[int, list[str]] = {}
    for sentence in sentences:
        start = float(sentence.get("start") or 0)
        bucket = int(start // window_seconds)
        windows.setdefault(bucket, []).append(str(sentence.get("text") or ""))
    result = []
    for bucket in sorted(windows):
        text = "".join(windows[bucket]).strip()
        result.append(
            {
                "start": bucket * window_seconds,
                "end": (bucket + 1) * window_seconds,
                "text": text[:1400],
            }
        )
    return result


def build_fallback_analysis(
    metadata: dict[str, Any],
    transcript: dict[str, Any],
    metrics: dict[str, Any],
    visual: dict[str, Any],
) -> dict[str, Any]:
    text = transcript.get("text") or ""
    hook_text = metrics.get("first_3s_text") or ""
    transcript_available = bool(text.strip())
    signals = classify_content_signals(text)

    hook_score = 50
    content_score = 50
    conversion_score = 50
    if transcript_available:
        hook_score = 42
        if hook_text:
            hook_score += 12
        if re.search(r"\d", hook_text):
            hook_score += 10
        if any(signals["hook"]):
            hook_score += 16
        if any(char in hook_text for char in "？！?"):
            hook_score += 6

        content_score = 42 + min(30, len(signals["benefit"]) * 5 + len(signals["detail"]) * 5)
        if metrics.get("transcript_characters", 0) >= 30:
            content_score += 8

        conversion_score = 35
        conversion_score += min(20, len(signals["benefit"]) * 4)
        conversion_score += min(15, len(signals["trust"]) * 5)
        conversion_score += 12 if signals["price"] else 0
        conversion_score += 18 if signals["cta"] else 0

    pace_score = 65
    avg_shot = float(metrics.get("average_shot_seconds") or 0)
    if avg_shot:
        pace_score = 82 if 1.2 <= avg_shot <= 4.0 else 65 if 0.7 <= avg_shot <= 6.0 else 48
    cps = float(metrics.get("characters_per_second") or 0)
    if cps > 6.5:
        pace_score -= 12
    elif 2.5 <= cps <= 5.5:
        pace_score += 6
    if float(metrics.get("silence_ratio") or 0) > 0.2:
        pace_score -= 12

    visual_score = int(visual.get("presentation_score") or 55)
    scores = {
        "hook": clamp_score(hook_score),
        "content": clamp_score(content_score),
        "visual": clamp_score(visual_score),
        "pacing": clamp_score(pace_score),
        "conversion": clamp_score(conversion_score),
    }
    scores["overall"] = clamp_score(
        scores["hook"] * 0.22
        + scores["content"] * 0.23
        + scores["visual"] * 0.2
        + scores["pacing"] * 0.17
        + scores["conversion"] * 0.18
    )

    strengths = []
    issues = []
    recommendations = []
    if not transcript_available:
        recommendations.append("本次没有可用转写，前 3 秒、卖点和行动引导暂未评估；启用 ASR 后重新生成报告。")
    elif signals["benefit"] or signals["detail"]:
        strengths.append("口播包含产品利益点或具体细节，具备基础的信息价值。")
    else:
        issues.append("口播中的产品利益点和具体证据偏少。")
        recommendations.append("补充材质、效果、适用人群或使用场景等可验证细节。")
    if transcript_available and signals["cta"]:
        strengths.append("视频包含明确的行动引导。")
    elif transcript_available:
        issues.append("没有识别到明确的行动引导。")
        recommendations.append("结尾增加一个单一、明确的行动指令，例如进入橱窗或评论关键词。")
    if transcript_available and scores["hook"] < 65:
        issues.append("前 3 秒的钩子信号较弱，可能难以快速建立观看理由。")
        recommendations.append("把结果、反差、痛点或核心利益前置到前 3 秒。")
    if float(metrics.get("silence_ratio") or 0) > 0.2:
        issues.append("静音或低声段占比较高，节奏可能出现停滞。")
        recommendations.append("压缩无信息停顿，并用字幕、特写或动作承接口播空档。")
    if avg_shot > 6:
        issues.append("平均镜头时长偏长，短视频画面变化可能不足。")
        recommendations.append("在关键信息点增加特写、角度变化或补充画面。")
    strengths.extend(str(item) for item in visual.get("visual_strengths", [])[:3])
    issues.extend(str(item) for item in visual.get("visual_issues", [])[:3])
    if not recommendations:
        recommendations.append("保留当前结构，优先通过前 3 秒文案和结尾行动引导做 A/B 测试。")

    return {
        "mode": "基础规则分析",
        "summary": visual.get("summary") or (
            "已完成视频元数据、语音文本、节奏和基础内容信号分析。"
            if transcript_available
            else "已完成视频元数据、镜头和声音节奏分析；因没有可用转写，口播内容维度暂未评估。"
        ),
        "video_type": visual.get("video_type") or "未识别",
        "scores": scores,
        "hook_analysis": (
            f"前 3 秒识别文本：{hook_text}。钩子评分 {scores['hook']} 分。"
            if transcript_available
            else "没有可用语音转写，无法可靠评估前 3 秒口播钩子。"
        ),
        "content_structure": [name for name, hits in signals.items() if hits],
        "strengths": strengths or ["视频文件和基础媒体信息可正常解析。"],
        "issues": issues or ["基础规则未发现明显结构性问题，仍建议结合真实完播和互动数据复核。"],
        "recommendations": recommendations,
        "content_signals": signals,
        "visual_analysis": visual,
        "executive_decision": {
            "objective": "提升视频信息传达效率和观看完成度",
            "target_audience": "根据视频内容进一步确认目标观众",
            "core_value": visual.get("summary") or "视频现有核心内容",
            "biggest_bottleneck": issues[0] if issues else "需要结合真实数据确认主要瓶颈",
            "recommended_strategy": recommendations[0] if recommendations else "优先优化开场和结构",
        },
        "process_map": [],
        "priority_actions": [
            {
                "priority": f"P{min(index, 2)}",
                "timestamp": "全片",
                "action": item,
                "reason": "来自基础规则分析",
                "owner": "编导/剪辑",
                "effort": "待评估",
                "acceptance": "完成后人工复核信息是否更清晰",
            }
            for index, item in enumerate(recommendations[:6])
        ],
        "execution_plan": [],
        "rewrite_blueprint": {
            "opening": hook_text or "重新设计前3秒核心承诺",
            "structure": "钩子 → 核心价值 → 证据/演示 → 总结 → CTA",
            "cta": "设置单一、明确、可执行的行动指令",
        },
        "acceptance_criteria": [],
        "release_flow": [],
        "schedule": [],
        "version_plan": {},
        "first_tasks": [item for item in recommendations[:5]],
    }


def analyze_report_with_qwen(
    metadata: dict[str, Any],
    transcript: dict[str, Any],
    metrics: dict[str, Any],
    visual: dict[str, Any],
    fallback: dict[str, Any],
) -> dict[str, Any]:
    import dashscope
    from dashscope import Generation
    from live_clip_agent.dashscope_runtime import dashscope_request_options
    from live_clip_agent.model_runtime import role_model

    dashscope.api_key = os.environ.get("DASHSCOPE_API_KEY", "")
    transcript_text = transcript.get("text") or ""
    if len(transcript_text) > 16000:
        transcript_text = transcript_text[:16000] + "……（转写过长，已截断）"
    source = {
        "metadata": metadata,
        "metrics": metrics,
        "transcript": transcript_text,
        "sentences": (transcript.get("sentences") or [])[:200],
        "transcript_windows": build_transcript_windows(transcript),
        "visual": visual,
        "rule_analysis": fallback,
    }
    prompt = f"""你是一名资深视频内容策略师和执行制片。请基于下面的实际视频分析数据，生成一份可以直接交给编导、剪辑和运营执行的结构化方案。
禁止虚构播放量、完播率、点赞、评论、转化或账号信息；没有的数据必须明确说无法判断。
不要只给抽象评价。所有改动建议尽量绑定时间段、负责人、工作量和可验证的验收标准。
这是长视频还是短视频必须根据实际时长和内容判断，不要把短视频的3-8秒切镜规则机械套给40分钟长视频。
严禁虚构品牌网址、二维码去向、LOGO、素材文件、产品功能、术语正确拼写或实际运营资源。来源不确定时写“待确认”，新增项写“可选实验/需提供素材”。
不要给没有来源的像素尺寸、具体URL、具体二维码地址。不要把ASR识别结果擅自改成另一个专有名词。
process_map 中每项的 action 所引用时间必须落在该项 start-end 范围内，所有阶段按时间连续覆盖全片。
所有面向人的字段使用中文，原视频中的英文产品名或技术名词可以保留。
process_map 必须覆盖全片主要阶段，并让读者一眼看懂视频从开始到结束讲了什么、每段的作用和应该怎么改。

输入数据：
{json.dumps(source, ensure_ascii=False)}

只输出一个 JSON 对象，必须包含以下字段：
- mode: 固定为"AI综合分析"
- summary: 2到4句总结
- video_type: 视频类型
- scores: 对象，包含 overall、hook、content、visual、pacing、conversion，均为0到100整数
- hook_analysis: 前3秒分析字符串
- content_structure: 字符串数组，按出现顺序概括内容结构
- strengths: 字符串数组，最多5项
- issues: 字符串数组，最多5项
- recommendations: 字符串数组，必须具体可执行，最多8项
- content_signals: 对象
- visual_analysis: 对象
- executive_decision: 对象，包含 objective(视频目标)、target_audience(目标观众)、core_value(核心价值)、biggest_bottleneck(最大瓶颈)、recommended_strategy(总策略)
- process_map: 数组，覆盖全片主要阶段，每项包含 start(秒数)、end(秒数)、phase(阶段名)、purpose(本段作用)、content(本段讲什么)、viewer_takeaway(观众获得什么)、issue(当前问题)、action(具体改法)
- priority_actions: 数组，按优先级排序，每项包含 priority(P0/P1/P2)、timestamp(时间范围)、action(动作)、reason(基于什么证据)、owner(编导/剪辑/运营/出镜人)、effort(小/中/大)、acceptance(可验证验收标准)、dependency(依赖，没有则为空字符串)
- execution_plan: 数组，按执行顺序排列，每项包含 step(序号)、stage(阶段)、tasks(任务数组)、deliverable(交付物)、acceptance(验收标准)
- rewrite_blueprint: 对象，包含 opening(建议开场文案)、structure(建议的新结构)、visual_plan(画面策略)、pacing_rule(节奏规则)、cta(建议结尾行动引导)
- acceptance_criteria: 数组，最多10项，每项包含 category(验收类别)、criterion(验收项)、target(必须达到的目标)、evidence(如何证明)
- release_flow: 字符串数组，8到12步，描述从锁定修改范围到正式发布归档的完整流程
- schedule: 数组，最多6项，每项包含 period(周期，如第1天/第1阶段)、work(工作内容)、deliverable(成果)、owner(负责人)
- version_plan: 对象，包含 naming(版本命名规则)、baseline(基线版本)、review(审片版本)、final(正式版本)、iteration(发布后如何结合数据迭代)
- first_tasks: 字符串数组，严格输出最先执行的5个任务，必须从P0和前置依赖中选取
只输出 JSON，不要输出 Markdown。"""
    response = Generation.call(
        model=role_model("quality_review", "qwen-plus"),
        messages=[{"role": "user", "content": prompt}],
        result_format="message",
        **dashscope_request_options(),
        max_tokens=8000,
    )
    result = extract_json_object(response_text(response))
    result["mode"] = "AI综合分析"
    normalized = normalize_analysis(result, fallback)
    return sanitize_execution_analysis(
        normalized,
        float(metadata.get("duration_seconds") or 0),
        transcript.get("text") or "",
    )


def format_seconds(seconds: float | int | None) -> str:
    value = max(0, float(seconds or 0))
    minutes = int(value // 60)
    remainder = value - minutes * 60
    return f"{minutes:02d}:{remainder:05.2f}"


def md_escape(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def video_path_stem(filename: str) -> str:
    stem = Path(filename).stem.strip()
    return re.sub(r'[\\/:*?"<>|]+', "_", stem) or "视频"


def list_section(items: list[Any] | None, empty_text: str = "暂无") -> str:
    if not items:
        return f"- {empty_text}"
    return "\n".join(f"- {item}" for item in items)


def score_decision(value: Any) -> str:
    try:
        score = float(value)
    except (TypeError, ValueError):
        return "未评估"
    if score >= 80:
        return "保持并放大"
    if score >= 65:
        return "可用，继续优化"
    return "优先整改"


def render_process_map(items: list[dict[str, Any]]) -> str:
    if not items:
        return "| - | 暂无流程拆解 | - | - | - |"
    rows = []
    for item in items:
        start = item.get("start", 0)
        end = item.get("end", start)
        time_range = f"{format_seconds(start)}-{format_seconds(end)}"
        phase = md_escape(item.get("phase", "未命名阶段"))
        purpose = md_escape(item.get("purpose", ""))
        content = md_escape(item.get("content", ""))
        takeaway = md_escape(item.get("viewer_takeaway", ""))
        issue = md_escape(item.get("issue", ""))
        action = md_escape(item.get("action", ""))
        rows.append(
            f"| {time_range} | **{phase}**<br>{purpose} | {content} | {takeaway} | "
            f"**问题：** {issue}<br>**动作：** {action} |"
        )
    return "\n".join(rows)


def render_priority_actions(items: list[dict[str, Any]]) -> str:
    if not items:
        return "| - | - | 暂无明确行动 | - | - | - | - | - |"
    priority_order = {"P0": 0, "P1": 1, "P2": 2}
    ordered = sorted(items, key=lambda item: priority_order.get(str(item.get("priority")), 9))
    rows = []
    for item in ordered:
        rows.append(
            "| {priority} | {timestamp} | {action} | {reason} | {owner} | {effort} | {dependency} | {acceptance} |".format(
                priority=md_escape(item.get("priority", "P2")),
                timestamp=md_escape(item.get("timestamp", "全片")),
                action=md_escape(item.get("action", "")),
                reason=md_escape(item.get("reason", "")),
                owner=md_escape(item.get("owner", "待指定")),
                effort=md_escape(item.get("effort", "待评估")),
                dependency=md_escape(item.get("dependency", "无")),
                acceptance=md_escape(item.get("acceptance", "")),
            )
        )
    return "\n".join(rows)


def render_execution_plan(items: list[dict[str, Any]]) -> str:
    if not items:
        return "- 暂无分阶段执行计划，请先完成 P0 行动。"
    sections = []
    for index, item in enumerate(items, start=1):
        step = item.get("step", index)
        stage = item.get("stage", f"阶段 {step}")
        tasks = item.get("tasks") if isinstance(item.get("tasks"), list) else []
        task_lines = "\n".join(f"- [ ] {task}" for task in tasks) or "- [ ] 明确本阶段任务"
        sections.append(
            f"### 第 {step} 步：{stage}\n\n"
            f"{task_lines}\n\n"
            f"**交付物：** {item.get('deliverable', '待明确')}  \n"
            f"**验收标准：** {item.get('acceptance', '待明确')}"
        )
    return "\n\n".join(sections)


def render_acceptance_criteria(items: list[dict[str, Any]], scores: dict[str, Any]) -> str:
    rows = []
    for item in items:
        rows.append(
            "| {category} | {criterion} | {target} | {evidence} |".format(
                category=md_escape(item.get("category", "内容")),
                criterion=md_escape(item.get("criterion", "")),
                target=md_escape(item.get("target", "")),
                evidence=md_escape(item.get("evidence", "")),
            )
        )
    if not rows:
        rows = [
            "| 内容结构 | 章节主线 | 各章节目标明确、无明显重复 | 编导逐章审片记录 |",
            "| 开场 | 核心承诺 | 前30秒说清视频价值和观看理由 | 对照开场脚本人工验收 |",
            "| 视觉 | 关键术语 | 首次出现时有字幕或画面解释 | 逐项检查术语清单 |",
            "| 节奏 | 画面变化 | 随信息节点变化，不出现长时间无信息变化 | 时间线抽查 |",
            "| 发布 | 文件可用 | 画面、声音、字幕无明显错误 | 全片播放检查 |",
        ]
    score_targets = []
    for key, label in (("hook", "开场钩子"), ("content", "内容信息"), ("visual", "视觉呈现"), ("pacing", "观看节奏"), ("conversion", "行动引导")):
        value = scores.get(key)
        if value is not None:
            score_targets.append(f"{label}基线 {value} 分")
    if score_targets:
        rows.append(f"| 分析基线 | 当前评分 | {'；'.join(score_targets)} | 新版完成后使用同一脚本复测 |")
    return "\n".join(rows)


def render_schedule(items: list[dict[str, Any]]) -> str:
    if not items:
        return "| 第1阶段 | 锁定脚本和P0修改项 | 修改清单与新版脚本 | 编导 |\n| 第2阶段 | 完成剪辑与视觉增强 | 粗剪版 | 剪辑 |\n| 第3阶段 | 审片、修复与发布检查 | 正式交付版 | 编导/运营 |"
    rows = []
    for item in items:
        rows.append(
            "| {period} | {work} | {deliverable} | {owner} |".format(
                period=md_escape(item.get("period", "待排期")),
                work=md_escape(item.get("work", "")),
                deliverable=md_escape(item.get("deliverable", "")),
                owner=md_escape(item.get("owner", "待指定")),
            )
        )
    return "\n".join(rows)


def render_release_flow(items: list[Any]) -> str:
    steps = [str(item).strip() for item in items if str(item).strip()]
    if not steps:
        steps = [
            "锁定原视频和分析报告版本",
            "确认P0/P1/P2修改范围",
            "完成新版脚本和素材准备",
            "输出粗剪版",
            "执行内容、字幕、画面和声音检查",
            "修复问题并输出终审版",
            "按发布平台导出正式文件",
            "归档源文件、成片、报告和验收记录",
        ]
    return "\n→ ".join(steps)


def render_markdown(report: dict[str, Any]) -> str:
    metadata = report["metadata"]
    metrics = report["metrics"]
    analysis = report["analysis"]
    transcript = report.get("transcript", {})
    scores = analysis.get("scores", {})
    visual = analysis.get("visual_analysis") or report.get("visual_analysis") or {}
    decision = analysis.get("executive_decision") or {}
    blueprint = analysis.get("rewrite_blueprint") or {}

    score_rows = []
    labels = {
        "overall": "综合",
        "hook": "前3秒钩子",
        "content": "内容信息",
        "visual": "视觉呈现",
        "pacing": "剪辑节奏",
        "conversion": "转化引导",
    }
    for key, label in labels.items():
        value = scores.get(key, "未评估")
        score_rows.append(f"| {label} | {value} | {score_decision(value)} |")

    timeline_rows = []
    for item in visual.get("timeline", [])[:20]:
        timeline_rows.append(
            f"| {format_seconds(item.get('timestamp'))} | {md_escape(item.get('description', ''))} |"
        )
    if not timeline_rows:
        for sentence in (transcript.get("sentences") or [])[:20]:
            timeline_rows.append(
                f"| {format_seconds(sentence.get('start'))} | {md_escape(sentence.get('text', ''))} |"
            )

    transcript_rows = []
    for sentence in (transcript.get("sentences") or []):
        transcript_rows.append(
            f"| {format_seconds(sentence.get('start'))}-{format_seconds(sentence.get('end'))} | "
            f"{md_escape(sentence.get('text', ''))} |"
        )
    if not transcript_rows:
        transcript_rows.append("| - | 未生成语音转写 |")

    warnings = report.get("warnings") or []
    warning_block = ""
    if warnings:
        warning_block = "\n## 运行说明\n\n" + list_section(warnings) + "\n"

    generated_at = report.get("generated_at", "")
    process_map = render_process_map(analysis.get("process_map") or [])
    priority_actions = render_priority_actions(analysis.get("priority_actions") or [])
    execution_plan = render_execution_plan(analysis.get("execution_plan") or [])
    structure_value = blueprint.get("structure", "待设计")
    if isinstance(structure_value, list):
        structure_value = " → ".join(str(item) for item in structure_value)
    transcript_detail = (
        f"<details>\n<summary>展开完整口播转写（{len(transcript.get('sentences') or [])} 句）</summary>\n\n"
        f"| 时间 | 文本 |\n|---|---|\n{chr(10).join(transcript_rows)}\n\n</details>"
    )

    acceptance_rows = render_acceptance_criteria(analysis.get("acceptance_criteria") or [], scores)
    release_flow = render_release_flow(analysis.get("release_flow") or [])
    schedule_rows = render_schedule(analysis.get("schedule") or [])
    version_plan = analysis.get("version_plan") or {}
    first_tasks = (analysis.get("first_tasks") or [])[:5]
    if not first_tasks:
        first_tasks = [item.get("action", "") for item in (analysis.get("priority_actions") or [])[:5]]

    return f"""# {metadata['filename']} 视频优化交付落地计划

原始视频：{metadata['filename']}  
计划生成时间：{generated_at}  
分析模式：{analysis.get('mode', '未知')}

## 一、交付目标

{analysis.get('summary', '暂无综合结论')}

将当前视频优化成一份结构清楚、观看路径明确、关键概念易理解、可直接发布并能持续复盘迭代的正式版本。

最终观众观看流程：

明确开场承诺
→ 理解核心方法
→ 跟随完整流程
→ 看到真实操作与结果
→ 获得总结和下一步行动

运行目标：

- 视频目标：{md_escape(decision.get('objective', '待明确'))}
- 目标观众：{md_escape(decision.get('target_audience', '待明确'))}
- 核心价值：{md_escape(decision.get('core_value', '待明确'))}
- 最大瓶颈：{md_escape(decision.get('biggest_bottleneck', '待明确'))}
- 总体策略：{md_escape(decision.get('recommended_strategy', '待明确'))}

## 二、最终交付内容

```text
{video_path_stem(metadata['filename'])}_视频优化交付包/
├─ {video_path_stem(metadata['filename'])}_正式发布版.mp4
├─ {video_path_stem(metadata['filename'])}_审片版.mp4
├─ 新版脚本与章节时间线.md
├─ 修改清单与验收记录.xlsx
├─ 发布文案与封面要求.txt
├─ 视频分析报告.md
└─ 视频分析报告.json
```

其中正式发布版应达到：

- 内容主线完整，章节边界清楚；
- 关键术语首次出现时有解释；
- 画面变化跟随信息节点，不机械快切；
- 字幕、声音和画面无明显错误；
- 外部链接、二维码和品牌素材只在运营明确提供后使用；
- 报告中的P0修改项全部完成并验收。

## 三、分析与改造方案

| 模块 | 当前基线 | 改造方向 |
|---|---|---|
| 视频类型 | {md_escape(analysis.get('video_type', '未识别'))} | 保留内容深度，提升章节导航和观看效率 |
| 开场 | {scores.get('hook', '未评估')}分 | {md_escape(blueprint.get('opening', '重写核心承诺'))} |
| 内容 | {scores.get('content', '未评估')}分 | {md_escape(structure_value)} |
| 视觉 | {scores.get('visual', '未评估')}分 | {md_escape(blueprint.get('visual_plan', '按信息节点优化画面'))} |
| 节奏 | {scores.get('pacing', '未评估')}分 | {md_escape(blueprint.get('pacing_rule', '按章节调整节奏'))} |
| 行动引导 | {scores.get('conversion', '未评估')}分 | {md_escape(blueprint.get('cta', '保留单一明确行动'))} |

分析处理链路：

读取视频元数据
→ GPU语音转写
→ 按时间窗整理口播
→ 均匀抽帧分析画面
→ 拆解全片流程
→ 识别问题和优先级
→ 生成改版方案
→ 建立验收和发布计划

### 全片内容流程

下表用于编导和剪辑理解全片，不要求机械照抄动作建议；所有新增素材需先确认来源。

| 时间 | 阶段与作用 | 当前内容 | 观众收获 | 问题与改法 |
|---|---|---|---|---|
{process_map}

## 四、实施阶段

{execution_plan}

### 优先级修改清单

| 优先级 | 时间范围 | 具体动作 | 依据 | 负责人 | 工作量 | 依赖 | 验收标准 |
|---|---|---|---|---|---|---|---|
{priority_actions}

## 五、内容与质量验收

| 验收类别 | 验收项 | 必须达到的目标 | 验收证据 |
|---|---|---|---|
{acceptance_rows}

质量分级：

- 必须完成：P0动作、术语校对、画面声音字幕无明显错误、正式文件可播放；
- 基本完成：P1动作、章节导航、重点画面解释、发布文案；
- 可后续优化：P2实验、外部引流素材、复杂动画和更精细视觉包装。

## 六、发布与观看场景验收矩阵

| 场景 | 必测内容 | 要求 |
|---|---|---|
| Windows电脑 | 画面、声音、字幕、时间轴 | 必测 |
| 手机竖屏观看 | 字幕可读性、画面主体、封面显示 | 必测 |
| 抖音发布前预览 | 时长、封面、标题、安全区 | 目标平台为抖音时必测 |
| 微信/网盘转发 | 文件能否正常播放、文件大小 | 建议测试 |
| 耳机与外放 | 人声清晰、音量稳定、无爆音 | 必测 |
| 弱网或本地缓存播放 | 首屏加载与拖动播放 | 建议测试 |

测试场景：

- 从头完整播放；
- 随机抽查每个流程阶段；
- 检查字幕错字和专有名词；
- 检查画中画、标注和动画时序；
- 检查封面、标题和行动引导；
- 检查可选外部素材是否已经获得运营确认。

## 七、业务与传播验收标准

当前视频基线：

| 项目 | 数值 |
|---|---|
| 时长 | {format_seconds(metadata.get('duration_seconds'))} |
| 分辨率 | {metadata.get('resolution')} |
| 画面方向 | {metadata.get('orientation')} |
| 帧率 | {metadata.get('fps')} fps |
| 视频编码 | {metadata.get('video_codec')} |
| 音频编码 | {metadata.get('audio_codec')} |
| 文件大小 | {metadata.get('size_mb')} MB |
| 估算镜头数 | {metrics.get('estimated_shot_count')} |
| 平均镜头时长 | {metrics.get('average_shot_seconds')} 秒 |
| 静音占比 | {float(metrics.get('silence_ratio') or 0) * 100:.1f}% |
| 口播字速 | {metrics.get('characters_per_second')} 字/秒 |

必须达到：

- P0遗漏项 = 0；
- 未确认外部链接或二维码直接进入成片 = 0；
- 明显字幕错字和术语错误 = 0；
- 画面、声音、字幕不同步问题 = 0；
- 无法正常播放的正式交付文件 = 0；
- 未捕获的报告生成错误 = 0。

发布后的播放量、平均观看时长、完播率、点赞、收藏、评论和转化数据由运营回填，用于下一版本复盘，当前报告不虚构这些指标。

## 八、正式交付流程

{release_flow}

## 九、版本与迭代机制

- 版本命名：{md_escape(version_plan.get('naming', '视频名_主版本.修改版本.修复版本'))}
- 分析基线：{md_escape(version_plan.get('baseline', 'V0_原始版'))}
- 审片版本：{md_escape(version_plan.get('review', 'V1_审片版'))}
- 正式版本：{md_escape(version_plan.get('final', 'V1.0_正式发布版'))}
- 数据迭代：{md_escape(version_plan.get('iteration', '发布后回填平台数据，再生成下一轮优化计划'))}

不要直接覆盖唯一原文件。每轮应保留原视频、审片版、正式版、修改清单和验收记录。

## 十、建议排期

| 周期 | 内容 | 成果 | 负责人 |
|---|---|---|---|
{schedule_rows}

## 十一、人员与素材要求

最低配置：

- 1名熟悉内容结构的编导；
- 1名能执行字幕、画中画和基础动画的剪辑；
- 1名负责封面、文案和发布数据回填的运营；
- 原始视频、可编辑工程或可替换素材；
- 专有名词正确写法确认表；
- 如使用品牌LOGO、二维码或外部链接，必须由运营提供并确认有效性。

## 十二、最先执行的五个任务

{list_section(first_tasks, '先确认P0修改项')}

完成这五项后，再开始大规模视觉包装。项目成败的关键是先确保内容主线、术语、开场承诺和P0修改全部正确，而不是先堆叠动画效果。

## 附录A：关键诊断依据

### 前3秒钩子

{analysis.get('hook_analysis', '未生成钩子分析')}

### 现有优势

{list_section(analysis.get('strengths'))}

### 风险与问题

{list_section(analysis.get('issues'))}

### 抽帧证据时间线

| 时间 | 内容 |
|---|---|
{chr(10).join(timeline_rows) if timeline_rows else '| - | 暂无 |'}

## 附录B：完整口播转写

{transcript_detail}
{warning_block}
## 数据边界

本计划只分析视频文件本身，不包含平台后台的真实播放量、完播率、点赞、评论、收藏、转发或成交数据。发布后必须由运营补充真实数据再决定下一轮修改。
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="分析本地视频并生成视频分析报告")
    parser.add_argument("video", help="本地视频文件路径")
    parser.add_argument("--output-dir", help="报告输出目录；默认在视频同级目录创建")
    parser.add_argument("--frame-count", type=int, default=8, choices=range(4, 17), help="均匀抽帧数量")
    parser.add_argument("--no-api", action="store_true", help="不调用千问，仅生成本地基础分析")
    parser.add_argument("--skip-asr", action="store_true", help="跳过语音转写")
    parser.add_argument(
        "--asr-device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="ASR 设备；auto 优先使用 CTranslate2 CUDA",
    )
    parser.add_argument(
        "--asr-speed",
        choices=["fast", "balanced", "accurate"],
        default="balanced",
        help="ASR 速度档位；长视频推荐 balanced 或 fast",
    )
    parser.add_argument(
        "--allow-model-download",
        action="store_true",
        help="本地无 Faster-Whisper large-v3 时允许自动下载模型",
    )
    parser.add_argument("--keep-audio", action="store_true", help="在输出目录保留分析用音频")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    video_path = Path(args.video).expanduser().resolve()
    if not video_path.is_file():
        print(f"视频文件不存在：{video_path}", file=sys.stderr)
        return 2
    if video_path.suffix.lower() not in VIDEO_EXTENSIONS:
        print(f"不支持的视频格式：{video_path.suffix}", file=sys.stderr)
        return 2

    try:
        ensure_command("ffmpeg")
        ensure_command("ffprobe")
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 2

    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else video_path.parent / f"{video_path.stem}_分析报告"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    frame_dir = output_dir / "抽帧"
    warnings: list[str] = []

    print("[1/6] 读取视频信息")
    try:
        metadata = probe_video(video_path)
    except Exception as exc:
        print(f"读取视频失败：{exc}", file=sys.stderr)
        return 1

    print("[2/6] 分析镜头与声音节奏")
    scene_changes = detect_scene_changes(video_path)
    silence = analyze_silence(video_path, metadata["duration_seconds"]) if metadata["has_audio"] else {
        "intervals": [],
        "silence_seconds": 0,
        "silence_ratio": 0,
    }

    transcript: dict[str, Any] = {"text": "", "sentences": [], "words": []}
    audio_path = output_dir / "分析音频.mp3"
    if args.skip_asr:
        warnings.append("已按参数跳过语音转写，内容分析主要基于画面和媒体指标。")
    elif not metadata["has_audio"]:
        warnings.append("视频没有音轨，未执行语音转写。")
    else:
        print("[3/6] 语音转写")
        if extract_audio(video_path, audio_path):
            try:
                transcript = transcribe_audio(
                    audio_path,
                    args.allow_model_download,
                    args.asr_device,
                    args.asr_speed,
                )
            except Exception as exc:
                warnings.append(f"语音转写失败，报告已降级：{exc}")
        else:
            warnings.append("无法提取分析音频，未执行语音转写。")

    print("[4/6] 抽取代表画面")
    frames = extract_sample_frames(
        video_path,
        float(metadata["duration_seconds"]),
        frame_dir,
        args.frame_count,
    )
    if not frames:
        warnings.append("没有成功抽取代表画面，视觉分析不可用。")

    api_enabled = not args.no_api and bool(os.environ.get("DASHSCOPE_API_KEY"))
    if not args.no_api and not api_enabled:
        warnings.append("未设置 DASHSCOPE_API_KEY，已使用基础规则分析。")

    visual: dict[str, Any] = {}
    if api_enabled and frames:
        print("[5/6] 千问视觉分析")
        try:
            visual = analyze_frames_with_qwen(frames)
        except Exception as exc:
            warnings.append(f"千问视觉分析失败，已降级：{exc}")

    metrics = calculate_metrics(metadata, transcript, scene_changes, silence)
    fallback = build_fallback_analysis(metadata, transcript, metrics, visual)
    analysis = fallback
    if api_enabled:
        print("[6/6] 生成综合分析结论")
        try:
            analysis = analyze_report_with_qwen(metadata, transcript, metrics, visual, fallback)
        except Exception as exc:
            warnings.append(f"千问综合分析失败，已使用基础规则报告：{exc}")

    report = {
        "schema_version": 1,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "metadata": metadata,
        "metrics": metrics,
        "transcript": transcript,
        "visual_analysis": visual,
        "analysis": analysis,
        "sample_frames": frames,
        "warnings": warnings,
    }
    json_path = output_dir / "视频分析报告.json"
    markdown_path = output_dir / "视频分析报告.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown_path.write_text(render_markdown(report), encoding="utf-8")

    if audio_path.exists() and not args.keep_audio:
        audio_path.unlink()

    print(f"\n分析完成：\n  Markdown：{markdown_path}\n  JSON：{json_path}")
    if warnings:
        print("\n运行提醒：")
        for warning in warnings:
            print(f"  - {warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
