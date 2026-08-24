"""Multimodal final review for ranked candidate clips.

This stage is advisory to the human reviewer. The model never edits
timestamps or invents subtitle text; it only evaluates supplied evidence.
"""

from __future__ import annotations

import base64
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any


def review_candidates_multimodal(
    candidates: list[dict[str, Any]],
    video: str | Path | None,
    work_dir: str | Path,
    human_history: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Attach a frame-and-transcript review to each ranked candidate.

    Missing credentials, unsupported providers, frame extraction failures, or
    invalid model output remain visible as ``unavailable`` and never silently
    become an approval.
    """
    if not candidates or video is None:
        return candidates
    # The desktop client stores provider keys in Windows Credential Manager;
    # environment variables remain supported for CLI and unattended runs.
    try:
        from .credentials import get_secret

        api_key = os.environ.get("DASHSCOPE_API_KEY") or get_secret(
            "dashscope", "DASHSCOPE_API_KEY"
        )
    except Exception:
        api_key = os.environ.get("DASHSCOPE_API_KEY", "")
    if not api_key:
        return [{**item, "multimodal_review": _unavailable("missing_dashscope_api_key")} for item in candidates]
    try:
        from .model_runtime import role_model, role_spec

        spec = role_spec("quality_review")
        if str(spec.get("provider", "dashscope")) != "dashscope":
            return [{**item, "multimodal_review": _unavailable("quality_review_provider_not_dashscope")} for item in candidates]
        model = role_model("quality_review", "qwen3-vl-flash")
    except Exception as exc:
        return [{**item, "multimodal_review": _unavailable(f"model_route_error:{type(exc).__name__}")} for item in candidates]

    try:
        from dashscope import MultiModalConversation
        from .dashscope_runtime import dashscope_request_options
    except Exception as exc:
        return [{**item, "multimodal_review": _unavailable(f"dashscope_unavailable:{type(exc).__name__}")} for item in candidates]

    source = Path(video).expanduser().resolve()
    if not source.is_file():
        return [{**item, "multimodal_review": _unavailable("video_not_found")} for item in candidates]
    target = Path(work_dir) / "multimodal_review"
    target.mkdir(parents=True, exist_ok=True)
    try:
        limit = max(1, min(20, int(os.environ.get("LIVE_CLIP_MULTIMODAL_REVIEW_MAX_CANDIDATES", "10"))))
    except ValueError:
        limit = 10
    output = list(candidates)
    for index, candidate in enumerate(output):
        if index >= limit:
            candidate["multimodal_review"] = _unavailable("candidate_review_budget_exhausted")
            continue
        frames = _extract_frames(source, candidate, target / _safe_name(str(candidate.get("candidate_id") or index)))
        if not frames:
            candidate["multimodal_review"] = _unavailable("frame_extraction_failed")
            continue
        review = _call_review(
            MultiModalConversation,
            dashscope_request_options,
            api_key,
            model,
            frames,
            candidate,
            human_history or {},
        )
        candidate["multimodal_review"] = review
        _merge_into_auto_review(candidate, review)
    return output


def _extract_frames(source: Path, candidate: dict[str, Any], directory: Path) -> list[Path]:
    start = max(0, int(candidate.get("start_ms", 0)))
    end = max(start + 1, int(candidate.get("end_ms", start + 1)))
    try:
        count = max(2, min(6, int(os.environ.get("LIVE_CLIP_MULTIMODAL_REVIEW_FRAMES", "4"))))
    except ValueError:
        count = 4
    timestamps = sorted({start + round((end - start) * i / max(1, count - 1)) for i in range(count)})
    directory.mkdir(parents=True, exist_ok=True)
    frames: list[Path] = []
    for timestamp in timestamps:
        output = directory / f"frame_{timestamp:012d}.jpg"
        result = subprocess.run(
            ["ffmpeg", "-y", "-ss", f"{timestamp / 1000:.3f}", "-i", str(source),
             "-frames:v", "1", "-q:v", "4", "-loglevel", "error", str(output)],
            capture_output=True,
            check=False,
        )
        if result.returncode == 0 and output.is_file() and output.stat().st_size > 0:
            frames.append(output)
    return frames


def _call_review(
    client: Any,
    request_options: Any,
    api_key: str,
    model: str,
    frames: list[Path],
    candidate: dict[str, Any],
    history: dict[str, Any],
) -> dict[str, Any]:
    content: list[dict[str, str]] = []
    for frame in frames:
        encoded = base64.b64encode(frame.read_bytes()).decode("ascii")
        content.append({"image": f"data:image/jpeg;base64,{encoded}"})
    prompt = (
        "你是短视频候选片段的多模态复核器。请同时检查画面、字幕和人工审核历史。"
        "只能输出 JSON，不得修改时间戳，不得补写视频中没有的事实。"
        "decision 只能是 approve、reject、needs_human_review；confidence 为 0 到 1；"
        "reasons 必须是数组，优先只使用以下稳定代码：subtitle_incorrect、asr_incorrect、"
        "audio_transcript_mismatch、audio_unintelligible、filler_or_irrelevant_speech、"
        "semantic_incomplete、hook_invalid、visual_mismatch、product_identity_uncertain。"
        "音频必须单独审核：闲聊、招呼、口头禅、语义残句、明显错转写不能因为画面好看而通过。"
        "如果候选标为 hook，还必须判断它能否脱离上下文独立作为成片开头，并且与商品卖点有关；"
        "否则返回 hook_invalid。evidence 必须说明音频、画面或字幕依据。\n"
        f"候选字幕：{candidate.get('text', '')}\n"
        f"候选时间：{candidate.get('start_ms', 0)}-{candidate.get('end_ms', 0)} ms\n"
        f"候选结构：{json.dumps(candidate.get('structure', []), ensure_ascii=False)}\n"
        f"已有视觉证据：{json.dumps(candidate.get('visual_events', []), ensure_ascii=False)[:5000]}\n"
        f"人工历史：{json.dumps(history, ensure_ascii=False)[:6000]}\n"
        '输出格式：{"decision":"approve","confidence":0.0,"reasons":[],"evidence":[]}'
    )
    # This request contains frames and transcript text only; it does not
    # contain an audible clip. Audio/ASR suspicions must remain review signals
    # until a human hears the source audio.
    prompt += (
        "\nSystem constraint: audio_evidence_available=false. "
        "Use needs_human_review, not reject, for ASR/audio/subtitle uncertainty "
        "that cannot be verified from the supplied frames."
    )
    content.append({"text": prompt})
    try:
        response = client.call(
            api_key=api_key,
            model=model,
            messages=[{"role": "user", "content": content}],
            result_format="message",
            temperature=0.0,
            **request_options(),
        )
        if getattr(response, "status_code", 500) != 200:
            return _unavailable(f"provider_status:{getattr(response, 'status_code', 'unknown')}")
        raw = response.output.choices[0].message.content
        text = raw[0].get("text", "") if isinstance(raw, list) else str(raw)
        match = re.search(r"\{[\s\S]*\}", text)
        parsed = json.loads(match.group(0) if match else text)
        decision = str(parsed.get("decision", "needs_human_review"))
        if decision not in {"approve", "reject", "needs_human_review"}:
            decision = "needs_human_review"
        confidence = max(0.0, min(1.0, float(parsed.get("confidence", 0.0))))
        return {
            "status": "reviewed",
            "decision": decision,
            "confidence": round(confidence, 4),
            "audio_evidence_available": False,
            "reasons": [str(item) for item in (parsed.get("reasons") or [])][:10],
            "evidence": [str(item) for item in (parsed.get("evidence") or [])][:10],
            "model": model,
            "frame_count": len(frames),
        }
    except Exception as exc:
        return _unavailable(f"review_call_failed:{type(exc).__name__}")


def _merge_into_auto_review(candidate: dict[str, Any], review: dict[str, Any]) -> None:
    auto = dict(candidate.get("auto_review") or {})
    if review.get("status") != "reviewed":
        auto.setdefault("reasons", []).append("multimodal_review_unavailable")
        auto["status"] = "needs_review"
    elif review.get("decision") == "reject":
        # Human review remains authoritative. A multimodal rejection is an
        # auditable recommendation and never removes a candidate by itself.
        auto["status"] = "needs_review"
        auto["reasons"] = sorted(set([*(auto.get("reasons") or []), "multimodal_rejected", *(review.get("reasons") or [])]))
    elif review.get("decision") == "needs_human_review" or float(review.get("confidence", 0.0)) < 0.75:
        auto["status"] = "needs_review"
        auto["reasons"] = sorted(set([*(auto.get("reasons") or []), "multimodal_needs_human_review", *(review.get("reasons") or [])]))
    auto["multimodal"] = review
    candidate["auto_review"] = auto


def _unavailable(reason: str) -> dict[str, Any]:
    return {"status": "unavailable", "decision": "needs_human_review", "confidence": 0.0, "reasons": [reason], "evidence": []}


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)[:100] or "candidate"
