"""剪映自动剪辑 12 步统一入口。"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from live_clip_agent.contracts import ContractError, load_skill
from jianying_compat import (
    discover_jianying,
    draft_storage_format,
    read_draft_meta,
    sync_draft_index,
)


ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent)).resolve()
DRAFT_ROOT = Path(
    os.environ.get(
        "JIANYING_DRAFT_ROOT",
        Path.home() / "AppData/Local/JianyingPro/User Data/Projects/com.lveditor.draft",
    )
)


@dataclass(frozen=True)
class Step:
    number: int
    name: str
    script: str


STEPS = [
    Step(1, "导入视频", "导入视频到剪映.py"),
    Step(2, "分离音频", "步骤2-分离音频.py"),
    Step(3, "ASR 转写、校正与过滤", "步骤3-ASR转写.py"),
    Step(4, "切割排序", "步骤4-切割排序.py"),
    Step(5, "淡入淡出", "步骤5-淡入淡出.py"),
    Step(6, "画面匹配", "步骤6-画面匹配.py"),
    Step(7, "生成字幕", "步骤7-生成字幕.py"),
    Step(8, "转场特效", "步骤8-转场特效.py"),
    # Flower/SFX may add text materials; apply subtitle styling after it so
    # the final draft cannot lose highlighted captions.
    Step(9, "花字和音效", "步骤9-花字音效.py"),
    Step(10, "添加 BGM", "步骤10-添加BGM.py"),
    Step(11, "水印", "步骤11-添加水印.py"),
    Step(12, "字体样式", "步骤12-字体样式.py"),
]

# Step 3 only reads the extracted audio and writes sidecar ASR artifacts. It
# does not touch Jianying's draft JSON, so it remains safe after Jianying 8.9
# seals the project. All timeline-mutating steps still require plaintext.
READ_ONLY_ANALYSIS_STEPS = frozenset({3})


def module_exists(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def faster_whisper_vad_asset() -> Path | None:
    """Resolve the Silero VAD asset used by Faster-Whisper at runtime."""
    try:
        spec = importlib.util.find_spec("faster_whisper")
        locations = list(spec.submodule_search_locations or []) if spec else []
        for location in locations:
            candidate = Path(location) / "assets" / "silero_vad_v6.onnx"
            if candidate.is_file():
                return candidate
    except (ImportError, OSError, TypeError):
        pass
    try:
        from importlib.resources import files

        resource = files("faster_whisper").joinpath("assets", "silero_vad_v6.onnx")
        try:
            candidate = Path(resource)
        except TypeError:
            return None
        return candidate if candidate.is_file() else None
    except (ImportError, OSError, TypeError):
        return None


def find_jianying() -> Path | None:
    return discover_jianying()


def validate_draft_root() -> str | None:
    """Ensure step 1 can create a fresh Jianying draft.

    The Windows importer builds every required draft file from the source
    video.  A pre-existing draft named ``草稿`` is neither an input nor a
    template, so requiring it prevents the importer from ever running on a
    clean installation.
    """
    probe = DRAFT_ROOT / f".liveclip-write-test-{os.getpid()}"
    try:
        DRAFT_ROOT.mkdir(parents=True, exist_ok=True)
        probe.write_text("ok", encoding="ascii")
        probe.unlink()
    except OSError as exc:
        try:
            probe.unlink(missing_ok=True)
        except OSError:
            pass
        return f"剪映草稿目录不可写：{DRAFT_ROOT}（{exc}）"
    return None


def preflight(require_api: bool = True, skill_path: str | None = None) -> list[str]:
    errors: list[str] = []
    warnings: list[str] = []
    for command in ("ffmpeg", "ffprobe"):
        if shutil.which(command) is None:
            errors.append(f"缺少命令：{command}")
    required_modules = {
        "dashscope": "dashscope",
        "faster_whisper": "faster-whisper",
        "torch": "torch",
    }
    if sys.version_info < (3, 14):
        required_modules["whisperx"] = "whisperx==3.8.6"
    for module, package in required_modules.items():
        if not module_exists(module):
            errors.append(f"缺少 Python 包：{package}")
    if module_exists("faster_whisper") and faster_whisper_vad_asset() is None:
        errors.append(
            "Faster-Whisper VAD 妯″瀷缂哄け锛歵aster_whisper/assets/silero_vad_v6.onnx；"
            "璇峰畨瑁呮垨琛ュ叏鎵撳寘璧勬簮"
        )
    if os.name == "nt":
        try:
            from liveclip_gpu_path_fix import verify_gpu_runtime

            gpu = verify_gpu_runtime()
            print(f"[GPU] {gpu['driver']}；CUDA 12 + cuDNN 9 已就绪")
        except Exception as exc:
            errors.append(f"GPU 转写环境不可用：{exc}")
    for step in STEPS:
        if not (ROOT / step.script).is_file():
            errors.append(f"缺少步骤脚本：{step.script}")
    if not (ROOT / "步骤7_注入字幕.py").is_file():
        errors.append("缺少字幕注入脚本：步骤7_注入字幕.py")
    draft_root_error = validate_draft_root()
    if draft_root_error:
        errors.append(draft_root_error)
    if require_api and not os.environ.get("DASHSCOPE_API_KEY"):
        errors.append("未设置环境变量 DASHSCOPE_API_KEY")
    elif not os.environ.get("DASHSCOPE_API_KEY"):
        warnings.append("尚未设置 DASHSCOPE_API_KEY；正式运行步骤3/4/6时需要配置")
    if find_jianying() is None:
        warnings.append("未找到剪映程序；设置 JIANYING_EXE 后才能自动打开最终草稿")
    if skill_path:
        try:
            load_skill(skill_path)
        except ContractError as exc:
            errors.append(f"Skill 无效：{exc}")
    if sys.version_info >= (3, 14):
        warnings.append(
            "当前 Python 3.14 不在 WhisperX 官方支持范围内；步骤3将使用 Faster-Whisper 兼容路径"
        )
    print("\n=== 环境自检 ===")
    for item in errors:
        print(f"[错误] {item}")
    for item in warnings:
        print(f"[提醒] {item}")
    if not errors:
        print("[通过] 核心运行条件已满足")
    return errors


def list_drafts() -> set[Path]:
    if not DRAFT_ROOT.is_dir():
        return set()
    return {path.resolve() for path in DRAFT_ROOT.iterdir() if path.is_dir()}


def resolve_draft(value: str | None) -> Path | None:
    if not value:
        return None
    candidate = Path(value).expanduser()
    if not candidate.is_dir():
        candidate = DRAFT_ROOT / value
    if not (candidate / "draft_content.json").is_file():
        raise FileNotFoundError(f"无效草稿目录：{candidate}")
    return candidate.resolve()


def newest_created_draft(before: set[Path]) -> Path:
    candidates = list_drafts() - before
    if not candidates:
        raise RuntimeError("步骤1结束后未发现新草稿目录")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def snapshot(draft: Path, step_number: int) -> Path:
    backup_root = draft / "_auto_run_backups"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    target = backup_root / f"before_step_{step_number:02d}_{stamp}"
    target.mkdir(parents=True, exist_ok=False)
    for name in (
        "draft_content.json",
        "draft_info.json",
        "template-2.tmp",
        "step4_segments.json",
        "asr_result.json",
        "asr_result_v2.json",
        "vision_events.json",
        "candidates.json",
        "ranked_candidates.json",
        "hotwords.json",
        "字幕.txt",
    ):
        source = draft / name
        if source.is_file():
            shutil.copy2(source, target / name)
    return target


def validate_draft(draft: Path) -> None:
    storage = draft_storage_format(draft)
    if not storage["legacy_plaintext_writable"]:
        if storage["migrated_89"]:
            if _sealed_mirror_recovery_allowed():
                backup = _recover_legacy_draft_from_mirror(draft)
                print(f"剪映8.9镜像恢复备份：{backup}")
                storage = draft_storage_format(draft)
                if storage["legacy_plaintext_writable"]:
                    validate_draft(draft)
                    return
            raise RuntimeError(
                "该草稿已由剪映 8.9 原生封装，当前流水线的 5.9 明文写入步骤已被门禁阻止，"
                "以免覆盖后出现编辑器白屏"
            )
        raise RuntimeError("草稿不是可写的明文 JSON 格式")
    content: dict | None = None
    for name in ("draft_content.json", "draft_info.json", "template-2.tmp"):
        path = draft / name
        if not path.is_file():
            raise RuntimeError(f"草稿缺少关键文件：{path}")
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
            if name == "draft_content.json":
                content = data
    meta_path = draft / "draft_meta_info.json"
    if content is not None and meta_path.is_file():
        # Jianying 8.9 can seal draft_meta_info.json while leaving a readable
        # root-index entry. After an explicitly restored plaintext draft, use
        # that authoritative entry to rebuild compatible local metadata.
        meta = read_draft_meta(draft)
        changed = False
        for key, value in (
            ("draft_name", content.get("name") or draft.name),
            ("tm_duration", int(content.get("duration", 0) or 0)),
            ("draft_new_version", str(content.get("new_version", ""))),
            ("tm_draft_modified", int(time.time() * 1_000_000)),
        ):
            if value not in (None, "") and meta.get(key) != value:
                meta[key] = value
                changed = True
        if changed:
            temporary = meta_path.with_suffix(".json.liveclip.tmp")
            temporary.write_text(json.dumps(meta, ensure_ascii=False, indent=4), encoding="utf-8")
            for attempt in range(10):
                try:
                    temporary.replace(meta_path)
                    break
                except PermissionError:
                    if attempt == 9:
                        raise
                    time.sleep(0.1)
    sync_draft_index(draft)


def _sealed_mirror_recovery_allowed() -> bool:
    raw = os.environ.get("LIVECLIP_ALLOW_SEALED_MIRROR_RECOVERY", "").strip().lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    skill_path = os.environ.get("LIVE_CLIP_SKILL", "").strip()
    if not skill_path:
        return False
    try:
        skill = load_skill(skill_path)
    except (ContractError, OSError, json.JSONDecodeError):
        return False
    rules = skill.get("compatibility_rules", {})
    return isinstance(rules, dict) and rules.get("allow_sealed_mirror_recovery") is True


def _recover_legacy_draft_from_mirror(draft: Path) -> Path:
    """Restore an explicitly authorized 8.9 draft from its readable 5.9 mirror."""
    mirror_path = draft / "draft_info.json"
    try:
        mirror = json.loads(mirror_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("剪映8.9草稿缺少有效明文镜像，禁止解除写入门禁") from exc
    if not isinstance(mirror, dict) or not isinstance(mirror.get("tracks"), list):
        raise RuntimeError("剪映8.9明文镜像缺少时间线，禁止解除写入门禁")
    version = str(mirror.get("new_version", ""))
    match = __import__("re").match(r"\s*(\d+)", version)
    if match and int(match.group(1)) >= 100:
        raise RuntimeError("剪映8.9明文镜像版本仍为原生格式，禁止用5.9写入器覆盖")

    backup_root = draft / "_auto_run_backups"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    backup = backup_root / f"before_sealed_mirror_recovery_{stamp}"
    backup.mkdir(parents=True, exist_ok=False)
    for name in ("draft_content.json", "draft_info.json", "template-2.tmp", "draft_meta_info.json"):
        source = draft / name
        if source.is_file():
            shutil.copy2(source, backup / name)
    root_meta = draft.parent / "root_meta_info.json"
    if root_meta.is_file():
        shutil.copy2(root_meta, backup / "root_meta_info.json")

    for name in ("draft_content.json", "template-2.tmp"):
        target = draft / name
        temporary = target.with_suffix(target.suffix + ".liveclip.tmp")
        temporary.write_text(json.dumps(mirror, ensure_ascii=False, indent=4), encoding="utf-8")
        temporary.replace(target)
    meta_path = draft / "draft_meta_info.json"
    try:
        meta = read_draft_meta(draft)
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError):
        meta = {}
    meta.update({
        "draft_id": str(mirror.get("id") or (mirror.get("config") or {}).get("draft_id") or meta.get("draft_id") or ""),
        "draft_name": str(mirror.get("name") or draft.name),
        "draft_new_version": version,
        "tm_duration": int(mirror.get("duration", 0) or 0),
        "tm_draft_modified": int(time.time() * 1_000_000),
    })
    meta_temp = meta_path.with_suffix(".json.liveclip.tmp")
    meta_temp.write_text(json.dumps(meta, ensure_ascii=False, indent=4), encoding="utf-8")
    meta_temp.replace(meta_path)
    return backup


def validate_step_draft(draft: Path, step_number: int, *, completed: bool = False) -> None:
    """Apply the sealed-draft gate only to steps that write Jianying JSON."""
    if step_number not in READ_ONLY_ANALYSIS_STEPS:
        validate_draft(draft)
        return
    if not draft.is_dir():
        raise RuntimeError(f"草稿目录不存在：{draft}")
    if not completed:
        audio = next(
            (
                path for path in draft.iterdir()
                if path.is_file()
                and path.suffix.lower() in {".mp3", ".aac", ".wav", ".m4a"}
                and "audio" in path.stem.lower()
            ),
            None,
        )
        if audio is None:
            raise RuntimeError("步骤3缺少可读取的 audio 音频文件")
        return
    for name in ("asr_result.json", "asr_result_v2.json"):
        path = draft / name
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"步骤3输出无效：{path}") from exc
        if not isinstance(payload, dict) or not payload.get("words"):
            raise RuntimeError(f"步骤3输出缺少逐词时间戳：{path}")
    transcript = draft / "asr_result.txt"
    if not transcript.is_file() or not transcript.stat().st_size:
        raise RuntimeError(f"步骤3输出无效：{transcript}")


def step6_product_review_state(draft: Path) -> dict | None:
    """Stop the pipeline on REVIEW; a conflict should already have blocked Step 6."""
    report_path = draft / "step6_product_match.json"
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"步骤6缺少商品身份门禁证据：{report_path}") from exc
    decision = str(report.get("decision") or "").lower()
    if decision == "block":
        reasons = report.get("block_reasons") or ["商品身份或穿搭关系冲突"]
        raise RuntimeError("步骤6商品身份门禁阻断：" + "；".join(map(str, reasons)))
    if decision == "review":
        return report
    if decision != "pass":
        raise RuntimeError(f"步骤6商品身份门禁返回未知状态：{decision or 'missing'}")
    return None


def run_step(
    step: Step,
    video: Path | None,
    draft: Path | None,
    bgm: int,
    bgm_name: str | None = None,
) -> None:
    if step.number == 10 and bgm == 0:
        print("步骤 10：已关闭 BGM，跳过")
        return
    script = ROOT / step.script
    if step.number == 1:
        if video is None:
            raise RuntimeError("步骤1需要视频路径")
        command = _script_command(script) + [str(video)]
    else:
        if draft is None:
            raise RuntimeError(f"步骤{step.number}需要草稿目录")
        command = _script_command(script) + [str(draft)]
        if step.number == 10:
            command += ["--bgm", str(bgm)]
            if bgm_name:
                command += ["--bgm-name", bgm_name]
    env = os.environ.copy()
    env["JIANJI_NO_OPEN_DRAFT"] = "1"
    # A recovery retry must change the Step-4 search policy. Re-running the
    # same candidate pool with the same boundary rules is not recovery.
    if step.number == 4:
        recovery_path = env.get("LIVE_CLIP_RECOVERY_PLAN", "").strip()
        if recovery_path:
            try:
                recovery = json.loads(Path(recovery_path).read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError):
                recovery = {}
            strategy = str(recovery.get("strategy") or "") if isinstance(recovery, dict) else ""
            recovery_mode = {
                # audio_boundary_failed is a different failure class from a
                # missing required category, but it must still change the
                # step-4 candidate plan instead of replaying identical cuts.
                "reselect_audio_boundaries": "alternate_required_audio",
                "reselect_required_audio": "alternate_required_audio",
                "fallback_required_audio_boundaries": "relaxed_required_audio",
            }.get(strategy)
            if recovery_mode:
                env["LIVE_CLIP_STEP4_RECOVERY_MODE"] = recovery_mode
    print(f"\n{'=' * 68}\n步骤 {step.number:02d}：{step.name}\n{'=' * 68}")
    result = subprocess.run(command, cwd=str(ROOT), env=env)
    if result.returncode != 0:
        raise RuntimeError(f"步骤 {step.number:02d} 返回退出码 {result.returncode}")


def _script_command(script: Path) -> list[str]:
    if getattr(sys, "frozen", False):
        return [sys.executable, "--internal-script", script.name]
    return [sys.executable, str(script)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="剪映自动剪辑统一入口")
    parser.add_argument("video", nargs="?", help="源视频路径；从步骤1开始时必填")
    parser.add_argument("--draft", help="已有草稿名称或目录，适合断点续跑")
    parser.add_argument("--start-from", type=int, default=1, choices=range(1, 13))
    parser.add_argument("--stop-after", type=int, choices=range(1, 13))
    parser.add_argument("--bgm", type=int, default=10, choices=[0, 1, 2, 3, 4, 6, 7, 8, 9, 10])
    parser.add_argument("--bgm-name", help="按名称选择“7月28日”素材草稿中的 BGM")
    parser.add_argument("--no-watermark", action="store_true", help="兼容旧命令；步骤11目前已禁用")
    parser.add_argument("--open-final", action="store_true", help="完成后启动剪映并打开草稿")
    parser.add_argument("--continue-on-error", action="store_true", help="失败后继续执行后续步骤")
    parser.add_argument("--production", action="store_true", help="正式无人值守模式：关键失败立即终止")
    parser.add_argument("--skill", help="正式模式使用的 Skill JSON")
    parser.add_argument("--result-json", type=Path, help="将结构化运行结果写入 JSON")
    parser.add_argument("--check", action="store_true", help="只进行环境自检")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.production and not args.skill:
        print("正式模式必须提供 --skill。", file=sys.stderr)
        return 2
    errors = preflight(
        require_api=args.production or not args.check or bool(os.environ.get("DASHSCOPE_API_KEY")),
        skill_path=args.skill,
    )
    if args.check:
        return 1 if errors else 0
    if errors:
        return 2
    video = Path(args.video).expanduser().resolve() if args.video else None
    if args.start_from == 1 and (video is None or not video.is_file()):
        print("从步骤1开始时必须提供存在的源视频路径。", file=sys.stderr)
        return 2
    try:
        draft = resolve_draft(args.draft)
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 2
    if args.start_from > 1 and draft is None:
        print("断点续跑必须通过 --draft 指定已有草稿。", file=sys.stderr)
        return 2
    started = time.monotonic()
    failures: list[str] = []
    review_required: dict | None = None
    last_backup: str | None = None
    before = list_drafts()
    selected = [
        step
        for step in STEPS
        if step.number >= args.start_from
        and (args.stop_after is None or step.number <= args.stop_after)
        and not (args.no_watermark and step.number == 11)
    ]
    if args.skill:
        skill_file = Path(args.skill).expanduser().resolve()
        os.environ["LIVE_CLIP_SKILL"] = str(skill_file)
        active_skill = load_skill(skill_file)
        asr_rules = active_skill.get("asr_rules", {})
        if isinstance(asr_rules, dict):
            asr_env = {
                "ASR_SEMANTIC_SEGMENT": (
                    "1" if asr_rules.get("semantic_segment") is True else
                    "0" if asr_rules.get("semantic_segment") is False else None
                ),
                "ASR_SEMANTIC_UNIT_MAX_CHARS": asr_rules.get("semantic_unit_max_chars"),
                "ASR_SEMANTIC_MAX_SENTENCE_MS": asr_rules.get("semantic_max_sentence_ms"),
                "ASR_SEMANTIC_MAX_SENTENCE_CHARS": asr_rules.get("semantic_max_sentence_chars"),
                "ASR_BREAK_BEFORE_PHRASES": (
                    json.dumps(asr_rules.get("break_before_phrases"), ensure_ascii=False)
                    if isinstance(asr_rules.get("break_before_phrases"), list) else None
                ),
                "ASR_BREAK_AFTER_PHRASES": (
                    json.dumps(asr_rules.get("break_after_phrases"), ensure_ascii=False)
                    if isinstance(asr_rules.get("break_after_phrases"), list) else None
                ),
                "ASR_PROTECTED_PHRASES": (
                    json.dumps(asr_rules.get("protected_phrases"), ensure_ascii=False)
                    if isinstance(asr_rules.get("protected_phrases"), list) else None
                ),
            }
            for env_name, value in asr_env.items():
                if value is not None:
                    os.environ.setdefault(env_name, str(value))
        packaging = active_skill.get("packaging_rules", {})
        if not args.bgm_name and isinstance(packaging, dict):
            default_bgm_name = str(packaging.get("default_bgm_name") or "").strip()
            if default_bgm_name:
                args.bgm_name = default_bgm_name
        if isinstance(packaging, dict) and packaging.get("watermark_enabled") is False:
            selected = [step for step in selected if step.number != 11]
    for step in selected:
        backup = None
        try:
            if step.number != 1:
                assert draft is not None
                validate_step_draft(draft, step.number)
                backup = snapshot(draft, step.number)
                last_backup = str(backup)
                print(f"草稿快照：{backup}")
            run_step(step, video, draft, args.bgm, args.bgm_name)
            if step.number == 1:
                draft = newest_created_draft(before)
                print(f"已识别新草稿：{draft}")
            assert draft is not None
            validate_step_draft(draft, step.number, completed=True)
            if step.number == 6:
                review_required = step6_product_review_state(draft)
                # Agent mode executes one legacy step per child process.  The
                # parent Agent owns the whole-plan review pause, so a Step 6
                # evidence-only invocation must return success to that parent.
                if review_required and (args.stop_after is None or args.stop_after > 6):
                    print(
                        "\n[等待人工确认] 商品品类可用，但至少一个画面槽无法确认是同一商品；"
                        "已停止字幕、包装和导出步骤。",
                        flush=True,
                    )
                    break
        except Exception as exc:
            recovered = False
            if step.number == 7 and draft is not None:
                # Subtitle failures are recoverable analysis failures, not a
                # reason to abandon an unattended task. Retry only Step 7;
                # Step 3-6 and any human-approved ranges are authoritative.
                # The retry is bounded so a genuine external/model outage
                # still returns a clear failure without changing the plan.
                first_error = str(exc)
                for attempt in range(1, 3):
                    print(
                        f"\n[字幕自动恢复] 第 {attempt}/2 次：重新识别并重跑步骤3-7；"
                        f"原失败={first_error}",
                        flush=True,
                    )
                    os.environ["LIVE_CLIP_SUBTITLE_RECOVERY_ATTEMPT"] = str(attempt)
                    try:
                        # Step 7 consumes the already approved Step-4/6
                        # timeline.  Retry only the failing subtitle step;
                        # never regenerate ASR, audio selection or visuals.
                        for recovery_step in [step]:
                            validate_step_draft(draft, recovery_step.number)
                            recovery_backup = snapshot(draft, recovery_step.number)
                            last_backup = str(recovery_backup)
                            print(f"字幕恢复快照：{recovery_backup}")
                            run_step(
                                recovery_step, video, draft, args.bgm, args.bgm_name
                            )
                            validate_step_draft(
                                draft, recovery_step.number, completed=True
                            )
                        recovered = True
                        print("[字幕自动恢复] 步骤7重跑成功（保留步骤3-6）", flush=True)
                        break
                    except Exception as recovery_exc:
                        first_error = str(recovery_exc)
                        print(
                            f"[字幕自动恢复] 第 {attempt}/2 次仍失败：{recovery_exc}",
                            file=sys.stderr,
                            flush=True,
                        )
                # If fresh word-level timing still cannot produce a legal
                # caption, change the upstream selection instead of replaying
                # the same Step-4 range.  The alternate policy is bounded and
                # re-runs Steps 4-7 so audio/video/subtitle evidence stays in
                # sync.
                if not recovered:
                    print(
                        "\n[字幕自主恢复] 词级证据或语义边界仍不满足，切换备用音频选片并重建步骤4-7",
                        flush=True,
                    )
                    previous_mode = os.environ.get("LIVE_CLIP_STEP4_RECOVERY_MODE")
                    os.environ["LIVE_CLIP_STEP4_RECOVERY_MODE"] = "alternate_required_audio"
                    os.environ["LIVE_CLIP_SUBTITLE_RECOVERY_ATTEMPT"] = "3"
                    try:
                        for recovery_number in (4, 5, 6, 7):
                            recovery_step = next(item for item in STEPS if item.number == recovery_number)
                            validate_step_draft(draft, recovery_number)
                            recovery_backup = snapshot(draft, recovery_number)
                            last_backup = str(recovery_backup)
                            run_step(recovery_step, video, draft, args.bgm, args.bgm_name)
                            validate_step_draft(draft, recovery_number, completed=True)
                        recovered = True
                        print("[字幕自主恢复] 已切换备用音频选片并完成步骤4-7", flush=True)
                    except Exception as recovery_exc:
                        print(
                            f"[字幕自主恢复] 备用选片仍失败：{recovery_exc}",
                            file=sys.stderr,
                            flush=True,
                        )
                    finally:
                        if previous_mode is None:
                            os.environ.pop("LIVE_CLIP_STEP4_RECOVERY_MODE", None)
                        else:
                            os.environ["LIVE_CLIP_STEP4_RECOVERY_MODE"] = previous_mode
                os.environ.pop("LIVE_CLIP_SUBTITLE_RECOVERY_ATTEMPT", None)
            if recovered:
                continue
            message = f"步骤 {step.number:02d}（{step.name}）失败：{exc}"
            failures.append(message)
            print(f"\n[失败] {message}", file=sys.stderr)
            if backup:
                print(f"失败前快照保存在：{backup}", file=sys.stderr)
            if args.production or not args.continue_on_error:
                break
    elapsed = time.monotonic() - started
    print(f"\n流程结束，耗时 {elapsed / 60:.1f} 分钟")
    if draft:
        print(f"草稿目录：{draft}")
    if failures:
        if args.result_json:
            args.result_json.parent.mkdir(parents=True, exist_ok=True)
            args.result_json.write_text(
                json.dumps(
                    {"success": False, "draft": str(draft) if draft else None, "failures": failures,
                     "last_backup": last_backup},
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
        for item in failures:
            print(f"  - {item}")
        return 1
    if review_required:
        if args.result_json:
            args.result_json.parent.mkdir(parents=True, exist_ok=True)
            args.result_json.write_text(
                json.dumps(
                    {
                        "success": False,
                        "status": "needs_review",
                        "draft": str(draft) if draft else None,
                        "review_stage": "product_identity",
                        "review_report": str(
                            (draft / "step6_product_match.json") if draft else ""
                        ),
                        "review": review_required,
                        "failures": [],
                        "last_backup": last_backup,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
        print("流程已暂停，状态：needs_review（商品身份人工确认）")
        return 3
    print("全部所选步骤执行成功。")
    if args.result_json:
        args.result_json.parent.mkdir(parents=True, exist_ok=True)
        args.result_json.write_text(
                json.dumps({"success": True, "draft": str(draft), "failures": [],
                            "last_backup": last_backup}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    if args.open_final and draft:
        subprocess.run(_script_command(ROOT / "open_draft.py") + [str(draft)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
