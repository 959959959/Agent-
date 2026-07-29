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

from live_clip_agent.contracts import ContractError, load_skill
from jianying_compat import (
    discover_jianying,
    draft_storage_format,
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
    Step(3, "ASR 文本与时间戳对齐", "步骤3-文本匹配ASR.py"),
    Step(4, "切割排序", "步骤4-切割排序.py"),
    Step(5, "淡入淡出", "步骤5-淡入淡出.py"),
    Step(6, "画面匹配", "步骤6-画面匹配.py"),
    Step(7, "生成字幕", "步骤7-生成字幕.py"),
    Step(8, "转场特效", "步骤8-转场特效.py"),
    Step(10, "添加 BGM", "步骤10-添加BGM.py"),
    Step(11, "水印", "步骤11-添加水印.py"),
    Step(12, "字体样式", "步骤12-字体样式.py"),
    Step(9, "花字和音效", "步骤9-花字音效.py"),
]


def module_exists(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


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
    for module, package in {
        "dashscope": "dashscope",
        "faster_whisper": "faster-whisper",
        "whisperx": "whisperx",
        "torch": "torch",
    }.items():
        if not module_exists(module):
            errors.append(f"缺少 Python 包：{package}")
    if os.name == "nt":
        try:
            from live_clip_agent.gpu_runtime import verify_gpu_runtime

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
    if sys.version_info >= (3, 13):
        warnings.append(
            f"当前 Python {sys.version_info.major}.{sys.version_info.minor}；AI 音频库更推荐 Python 3.11"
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
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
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
        os.environ["LIVE_CLIP_SKILL"] = str(Path(args.skill).expanduser().resolve())
    for step in selected:
        backup = None
        try:
            if step.number != 1:
                assert draft is not None
                validate_draft(draft)
                backup = snapshot(draft, step.number)
                last_backup = str(backup)
                print(f"草稿快照：{backup}")
            run_step(step, video, draft, args.bgm, args.bgm_name)
            if step.number == 1:
                draft = newest_created_draft(before)
                print(f"已识别新草稿：{draft}")
            assert draft is not None
            validate_draft(draft)
        except Exception as exc:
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
