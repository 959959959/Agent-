"""对现有 Windows 剪映脚本的受控适配。"""

from __future__ import annotations

import os
import json
import subprocess
import sys
from pathlib import Path

from live_clip_agent.jianying_subagent import JianyingSubAgent


class WindowsJianyingAdapter:
    version = "2.0.0"

    def __init__(self, root: Path):
        self.root = root.resolve()
        self.jianying_agent = JianyingSubAgent(self.root)

    @staticmethod
    def _python_command(flag: str, script: Path) -> list[str]:
        if getattr(sys, "frozen", False):
            return [sys.executable, flag]
        return [sys.executable, str(script)]

    def run_legacy_pipeline(
        self,
        video: Path,
        skill_path: Path,
        start_from: int = 1,
        stop_after: int | None = None,
        bgm: int = 10,
        result_json: Path | None = None,
        model_profile_path: Path | None = None,
    ) -> Path:
        result_json = result_json or (self.root / ".codex_tmp" / "live_clip_pipeline_result.json")
        command = self._python_command("--legacy-pipeline", self.root / "auto_run.py") + [
            str(video),
            "--start-from",
            str(start_from),
            "--bgm",
            str(bgm),
            "--production",
            "--skill",
            str(skill_path),
            "--result-json",
            str(result_json),
        ]
        if stop_after is not None:
            command += ["--stop-after", str(stop_after)]
        env = os.environ.copy()
        env["LIVE_CLIP_SKILL"] = str(skill_path)
        if model_profile_path:
            env["LIVE_CLIP_MODEL_PROFILE"] = str(model_profile_path.resolve())
        env["JIANJI_NO_OPEN_DRAFT"] = "1"
        result = subprocess.run(command, cwd=self.root, env=env)
        if result.returncode:
            raise RuntimeError(f"Windows 剪映流水线失败，退出码 {result.returncode}")
        try:
            payload = json.loads(result_json.read_text(encoding="utf-8"))
            draft = Path(payload["draft"]).resolve()
        except (FileNotFoundError, KeyError, TypeError, json.JSONDecodeError) as exc:
            raise RuntimeError("Windows 流水线未返回有效草稿路径") from exc
        if not (draft / "draft_content.json").is_file():
            raise RuntimeError(f"Windows 流水线草稿无效：{draft}")
        return draft

    def run_agent_step(
        self, step: int, video: Path, skill_path: Path, *, draft: Path | None,
        bgm: int, result_json: Path, model_profile_path: Path | None = None,
    ) -> Path:
        command = self._python_command("--legacy-pipeline", self.root / "auto_run.py")
        if step == 1:
            command += [str(video)]
        elif draft:
            command += ["--draft", str(draft)]
        else:
            raise RuntimeError(f"Agent 执行步骤 {step} 前缺少剪映草稿")
        command += [
            "--start-from", str(step), "--stop-after", str(step),
            "--bgm", str(bgm), "--production", "--skill", str(skill_path),
            "--result-json", str(result_json),
        ]
        env = os.environ.copy()
        env["LIVE_CLIP_SKILL"] = str(skill_path)
        if model_profile_path:
            env["LIVE_CLIP_MODEL_PROFILE"] = str(model_profile_path.resolve())
        env["JIANJI_NO_OPEN_DRAFT"] = "1"
        result = subprocess.run(command, cwd=self.root, env=env)
        payload: dict = {}
        try:
            payload = json.loads(result_json.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass
        if result.returncode:
            failures = payload.get("failures") or []
            detail = str(failures[-1]) if failures else f"退出码 {result.returncode}"
            raise RuntimeError(f"Agent 工具步骤 {step} 失败：{detail}")
        resolved = Path(str(payload.get("draft") or draft or "")).resolve()
        if not (resolved / "draft_content.json").is_file():
            raise RuntimeError(f"Agent 工具步骤 {step} 未返回有效剪映草稿")
        return resolved

    def export(self, draft: Path, output: Path, retries: int = 2) -> Path:
        return self.jianying_agent.export(draft, output, retries=retries)

    def recut(
        self, draft: Path, skill_path: Path, actions: list[str], result_json: Path,
        model_profile_path: Path | None = None, bgm: int = 10,
    ) -> Path:
        content_actions = {
            "reselect_non_overlapping_segments",
            "adjust_structure_or_extend_context",
            "reselect_required_content",
            "replace_hook",
            "change_style_or_reselect_segments",
        }
        subtitle_actions = {"retranscribe_and_verify_numbers"}
        if any(action in content_actions for action in actions):
            start_from = 4
        elif any(action in subtitle_actions for action in actions):
            start_from = 7
        elif actions == ["restart_adapter_and_export"]:
            return draft
        else:
            raise RuntimeError(f"没有可自动执行的重剪动作：{', '.join(actions)}")
        command = self._python_command("--legacy-pipeline", self.root / "auto_run.py") + [
            "--draft",
            str(draft),
            "--start-from",
            str(start_from),
            "--production",
            "--bgm",
            str(bgm),
            "--skill",
            str(skill_path),
            "--result-json",
            str(result_json),
        ]
        env = os.environ.copy()
        env["LIVE_CLIP_SKILL"] = str(skill_path)
        if model_profile_path:
            env["LIVE_CLIP_MODEL_PROFILE"] = str(model_profile_path.resolve())
        env["JIANJI_NO_OPEN_DRAFT"] = "1"
        result = subprocess.run(command, cwd=self.root, env=env)
        if result.returncode:
            raise RuntimeError(f"自动重剪失败，退出码 {result.returncode}")
        return draft
