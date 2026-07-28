"""macOS CapCut/剪映模板和辅助功能导出适配器。"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
from pathlib import Path


class MacOSAdapter:
    version = "1.0.0"

    def __init__(self, root: Path):
        self.root = root.resolve()
        self.app = Path(os.environ.get("CAPCUT_APP", "/Applications/CapCut.app"))
        self.draft_root = Path(
            os.environ.get(
                "CAPCUT_DRAFT_ROOT",
                Path.home() / "Movies/CapCut/User Data/Projects/com.lveditor.draft",
            )
        )
        self.template_root = Path(
            os.environ.get("CAPCUT_TEMPLATE_ROOT", self.root / "config/templates/macos")
        )

    def preflight(self) -> list[str]:
        errors: list[str] = []
        if platform.system() != "Darwin":
            errors.append("macOS 适配器只能在 macOS 运行")
        if not self.app.exists():
            errors.append(f"未找到 CapCut/剪映应用：{self.app}")
        if not self.template_root.is_dir():
            errors.append(f"未配置 macOS 模板目录：{self.template_root}")
        elif not any(path.is_dir() for path in self.template_root.iterdir()):
            errors.append(f"macOS 模板目录中没有可用工程：{self.template_root}")
        if shutil.which("osascript") is None:
            errors.append("缺少 osascript，无法执行辅助功能导出")
        return errors

    def create_project(self, timeline: dict, video: Path, style_pack: dict, task_id: str) -> Path:
        errors = self.preflight()
        if errors:
            raise RuntimeError("；".join(errors))
        template_id = style_pack.get("platform", {}).get("macos_template", "default")
        template = self.template_root / template_id
        if not template.is_dir():
            raise RuntimeError(f"缺少 macOS 模板工程：{template}")
        project = self.draft_root / f"LiveClip_{task_id}"
        if project.exists():
            shutil.rmtree(project)
        shutil.copytree(template, project)
        media_dir = project / "AgentMedia"
        media_dir.mkdir(parents=True, exist_ok=True)
        staged_video = media_dir / video.name
        shutil.copy2(video, staged_video)
        payload = {
            "schema_version": 1,
            "task_id": task_id,
            "source": str(staged_video),
            "timeline": timeline,
            "style_pack": style_pack,
            "note": "由 Live Clip Agent 生成；模板内平台字段在目标 Mac 回归验证后锁定。",
        }
        (project / "live_clip_agent.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return project

    def export(self, project: Path, output: Path, retries: int = 2) -> Path:
        script = self.root / "scripts/macos/export_capcut.applescript"
        if not script.is_file():
            raise RuntimeError(f"缺少 macOS 导出脚本：{script}")
        output.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(retries + 1):
            result = subprocess.run(
                ["osascript", str(script), str(self.app), str(project), str(output)],
                capture_output=True,
                text=True,
            )
            if result.returncode == 0 and output.is_file() and output.stat().st_size > 0:
                return output
        raise RuntimeError("CapCut 导出失败；请检查辅助功能权限、模板版本和导出按钮映射")
