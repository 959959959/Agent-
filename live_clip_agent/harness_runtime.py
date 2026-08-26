"""Optional DeepSeek Harness adapter used only above the editing pipeline.

The adapter deliberately launches the official headless profile with a locked
Cordis overlay.  It never gives Harness direct shell, filesystem, mouse, or
Jianying access; the only visible capabilities are the local client's audited
HTTP tools.  The deterministic Windows pipeline remains the execution owner.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .credentials import get_secret
from .model_runtime import resolve_role


MINIMUM_NODE_MAJOR = 22
MINIMUM_NODE_22_MINOR = 19
DSH_PACKAGE_VERSION = "0.1.1-rc.2"


class HarnessRuntimeError(RuntimeError):
    """Raised when the optional Harness runtime cannot safely serve a request."""


@dataclass(frozen=True)
class HarnessStatus:
    available: bool
    detail: str
    node_path: str = ""
    cli_path: str = ""
    patch_path: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "detail": self.detail,
            "node_path": self.node_path,
            "cli_path": self.cli_path,
            "patch_path": self.patch_path,
            "package_version": DSH_PACKAGE_VERSION,
        }


def _node_version(node_path: Path) -> tuple[int, int, int]:
    result = subprocess.run(
        [str(node_path), "--version"], capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=10,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if result.returncode:
        raise HarnessRuntimeError("Node.js 无法启动")
    match = re.search(r"v?(\d+)\.(\d+)\.(\d+)", result.stdout.strip())
    if not match:
        raise HarnessRuntimeError("无法识别 Node.js 版本")
    return tuple(int(item) for item in match.groups())


def _supported_node(version: tuple[int, int, int]) -> bool:
    major, minor, _patch = version
    return major >= 24 or (major == MINIMUM_NODE_MAJOR and minor >= MINIMUM_NODE_22_MINOR)


def deepseek_harness_status(root: Path) -> HarnessStatus:
    root = root.resolve()
    integration = root / "integrations" / "deepseek-harness"
    patch_path = integration / "cordis.patch.yml"
    cli_path = integration / "node_modules" / "@deepseek-ai" / "dsh" / "lib" / "bin.js"
    configured_node = os.environ.get("LIVE_CLIP_DSH_NODE", "").strip()
    portable_nodes = sorted(
        (root / ".runtime" / "deepseek-harness").glob("node-*-win-x64/node.exe"),
        reverse=True,
    )
    portable_node = str(portable_nodes[0]) if portable_nodes else ""
    node_raw = configured_node or portable_node or shutil.which("node") or ""
    node_path = Path(node_raw).expanduser().resolve() if node_raw else None
    if not patch_path.is_file():
        return HarnessStatus(False, "缺少 DeepSeek Harness Cordis 配置", patch_path=str(patch_path))
    if not cli_path.is_file():
        return HarnessStatus(
            False,
            "尚未安装 DeepSeek Harness；运行 scripts/setup_deepseek_harness.ps1",
            node_path=str(node_path or ""), cli_path=str(cli_path), patch_path=str(patch_path),
        )
    if not node_path or not node_path.is_file():
        return HarnessStatus(
            False, "未找到 Node.js 22.19+ 或 24+", cli_path=str(cli_path), patch_path=str(patch_path)
        )
    try:
        version = _node_version(node_path)
    except (OSError, subprocess.SubprocessError, HarnessRuntimeError) as exc:
        return HarnessStatus(
            False, f"Node.js 检测失败：{exc}", str(node_path), str(cli_path), str(patch_path)
        )
    if not _supported_node(version):
        label = ".".join(str(item) for item in version)
        return HarnessStatus(
            False, f"Node.js {label} 过低；DeepSeek Harness 需要 22.19+ 或 24+",
            str(node_path), str(cli_path), str(patch_path),
        )
    return HarnessStatus(
        True, f"DeepSeek Harness {DSH_PACKAGE_VERSION} 已就绪（规划试点，剪辑仍由本机执行）",
        str(node_path), str(cli_path), str(patch_path),
    )


def _provider_config(profile: dict[str, Any]) -> dict[str, str]:
    spec = resolve_role(profile, "supervisor")
    provider = str(spec.get("provider") or "").strip()
    model = str(spec.get("model") or "").strip()
    if not provider or not model:
        raise HarnessRuntimeError("总控模型 Profile 缺少 provider 或 model")
    env_names = {
        "dashscope": "DASHSCOPE_API_KEY",
        "openai": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "openai_compatible": "OPENAI_COMPATIBLE_API_KEY",
        "local": "LOCAL_MODEL_API_KEY",
    }
    defaults = {
        "dashscope": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "openai": "https://api.openai.com/v1",
        "anthropic": "https://api.anthropic.com",
        "local": "http://127.0.0.1:11434/v1",
    }
    if provider not in env_names:
        raise HarnessRuntimeError(f"DeepSeek Harness 试点尚不支持 Provider：{provider}")
    base_url = str(spec.get("base_url") or defaults.get(provider, "")).strip().rstrip("/")
    if not base_url:
        raise HarnessRuntimeError(f"Provider {provider} 缺少 API 地址")
    api_key = get_secret(provider, env_names[provider])
    if provider == "local" and not api_key:
        api_key = "local"
    if not api_key:
        raise HarnessRuntimeError(f"Provider {provider} 未配置 API Key")
    return {
        "provider": provider,
        "model": model,
        "api": "anthropic-messages" if provider == "anthropic" else "openai-completions",
        "base_url": base_url,
        "api_key": api_key,
    }


def extract_json_object(output: str) -> dict[str, Any]:
    """Extract a complete JSON object from headless stdout without accepting prose fragments."""
    text = output.strip()
    try:
        direct = json.loads(text)
        if isinstance(direct, dict):
            return direct
    except json.JSONDecodeError:
        pass
    fenced = re.search(r"```(?:json)?\s*(\{[\s\S]*\})\s*```", text, re.IGNORECASE)
    candidates = [fenced.group(1)] if fenced else []
    candidates.extend(re.findall(r"\{[\s\S]*\}", text))
    for raw in reversed(candidates):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    raise HarnessRuntimeError("DeepSeek Harness 未返回有效 JSON 对象")


class DeepSeekHarnessRuntime:
    """One-shot headless Harness runner for planning and supervisor decisions."""

    def __init__(
        self, root: Path, *, base_url: str = "http://127.0.0.1:8765",
        data_root: Path | None = None,
    ):
        self.root = root.resolve()
        self.base_url = base_url.rstrip("/")
        self.data_root = data_root.resolve() if data_root else None

    @staticmethod
    def _render_patch(template: Path, plugin_path: Path, harness_home: Path) -> Path:
        harness_home.mkdir(parents=True, exist_ok=True)
        text = template.read_text(encoding="utf-8")
        marker = "__LIVE_CLIP_DSH_PLUGIN__"
        if text.count(marker) != 1:
            raise HarnessRuntimeError("DeepSeek Harness 配置中的插件占位符无效")
        # Node's Windows ESM loader requires a file:// URL, not a drive-letter
        # absolute path. A YAML single-quoted scalar escapes quotes by doubling.
        rendered_plugin = plugin_path.resolve().as_uri().replace("'", "''")
        rendered = text.replace(marker, rendered_plugin)
        path = harness_home / "live-clip.cordis.patch.yml"
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(rendered, encoding="utf-8")
        temporary.replace(path)
        return path

    def plan(self, prompt: str, profile: dict[str, Any], *, timeout: int = 240) -> dict[str, Any]:
        status = deepseek_harness_status(self.root)
        if not status.available:
            raise HarnessRuntimeError(status.detail)
        provider = _provider_config(profile)
        plugin_path = self.root / "integrations" / "deepseek-harness" / "src" / "plugin.js"
        if not plugin_path.is_file():
            raise HarnessRuntimeError("缺少 Live Clip Agent 的 DeepSeek Harness 工具插件")
        data_root = self.data_root or Path(os.environ.get("LOCALAPPDATA", self.root / ".runtime-data"))
        harness_home = data_root / "LiveClipAgent" / "deepseek-harness"
        harness_home.mkdir(parents=True, exist_ok=True)
        rendered_patch = self._render_patch(Path(status.patch_path), plugin_path, harness_home)
        env = os.environ.copy()
        env.update({
            "DSH_HOME": str(harness_home),
            "DSH_PERMISSION_MODE": "read-only",
            "DSH_TELEMETRY_DISABLED": "1",
            "DSH_TOOLS_MODE": "native",
            "NO_COLOR": "1",
            "LIVE_CLIP_BASE_URL": self.base_url,
            "LIVE_CLIP_DSH_ALLOW_MUTATIONS": "0",
            "LIVE_CLIP_DSH_API_KEY": provider["api_key"],
            "LIVE_CLIP_DSH_API": provider["api"],
            "LIVE_CLIP_DSH_BASE_URL": provider["base_url"],
            "LIVE_CLIP_DSH_MODEL": provider["model"],
        })
        command = [
            status.node_path, status.cli_path,
            "--profile", "headless", "--patch", str(rendered_patch), prompt,
        ]
        result = subprocess.run(
            command, cwd=self.root, env=env, capture_output=True, text=True,
            encoding="utf-8", errors="replace",
            timeout=max(30, min(int(timeout), 600)),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if result.returncode:
            detail = (result.stderr or result.stdout).strip()[-1600:]
            raise HarnessRuntimeError(detail or f"DeepSeek Harness 退出码 {result.returncode}")
        return extract_json_object(result.stdout)
