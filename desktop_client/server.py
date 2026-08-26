"""Local-only HTTP API and static desktop UI server."""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import platform
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from live_clip_agent.contracts import (
    ContractError, file_sha256, load_manifest, load_model_profile, load_skill, load_style_pack
)
from live_clip_agent.credentials import get_secret, set_secret
from live_clip_agent.harness_runtime import deepseek_harness_status
from live_clip_agent.model_runtime import validate_profile_capabilities
from live_clip_agent.models import ProviderRequest, default_registry
from live_clip_agent.skill_packages import (
    discover_skill_packages, install_skill_package, skill_markdown,
)
from live_clip_agent.platforms import create_adapter
from live_clip_agent.jianying_tools import agent_tool_manifest

from .runtime import JobRuntime
from .store import ClientStore
from .agent import AgentCoordinator, classify_failure


ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1])).resolve()
WEB_ROOT = ROOT / "desktop_client/web"
VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".m4v", ".avi", ".webm"}


def decode_log_bytes(data: bytes) -> str:
    """Decode logs that may contain both UTF-8 and legacy Windows Chinese lines."""
    decoded: list[str] = []
    for line in data.splitlines(keepends=True):
        for encoding in ("utf-8", "gb18030"):
            try:
                decoded.append(line.decode(encoding))
                break
            except UnicodeDecodeError:
                continue
        else:
            decoded.append(line.decode("utf-8", errors="replace"))
    return "".join(decoded)


def default_data_dir() -> Path:
    if platform.system() == "Windows":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local"))
        return base / "LiveClipAgent"
    if platform.system() == "Darwin":
        return Path.home() / "Library/Application Support/LiveClipAgent"
    return Path.home() / ".local/share/live-clip-agent"


def platform_name() -> str:
    return "macos" if platform.system() == "Darwin" else "windows"


class DesktopApplication:
    def __init__(self, data_dir: Path):
        self.data_dir = data_dir.resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.store = ClientStore(self.data_dir / "client.sqlite3")
        self.runtime = JobRuntime(ROOT, self.data_dir, self.store)
        self.agent = AgentCoordinator(ROOT, self.store, self.runtime)
        self.runtime.supervisor = self.agent
        self.token = secrets.token_urlsafe(24)
        self.dialog_lock = threading.Lock()
        self._seed_defaults()

    def _seed_defaults(self) -> None:
        defaults = {
            "default_platform": platform_name(),
            "default_skill": str((ROOT / "config/skills/fashion_live_v1.json").resolve()),
            "default_style": str((ROOT / "config/style_packs/fashion_clean_red.json").resolve()),
            "default_manifest": str((ROOT / "config/manifests/local_v1.json").resolve()),
            "default_model_profile": str((ROOT / "config/model_profiles/qwen_default.json").resolve()),
            "watch_enabled": False,
            "watch_path": "",
            "watch_mode": "production",
            "resume_incomplete_jobs": False,
            "global_agent_enabled": True,
            "global_agent_runtime": "model_api",
            "global_agent_intervention": "supervise",
            "global_agent_reasoning_effort": "high",
            "agent_max_recovery_attempts": 2,
            "agent_max_step_retries": 2,
            "agent_full_control": True,
            "agent_experience_backfill_version": 1,
            "queue_enabled": True,
        }
        config_keys = {"default_skill", "default_style", "default_manifest", "default_model_profile"}
        for key, value in defaults.items():
            current = self.store.get_setting(key)
            stale_bundle_path = key in config_keys and (
                not current
                or not Path(current).is_file()
                or (getattr(sys, "frozen", False) and ROOT not in Path(current).resolve().parents)
            )
            if current is None or stale_bundle_path:
                self.store.set_setting(key, value)
        if int(self.store.get_setting("agent_experience_backfilled", 0)) < 1:
            self._backfill_agent_experience()
            self.store.set_setting("agent_experience_backfilled", 1)

    def _backfill_agent_experience(self) -> None:
        """Seed factual historical outcomes without inventing recovery decisions."""
        for job in self.store.list_jobs(limit=200):
            if job["status"] not in {"completed", "failed", "recovery_pending"}:
                continue
            if job["status"] == "completed":
                failure_code = None
                outcome = "completed"
                action = "complete_task"
                summary = "历史任务已完成并通过质量门禁。"
            else:
                details = {"reason": job.get("error") or "", "checkpoint": {
                    "current_step": job.get("current_step"),
                    "media_export_status": job.get("media_export_status"),
                    "editor_cleanup_status": job.get("editor_cleanup_status"),
                }}
                failure_code = classify_failure(int(job.get("exit_code") or 1), details)
                outcome = "failed"
                action = "pause_task"
                summary = f"历史任务失败记录：{job.get('error') or failure_code}"
            self.store.add_agent_experience(
                job_id=job["id"], session_id=job.get("agent_session_id"),
                skill_id=job.get("skill_id"), model_profile_id=job.get("model_profile_id"),
                failure_code=failure_code, action=action, outcome=outcome, summary=summary,
                evidence={"historical_backfill": True, "status": job["status"], "exit_code": job.get("exit_code")},
            )

    def bootstrap(self) -> dict[str, Any]:
        sessions = self.store.list_agent_sessions()
        latest_session = self.store.get_agent_session(sessions[0]["id"]) if sessions else None
        return {
            "app": {"name": "Live Clip Agent", "version": "2.0.0-preview", "platform": platform_name()},
            "token": self.token,
            "settings": self.store.all_settings(),
            "skills": self.skills(),
            "styles": self._config_list(ROOT / "config/style_packs", "style_pack_id", "name", load_style_pack),
            "manifests": self._config_list(ROOT / "config/manifests", "manifest_id", "manifest_id", load_manifest),
            "model_profiles": self._model_profiles(),
            "providers": self.providers(),
            "agent_runtimes": self.agent_runtimes(),
            "agent_sessions": sessions,
            "latest_agent_session": latest_session,
            "agent_experience": self.store.agent_experience_summary(),
            "agent_tools": agent_tool_manifest(),
            "jobs": self.store.list_jobs(),
            "queue": self.runtime.queue_status(),
            "environment": self.environment(),
            "paths": {
                "data": str(self.data_dir),
                "official": str(self.runtime.output_dir / "official"),
                "failed": str(self.runtime.output_dir / "failed"),
            },
        }

    @property
    def installed_skills_dir(self) -> Path:
        path = self.data_dir / "skills"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def skills(self) -> list[dict[str, Any]]:
        return discover_skill_packages(
            ROOT / "skills", ROOT / "config/skills", self.installed_skills_dir,
            self.store.skill_states(),
        )

    def install_skill(self, source: str) -> dict[str, Any]:
        skills = self.skills()
        result = install_skill_package(
            Path(source), self.installed_skills_dir, {item["id"] for item in skills}
        )
        self.store.set_skill_state(
            result["skill_id"], enabled=True, installed_path=str(result["path"])
        )
        return next(item for item in self.skills() if item["id"] == result["skill_id"])

    def set_skill_enabled(self, skill_id: str, enabled: bool) -> dict[str, Any]:
        skill = next((item for item in self.skills() if item["id"] == skill_id), None)
        if not skill:
            raise ValueError("Skill 不存在")
        self.store.set_skill_state(skill_id, enabled=enabled)
        return next(item for item in self.skills() if item["id"] == skill_id)

    def delete_skill(self, skill_id: str) -> None:
        skill = next((item for item in self.skills() if item["id"] == skill_id), None)
        if not skill:
            raise ValueError("Skill 不存在")
        if skill["kind"] != "installed":
            raise ValueError("内置或兼容 Skill 不能删除，只能禁用")
        folder = Path(skill["path"]).resolve().parent
        installed_root = self.installed_skills_dir.resolve()
        if folder.parent != installed_root:
            raise ValueError("Skill 删除路径未通过安全检查")
        shutil.rmtree(folder)
        self.store.delete_skill_state(skill_id)

    def _model_profiles(self) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        seen: set[str] = set()
        user_root = self.data_dir / "model_profiles"
        for folder in (user_root, ROOT / "config/model_profiles"):
            if not folder.is_dir():
                continue
            for path in sorted(folder.glob("*.json")):
                try:
                    data = load_model_profile(path)
                    if data["profile_id"] in seen:
                        continue
                    seen.add(data["profile_id"])
                    errors = validate_profile_capabilities(data)
                    result.append({
                        "id": data["profile_id"], "name": data["name"],
                        "version": data.get("version", ""), "description": data.get("description", ""),
                        "path": str(path.resolve()), "supervisor": data["supervisor"],
                        "steps": data["steps"], "valid": not errors, "errors": errors,
                        "editable": folder == user_root,
                    })
                except ContractError:
                    continue
        return result

    @staticmethod
    def _provider_env_names() -> dict[str, str]:
        return {
            "dashscope": "DASHSCOPE_API_KEY", "openai": "OPENAI_API_KEY",
            "anthropic": "ANTHROPIC_API_KEY", "openai_compatible": "OPENAI_COMPATIBLE_API_KEY",
            "local": "LOCAL_MODEL_API_KEY",
        }

    def providers(self) -> list[dict[str, Any]]:
        configs = self.store.provider_configs()
        provider_names = {
            "anthropic": "Anthropic · Claude",
            "dashscope": "阿里云百炼 · DashScope",
            "local": "本地模型服务",
            "openai": "OpenAI",
            "openai_compatible": "OpenAI 兼容接口",
        }
        result = []
        for item in default_registry.describe():
            provider_id = item["id"]
            config = configs.get(provider_id, {})
            result.append({
                **item,
                "name": provider_names.get(provider_id, provider_id),
                "base_url": config.get("base_url", ""),
                "model_id": config.get("model_id", ""),
                "credential_ref": config.get("credential_ref", ""),
                "credential_configured": bool(
                    get_secret(provider_id, self._provider_env_names().get(provider_id, ""))
                ),
            })
        return result

    def agent_runtimes(self) -> list[dict[str, Any]]:
        def executable_status(name: str) -> tuple[str, bool, str]:
            executable = shutil.which(name)
            if not executable:
                return "", False, "未安装"
            return executable, True, f"已发现：{executable}；登录状态在首次介入时验证"

        codex_path, codex_ok, codex_detail = executable_status("codex")
        claude_path, claude_ok, claude_detail = executable_status("claude")
        harness = deepseek_harness_status(ROOT)
        return [
            {
                "id": "model_api", "name": "第三方模型 API", "available": True,
                "detail": "使用已选择的模型 Profile 作为全局总控 Agent",
                "path": "", "supports_reasoning_effort": False,
            },
            {
                "id": "codex", "name": "Codex", "available": codex_ok,
                "detail": codex_detail, "path": codex_path,
                "supports_reasoning_effort": True,
            },
            {
                "id": "claude_code", "name": "Claude Code", "available": claude_ok,
                "detail": claude_detail, "path": claude_path,
                "supports_reasoning_effort": False,
            },
            {
                "id": "deepseek_harness", "name": "DeepSeek Harness（规划试点）",
                "available": harness.available, "detail": harness.detail,
                "path": harness.cli_path, "supports_reasoning_effort": False,
            },
        ]

    def configure_provider(self, payload: dict[str, Any]) -> dict[str, Any]:
        provider_id = str(payload.get("provider", "")).strip()
        if provider_id not in {item["id"] for item in default_registry.describe()}:
            raise ValueError("未知模型 Provider")
        base_url = str(payload.get("base_url", "")).strip()
        if provider_id == "openai" and "api.example.com" in base_url.lower():
            raise ValueError("OpenAI 官方地址请留空或填写 https://api.openai.com/v1")
        if provider_id == "openai_compatible" and not base_url:
            raise ValueError("OpenAI 兼容接口必须填写服务商提供的 API 地址")
        api_key = str(payload.get("api_key", "")).strip()
        model_id = str(payload.get("model_id", "")).strip()
        if "," in model_id or "，" in model_id:
            raise ValueError("模型 ID 的版本号必须使用英文句点，例如 qwen3.7-plus")
        previous = self.store.provider_configs().get(provider_id, {})
        credential_ref = set_secret(provider_id, api_key) if api_key else previous.get("credential_ref", "")
        self.store.save_provider(
            provider_id, {
                "base_url": base_url,
                "model_id": model_id or previous.get("model_id", ""),
                "credential_ref": credential_ref,
            }
        )
        return next(item for item in self.providers() if item["id"] == provider_id)

    def provider_client(self, payload: dict[str, Any]):
        provider_id = str(payload.get("provider", "")).strip()
        config = self.store.provider_configs().get(provider_id, {})
        base_url = str(payload.get("base_url") or config.get("base_url") or "")
        if provider_id == "openai" and "api.example.com" in base_url.lower():
            raise ValueError("OpenAI 官方地址请留空或填写 https://api.openai.com/v1")
        if provider_id == "openai_compatible" and not base_url:
            raise ValueError("OpenAI 兼容接口必须填写服务商提供的 API 地址")
        api_key = str(payload.get("api_key") or get_secret(
            provider_id, self._provider_env_names().get(provider_id, "")
        ))
        if "teamorouter.com" in base_url.lower() and not api_key.startswith("sk-teamo-"):
            raise ValueError("TeamoRouter requires an sk-teamo-* API Key")
        return default_registry.create(provider_id, base_url=base_url, api_key=api_key)

    def test_provider(self, payload: dict[str, Any]) -> dict[str, Any]:
        provider_id = str(payload.get("provider", "")).strip()
        config = self.store.provider_configs().get(provider_id, {})
        model_id = str(payload.get("model_id") or config.get("model_id") or "").strip()
        if "," in model_id or "，" in model_id:
            raise ValueError("模型 ID 的版本号必须使用英文句点，例如 qwen3.7-plus")
        provider = self.provider_client(payload)
        if not model_id:
            models = provider.list_models()
            if not models:
                raise ValueError("请先填写要测试的模型 ID")
            model_id = models[0]
        result = provider.text(ProviderRequest(
            model=model_id,
            prompt="这是连通性测试。请只回复 OK。",
            temperature=0,
            max_tokens=8,
        ))
        if not str(result).strip():
            raise RuntimeError("模型已连接，但没有返回内容")
        return {"ok": True, "provider": provider_id, "model": model_id}

    def save_model_profile(self, payload: dict[str, Any]) -> dict[str, Any]:
        profile = dict(payload.get("profile") or {})
        profile.pop("api_key", None)
        profile_id = str(profile.get("profile_id", "")).strip()
        if not profile_id or not all(char.isalnum() or char in "_-" for char in profile_id):
            raise ValueError("Profile ID 只能包含字母、数字、下划线和连字符")
        folder = self.data_dir / "model_profiles"
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / f"{profile_id}.json"
        target.write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")
        try:
            checked = load_model_profile(target)
            errors = validate_profile_capabilities(checked)
            if errors:
                raise ValueError("模型 Profile 能力不匹配：" + "；".join(errors))
        except Exception:
            target.unlink(missing_ok=True)
            raise
        self.store.save_model_profile_record(profile_id, checked, file_sha256(target))
        return next(item for item in self._model_profiles() if item["id"] == profile_id)

    def _config_list(self, folder: Path, id_field: str, name_field: str, loader) -> list[dict[str, Any]]:
        result = []
        for path in sorted(folder.glob("*.json")):
            try:
                data = loader(path)
                result.append({
                    "id": data[id_field], "name": data[name_field], "version": data.get("version", ""),
                    "path": str(path.resolve()), "colors": data.get("colors"),
                })
            except ContractError:
                continue
        return result

    def environment(self) -> dict[str, Any]:
        checks = []
        checks.append(self._check("ffmpeg", shutil.which("ffmpeg") is not None, shutil.which("ffmpeg") or "未安装"))
        checks.append(self._check("ffprobe", shutil.which("ffprobe") is not None, shutil.which("ffprobe") or "未安装"))
        qwen_key = get_secret("dashscope", "DASHSCOPE_API_KEY")
        checks.append(self._check("Qwen API", bool(qwen_key), "已安全配置" if qwen_key else "未配置"))
        checks.append(self._gpu_asr_check())
        current_platform = platform_name()
        adapter = create_adapter(current_platform, ROOT)
        if current_platform == "windows":
            from jianying_compat import DEFAULT_LEARNING_ROOT, discover_jianying, version_tuple

            editor = adapter.root / "open_draft.py"
            checks.append(
                self._check(
                    "主控 Agent 剪映导出能力",
                    editor.is_file(),
                    f"策略记忆：{DEFAULT_LEARNING_ROOT}",
                )
            )
            executable = discover_jianying()
            version = ".".join(str(item) for item in version_tuple(executable)) if executable else ""
            checks.append(
                self._check(
                    "剪映桌面端",
                    executable is not None,
                    f"{version}；{executable}" if executable else "未检测到具体版本目录",
                )
            )
        else:
            errors = adapter.preflight()
            checks.append(self._check("CapCut macOS 适配", not errors, "；".join(errors) if errors else "已就绪"))
        bundled_runtime = bool(getattr(sys, "frozen", False))
        python_ok = bundled_runtime or sys.version_info < (3, 13)
        python_detail = (
            f"{sys.version_info.major}.{sys.version_info.minor}（客户端内置，已验证）"
            if bundled_runtime else f"{sys.version_info.major}.{sys.version_info.minor}"
        )
        checks.append(self._check("Python", python_ok, python_detail))
        return {"ready": all(item["ok"] for item in checks), "checks": checks}

    @staticmethod
    def _gpu_asr_check() -> dict[str, Any]:
        try:
            from live_clip_agent.gpu_runtime import verify_gpu_runtime

            status = verify_gpu_runtime()
            return DesktopApplication._check(
                "GPU 转写（强制）", True, f"{status['driver']}；CUDA 12 + cuDNN 9 已就绪"
            )
        except Exception as exc:
            return DesktopApplication._check("GPU 转写（强制）", False, str(exc))

    @staticmethod
    def _check(name: str, ok: bool, detail: str) -> dict[str, Any]:
        return {"name": name, "ok": ok, "detail": detail}

    def native_dialog(self, mode: str, initial: str = "") -> str:
        if mode not in {"video", "folder", "skill_folder", "skill_zip"}:
            raise ValueError(f"不支持的选择器类型：{mode}")
        command = [sys.executable, "--dialog-helper", mode] if getattr(sys, "frozen", False) else [
            sys.executable, str(ROOT / "desktop_client/dialog_helper.py"), mode
        ]
        if initial:
            command += ["--initial", initial]
        if not self.dialog_lock.acquire(blocking=False):
            raise RuntimeError("已有文件选择窗口打开，请先完成或关闭它")
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=300)
        finally:
            self.dialog_lock.release()
        if result.returncode:
            raise RuntimeError(result.stderr.strip() or "系统选择器失败")
        selected = result.stdout.strip()
        if not selected:
            return ""
        target = Path(selected).expanduser().resolve()
        if mode in {"video", "skill_zip"} and not target.is_file():
            raise RuntimeError(f"没有选择有效的视频文件：{target}")
        if mode in {"folder", "skill_folder"} and not target.is_dir():
            raise RuntimeError(f"没有选择有效的文件夹：{target}")
        return str(target)

    @staticmethod
    def open_path(path: str) -> None:
        target = Path(path).expanduser().resolve()
        if not target.exists():
            raise ValueError(f"路径不存在：{target}")
        if platform.system() == "Windows":
            os.startfile(str(target))
        elif platform.system() == "Darwin":
            subprocess.Popen(["open", str(target)])
        else:
            subprocess.Popen(["xdg-open", str(target)])

    @staticmethod
    def browse_path(path: str = "", mode: str = "folder") -> dict[str, Any]:
        if mode not in {"video", "folder"}:
            raise ValueError(f"不支持的浏览类型：{mode}")
        if platform.system() == "Windows" and not path:
            roots = [
                {"name": f"{letter}:\\", "path": f"{letter}:\\", "kind": "folder"}
                for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                if Path(f"{letter}:\\").exists()
            ]
            return {"current": "", "parent": "", "roots": roots, "entries": []}
        current = Path(path).expanduser().resolve() if path else Path.home().resolve()
        if not current.is_dir():
            raise ValueError(f"目录不存在：{current}")
        entries: list[dict[str, str]] = []
        try:
            children = sorted(current.iterdir(), key=lambda item: (not item.is_dir(), item.name.lower()))
        except PermissionError as exc:
            raise ValueError(f"无权读取目录：{current}") from exc
        for child in children:
            try:
                if child.is_dir():
                    entries.append({"name": child.name, "path": str(child), "kind": "folder"})
                elif mode == "video" and child.suffix.lower() in VIDEO_SUFFIXES:
                    entries.append({"name": child.name, "path": str(child), "kind": "video"})
            except OSError:
                continue
            if len(entries) >= 1000:
                break
        parent = str(current.parent) if current.parent != current else ""
        return {"current": str(current), "parent": parent, "roots": [], "entries": entries}

    def close(self) -> None:
        self.runtime.stop()
        self.store.close()


class RequestHandler(BaseHTTPRequestHandler):
    server_version = "LiveClipAgent/1.0"

    @property
    def app(self) -> DesktopApplication:
        return self.server.app

    def log_message(self, format: str, *args) -> None:
        return

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/bootstrap":
            return self._json(self.app.bootstrap())
        if parsed.path == "/api/jobs":
            return self._json({"jobs": self.app.store.list_jobs()})
        if parsed.path == "/api/agent/sessions":
            return self._json({"sessions": self.app.store.list_agent_sessions()})
        if parsed.path.startswith("/api/agent/sessions/"):
            session_id = parsed.path.rstrip("/").split("/")[-1]
            session = self.app.store.get_agent_session(session_id)
            if not session:
                return self._error(HTTPStatus.NOT_FOUND, "Agent 会话不存在")
            return self._json({"session": session})
        if parsed.path.startswith("/api/jobs/"):
            parts = parsed.path.strip("/").split("/")
            job = self.app.store.get_job(parts[2]) if len(parts) >= 3 else None
            if not job:
                return self._error(HTTPStatus.NOT_FOUND, "任务不存在")
            if len(parts) == 4 and parts[3] == "log":
                log = Path(job["log_path"])
                content = decode_log_bytes(log.read_bytes())[-30000:] if log.is_file() else ""
                return self._json({"log": content})
            if len(parts) == 4 and parts[3] == "report":
                report = Path(job["quality_report"] or "")
                if not report.is_file():
                    return self._json({"report": None})
                return self._json({"report": json.loads(report.read_text(encoding="utf-8"))})
            if len(parts) == 4 and parts[3] == "candidates":
                task_root = Path(job.get("task_path") or self.app.runtime.tasks_dir / job["id"])
                candidate_path = task_root / "work" / "ranked_candidates.json"
                if not candidate_path.is_file():
                    return self._json({"candidates": []})
                payload = json.loads(candidate_path.read_text(encoding="utf-8"))
                return self._json({"candidates": payload.get("candidates", [])})
            if len(parts) == 4 and parts[3] == "checkpoints":
                return self._json({"checkpoints": self.app.store.list_checkpoints(job["id"])})
            return self._json({"job": job})
        if parsed.path == "/api/environment":
            return self._json(self.app.environment())
        if parsed.path == "/api/providers":
            return self._json({"providers": self.app.providers()})
        if parsed.path.startswith("/api/skills/") and parsed.path.endswith("/markdown"):
            skill_id = urllib.parse.unquote(parsed.path.strip("/").split("/")[2])
            skill = next((item for item in self.app.skills() if item["id"] == skill_id), None)
            if not skill or not skill.get("markdown_path"):
                return self._error(HTTPStatus.NOT_FOUND, "Skill Markdown 不存在")
            return self._json({"markdown": skill_markdown(skill["markdown_path"])})
        return self._static(parsed.path)

    def do_POST(self) -> None:
        if not self._authorized():
            return self._error(HTTPStatus.FORBIDDEN, "无效会话")
        try:
            payload = self._body()
            if self.path == "/api/jobs":
                raw_sources = payload.get("video_paths") or [payload["video_path"]]
                if not isinstance(raw_sources, list):
                    raise ValueError("video_paths 必须是路径数组")
                videos = self.app.runtime.expand_video_sources(raw_sources)
                jobs = [self.app.runtime.enqueue(
                    video, payload["platform"], payload["mode"], Path(payload["skill_path"]),
                    Path(payload["style_path"]), Path(payload["manifest_path"]),
                    Path(payload.get("model_profile_path") or self.app.store.get_setting("default_model_profile")),
                ) for video in videos]
                return self._json(
                    {"job": jobs[0], "jobs": jobs, "count": len(jobs)}, HTTPStatus.CREATED
                )
            if self.path == "/api/agent/submit":
                if isinstance(payload.get("video_paths"), list) and payload["video_paths"]:
                    videos = self.app.runtime.expand_video_sources(payload["video_paths"])
                    items = [
                        {
                            "video_path": str(video),
                            "skill_path": payload.get("skill_path")
                            or self.app.store.get_setting("default_skill", ""),
                        }
                        for video in videos
                    ]
                    session = self.app.agent.submit_batch(
                        payload.get("message", ""), items,
                        payload.get("model_profile_path") or self.app.store.get_setting("default_model_profile"),
                        payload.get("style_path") or self.app.store.get_setting("default_style"),
                        payload.get("manifest_path") or self.app.store.get_setting("default_manifest"),
                        payload.get("platform", "windows"), payload.get("mode", "production"),
                    )
                elif isinstance(payload.get("items"), list) and payload["items"]:
                    session = self.app.agent.submit_batch(
                        payload.get("message", ""), payload["items"],
                        payload.get("model_profile_path") or self.app.store.get_setting("default_model_profile"),
                        payload.get("style_path") or self.app.store.get_setting("default_style"),
                        payload.get("manifest_path") or self.app.store.get_setting("default_manifest"),
                        payload.get("platform", "windows"), payload.get("mode", "production"),
                    )
                else:
                    session = self.app.agent.submit(
                        payload.get("message", ""), payload["video_path"], payload.get("skill_path", ""),
                        payload["model_profile_path"], payload["style_path"], payload["manifest_path"],
                        payload.get("platform", "windows"), payload.get("mode", "production"),
                    )
                return self._json({"session": session}, HTTPStatus.CREATED)
            if self.path == "/api/queue/pause":
                return self._json({"queue": self.app.runtime.pause_queue()})
            if self.path == "/api/queue/start":
                return self._json({"queue": self.app.runtime.start_queue()})
            if self.path == "/api/queue/clear-recent":
                return self._json(self.app.runtime.clear_recent_jobs())
            if self.path == "/api/skills/import":
                skill = self.app.install_skill(payload["path"])
                return self._json({"skill": skill}, HTTPStatus.CREATED)
            if self.path.startswith("/api/skills/"):
                parts = self.path.strip("/").split("/")
                skill_id = urllib.parse.unquote(parts[2]) if len(parts) >= 3 else ""
                if len(parts) == 4 and parts[3] == "enabled":
                    return self._json({"skill": self.app.set_skill_enabled(skill_id, bool(payload["enabled"]))})
                if len(parts) == 4 and parts[3] == "delete":
                    self.app.delete_skill(skill_id)
                    return self._json({"deleted": True})
            if self.path == "/api/providers/configure":
                return self._json({"provider": self.app.configure_provider(payload)})
            if self.path == "/api/providers/test":
                return self._json({"result": self.app.test_provider(payload)})
            if self.path == "/api/providers/models":
                return self._json({"models": self.app.provider_client(payload).list_models()})
            if self.path == "/api/model-profiles":
                return self._json({"profile": self.app.save_model_profile(payload)}, HTTPStatus.CREATED)
            if self.path.startswith("/api/jobs/"):
                parts = self.path.strip("/").split("/")
                if len(parts) == 4 and parts[3] == "cancel":
                    return self._json({"cancelled": self.app.runtime.cancel(parts[2])})
                if len(parts) == 4 and parts[3] == "retry":
                    return self._json({"job": self.app.runtime.retry(parts[2])}, HTTPStatus.CREATED)
                if len(parts) == 4 and parts[3] == "resume":
                    return self._json({"job": self.app.runtime.resume(parts[2])})
                if len(parts) == 4 and parts[3] == "recover":
                    return self._json({"job": self.app.runtime.recover(parts[2])})
                if len(parts) == 4 and parts[3] == "retry-checkpoint":
                    return self._json({"job": self.app.runtime.retry_from_checkpoint(parts[2])})
            if self.path == "/api/settings":
                for key, value in payload.items():
                    self.app.store.set_setting(key, value)
                return self._json({"settings": self.app.store.all_settings()})
            if self.path == "/api/dialog":
                return self._json({"path": self.app.native_dialog(payload["mode"], payload.get("initial", ""))})
            if self.path == "/api/browse":
                return self._json(self.app.browse_path(payload.get("path", ""), payload.get("mode", "folder")))
            if self.path == "/api/open-path":
                self.app.open_path(payload["path"])
                return self._json({"opened": True})
        except (KeyError, ValueError, RuntimeError, OSError, ImportError, json.JSONDecodeError) as exc:
            return self._error(HTTPStatus.BAD_REQUEST, str(exc))
        return self._error(HTTPStatus.NOT_FOUND, "接口不存在")

    def _authorized(self) -> bool:
        return self.headers.get("X-Live-Clip-Token") == self.app.token

    def _body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length > 1024 * 1024:
            raise ValueError("请求过大")
        raw = self.rfile.read(length) if length else b"{}"
        return json.loads(raw.decode("utf-8"))

    def _json(self, payload: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _error(self, status: HTTPStatus, message: str) -> None:
        self._json({"error": message}, status)

    def _static(self, requested: str) -> None:
        relative = requested.lstrip("/") or "index.html"
        target = (WEB_ROOT / relative).resolve()
        if WEB_ROOT.resolve() not in target.parents and target != WEB_ROOT.resolve():
            return self._error(HTTPStatus.FORBIDDEN, "禁止访问")
        if not target.is_file():
            target = WEB_ROOT / "index.html"
        data = target.read_bytes()
        content_type = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type + ("; charset=utf-8" if content_type.startswith("text/") else ""))
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)


class ApplicationServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, app):
        super().__init__(address, RequestHandler)
        self.app = app


def available_port(host: str, preferred: int) -> int:
    with socket.socket() as sock:
        try:
            sock.bind((host, preferred))
            return preferred
        except OSError:
            sock.bind((host, 0))
            return int(sock.getsockname()[1])


def main() -> int:
    parser = argparse.ArgumentParser(description="Live Clip Agent desktop client")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--data-dir", type=Path, default=default_data_dir())
    parser.add_argument("--no-open", action="store_true")
    args = parser.parse_args()
    app = DesktopApplication(args.data_dir)
    app.runtime.start()
    port = available_port(args.host, args.port)
    server = ApplicationServer((args.host, port), app)
    url = f"http://{args.host}:{port}/"
    print(url, flush=True)
    if not args.no_open:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        app.close()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
