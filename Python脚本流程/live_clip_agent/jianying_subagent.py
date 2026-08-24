"""The supervisor Agent's in-process Jianying export controller."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from jianying_compat import (
    DEFAULT_LEARNING_ROOT,
    discover_jianying,
    executable_fingerprint,
    version_tuple,
)

MEMBERSHIP_BLOCKED_EXIT_CODE = 10
MEMBERSHIP_UNKNOWN_EXIT_CODE = 11
EDITOR_NOT_READY_EXIT_CODE = 12
EXPORT_OPEN_TIMEOUT_EXIT_CODE = 13
JIANYING_BUSY_EXIT_CODE = 14
# A draft-open timeout happens before Export is clicked, so one bounded retry is
# safe and cannot create a duplicate render.  Keep it inside the current worker
# process: returning it to the desktop supervisor used to put the same task at
# the back of the global queue, which made export appear to wait for "next
# round".  All failures after the export interaction starts remain non-retryable.
RETRYABLE_EXPORT_EXIT_CODES: set[int] = {EXPORT_OPEN_TIMEOUT_EXIT_CODE}


class EditorNotReadyError(RuntimeError):
    def __init__(self, output: Path):
        self.output = output.resolve()
        super().__init__(f"成片已生成但剪映编辑器未就绪：{self.output}")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class Strategy:
    name: str
    kind: str
    params: dict[str, Any]
    source: str
    score: float = 0.0


class JianyingStrategyMemory:
    """按剪映可执行文件指纹保存成功/失败证据，不修改程序内置配置。"""

    def __init__(self, executable: Path, root: Path | None = None):
        self.executable = executable.resolve()
        self.root = (root or DEFAULT_LEARNING_ROOT).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / f"{executable_fingerprint(self.executable)}.json"
        self.data = self._load()

    def _load(self) -> dict[str, Any]:
        if self.path.is_file():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except (OSError, ValueError, json.JSONDecodeError):
                pass
        return {
            "schema_version": 1,
            "executable": str(self.executable),
            "version": list(version_tuple(self.executable)),
            "strategies": {},
            "events": [],
        }

    def score(self, action: str, name: str) -> float:
        row = self.data.get("strategies", {}).get(action, {}).get(name, {})
        return float(row.get("verified_successes", 0)) * 100 - float(row.get("failures", 0)) * 25

    def learned_strategies(self, action: str) -> list[Strategy]:
        result = []
        for name, row in self.data.get("strategies", {}).get(action, {}).items():
            if not isinstance(row, dict) or int(row.get("verified_successes", 0)) <= 0:
                continue
            result.append(
                Strategy(
                    name=name,
                    kind=str(row.get("kind", "")),
                    params=dict(row.get("params", {})),
                    source="learned",
                    score=self.score(action, name),
                )
            )
        return result

    def record(
        self,
        action: str,
        strategy: Strategy,
        verified: bool,
        evidence: dict[str, Any],
        error: str = "",
    ) -> None:
        action_rows = self.data.setdefault("strategies", {}).setdefault(action, {})
        row = action_rows.setdefault(
            strategy.name,
            {"kind": strategy.kind, "params": strategy.params, "verified_successes": 0, "failures": 0},
        )
        if verified:
            row["verified_successes"] = int(row.get("verified_successes", 0)) + 1
            row["last_verified_at"] = utc_now()
            row["last_evidence"] = evidence
        else:
            row["failures"] = int(row.get("failures", 0)) + 1
            row["last_failure_at"] = utc_now()
            row["last_error"] = error
        row["params"] = strategy.params
        self.data.setdefault("events", []).append(
            {
                "at": utc_now(),
                "action": action,
                "strategy": strategy.name,
                "verified": verified,
                "evidence": evidence,
                "error": error,
            }
        )
        self.data["events"] = self.data["events"][-200:]
        temporary = self.path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(self.path)


class JianyingSubAgent:
    """Run Jianying export, verification and recovery in the supervisor process.

    The historical class name is retained for compatibility with saved imports;
    this is no longer launched or supervised as an independent child Agent.
    """

    version = "1.0.0"

    def __init__(self, root: Path, learning_root: Path | None = None):
        self.root = root.resolve()
        self.learning_root = learning_root

    @staticmethod
    def _command(flag: str, script: Path) -> list[str]:
        if getattr(sys, "frozen", False):
            return [sys.executable, flag]
        return [sys.executable, str(script)]

    def export(self, draft: Path, output: Path, retries: int = 2) -> Path:
        from auto_exporter import (
            default_export_path,
            protected_export,
            read_export_status,
            run_export,
        )

        actual_output = default_export_path(draft)
        status_path = actual_output.with_suffix(".export-status.json")
        executable = discover_jianying()
        memory = JianyingStrategyMemory(executable, self.learning_root) if executable else None
        strategy = Strategy("auto_exporter_pipeline", "subprocess", {}, "builtin")
        last_code = 1

        def protected_output() -> Path | None:
            """Return a previously verified export without clicking Export again."""
            try:
                status = read_export_status(status_path)
                candidate = Path(str(status.get("output") or actual_output)).expanduser().resolve()
                if protected_export(status_path, candidate, draft) and candidate.is_file():
                    return candidate
            except (OSError, ValueError, RuntimeError):
                pass
            return None

        already_exported = protected_output()
        if already_exported is not None:
            print(f"主控 Agent：检测到同一草稿已有已验证成片，跳过重复导出：{already_exported}")
            return already_exported

        for attempt in range(retries + 1):
            last_code = run_export(
                draft,
                output,
                rerender=attempt > 0,
                lock_timeout=float(
                    os.environ.get("LIVE_CLIP_JIANYING_AGENT_LOCK_TIMEOUT", "900")
                ),
            )
            export_status = read_export_status(status_path)
            reported_output = Path(str(export_status.get("output") or actual_output)).resolve()
            # Jianying may return a transient non-zero code after it has already
            # written the MP4 and closed the completion surface. The completed
            # status plus draft fingerprint is stronger evidence than that code;
            # never start another export for the same verified draft.
            verified_after_attempt = protected_output()
            if verified_after_attempt is not None:
                if memory:
                    memory.record(
                        "export",
                        strategy,
                        True,
                        {
                            "output": str(verified_after_attempt),
                            "size": verified_after_attempt.stat().st_size,
                            "attempt": attempt + 1,
                            "run_export_code": last_code,
                            "completed_status_recovered": last_code != 0,
                        },
                    )
                return verified_after_attempt
            if last_code == 0 and reported_output.is_file() and reported_output.stat().st_size > 0:
                if memory:
                    memory.record(
                        "export",
                        strategy,
                        True,
                        {
                            "output": str(reported_output),
                            "size": reported_output.stat().st_size,
                            "attempt": attempt + 1,
                        },
                    )
                return reported_output
            if last_code == MEMBERSHIP_BLOCKED_EXIT_CODE:
                if memory:
                    memory.record(
                        "export",
                        strategy,
                        False,
                        {"output_exists": output.is_file(), "attempt": attempt + 1},
                        "membership_asset_blocked",
                    )
                raise RuntimeError(
                    "剪映检测到会员素材，已安全停止且不会自动购买。"
                    "请在剪映中替换或删除会员素材后重试。"
                )
            if last_code == MEMBERSHIP_UNKNOWN_EXIT_CODE:
                raise RuntimeError(
                    "剪映草稿包含会员素材，但当前账号会员状态无法确认，"
                    "已停止自动点击；请确认账号登录和会员状态后重试。"
                )
            if last_code == EDITOR_NOT_READY_EXIT_CODE and actual_output.is_file():
                if attempt < retries:
                    print("主控 Agent：成片已保护，仅重试编辑器收尾，不会重新导出")
                    continue
                raise EditorNotReadyError(actual_output)
            if last_code == EXPORT_OPEN_TIMEOUT_EXIT_CODE:
                if attempt < retries:
                    delay = min(8.0, 2.0 * (attempt + 1))
                    print(
                        "主控 Agent：剪映草稿首次打开未通过身份门禁；"
                        f"留在当前任务内等待 {delay:.0f} 秒后重试，不回排全局队列。"
                    )
                    time.sleep(delay)
                    continue
                raise RuntimeError(
                    "export_open_timeout: 打开剪映草稿连续超时，已停止当前任务内重试；"
                    "草稿和失败现场已保留，未点击导出。"
                )
            if last_code == JIANYING_BUSY_EXIT_CODE:
                raise RuntimeError(
                    "jianying_busy: 另一个任务正在操作剪映；本任务未启动第二套界面自动化。"
                )
            if memory:
                memory.record(
                    "export",
                    strategy,
                    False,
                    {"output_exists": output.is_file(), "attempt": attempt + 1},
                    f"exit_code={last_code}",
                )
            if last_code not in RETRYABLE_EXPORT_EXIT_CODES or attempt >= retries:
                break
            print(f"主控 Agent：导出失败，准备第 {attempt + 2} 次受控尝试")
        raise RuntimeError(f"主控 Agent 剪映导出失败，最后退出码 {last_code}")


def run_strategies(
    action: str,
    strategies: list[Strategy],
    memory: JianyingStrategyMemory,
    execute: Callable[[Strategy], dict[str, Any]],
) -> tuple[Strategy, dict[str, Any]]:
    merged: dict[str, Strategy] = {item.name: item for item in strategies}
    for learned in memory.learned_strategies(action):
        merged[learned.name] = learned
    ranked = sorted(
        merged.values(),
        key=lambda item: (memory.score(action, item.name) + item.score, item.source == "learned"),
        reverse=True,
    )
    errors: list[str] = []
    for strategy in ranked:
        try:
            evidence = execute(strategy)
            verified = bool(evidence.get("verified"))
            memory.record(action, strategy, verified, evidence)
            if verified:
                return strategy, evidence
            errors.append(f"{strategy.name}: 未通过验证门禁")
        except Exception as exc:
            memory.record(action, strategy, False, {}, str(exc))
            errors.append(f"{strategy.name}: {exc}")
    raise RuntimeError("；".join(errors))
