"""SQLite persistence for desktop jobs, settings, and watched files."""

from __future__ import annotations

import json
import shutil
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ClientStore:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._lock = threading.RLock()
        self._connection = sqlite3.connect(path, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._migrate()

    def _migrate(self) -> None:
        backup = self.path.with_suffix(self.path.suffix + ".pre-agent-migration.bak")
        if self.path.is_file() and self.path.stat().st_size and not backup.exists():
            shutil.copy2(self.path, backup)
        try:
            with self._connection:
                self._connection.executescript(
                """
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    status TEXT NOT NULL,
                    video_path TEXT NOT NULL,
                    platform TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    skill_path TEXT NOT NULL,
                    style_path TEXT NOT NULL,
                    manifest_path TEXT NOT NULL,
                    command_json TEXT NOT NULL,
                    pid INTEGER,
                    exit_code INTEGER,
                    log_path TEXT NOT NULL,
                    output_path TEXT,
                    task_path TEXT,
                    quality_report TEXT,
                    error TEXT
                );
                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS watch_seen (
                    path TEXT PRIMARY KEY,
                    size INTEGER NOT NULL,
                    mtime REAL NOT NULL,
                    queued_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS agent_sessions (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    status TEXT NOT NULL,
                    title TEXT NOT NULL,
                    skill_path TEXT,
                    model_profile_path TEXT,
                    video_path TEXT,
                    job_id TEXT
                );
                CREATE TABLE IF NOT EXISTS agent_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE TABLE IF NOT EXISTS agent_decisions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    action TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    evidence_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE TABLE IF NOT EXISTS task_checkpoints (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    name TEXT NOT NULL,
                    step INTEGER,
                    state_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE TABLE IF NOT EXISTS providers (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    config_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE TABLE IF NOT EXISTS model_profiles (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    profile_json TEXT NOT NULL,
                    sha256 TEXT
                );
                CREATE TABLE IF NOT EXISTS skills (
                    skill_id TEXT PRIMARY KEY,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    use_count INTEGER NOT NULL DEFAULT 0,
                    installed_path TEXT,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS task_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE TABLE IF NOT EXISTS task_artifacts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    path TEXT NOT NULL,
                    sha256 TEXT
                );
                CREATE TABLE IF NOT EXISTS agent_experiences (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    job_id TEXT NOT NULL,
                    session_id TEXT,
                    skill_id TEXT,
                    model_profile_id TEXT,
                    failure_code TEXT,
                    action TEXT NOT NULL,
                    outcome TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    evidence_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE INDEX IF NOT EXISTS idx_agent_experience_failure
                    ON agent_experiences(failure_code, skill_id, outcome);
                """
                )
                self._ensure_columns(
                    "jobs",
                    {
                        "skill_id": "TEXT",
                        "skill_snapshot_path": "TEXT",
                        "model_profile_id": "TEXT",
                        "model_snapshot_path": "TEXT",
                        "model_profile_path": "TEXT",
                        "agent_context_path": "TEXT",
                        "edit_spec_path": "TEXT",
                        "hotwords_path": "TEXT",
                        "agent_session_id": "TEXT",
                        "current_step": "INTEGER",
                        "last_completed_step": "INTEGER",
                        "next_action": "TEXT",
                        "media_export_status": "TEXT",
                        "editor_cleanup_status": "TEXT",
                        "checkpoint_id": "INTEGER",
                        "review_mode": "TEXT",
                        "review_policy_json": "TEXT",
                    },
                )
                self._ensure_columns(
                    "agent_sessions",
                    {
                        "runtime_id": "TEXT",
                        "intervention_mode": "TEXT",
                        "reasoning_effort": "TEXT",
                        "runtime_snapshot_json": "TEXT",
                    },
                )
        except Exception:
            if backup.is_file():
                self._connection.close()
                shutil.copy2(backup, self.path)
                self._connection = sqlite3.connect(self.path, check_same_thread=False)
                self._connection.row_factory = sqlite3.Row
            raise

    def _ensure_columns(self, table: str, columns: dict[str, str]) -> None:
        existing = {
            str(row[1]) for row in self._connection.execute(f"PRAGMA table_info({table})").fetchall()
        }
        for name, declaration in columns.items():
            if name not in existing:
                self._connection.execute(f"ALTER TABLE {table} ADD COLUMN {name} {declaration}")

    def add_job(self, job: dict[str, Any]) -> None:
        with self._lock, self._connection:
            self._connection.execute(
                f"""
                INSERT INTO jobs (
                    id, created_at, updated_at, status, video_path, platform, mode,
                    skill_path, style_path, manifest_path, command_json, log_path,
                    model_profile_path, agent_session_id, skill_id, skill_snapshot_path,
                    model_profile_id, model_snapshot_path, current_step,
                    last_completed_step, next_action, media_export_status,
                    editor_cleanup_status, agent_context_path, edit_spec_path,
                    hotwords_path, review_mode, review_policy_json
                ) VALUES ({", ".join("?" for _ in range(28))})
                """,
                (
                    job["id"], job["created_at"], job["updated_at"], job["status"],
                    job["video_path"], job["platform"], job["mode"], job["skill_path"],
                    job["style_path"], job["manifest_path"], json.dumps(job["command"], ensure_ascii=False),
                    job["log_path"], job.get("model_profile_path"), job.get("agent_session_id"),
                    job.get("skill_id"), job.get("skill_snapshot_path"),
                    job.get("model_profile_id"), job.get("model_snapshot_path"),
                    job.get("current_step", 0), job.get("last_completed_step", 0),
                    job.get("next_action", "inspect_source"),
                    job.get("media_export_status", "pending"),
                    job.get("editor_cleanup_status", "pending"),
                    job.get("agent_context_path"),
                    job.get("edit_spec_path"),
                    job.get("hotwords_path"),
                    job.get("review_mode"),
                    json.dumps(job.get("review_policy") or {}, ensure_ascii=False),
                ),
            )

    def update_job(self, job_id: str, **fields: Any) -> None:
        if not fields:
            return
        allowed = {
            "status", "pid", "exit_code", "output_path", "task_path",
            "quality_report", "error",
            "current_step", "last_completed_step", "next_action",
            "media_export_status", "editor_cleanup_status",
            "skill_id", "skill_snapshot_path", "model_profile_id",
            "model_snapshot_path", "checkpoint_id",
            "agent_session_id",
            "agent_context_path",
        }
        unknown = set(fields) - allowed
        if unknown:
            raise ValueError(f"Unsupported job fields: {sorted(unknown)}")
        fields["updated_at"] = now_iso()
        assignments = ", ".join(f"{name} = ?" for name in fields)
        values = list(fields.values()) + [job_id]
        with self._lock, self._connection:
            self._connection.execute(f"UPDATE jobs SET {assignments} WHERE id = ?", values)

    def update_job_command(self, job_id: str, command: list[str]) -> None:
        """Refresh a persisted worker command without changing job identity."""
        with self._lock, self._connection:
            self._connection.execute(
                "UPDATE jobs SET command_json = ?, updated_at = ? WHERE id = ?",
                (json.dumps(command, ensure_ascii=False), now_iso(), job_id),
            )

    def transition_job_status(
        self, job_id: str, expected_status: str, new_status: str, **fields: Any
    ) -> bool:
        """Atomically change a job only while it is still in the expected state."""
        values = {"status": new_status, **fields, "updated_at": now_iso()}
        allowed = {"status", "pid", "exit_code", "error", "updated_at"}
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(f"Unsupported transition fields: {sorted(unknown)}")
        assignments = ", ".join(f"{key} = ?" for key in values)
        with self._lock, self._connection:
            cursor = self._connection.execute(
                f"UPDATE jobs SET {assignments} WHERE id = ? AND status = ?",
                (*values.values(), job_id, expected_status),
            )
        return cursor.rowcount == 1

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._connection.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return self._row(row) if row else None

    def list_jobs(self, limit: int = 200) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._row(row) for row in rows]

    def clear_terminal_job_pids(self) -> int:
        """Remove stale process identifiers without deleting auditable job history."""
        terminal = ("completed", "failed", "cancelled", "interrupted", "paused", "recovery_pending", "awaiting_review")
        placeholders = ", ".join("?" for _ in terminal)
        with self._lock, self._connection:
            cursor = self._connection.execute(
                f"""
                UPDATE jobs SET pid = NULL, updated_at = ?
                WHERE pid IS NOT NULL AND status IN ({placeholders})
                """,
                (now_iso(), *terminal),
            )
        return int(cursor.rowcount)

    def clear_recent_jobs(self) -> dict[str, Any]:
        """Delete completed history and its relational audit rows atomically."""
        terminal = ("completed", "failed", "cancelled")
        placeholders = ", ".join("?" for _ in terminal)
        with self._lock, self._connection:
            rows = self._connection.execute(
                f"SELECT * FROM jobs WHERE status IN ({placeholders})", terminal
            ).fetchall()
            jobs = [self._row(row) for row in rows]
            job_ids = [job["id"] for job in jobs]
            if not job_ids:
                return {"jobs": [], "session_ids": []}
            job_placeholders = ", ".join("?" for _ in job_ids)
            session_rows = self._connection.execute(
                f"SELECT DISTINCT agent_session_id FROM jobs "
                f"WHERE id IN ({job_placeholders}) AND agent_session_id IS NOT NULL",
                job_ids,
            ).fetchall()
            candidate_sessions = [str(row[0]) for row in session_rows]
            for table in ("task_checkpoints", "task_events", "task_artifacts", "agent_experiences"):
                self._connection.execute(
                    f"DELETE FROM {table} WHERE job_id IN ({job_placeholders})", job_ids
                )
            self._connection.execute(
                f"DELETE FROM jobs WHERE id IN ({job_placeholders})", job_ids
            )
            orphan_sessions = []
            for session_id in candidate_sessions:
                remaining = self._connection.execute(
                    "SELECT id FROM jobs WHERE agent_session_id = ? ORDER BY created_at LIMIT 1",
                    (session_id,),
                ).fetchone()
                if not remaining:
                    orphan_sessions.append(session_id)
                else:
                    self._connection.execute(
                        "UPDATE agent_sessions SET job_id = ?, updated_at = ? WHERE id = ?",
                        (str(remaining[0]), now_iso(), session_id),
                    )
            if orphan_sessions:
                session_placeholders = ", ".join("?" for _ in orphan_sessions)
                for table in ("agent_messages", "agent_decisions"):
                    self._connection.execute(
                        f"DELETE FROM {table} WHERE session_id IN ({session_placeholders})",
                        orphan_sessions,
                    )
                self._connection.execute(
                    f"DELETE FROM agent_sessions WHERE id IN ({session_placeholders})",
                    orphan_sessions,
                )
        return {"jobs": jobs, "session_ids": orphan_sessions}

    def prune_terminal_jobs(self, cutoff_iso: str, limit: int = 100) -> list[dict[str, Any]]:
        """Remove old terminal history while leaving published media untouched."""
        terminal = ("completed", "failed", "cancelled", "interrupted", "paused", "recovery_pending", "awaiting_review")
        placeholders = ", ".join("?" for _ in terminal)
        with self._lock, self._connection:
            rows = self._connection.execute(
                f"SELECT * FROM jobs WHERE status IN ({placeholders}) "
                "AND updated_at < ? ORDER BY updated_at LIMIT ?",
                (*terminal, cutoff_iso, max(1, int(limit))),
            ).fetchall()
            jobs = [self._row(row) for row in rows]
            job_ids = [job["id"] for job in jobs]
            if not job_ids:
                return []
            job_placeholders = ", ".join("?" for _ in job_ids)
            sessions = [
                str(row[0]) for row in self._connection.execute(
                    f"SELECT DISTINCT agent_session_id FROM jobs "
                    f"WHERE id IN ({job_placeholders}) AND agent_session_id IS NOT NULL",
                    job_ids,
                ).fetchall()
            ]
            for table in ("task_checkpoints", "task_events", "task_artifacts", "agent_experiences"):
                self._connection.execute(
                    f"DELETE FROM {table} WHERE job_id IN ({job_placeholders})", job_ids
                )
            self._connection.execute(
                f"DELETE FROM jobs WHERE id IN ({job_placeholders})", job_ids
            )
            for session_id in sessions:
                remaining = self._connection.execute(
                    "SELECT 1 FROM jobs WHERE agent_session_id = ? LIMIT 1", (session_id,)
                ).fetchone()
                if remaining:
                    continue
                self._connection.execute(
                    "DELETE FROM agent_messages WHERE session_id = ?", (session_id,)
                )
                self._connection.execute(
                    "DELETE FROM agent_decisions WHERE session_id = ?", (session_id,)
                )
                self._connection.execute(
                    "DELETE FROM agent_sessions WHERE id = ?", (session_id,)
                )
        return jobs

    def prune_watch_seen(self, cutoff_iso: str) -> int:
        with self._lock, self._connection:
            cursor = self._connection.execute(
                "DELETE FROM watch_seen WHERE queued_at < ?", (cutoff_iso,)
            )
        return int(cursor.rowcount)

    def _row(self, row: sqlite3.Row) -> dict[str, Any]:
        data = dict(row)
        data["command"] = json.loads(data.pop("command_json"))
        raw_review_policy = data.pop("review_policy_json", None)
        try:
            data["review_policy"] = json.loads(raw_review_policy or "{}")
        except json.JSONDecodeError:
            data["review_policy"] = {}
        return data

    def set_setting(self, key: str, value: Any) -> None:
        with self._lock, self._connection:
            self._connection.execute(
                """
                INSERT INTO settings (key, value_json, updated_at) VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
                """,
                (key, json.dumps(value, ensure_ascii=False), now_iso()),
            )

    def get_setting(self, key: str, default: Any = None) -> Any:
        with self._lock:
            row = self._connection.execute("SELECT value_json FROM settings WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def all_settings(self) -> dict[str, Any]:
        with self._lock:
            rows = self._connection.execute("SELECT key, value_json FROM settings").fetchall()
        return {row[0]: json.loads(row[1]) for row in rows}

    def seen(self, path: Path, size: int, mtime: float) -> bool:
        with self._lock:
            row = self._connection.execute(
                "SELECT size, mtime FROM watch_seen WHERE path = ?", (str(path.resolve()),)
            ).fetchone()
        return bool(row and int(row[0]) == size and float(row[1]) == mtime)

    def mark_seen(self, path: Path, size: int, mtime: float) -> None:
        with self._lock, self._connection:
            self._connection.execute(
                """
                INSERT INTO watch_seen(path, size, mtime, queued_at) VALUES (?, ?, ?, ?)
                ON CONFLICT(path) DO UPDATE SET size = excluded.size, mtime = excluded.mtime,
                    queued_at = excluded.queued_at
                """,
                (str(path.resolve()), size, mtime, now_iso()),
            )

    def create_agent_session(self, session: dict[str, Any]) -> dict[str, Any]:
        with self._lock, self._connection:
            self._connection.execute(
                """
                INSERT INTO agent_sessions (
                    id, created_at, updated_at, status, title, skill_path,
                    model_profile_path, video_path, job_id, runtime_id,
                    intervention_mode, reasoning_effort, runtime_snapshot_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session["id"], session["created_at"], session["updated_at"],
                    session["status"], session["title"], session.get("skill_path"),
                    session.get("model_profile_path"), session.get("video_path"), session.get("job_id"),
                    session.get("runtime_id"), session.get("intervention_mode"),
                    session.get("reasoning_effort"),
                    json.dumps(session.get("runtime_snapshot") or {}, ensure_ascii=False),
                ),
            )
        return self.get_agent_session(session["id"]) or session

    def update_agent_session(self, session_id: str, **fields: Any) -> None:
        allowed = {"status", "title", "skill_path", "model_profile_path", "video_path", "job_id"}
        if set(fields) - allowed:
            raise ValueError("Agent 会话更新字段无效")
        fields["updated_at"] = now_iso()
        assignments = ", ".join(f"{name} = ?" for name in fields)
        with self._lock, self._connection:
            self._connection.execute(
                f"UPDATE agent_sessions SET {assignments} WHERE id = ?",
                [*fields.values(), session_id],
            )

    def get_agent_session(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM agent_sessions WHERE id = ?", (session_id,)
            ).fetchone()
        if not row:
            return None
        session = dict(row)
        session["runtime_snapshot"] = json.loads(session.pop("runtime_snapshot_json") or "{}")
        session["messages"] = self.list_agent_messages(session_id)
        session["decisions"] = self.list_agent_decisions(session_id)
        return session

    def list_agent_sessions(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM agent_sessions ORDER BY updated_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(row) for row in rows]

    def add_agent_message(
        self, session_id: str, role: str, content: str, metadata: dict[str, Any] | None = None
    ) -> None:
        with self._lock, self._connection:
            self._connection.execute(
                "INSERT INTO agent_messages(session_id, created_at, role, content, metadata_json) VALUES (?, ?, ?, ?, ?)",
                (session_id, now_iso(), role, content, json.dumps(metadata or {}, ensure_ascii=False)),
            )

    def list_agent_messages(self, session_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM agent_messages WHERE session_id = ? ORDER BY id", (session_id,)
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["metadata"] = json.loads(item.pop("metadata_json"))
            result.append(item)
        return result

    def add_agent_decision(
        self, session_id: str, action: str, reason: str, evidence: dict[str, Any] | None = None
    ) -> None:
        with self._lock, self._connection:
            self._connection.execute(
                "INSERT INTO agent_decisions(session_id, created_at, action, reason, evidence_json) VALUES (?, ?, ?, ?, ?)",
                (session_id, now_iso(), action, reason, json.dumps(evidence or {}, ensure_ascii=False)),
            )

    def list_agent_decisions(self, session_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM agent_decisions WHERE session_id = ? ORDER BY id", (session_id,)
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["evidence"] = json.loads(item.pop("evidence_json"))
            result.append(item)
        return result

    def add_agent_experience(
        self, *, job_id: str, session_id: str | None, skill_id: str | None,
        model_profile_id: str | None, failure_code: str | None, action: str,
        outcome: str, summary: str, evidence: dict[str, Any] | None = None,
    ) -> int:
        timestamp = now_iso()
        with self._lock, self._connection:
            cursor = self._connection.execute(
                """
                INSERT INTO agent_experiences(
                    created_at, updated_at, job_id, session_id, skill_id,
                    model_profile_id, failure_code, action, outcome, summary, evidence_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    timestamp, timestamp, job_id, session_id, skill_id,
                    model_profile_id, failure_code, action, outcome, summary,
                    json.dumps(evidence or {}, ensure_ascii=False),
                ),
            )
            return int(cursor.lastrowid)

    def resolve_agent_experiences(self, job_id: str, outcome: str) -> None:
        with self._lock, self._connection:
            self._connection.execute(
                """
                UPDATE agent_experiences SET outcome = ?, updated_at = ?
                WHERE job_id = ? AND outcome IN ('recovery_queued', 'retrying')
                """,
                (outcome, now_iso(), job_id),
            )

    def similar_agent_experiences(
        self, failure_code: str, skill_id: str | None = None, limit: int = 5
    ) -> list[dict[str, Any]]:
        parameters: list[Any] = [failure_code]
        skill_clause = ""
        if skill_id:
            skill_clause = " AND (skill_id = ? OR skill_id IS NULL)"
            parameters.append(skill_id)
        parameters.append(limit)
        with self._lock:
            rows = self._connection.execute(
                f"""
                SELECT * FROM agent_experiences
                WHERE failure_code = ?{skill_clause}
                ORDER BY CASE outcome WHEN 'succeeded' THEN 0 WHEN 'completed' THEN 1 ELSE 2 END,
                         updated_at DESC LIMIT ?
                """,
                parameters,
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["evidence"] = json.loads(item.pop("evidence_json"))
            result.append(item)
        return result

    def agent_context(self, skill_id: str | None = None, limit: int = 20) -> dict[str, Any]:
        """Return a compact, task-safe memory snapshot consumed by the child Agent."""
        parameters: list[Any] = []
        clause = ""
        if skill_id:
            clause = "WHERE skill_id = ? OR skill_id IS NULL"
            parameters.append(skill_id)
        parameters.append(limit)
        with self._lock:
            rows = self._connection.execute(
                f"SELECT * FROM agent_experiences {clause} ORDER BY updated_at DESC LIMIT ?",
                parameters,
            ).fetchall()
        experiences = []
        for row in rows:
            item = dict(row)
            item["evidence"] = json.loads(item.pop("evidence_json") or "{}")
            experiences.append(item)
        return {
            "schema_version": 1,
            "experience": {
                "similar": experiences,
                "summary": self.agent_experience_summary(),
            },
        }

    def agent_recovery_attempts(self, job_id: str) -> int:
        with self._lock:
            row = self._connection.execute(
                """
                SELECT COUNT(*) FROM agent_experiences
                WHERE job_id = ? AND outcome IN ('recovery_queued', 'retrying', 'succeeded')
                """,
                (job_id,),
            ).fetchone()
        return int(row[0] or 0)

    def agent_experience_summary(self) -> dict[str, Any]:
        with self._lock:
            totals = self._connection.execute(
                """
                SELECT COUNT(*) AS total,
                    SUM(CASE WHEN outcome IN ('succeeded', 'completed') THEN 1 ELSE 0 END) AS successes,
                    SUM(CASE WHEN outcome IN ('failed', 'paused') THEN 1 ELSE 0 END) AS failures
                FROM agent_experiences
                """
            ).fetchone()
            recent = self._connection.execute(
                "SELECT * FROM agent_experiences ORDER BY updated_at DESC LIMIT 5"
            ).fetchall()
        items = []
        for row in recent:
            item = dict(row)
            item["evidence"] = json.loads(item.pop("evidence_json"))
            items.append(item)
        return {
            "total": int(totals["total"] or 0),
            "successes": int(totals["successes"] or 0),
            "failures": int(totals["failures"] or 0),
            "recent": items,
        }

    def add_checkpoint(self, job_id: str, name: str, step: int | None, state: dict[str, Any]) -> int:
        with self._lock, self._connection:
            cursor = self._connection.execute(
                "INSERT INTO task_checkpoints(job_id, created_at, name, step, state_json) VALUES (?, ?, ?, ?, ?)",
                (job_id, now_iso(), name, step, json.dumps(state, ensure_ascii=False)),
            )
            return int(cursor.lastrowid)

    def add_task_event(self, job_id: str, event_type: str, payload: dict[str, Any] | None = None) -> int:
        with self._lock, self._connection:
            cursor = self._connection.execute(
                "INSERT INTO task_events(job_id, created_at, event_type, payload_json) VALUES (?, ?, ?, ?)",
                (job_id, now_iso(), event_type, json.dumps(payload or {}, ensure_ascii=False)),
            )
            return int(cursor.lastrowid)

    def add_task_artifact(
        self, job_id: str, kind: str, path: str, sha256: str | None = None
    ) -> int:
        with self._lock, self._connection:
            cursor = self._connection.execute(
                "INSERT INTO task_artifacts(job_id, created_at, kind, path, sha256) VALUES (?, ?, ?, ?, ?)",
                (job_id, now_iso(), kind, path, sha256),
            )
            return int(cursor.lastrowid)

    def skill_states(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            rows = self._connection.execute("SELECT * FROM skills").fetchall()
        return {
            str(row["skill_id"]): {
                "enabled": bool(row["enabled"]),
                "use_count": int(row["use_count"]),
                "installed_path": row["installed_path"],
            }
            for row in rows
        }

    def set_skill_state(
        self, skill_id: str, *, enabled: bool | None = None,
        installed_path: str | None = None, increment_use: bool = False
    ) -> None:
        current = self.skill_states().get(skill_id, {})
        next_enabled = bool(current.get("enabled", True) if enabled is None else enabled)
        use_count = int(current.get("use_count", 0)) + (1 if increment_use else 0)
        next_path = installed_path if installed_path is not None else current.get("installed_path")
        with self._lock, self._connection:
            self._connection.execute(
                """
                INSERT INTO skills(skill_id, enabled, use_count, installed_path, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(skill_id) DO UPDATE SET enabled=excluded.enabled,
                    use_count=excluded.use_count, installed_path=excluded.installed_path,
                    updated_at=excluded.updated_at
                """,
                (skill_id, int(next_enabled), use_count, next_path, now_iso()),
            )

    def delete_skill_state(self, skill_id: str) -> None:
        with self._lock, self._connection:
            self._connection.execute("DELETE FROM skills WHERE skill_id = ?", (skill_id,))

    def save_provider(self, provider_id: str, config: dict[str, Any]) -> None:
        clean = dict(config)
        for key in list(clean):
            if "key" in key.lower() or "secret" in key.lower() or "token" in key.lower():
                clean.pop(key)
        timestamp = now_iso()
        with self._lock, self._connection:
            self._connection.execute(
                """
                INSERT INTO providers(id, created_at, updated_at, config_json) VALUES (?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET updated_at=excluded.updated_at,
                    config_json=excluded.config_json
                """,
                (provider_id, timestamp, timestamp, json.dumps(clean, ensure_ascii=False)),
            )

    def provider_configs(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            rows = self._connection.execute("SELECT id, config_json FROM providers").fetchall()
        return {str(row["id"]): json.loads(row["config_json"]) for row in rows}

    def model_profile_records(self) -> list[dict[str, Any]]:
        """Return persisted profile snapshots used to recover bundle-local files."""
        with self._lock:
            rows = self._connection.execute(
                "SELECT id, profile_json, sha256 FROM model_profiles ORDER BY id"
            ).fetchall()
        records = []
        for row in rows:
            try:
                profile = json.loads(row["profile_json"])
            except (TypeError, json.JSONDecodeError):
                continue
            records.append({
                "id": str(row["id"]),
                "profile": profile,
                "sha256": row["sha256"],
            })
        return records

    def save_model_profile_record(self, profile_id: str, profile: dict[str, Any], sha256: str) -> None:
        timestamp = now_iso()
        with self._lock, self._connection:
            self._connection.execute(
                """
                INSERT INTO model_profiles(id, created_at, updated_at, profile_json, sha256)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET updated_at=excluded.updated_at,
                    profile_json=excluded.profile_json, sha256=excluded.sha256
                """,
                (profile_id, timestamp, timestamp, json.dumps(profile, ensure_ascii=False), sha256),
            )

    def delete_model_profile_record(self, profile_id: str) -> None:
        with self._lock, self._connection:
            self._connection.execute("DELETE FROM model_profiles WHERE id = ?", (profile_id,))

    def list_checkpoints(self, job_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM task_checkpoints WHERE job_id = ? ORDER BY id DESC", (job_id,)
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["state"] = json.loads(item.pop("state_json"))
            result.append(item)
        return result

    def close(self) -> None:
        with self._lock:
            self._connection.close()
