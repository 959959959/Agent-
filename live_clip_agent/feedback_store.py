"""SQLite knowledge and human-feedback store for ranking iteration."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any


SCHEMA = """
CREATE TABLE IF NOT EXISTS products (product_id TEXT PRIMARY KEY, data_json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS live_sessions (session_id TEXT PRIMARY KEY, source_path TEXT, data_json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS sentences (sentence_id TEXT PRIMARY KEY, session_id TEXT NOT NULL, start_ms INTEGER, end_ms INTEGER, data_json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS visual_events (event_id TEXT PRIMARY KEY, session_id TEXT NOT NULL, start_ms INTEGER, end_ms INTEGER, data_json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS clip_candidates (candidate_id TEXT PRIMARY KEY, session_id TEXT NOT NULL, score REAL, data_json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS published_clips (clip_id TEXT PRIMARY KEY, session_id TEXT NOT NULL, candidate_id TEXT, data_json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS user_edits (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, candidate_id TEXT, action TEXT NOT NULL, before_json TEXT, after_json TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS performance_metrics (id INTEGER PRIMARY KEY AUTOINCREMENT, clip_id TEXT NOT NULL, metric TEXT NOT NULL, value REAL NOT NULL, recorded_at TEXT DEFAULT CURRENT_TIMESTAMP);
"""


class FeedbackStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as connection:
            with connection:
                connection.executescript(SCHEMA)

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        return connection

    def save_analysis(self, session_id: str, source_path: str, asr: dict[str, Any], vision: dict[str, Any], candidates: list[dict[str, Any]]) -> None:
        with closing(self.connect()) as connection:
            with connection:
                connection.execute("INSERT OR REPLACE INTO live_sessions VALUES (?, ?, ?)", (session_id, source_path, _json({"asr_schema": asr.get("schema_version")})))
                for sentence in asr.get("sentences", []):
                    connection.execute("INSERT OR REPLACE INTO sentences VALUES (?, ?, ?, ?, ?)", (sentence["sentence_id"], session_id, sentence["start_ms"], sentence["end_ms"], _json(sentence)))
                for event in vision.get("events", []):
                    connection.execute("INSERT OR REPLACE INTO visual_events VALUES (?, ?, ?, ?, ?)", (event["event_id"], session_id, event["start_ms"], event["end_ms"], _json(event)))
                for candidate in candidates:
                    connection.execute("INSERT OR REPLACE INTO clip_candidates VALUES (?, ?, ?, ?)", (candidate["candidate_id"], session_id, candidate.get("content_score"), _json(candidate)))

    def record_edit(self, session_id: str, candidate_id: str | None, action: str, before: Any = None, after: Any = None) -> int:
        with closing(self.connect()) as connection:
            with connection:
                cursor = connection.execute("INSERT INTO user_edits(session_id, candidate_id, action, before_json, after_json) VALUES (?, ?, ?, ?, ?)", (session_id, candidate_id, action, _json(before), _json(after)))
                return int(cursor.lastrowid)


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)
