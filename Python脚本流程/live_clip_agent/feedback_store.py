"""SQLite knowledge and human-feedback store for ranking iteration."""

from __future__ import annotations

import json
import difflib
import re
import statistics
import sqlite3
import uuid
from copy import deepcopy
from contextlib import closing
from pathlib import Path
from typing import Any

from .learning_strategy import build_strategy_profile, canary_bucket, score_timeline_against_strategy


# A correction saved through the human-review endpoint is already an explicit
# human decision, so it becomes reusable ASR memory after the first review.
_SUBTITLE_CORRECTION_MIN_SAMPLES = 1
_SUBTITLE_CORRECTION_MAX_TOKEN_LENGTH = 12
_SUBTITLE_NUMBER_CHARS = set("0123456789零〇一二两三四五六七八九十百千万亿兆")
_SUBTITLE_WORD_CHARS = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fffA-Za-z]")


SCHEMA = """
CREATE TABLE IF NOT EXISTS products (product_id TEXT PRIMARY KEY, data_json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS live_sessions (session_id TEXT PRIMARY KEY, source_path TEXT, data_json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS sentences (sentence_id TEXT PRIMARY KEY, session_id TEXT NOT NULL, start_ms INTEGER, end_ms INTEGER, data_json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS visual_events (event_id TEXT PRIMARY KEY, session_id TEXT NOT NULL, start_ms INTEGER, end_ms INTEGER, data_json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS clip_candidates (candidate_id TEXT PRIMARY KEY, session_id TEXT NOT NULL, score REAL, data_json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS published_clips (clip_id TEXT PRIMARY KEY, session_id TEXT NOT NULL, candidate_id TEXT, data_json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS user_edits (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, candidate_id TEXT, action TEXT NOT NULL, before_json TEXT, after_json TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS review_feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    candidate_id TEXT NOT NULL,
    skill_id TEXT,
    category_id TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL,
    reason_codes_json TEXT NOT NULL DEFAULT '[]',
    correct_start_ms INTEGER,
    correct_end_ms INTEGER,
    correct_start_text TEXT NOT NULL DEFAULT '',
    correct_end_text TEXT NOT NULL DEFAULT '',
    original_start_ms INTEGER,
    original_end_ms INTEGER,
    visual_profile_json TEXT NOT NULL DEFAULT '{}',
    subtitle_corrections_json TEXT NOT NULL DEFAULT '[]',
    comment TEXT NOT NULL DEFAULT '',
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_review_feedback_candidate
    ON review_feedback(session_id, candidate_id, created_at);
CREATE TABLE IF NOT EXISTS plan_feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id TEXT NOT NULL,
    skill_id TEXT,
    source_plan_sha256 TEXT NOT NULL,
    final_plan_sha256 TEXT NOT NULL,
    review_mode TEXT NOT NULL DEFAULT 'calibration',
    outcome TEXT NOT NULL,
    operations_json TEXT NOT NULL DEFAULT '[]',
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(task_id, final_plan_sha256)
);
CREATE INDEX IF NOT EXISTS idx_plan_feedback_skill
    ON plan_feedback(skill_id, created_at);
CREATE TABLE IF NOT EXISTS performance_metrics (id INTEGER PRIMARY KEY AUTOINCREMENT, clip_id TEXT NOT NULL, metric TEXT NOT NULL, value REAL NOT NULL, recorded_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS reference_samples (
    reference_id TEXT PRIMARY KEY,
    skill_id TEXT,
    source_path TEXT NOT NULL,
    status TEXT NOT NULL,
    data_json TEXT NOT NULL DEFAULT '{}',
    error TEXT NOT NULL DEFAULT '',
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_reference_samples_skill ON reference_samples(skill_id, status, created_at);
CREATE TABLE IF NOT EXISTS strategy_versions (
    strategy_id TEXT PRIMARY KEY,
    skill_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    status TEXT NOT NULL,
    parent_strategy_id TEXT,
    profile_hash TEXT NOT NULL,
    profile_json TEXT NOT NULL,
    rollout_percent INTEGER NOT NULL DEFAULT 0,
    reason TEXT NOT NULL DEFAULT '',
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
    activated_at TEXT,
    rolled_back_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_strategy_versions_skill ON strategy_versions(skill_id, status, version);
CREATE TABLE IF NOT EXISTS strategy_evaluations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    strategy_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    skill_id TEXT NOT NULL,
    selected_mode TEXT NOT NULL DEFAULT 'baseline',
    candidate_score REAL NOT NULL,
    baseline_score REAL NOT NULL,
    quality_passed INTEGER NOT NULL DEFAULT 0,
    metrics_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(strategy_id, task_id)
);
CREATE INDEX IF NOT EXISTS idx_strategy_evaluations_strategy ON strategy_evaluations(strategy_id, created_at);
"""


def _normalize_subtitle_corrections(values: list[dict[str, str]] | None) -> list[dict[str, str]]:
    """Keep human subtitle edits explicit and bounded before they become memory."""
    normalized: list[dict[str, str]] = []
    for item in values or []:
        if not isinstance(item, dict):
            continue
        original = str(item.get("original") or "").strip()
        corrected = str(item.get("corrected") or "").strip()
        if not original or not corrected or original == corrected:
            continue
        if len(original) > 500 or len(corrected) > 500:
            continue
        normalized.append({"original": original, "corrected": corrected})
    return normalized[:50]


def _extract_token_corrections(original: str, corrected: str) -> list[tuple[str, str]]:
    """Extract bounded replacement pairs from a manually corrected sentence."""
    pairs: list[tuple[str, str]] = []
    matcher = difflib.SequenceMatcher(None, original, corrected, autojunk=False)
    for tag, start, end, new_start, new_end in matcher.get_opcodes():
        if tag != "replace":
            continue
        wrong = original[start:end].strip()
        right = corrected[new_start:new_end].strip()
        if not _safe_correction_token(wrong, right):
            continue
        pairs.append((wrong, right))
    return list(dict.fromkeys(pairs))


def _safe_correction_token(wrong: str, right: str) -> bool:
    if not wrong or not right or wrong == right:
        return False
    if len(wrong) < 2 or len(right) < 2:
        return False
    if len(wrong) > _SUBTITLE_CORRECTION_MAX_TOKEN_LENGTH or len(right) > _SUBTITLE_CORRECTION_MAX_TOKEN_LENGTH:
        return False
    if any(char in _SUBTITLE_NUMBER_CHARS for char in wrong + right):
        return False
    if not _SUBTITLE_WORD_CHARS.search(wrong) or not _SUBTITLE_WORD_CHARS.search(right):
        return False
    # Ignore sentence-scale rewrites and punctuation-only changes.  A phrase
    # such as a misheard product term remains learnable when it is bounded.
    return len(wrong) + len(right) <= 20


def _contextual_correction(original: str, corrected: str) -> tuple[str, str] | None:
    """Keep the changed core plus context when token diffs are only one char."""
    prefix = 0
    while prefix < min(len(original), len(corrected)) and original[prefix] == corrected[prefix]:
        prefix += 1
    suffix = 0
    while (
        suffix < len(original) - prefix
        and suffix < len(corrected) - prefix
        and original[len(original) - suffix - 1] == corrected[len(corrected) - suffix - 1]
    ):
        suffix += 1
    start = max(0, prefix - 2)
    old_end = min(len(original), len(original) - suffix + 2)
    new_end = min(len(corrected), len(corrected) - suffix + 2)
    wrong, right = original[start:old_end].strip(), corrected[start:new_end].strip()
    if len(wrong) < 4 or len(right) < 4 or len(wrong) > 40 or len(right) > 40 or wrong == right:
        return None
    return wrong, right


def _bounded_unique(values: Any, limit: int = 30) -> list[str]:
    result: list[str] = []
    for value in values or []:
        text = str(value or "").strip()
        if text and text not in result:
            result.append(text[:120])
        if len(result) >= limit:
            break
    return result


def _subtitle_segmentation_evidence(
    before: Any,
    after: Any,
) -> dict[str, Any]:
    """Extract reusable line-break evidence from a human subtitle edit.

    Whole-plan reviews preserve the original and edited subtitle lines.  The
    old calibration only kept the text replacement and silently discarded the
    actual break locations.  Keep a small, source-grounded profile instead of
    memorising complete sentences: the next ASR run can apply the same break
    before/after anchors when those words are present.
    """
    def lines(value: Any) -> list[str]:
        if isinstance(value, list):
            raw = value
        else:
            raw = str(value or "").splitlines()
        return [re.sub(r"\s+", "", str(item or "")).strip() for item in raw if str(item or "").strip()]

    before_lines = lines(before)
    after_lines = lines(after)
    if len(after_lines) < 2:
        return {}
    # Do not infer a preference from a malformed edit that changed the text
    # itself; subtitle corrections and line-break learning are separate paths.
    if "".join(before_lines) and "".join(before_lines) != "".join(after_lines):
        if not before_lines or not after_lines:
            return {}
        similarity = difflib.SequenceMatcher(
            None, "".join(before_lines), "".join(after_lines), autojunk=False
        ).ratio()
        if similarity < 0.82:
            return {}

    before_phrases: list[str] = []
    after_phrases: list[str] = []
    connector_counts: dict[str, int] = {}
    line_lengths: list[int] = []
    connectors = (
        "然后", "但是", "所以", "因为", "如果", "不过", "而且", "同时",
        "接下来", "也就是说", "其实", "现在", "最后", "另外", "其中",
    )
    for index, line in enumerate(after_lines):
        line_lengths.append(len(line))
        if index >= len(after_lines) - 1:
            continue
        next_line = after_lines[index + 1]
        # Keep short anchors.  Long sentence memorisation would overfit one
        # product and would not generalise to another live source.
        if len(line) >= 2:
            after_phrases.append(line[-min(8, len(line)):])
        if len(next_line) >= 2:
            after_phrases.append(next_line[:min(8, len(next_line))])
            for connector in connectors:
                if next_line.startswith(connector):
                    connector_counts[connector] = connector_counts.get(connector, 0) + 1
                    before_phrases.append(connector)
                    break
        # A short prefix/suffix is useful when a future ASR differs by one
        # character; deterministic boundary matching still requires the
        # phrase to exist in the current transcript.
        if len(line) >= 4:
            before_phrases.append(line[-min(6, len(line)):])
        if len(next_line) >= 4:
            before_phrases.append(next_line[:min(6, len(next_line))])
    return {
        "sample_count": 1,
        "boundary_count": max(0, len(after_lines) - 1),
        "before_phrases": list(dict.fromkeys(before_phrases))[:12],
        "after_phrases": list(dict.fromkeys(after_phrases))[:12],
        "connector_counts": connector_counts,
        "line_lengths": line_lengths[:30],
        "example": after_lines[:20],
    }


def _merge_subtitle_segmentation(
    target: dict[str, Any], evidence: dict[str, Any]
) -> None:
    """Accumulate bounded subtitle segmentation evidence in-place."""
    if not evidence:
        return
    target["sample_count"] = int(target.get("sample_count") or 0) + 1
    target["boundary_count"] = int(target.get("boundary_count") or 0) + int(
        evidence.get("boundary_count") or 0
    )
    for source_key, target_key in (("before_phrases", "before_counts"), ("after_phrases", "after_counts")):
        counts = target.setdefault(target_key, {})
        for phrase in evidence.get(source_key) or []:
            value = str(phrase or "").strip()
            if value:
                counts[value] = counts.get(value, 0) + 1
    connectors = target.setdefault("connector_counts", {})
    for phrase, count in (evidence.get("connector_counts") or {}).items():
        connectors[str(phrase)] = connectors.get(str(phrase), 0) + max(0, int(count or 0))
    target.setdefault("line_lengths", []).extend(
        int(value) for value in (evidence.get("line_lengths") or [])
        if str(value).isdigit()
    )
    examples = target.setdefault("examples", [])
    example = evidence.get("example")
    if isinstance(example, list) and example and example not in examples:
        examples.append(example[:20])


def _build_experience_policy(calibration: dict[str, Any]) -> dict[str, Any]:
    """Project paired-reference/review memory into per-step controls.

    This is deliberately a compact policy, not a second model.  It lets each
    step use the evidence that is relevant to its decision while keeping ASR
    and vision grounded in the current source media.
    """
    visual = calibration.get("reference_visual_preferences") or {}
    audio = calibration.get("reference_audio_preferences") or {}
    positive_ranker_phrases = _bounded_unique(audio.get("phrase_examples"), 120)
    negative_ranker_phrases = _bounded_unique(audio.get("negative_phrase_examples"), 160)
    subtitle = {
        "corrections": calibration.get("learned_subtitle_corrections") or calibration.get("subtitle_corrections") or [],
        "preferred_start_phrases": _bounded_unique(calibration.get("start_phrases"), 20),
        "preferred_end_phrases": _bounded_unique(calibration.get("end_phrases"), 20),
        "segmentation": calibration.get("subtitle_segmentation") or {},
    }
    return {
        "schema_version": 1,
        "source": "program_reference_samples_only",
        "temporal_ranker": {
            "model": "reference_char_ngram_log_odds",
            "training_source": "program_reference_samples_only",
            "positive_phrases": positive_ranker_phrases,
            "negative_phrases": negative_ranker_phrases,
            "positive_count": len(positive_ranker_phrases),
            "negative_count": len(negative_ranker_phrases),
        },
        "confidence": calibration.get("confidence", 0),
        "asr": {
            "preferred_terms": _bounded_unique(audio.get("phrase_examples"), 20),
            "preferred_structures": _bounded_unique(
                (audio.get("structure_counts") or {}).keys(), 12
            ),
            "preferred_content_kinds": _bounded_unique(
                (audio.get("content_kind_counts") or {}).keys(), 12
            ),
            "preferred_start_phrases": subtitle["preferred_start_phrases"],
            "preferred_end_phrases": subtitle["preferred_end_phrases"],
            "subtitle_corrections": subtitle["corrections"][:30],
            "segmentation": subtitle["segmentation"],
            "protected_facts": ["价格", "数量", "尺码", "材质", "颜色"],
        },
        "audio": {
            "positive": {
                "phrases": _bounded_unique(audio.get("phrase_examples"), 30),
                "structures": dict(list((audio.get("structure_counts") or {}).items())[:20]),
                "content_kinds": dict(list((audio.get("content_kind_counts") or {}).items())[:20]),
            },
            "negative": {
                "phrases": _bounded_unique(audio.get("negative_phrase_examples"), 40),
                "terms": dict(list((audio.get("negative_key_term_counts") or {}).items())[:30]),
                "structures": dict(list((audio.get("negative_structure_counts") or {}).items())[:20]),
            },
        },
        "visual": {
            "preferred_opening_state": visual.get("preferred_opening_state"),
            "preferred_ending_state": visual.get("preferred_ending_state"),
            "opening_quality_median": visual.get("opening_quality_median"),
            "ending_quality_median": visual.get("ending_quality_median"),
            "continuous_product_display_preferred": visual.get("continuous_product_display_preferred"),
            "display_coverage_ratio_median": visual.get("display_coverage_ratio_median"),
            "display_run_count_median": visual.get("display_run_count_median"),
            "visual_state_changes_median": visual.get("visual_state_changes_median"),
            "transition_style": visual.get("transition_style"),
        },
        "subtitle": subtitle,
        "flow": {
            "smoothness_score_median": audio.get("smoothness_score_median"),
            "pacing_fit_median": audio.get("pacing_fit_median"),
            "transition_fit_median": audio.get("transition_fit_median"),
            "median_segment_duration_ms": audio.get("duration_median_ms"),
            "speech_density_median": audio.get("speech_density_median"),
            "preferred_structure_transitions": dict(list((audio.get("structure_transitions") or {}).items())[:20]),
            "preferred_content_kind_transitions": dict(list((audio.get("content_kind_transitions") or {}).items())[:20]),
            "transition_style": visual.get("transition_style"),
        },
        "quality": {
            "duration_error_tolerance_ms": 600,
            "smoothness_score_median": audio.get("smoothness_score_median"),
            "visual_coverage_target": visual.get("display_coverage_ratio_median"),
        },
    }


class FeedbackStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as connection:
            with connection:
                connection.executescript(SCHEMA)
                self._ensure_columns(connection)

    @staticmethod
    def _ensure_columns(connection: sqlite3.Connection) -> None:
        """Migrate databases created before feedback was linked to a Skill."""
        columns = {str(row[1]) for row in connection.execute("PRAGMA table_info(review_feedback)")}
        if "skill_id" not in columns:
            connection.execute("ALTER TABLE review_feedback ADD COLUMN skill_id TEXT")
        if "category_id" not in columns:
            connection.execute("ALTER TABLE review_feedback ADD COLUMN category_id TEXT NOT NULL DEFAULT ''")
        if "correct_start_text" not in columns:
            connection.execute("ALTER TABLE review_feedback ADD COLUMN correct_start_text TEXT NOT NULL DEFAULT ''")
        if "correct_end_text" not in columns:
            connection.execute("ALTER TABLE review_feedback ADD COLUMN correct_end_text TEXT NOT NULL DEFAULT ''")
        if "original_start_ms" not in columns:
            connection.execute("ALTER TABLE review_feedback ADD COLUMN original_start_ms INTEGER")
        if "original_end_ms" not in columns:
            connection.execute("ALTER TABLE review_feedback ADD COLUMN original_end_ms INTEGER")
        if "visual_profile_json" not in columns:
            connection.execute("ALTER TABLE review_feedback ADD COLUMN visual_profile_json TEXT NOT NULL DEFAULT '{}'")
        if "subtitle_corrections_json" not in columns:
            connection.execute("ALTER TABLE review_feedback ADD COLUMN subtitle_corrections_json TEXT NOT NULL DEFAULT '[]'")

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        return connection

    def save_analysis(
        self,
        session_id: str,
        source_path: str,
        asr: dict[str, Any],
        vision: dict[str, Any],
        candidates: list[dict[str, Any]],
        skill_id: str | None = None,
    ) -> None:
        with closing(self.connect()) as connection:
            with connection:
                connection.execute(
                    "INSERT OR REPLACE INTO live_sessions VALUES (?, ?, ?)",
                    (session_id, source_path, _json({"asr_schema": asr.get("schema_version"), "skill_id": skill_id})),
                )
                for sentence in asr.get("sentences", []):
                    connection.execute("INSERT OR REPLACE INTO sentences VALUES (?, ?, ?, ?, ?)", (sentence["sentence_id"], session_id, sentence["start_ms"], sentence["end_ms"], _json(sentence)))
                for event in vision.get("events", []):
                    connection.execute("INSERT OR REPLACE INTO visual_events VALUES (?, ?, ?, ?, ?)", (event["event_id"], session_id, event["start_ms"], event["end_ms"], _json(event)))
                for candidate in candidates:
                    connection.execute("INSERT OR REPLACE INTO clip_candidates VALUES (?, ?, ?, ?)", (candidate["candidate_id"], session_id, candidate.get("content_score"), _json(candidate)))

    def upsert_reference_sample(
        self,
        reference_id: str,
        source_path: str,
        *,
        skill_id: str | None = None,
        status: str = "queued",
        data: dict[str, Any] | None = None,
        error: str = "",
    ) -> None:
        with closing(self.connect()) as connection:
            with connection:
                connection.execute(
                    """
                    INSERT INTO reference_samples(
                        reference_id, skill_id, source_path, status, data_json, error, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                    ON CONFLICT(reference_id) DO UPDATE SET
                        skill_id=excluded.skill_id,
                        source_path=excluded.source_path,
                        status=excluded.status,
                        data_json=excluded.data_json,
                        error=excluded.error,
                        updated_at=CURRENT_TIMESTAMP
                    """,
                    (str(reference_id), skill_id, str(source_path), str(status), _json(data or {}), str(error or "")),
                )

    def list_reference_samples(self, skill_id: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM reference_samples"
        params: list[Any] = []
        if skill_id:
            query += " WHERE skill_id = ? OR skill_id IS NULL"
            params.append(str(skill_id))
        query += " ORDER BY created_at DESC, reference_id DESC"
        with closing(self.connect()) as connection:
            rows = connection.execute(query, params).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            try:
                item["data"] = json.loads(item.pop("data_json") or "{}")
            except (TypeError, json.JSONDecodeError):
                item["data"] = {}
            item["source_exists"] = Path(str(item.get("source_path") or "")).is_file()
            result.append(item)
        return result

    def reference_calibration(self, skill_id: str | None = None) -> dict[str, Any]:
        samples = [
            item for item in self.list_reference_samples(skill_id)
            if item.get("status") == "completed"
            and (
                str((item.get("data") or {}).get("source_type") or "") in {
                    "external_finished_clip",
                    "paired_original_and_finished",
                }
                # Older program reference records predate source_type. They
                # remain valid unless their id explicitly identifies a task
                # export, which the reference-only policy must exclude.
                or (
                    not str((item.get("data") or {}).get("source_type") or "")
                    and not str(item.get("reference_id") or "").startswith("task-")
                )
            )
        ]
        opening_states: dict[str, int] = {}
        ending_states: dict[str, int] = {}
        opening_quality: list[float] = []
        ending_quality: list[float] = []
        durations: list[int] = []
        display_coverage: list[float] = []
        display_runs: list[int] = []
        state_changes: list[int] = []
        duplicate_intervals = 0
        audio_sample_count = 0
        audio_segment_count = 0
        audio_structure_counts: dict[str, int] = {}
        audio_category_counts: dict[str, int] = {}
        audio_kind_counts: dict[str, int] = {}
        audio_key_term_counts: dict[str, int] = {}
        audio_phrase_examples: list[str] = []
        negative_audio_sample_count = 0
        negative_audio_segment_count = 0
        negative_key_term_counts: dict[str, int] = {}
        negative_structure_counts: dict[str, int] = {}
        negative_audio_phrase_examples: list[str] = []
        audio_opening_counts: dict[str, int] = {}
        audio_ending_counts: dict[str, int] = {}
        audio_durations: list[int] = []
        audio_durations_by_structure: dict[str, list[int]] = {}
        audio_speech_density: list[float] = []
        audio_semantic_complete: list[float] = []
        flow_scores: list[float] = []
        flow_pacing: list[float] = []
        flow_transition_fit: list[float] = []
        flow_structure_transitions: dict[str, int] = {}
        flow_kind_transitions: dict[str, int] = {}
        for sample in samples:
            data = sample.get("data") or {}
            profile = data.get("visual_profile") or {}
            for key, counts in (("opening", opening_states), ("ending", ending_states)):
                item = profile.get(key) if isinstance(profile, dict) else None
                state = str((item or {}).get("state") or "unknown")
                if state != "unknown":
                    counts[state] = counts.get(state, 0) + 1
                quality = (item or {}).get("visual_quality")
                try:
                    if quality is not None:
                        (opening_quality if key == "opening" else ending_quality).append(float(quality))
                except (TypeError, ValueError):
                    pass
            for value in (sample.get("data") or {}).get("product_durations_ms", []):
                try:
                    durations.append(int(value))
                except (TypeError, ValueError):
                    continue
            for key, target in (
                ("display_coverage_ratio", display_coverage),
                ("display_run_count", display_runs),
                ("visual_state_changes", state_changes),
            ):
                try:
                    value = data.get(key)
                    if value is not None:
                        target.append(float(value) if key == "display_coverage_ratio" else int(value))
                except (TypeError, ValueError):
                    continue
            try:
                duplicate_intervals += int(data.get("duplicate_source_intervals") or 0)
            except (TypeError, ValueError):
                pass
            audio = data.get("audio_profile") if isinstance(data, dict) else None
            if isinstance(audio, dict) and int(audio.get("segment_count") or 0) > 0:
                audio_sample_count += 1
                audio_segment_count += int(audio.get("segment_count") or 0)
                for source_counts, target_counts in (
                    (audio.get("structure_counts"), audio_structure_counts),
                    (audio.get("category_counts"), audio_category_counts),
                    (audio.get("content_kind_counts"), audio_kind_counts),
                    (audio.get("key_term_counts"), audio_key_term_counts),
                ):
                    if not isinstance(source_counts, dict):
                        continue
                    for key, value in source_counts.items():
                        try:
                            target_counts[str(key)] = target_counts.get(str(key), 0) + int(value)
                        except (TypeError, ValueError):
                            continue
                for key in audio.get("opening_structures") or []:
                    audio_opening_counts[str(key)] = audio_opening_counts.get(str(key), 0) + 1
                for key in audio.get("ending_structures") or []:
                    audio_ending_counts[str(key)] = audio_ending_counts.get(str(key), 0) + 1
                for phrase in audio.get("phrase_examples") or []:
                    text = str(phrase).strip()
                    if text and text not in audio_phrase_examples:
                        audio_phrase_examples.append(text[:80])
                try:
                    if audio.get("duration_median_ms") is not None:
                        audio_durations.append(int(audio["duration_median_ms"]))
                except (TypeError, ValueError):
                    pass
                for key, value in (audio.get("duration_median_by_structure_ms") or {}).items():
                    try:
                        audio_durations_by_structure.setdefault(str(key), []).append(int(value))
                    except (TypeError, ValueError):
                        continue
                for key, target in (
                    ("speech_density_median", audio_speech_density),
                    ("semantic_complete_ratio", audio_semantic_complete),
                ):
                    try:
                        if audio.get(key) is not None:
                            target.append(float(audio[key]))
                    except (TypeError, ValueError):
                        pass
            negative_audio = data.get("negative_audio_profile") if isinstance(data, dict) else None
            if isinstance(negative_audio, dict) and int(negative_audio.get("segment_count") or 0) > 0:
                negative_audio_sample_count += 1
                negative_audio_segment_count += int(negative_audio.get("segment_count") or 0)
                for source_counts, target_counts in (
                    (negative_audio.get("key_term_counts"), negative_key_term_counts),
                    (negative_audio.get("structure_counts"), negative_structure_counts),
                ):
                    if not isinstance(source_counts, dict):
                        continue
                    for key, value in source_counts.items():
                        try:
                            target_counts[str(key)] = target_counts.get(str(key), 0) + int(value)
                        except (TypeError, ValueError):
                            continue
                for phrase in negative_audio.get("phrase_examples") or []:
                    text = str(phrase).strip()
                    if text and text not in negative_audio_phrase_examples:
                        negative_audio_phrase_examples.append(text[:120])
            flow = data.get("flow_profile") if isinstance(data, dict) else None
            if isinstance(flow, dict):
                for key, target in (
                    ("smoothness_score", flow_scores),
                    ("pacing_fit", flow_pacing),
                    ("transition_fit", flow_transition_fit),
                ):
                    try:
                        if flow.get(key) is not None:
                            target.append(float(flow[key]))
                    except (TypeError, ValueError):
                        pass
                for source_counts, target_counts in (
                    (flow.get("structure_transitions"), flow_structure_transitions),
                    (flow.get("content_kind_transitions"), flow_kind_transitions),
                ):
                    if not isinstance(source_counts, dict):
                        continue
                    for key, value in source_counts.items():
                        try:
                            target_counts[str(key)] = target_counts.get(str(key), 0) + int(value)
                        except (TypeError, ValueError):
                            continue
        legacy_continuous = all(
            int((item.get("data") or {}).get("product_candidate_count") or 0) == 1
            and bool((item.get("data") or {}).get("product_durations_ms"))
            for item in samples
        )
        continuous_display = bool(samples) and (
            all(value >= 0.8 for value in display_coverage)
            if display_coverage
            else legacy_continuous
        )
        audio_preferences = {
            "sample_count": audio_sample_count,
            "segment_count": audio_segment_count,
            "structure_counts": dict(sorted(audio_structure_counts.items(), key=lambda item: (-item[1], item[0]))),
            "category_counts": dict(sorted(audio_category_counts.items(), key=lambda item: (-item[1], item[0]))),
            "content_kind_counts": dict(sorted(audio_kind_counts.items(), key=lambda item: (-item[1], item[0]))),
            "key_term_counts": dict(sorted(audio_key_term_counts.items(), key=lambda item: (-item[1], item[0]))[:100]),
            "phrase_examples": audio_phrase_examples[:50],
            "opening_structure_counts": dict(sorted(audio_opening_counts.items(), key=lambda item: (-item[1], item[0]))),
            "ending_structure_counts": dict(sorted(audio_ending_counts.items(), key=lambda item: (-item[1], item[0]))),
            "preferred_opening_structure": _most_common(audio_opening_counts),
            "preferred_ending_structure": _most_common(audio_ending_counts),
            "duration_median_ms": _median_int(audio_durations),
            "duration_median_by_structure_ms": {
                key: _median_int(values) for key, values in audio_durations_by_structure.items()
            },
            "speech_density_median": _median_float(audio_speech_density),
            "semantic_complete_ratio_median": _median_float(audio_semantic_complete),
            "confidence": round(min(1.0, audio_sample_count / 3), 3),
            "flow_sample_count": len(flow_scores),
            "smoothness_score_median": _median_float(flow_scores),
            "pacing_fit_median": _median_float(flow_pacing),
            "transition_fit_median": _median_float(flow_transition_fit),
            "structure_transitions": dict(sorted(flow_structure_transitions.items(), key=lambda item: (-item[1], item[0]))),
            "content_kind_transitions": dict(sorted(flow_kind_transitions.items(), key=lambda item: (-item[1], item[0]))),
            "negative_sample_count": negative_audio_sample_count,
            "negative_segment_count": negative_audio_segment_count,
            "negative_key_term_counts": dict(sorted(negative_key_term_counts.items(), key=lambda item: (-item[1], item[0]))[:100]),
            "negative_structure_counts": dict(sorted(negative_structure_counts.items(), key=lambda item: (-item[1], item[0]))),
            "negative_phrase_examples": negative_audio_phrase_examples[:160],
        }
        return {
            "sample_count": len(samples),
            "opening_states": dict(sorted(opening_states.items(), key=lambda item: (-item[1], item[0]))),
            "ending_states": dict(sorted(ending_states.items(), key=lambda item: (-item[1], item[0]))),
            "preferred_opening_state": _most_common(opening_states),
            "preferred_ending_state": _most_common(ending_states),
            "opening_quality_median": _median_float(opening_quality),
            "ending_quality_median": _median_float(ending_quality),
            "product_durations_ms": durations[:200],
            "display_coverage_ratio_median": _median_float(display_coverage) if display_coverage else (1.0 if legacy_continuous else None),
            "display_run_count_median": _median_float(display_runs) if display_runs else (1.0 if legacy_continuous else None),
            "visual_state_changes_median": _median_float(state_changes),
            "continuous_product_display_preferred": continuous_display,
            "duplicate_source_intervals": duplicate_intervals,
            "allow_source_reuse": False,
            "transition_style": "flash_black",
            "audio_preferences": audio_preferences,
            "training_source": "program_reference_samples_only",
        }

    def active_strategy(self, skill_id: str | None = None) -> dict[str, Any] | None:
        query = "SELECT * FROM strategy_versions WHERE status = 'active'"
        params: list[Any] = []
        if skill_id:
            query += " AND skill_id = ?"
            params.append(str(skill_id))
        query += " ORDER BY version DESC LIMIT 1"
        with closing(self.connect()) as connection:
            row = connection.execute(query, params).fetchone()
        return self._strategy_row(row) if row else None

    def strategy_version(self, strategy_id: str | None) -> dict[str, Any] | None:
        if not strategy_id:
            return None
        with closing(self.connect()) as connection:
            row = connection.execute(
                "SELECT * FROM strategy_versions WHERE strategy_id = ?", (str(strategy_id),)
            ).fetchone()
        return self._strategy_row(row) if row else None

    def strategy_summary(self, skill_id: str | None = None) -> dict[str, Any]:
        query = "SELECT * FROM strategy_versions"
        params: list[Any] = []
        if skill_id:
            query += " WHERE skill_id = ?"
            params.append(str(skill_id))
        query += " ORDER BY version DESC, created_at DESC"
        with closing(self.connect()) as connection:
            rows = connection.execute(query, params).fetchall()
        versions = [self._strategy_row(row) for row in rows]
        versions = [item for item in versions if item]
        return {
            "active": next((item for item in versions if item.get("status") == "active"), None),
            "shadow": [item for item in versions if item.get("status") == "shadow"],
            "recent": versions[:10],
        }

    @staticmethod
    def _strategy_row(row: sqlite3.Row | None) -> dict[str, Any] | None:
        if row is None:
            return None
        item = dict(row)
        try:
            item["profile"] = json.loads(item.pop("profile_json") or "{}")
        except (TypeError, json.JSONDecodeError):
            item["profile"] = {}
        return item

    def ensure_strategy_versions(
        self, skill_id: str | None, calibration: dict[str, Any],
    ) -> dict[str, Any]:
        """Create a first active strategy or a shadow candidate for new evidence."""
        skill_key = str(skill_id or "")
        profile = build_strategy_profile(calibration)
        sample_count = int(profile.get("sample_count") or 0)
        active = self.active_strategy(skill_key)
        result: dict[str, Any] = {
            "active": active,
            "candidate": None,
            "selected": active,
            "selected_mode": "baseline",
            "canary": False,
            "sample_count": sample_count,
        }
        if not skill_key or sample_count < 3 or not profile.get("profile_hash"):
            return result
        with closing(self.connect()) as connection:
            existing = connection.execute(
                "SELECT * FROM strategy_versions WHERE skill_id = ? AND profile_hash = ? ORDER BY version DESC LIMIT 1",
                (skill_key, str(profile["profile_hash"])),
            ).fetchone()
            if existing:
                current = self._strategy_row(existing)
                if current and current.get("status") == "shadow":
                    result["candidate"] = current
                elif current and current.get("status") == "active":
                    result["active"] = current
                    result["selected"] = current
                active = result.get("active")
            else:
                row = connection.execute(
                    "SELECT COALESCE(MAX(version), 0) AS version FROM strategy_versions WHERE skill_id = ?",
                    (skill_key,),
                ).fetchone()
                version = int(row["version"] or 0) + 1
                strategy_id = f"{skill_key}:{version}:{uuid.uuid4().hex[:8]}"
                if active is None:
                    status, rollout, reason = "active", 100, "first_reference_strategy"
                else:
                    status, rollout, reason = "shadow", 25, "new_reference_evidence_gray_rollout"
                connection.execute(
                    """
                    INSERT INTO strategy_versions(
                        strategy_id, skill_id, version, status, parent_strategy_id,
                        profile_hash, profile_json, rollout_percent, reason, activated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, CASE WHEN ? = 'active' THEN CURRENT_TIMESTAMP ELSE NULL END)
                    """,
                    (
                        strategy_id, skill_key, version, status,
                        active.get("strategy_id") if active else None,
                        profile["profile_hash"], _json(profile), rollout, reason, status,
                    ),
                )
                created = connection.execute(
                    "SELECT * FROM strategy_versions WHERE strategy_id = ?", (strategy_id,)
                ).fetchone()
                current = self._strategy_row(created)
                connection.commit()
                if status == "active":
                    active = current
                    result["active"] = current
                    result["selected"] = current
                else:
                    result["candidate"] = current
        return result

    def select_strategy_for_task(
        self, skill_id: str | None, calibration: dict[str, Any], subject_id: str,
    ) -> dict[str, Any]:
        result = self.ensure_strategy_versions(skill_id, calibration)
        active = result.get("active")
        candidate = result.get("candidate")
        if candidate and active:
            rollout = max(0, min(100, int(candidate.get("rollout_percent") or 0)))
            if canary_bucket(subject_id, str(candidate.get("strategy_id"))) < rollout:
                result["selected"] = candidate
                result["selected_mode"] = "canary"
                result["canary"] = True
        return result

    def record_strategy_evaluation(
        self, *, strategy_id: str, task_id: str, skill_id: str,
        selected_mode: str, candidate_score: float, baseline_score: float,
        quality_passed: bool, metrics: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with closing(self.connect()) as connection:
            with connection:
                connection.execute(
                    """
                    INSERT INTO strategy_evaluations(
                        strategy_id, task_id, skill_id, selected_mode,
                        candidate_score, baseline_score, quality_passed, metrics_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(strategy_id, task_id) DO UPDATE SET
                        selected_mode=excluded.selected_mode,
                        candidate_score=excluded.candidate_score,
                        baseline_score=excluded.baseline_score,
                        quality_passed=excluded.quality_passed,
                        metrics_json=excluded.metrics_json
                    """,
                    (
                        str(strategy_id), str(task_id), str(skill_id), str(selected_mode or "baseline"),
                        max(0.0, min(1.0, float(candidate_score))),
                        max(0.0, min(1.0, float(baseline_score))),
                        int(bool(quality_passed)), _json(metrics or {}),
                    ),
                )
        return self.manage_strategy(str(strategy_id))

    def manage_strategy(self, strategy_id: str) -> dict[str, Any]:
        strategy = self.strategy_version(strategy_id)
        if not strategy:
            return {"status": "missing", "strategy_id": strategy_id}
        with closing(self.connect()) as connection:
            rows = connection.execute(
                "SELECT * FROM strategy_evaluations WHERE strategy_id = ? ORDER BY created_at ASC, id ASC",
                (strategy_id,),
            ).fetchall()
        evaluations = [dict(row) for row in rows]
        if not evaluations:
            return {"status": strategy.get("status"), "strategy_id": strategy_id, "evaluation_count": 0}
        deltas = [float(row.get("candidate_score") or 0) - float(row.get("baseline_score") or 0) for row in evaluations]
        pass_rate = sum(int(row.get("quality_passed") or 0) for row in evaluations) / len(evaluations)
        average_delta = sum(deltas) / len(deltas)
        decision = "hold"
        if strategy.get("status") == "shadow" and len(evaluations) >= 3:
            if pass_rate < 0.67 or average_delta < 0.02:
                self.rollback_strategy(strategy_id, "gray_evaluation_below_baseline")
                decision = "rollback"
            elif average_delta >= 0.02 and pass_rate >= 0.67:
                self.promote_strategy(strategy_id, "gray_evaluation_improved")
                decision = "promote"
        elif strategy.get("status") == "active" and len(evaluations) >= 3 and average_delta < -0.05:
            self.rollback_strategy(strategy_id, "active_strategy_regression")
            decision = "rollback"
        return {
            "strategy_id": strategy_id,
            "status": strategy.get("status"),
            "evaluation_count": len(evaluations),
            "average_delta": round(average_delta, 4),
            "pass_rate": round(pass_rate, 4),
            "decision": decision,
        }

    def promote_strategy(self, strategy_id: str, reason: str = "") -> None:
        strategy = self.strategy_version(strategy_id)
        if not strategy:
            return
        with closing(self.connect()) as connection:
            with connection:
                connection.execute(
                    "UPDATE strategy_versions SET status = 'rolled_back', rollout_percent = 0, updated_at = CURRENT_TIMESTAMP, rolled_back_at = CURRENT_TIMESTAMP WHERE skill_id = ? AND status = 'active' AND strategy_id != ?",
                    (strategy["skill_id"], strategy_id),
                )
                connection.execute(
                    "UPDATE strategy_versions SET status = 'active', rollout_percent = 100, reason = ?, updated_at = CURRENT_TIMESTAMP, activated_at = CURRENT_TIMESTAMP WHERE strategy_id = ?",
                    (str(reason or "promoted"), strategy_id),
                )

    def rollback_strategy(self, strategy_id: str, reason: str = "") -> None:
        strategy = self.strategy_version(strategy_id)
        if not strategy:
            return
        parent_id = strategy.get("parent_strategy_id")
        with closing(self.connect()) as connection:
            with connection:
                connection.execute(
                    "UPDATE strategy_versions SET status = 'rolled_back', rollout_percent = 0, reason = ?, updated_at = CURRENT_TIMESTAMP, rolled_back_at = CURRENT_TIMESTAMP WHERE strategy_id = ?",
                    (str(reason or "rolled_back"), strategy_id),
                )
                if parent_id:
                    connection.execute(
                        "UPDATE strategy_versions SET status = 'active', rollout_percent = 100, updated_at = CURRENT_TIMESTAMP, activated_at = CURRENT_TIMESTAMP WHERE strategy_id = ?",
                        (parent_id,),
                    )

    def record_timeline_strategy_comparison(
        self, *, task_id: str, skill_id: str, strategy_info: dict[str, Any],
        timeline: dict[str, Any], quality_report: dict[str, Any],
    ) -> dict[str, Any]:
        active = strategy_info.get("active") or {}
        selected = strategy_info.get("selected") or active
        candidate = strategy_info.get("candidate") or selected
        selected_score = score_timeline_against_strategy(timeline, quality_report, selected.get("profile") or {})
        baseline_score = score_timeline_against_strategy(timeline, quality_report, active.get("profile") or {})
        comparison = {
            "strategy_id": selected.get("strategy_id"),
            "active_strategy_id": active.get("strategy_id"),
            "candidate_strategy_id": candidate.get("strategy_id"),
            "selected_mode": strategy_info.get("selected_mode", "baseline"),
            "selected": selected_score,
            "baseline": baseline_score,
            "delta": round(selected_score["score"] - baseline_score["score"], 4),
        }
        if selected.get("strategy_id"):
            comparison["management"] = self.record_strategy_evaluation(
                strategy_id=str(selected["strategy_id"]), task_id=str(task_id), skill_id=str(skill_id),
                selected_mode=str(strategy_info.get("selected_mode", "baseline")),
                candidate_score=selected_score["score"], baseline_score=baseline_score["score"],
                quality_passed=bool(quality_report.get("passed")), metrics=comparison,
            )
        return comparison

    def record_edit(self, session_id: str, candidate_id: str | None, action: str, before: Any = None, after: Any = None) -> int:
        with closing(self.connect()) as connection:
            with connection:
                cursor = connection.execute("INSERT INTO user_edits(session_id, candidate_id, action, before_json, after_json) VALUES (?, ?, ?, ?, ?)", (session_id, candidate_id, action, _json(before), _json(after)))
                return int(cursor.lastrowid)

    def record_plan_feedback(
        self,
        task_id: str,
        source_plan_sha256: str,
        final_plan_sha256: str,
        operations: list[dict[str, Any]] | None = None,
        *,
        skill_id: str | None = None,
        review_mode: str = "calibration",
        outcome: str = "approved",
        metadata: dict[str, Any] | None = None,
    ) -> int:
        """Persist the diff between an agent plan and the human outcome."""
        task = str(task_id or "").strip()
        source = str(source_plan_sha256 or "").strip()
        final = str(final_plan_sha256 or "").strip()
        if not task or not source or not final:
            raise ValueError("plan feedback requires task and plan hashes")
        if review_mode not in {"calibration", "selective", "automatic"}:
            raise ValueError("invalid review mode")
        if outcome not in {"approved", "rejected"}:
            raise ValueError("plan feedback outcome must be approved or rejected")
        bounded_operations = [item for item in (operations or []) if isinstance(item, dict)][:200]
        with closing(self.connect()) as connection:
            with connection:
                existing = connection.execute(
                    "SELECT id FROM plan_feedback WHERE task_id = ? AND final_plan_sha256 = ?",
                    (task, final),
                ).fetchone()
                if existing:
                    return int(existing["id"])
                cursor = connection.execute(
                    """
                    INSERT INTO plan_feedback(
                        task_id, skill_id, source_plan_sha256, final_plan_sha256,
                        review_mode, outcome, operations_json, metadata_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        task,
                        str(skill_id or "") or None,
                        source,
                        final,
                        review_mode,
                        outcome,
                        _json(bounded_operations),
                        _json(metadata or {}),
                    ),
                )
                return int(cursor.lastrowid)

    def list_plan_feedback(
        self, task_id: str | None = None, skill_id: str | None = None, limit: int = 100
    ) -> list[dict[str, Any]]:
        """Return explainable whole-plan feedback for calibration/reporting."""
        clauses: list[str] = []
        params: list[Any] = []
        if task_id:
            clauses.append("task_id = ?")
            params.append(str(task_id))
        if skill_id:
            clauses.append("(skill_id = ? OR skill_id IS NULL)")
            params.append(str(skill_id))
        query = "SELECT * FROM plan_feedback"
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY id DESC LIMIT ?"
        params.append(max(1, int(limit)))
        with closing(self.connect()) as connection:
            rows = connection.execute(query, params).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            for field, fallback in (("operations_json", []), ("metadata_json", {})):
                key = field.removesuffix("_json")
                try:
                    item[key] = json.loads(item.pop(field) or json.dumps(fallback))
                except (TypeError, json.JSONDecodeError):
                    item[key] = fallback
            result.append(item)
        return result

    def record_review(
        self,
        session_id: str,
        candidate_id: str,
        status: str,
        reason_codes: list[str] | None = None,
        correct_start_ms: int | None = None,
        correct_end_ms: int | None = None,
        correct_start_text: str = "",
        correct_end_text: str = "",
        comment: str = "",
        skill_id: str | None = None,
        category_id: str = "",
        original_start_ms: int | None = None,
        original_end_ms: int | None = None,
        visual_events: list[dict[str, Any]] | None = None,
        subtitle_corrections: list[dict[str, str]] | None = None,
    ) -> int:
        if status not in {"satisfied", "rejected", "needs_recut"}:
            raise ValueError("review status must be satisfied, rejected, or needs_recut")
        reasons = [str(item) for item in (reason_codes or []) if str(item)]
        start = int(correct_start_ms) if correct_start_ms is not None else None
        end = int(correct_end_ms) if correct_end_ms is not None else None
        original_start = int(original_start_ms) if original_start_ms is not None else None
        original_end = int(original_end_ms) if original_end_ms is not None else None
        if start is not None and end is not None and end <= start:
            raise ValueError("correct_end_ms must be greater than correct_start_ms")
        if original_start is not None and original_end is not None and original_end <= original_start:
            raise ValueError("original_end_ms must be greater than original_start_ms")
        with closing(self.connect()) as connection:
            with connection:
                cursor = connection.execute(
                    """
                    INSERT INTO review_feedback(
                        session_id, candidate_id, skill_id, category_id, status, reason_codes_json,
                        correct_start_ms, correct_end_ms, correct_start_text,
                        correct_end_text, original_start_ms, original_end_ms,
                        visual_profile_json, subtitle_corrections_json, comment
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        session_id, candidate_id, skill_id, str(category_id or ""), status, _json(reasons), start, end,
                        str(correct_start_text or ""), str(correct_end_text or ""),
                        original_start, original_end,
                        _json(_visual_boundary_profile(
                            visual_events or [],
                            start if start is not None else original_start,
                            end if end is not None else original_end,
                        )),
                        _json(_normalize_subtitle_corrections(subtitle_corrections)),
                        str(comment or ""),
                    ),
                )
                return int(cursor.lastrowid)

    def list_reviews(self, session_id: str, candidate_id: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM review_feedback WHERE session_id = ?"
        params: list[Any] = [session_id]
        if candidate_id:
            query += " AND candidate_id = ?"
            params.append(candidate_id)
        query += " ORDER BY id DESC"
        with closing(self.connect()) as connection:
            rows = connection.execute(query, params).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["reason_codes"] = json.loads(item.pop("reason_codes_json") or "[]")
            try:
                item["visual_profile"] = json.loads(item.pop("visual_profile_json") or "{}")
            except json.JSONDecodeError:
                item["visual_profile"] = {}
            try:
                item["subtitle_corrections"] = json.loads(item.pop("subtitle_corrections_json") or "[]")
            except (KeyError, TypeError, json.JSONDecodeError):
                item["subtitle_corrections"] = []
            result.append(item)
        return result

    def review_summary(self, skill_id: str | None = None, limit: int = 20) -> dict[str, Any]:
        """Return compact, explainable preference counts for future ranking."""
        with closing(self.connect()) as connection:
            query = "SELECT status, reason_codes_json, skill_id FROM review_feedback"
            params: list[Any] = []
            if skill_id:
                query += " WHERE skill_id = ? OR skill_id IS NULL"
                params.append(skill_id)
            query += " ORDER BY id DESC LIMIT ?"
            params.append(max(1, int(limit)) * 20)
            rows = connection.execute(query, params).fetchall()
        reasons: dict[str, int] = {}
        statuses: dict[str, int] = {}
        for row in rows:
            status = str(row["status"])
            statuses[status] = statuses.get(status, 0) + 1
            for reason in json.loads(row["reason_codes_json"] or "[]"):
                key = str(reason)
                reasons[key] = reasons.get(key, 0) + 1
        return {"statuses": statuses, "reason_counts": dict(sorted(reasons.items(), key=lambda item: (-item[1], item[0])))}

    def feedback_calibration(
        self,
        skill_id: str | None = None,
        *,
        limit: int | None = None,
        min_reason_samples: int = 1,
    ) -> dict[str, Any]:
        """Compile explainable, relative rules from human review history.

        Corrections are stored as absolute source timestamps, but the learned
        values are relative shifts.  This keeps the calibration reusable for
        videos with different durations and speech layouts.
        """
        with closing(self.connect()) as connection:
            review_query = """
                SELECT id, session_id, candidate_id, skill_id, category_id, status,
                       reason_codes_json, correct_start_ms, correct_end_ms,
                       correct_start_text, correct_end_text,
                       original_start_ms, original_end_ms, visual_profile_json,
                       subtitle_corrections_json
                FROM review_feedback
                ORDER BY id DESC
            """
            review_params: tuple[Any, ...] = ()
            if limit is not None:
                review_query += " LIMIT ?"
                review_params = (max(1, int(limit)),)
            rows = connection.execute(review_query, review_params).fetchall()
            candidate_rows = connection.execute(
                "SELECT session_id, candidate_id, data_json FROM clip_candidates"
            ).fetchall()
            plan_rows = connection.execute(
                "SELECT outcome, operations_json, metadata_json FROM plan_feedback ORDER BY id DESC"
            ).fetchall()
        candidates: dict[tuple[str, str], dict[str, Any]] = {}
        for row in candidate_rows:
            try:
                candidates[(str(row["session_id"]), str(row["candidate_id"]))] = json.loads(row["data_json"] or "{}")
            except json.JSONDecodeError:
                continue

        def artifact_candidate(session_id: str, candidate_id: str) -> dict[str, Any]:
            """Recover a candidate snapshot when the DB row was not backfilled."""
            path = self.path.parent / session_id / "work" / "ranked_candidates.json"
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError):
                return {}
            return next(
                (
                    item for item in payload.get("candidates", [])
                    if str(item.get("candidate_id")) == candidate_id
                ),
                {},
            )

        selected: list[sqlite3.Row] = []
        # Every review is evidence. Reopened candidates intentionally remain
        # in the sample so repeated corrections converge through the median
        # instead of silently discarding earlier human decisions.
        for row in rows:
            recorded_skill = row["skill_id"]
            # Legacy reviews predate the skill_id column.  They remain usable
            # for the default Skill, while explicitly tagged reviews stay
            # isolated between different Skills.
            if skill_id and recorded_skill and str(recorded_skill) != str(skill_id):
                continue
            selected.append(row)

        reason_counts: dict[str, int] = {}
        model_false_positive_counts: dict[str, int] = {}
        status_counts: dict[str, int] = {}
        start_shifts: list[int] = []
        end_shifts: list[int] = []
        start_phrases: list[str] = []
        end_phrases: list[str] = []
        opening_states: dict[str, int] = {}
        ending_states: dict[str, int] = {}
        opening_quality: list[float] = []
        ending_quality: list[float] = []
        visual_samples = 0
        product_display_start_shifts: list[int] = []
        product_display_end_shifts: list[int] = []
        product_display_samples = 0
        subtitle_correction_count = 0
        subtitle_corrections: list[dict[str, str]] = []
        subtitle_token_counts: dict[tuple[str, str], int] = {}
        subtitle_segmentation: dict[str, Any] = {
            "sample_count": 0,
            "boundary_count": 0,
            "before_counts": {},
            "after_counts": {},
            "connector_counts": {},
            "line_lengths": [],
            "examples": [],
        }
        preserved_structure_counts: dict[str, int] = {}
        preserved_content_kind_counts: dict[str, int] = {}
        supplement_plan_count = 0
        plan_edit_counts: dict[str, int] = {}
        for plan_row in plan_rows:
            try:
                metadata = json.loads(plan_row["metadata_json"] or "{}")
            except (TypeError, json.JSONDecodeError):
                metadata = {}
            if not isinstance(metadata, dict) or metadata.get("reselection_mode") != "preserve_and_supplement":
                pass
            else:
                supplement_plan_count += 1
                for item in metadata.get("preserved_items") or []:
                    if not isinstance(item, dict):
                        continue
                    for structure in item.get("structure") or []:
                        key = str(structure).strip()
                        if key:
                            preserved_structure_counts[key] = preserved_structure_counts.get(key, 0) + 1
                    kind = str(item.get("audio_content_kind") or "").strip()
                    if kind:
                        preserved_content_kind_counts[kind] = preserved_content_kind_counts.get(kind, 0) + 1
            try:
                operations = json.loads(plan_row["operations_json"] or "[]")
            except (KeyError, TypeError, json.JSONDecodeError):
                operations = []
            for operation in operations if isinstance(operations, list) else []:
                if not isinstance(operation, dict):
                    continue
                edit_type = str(operation.get("edit_type") or "").strip()
                if edit_type:
                    plan_edit_counts[edit_type] = plan_edit_counts.get(edit_type, 0) + 1
                if edit_type == "resegment_subtitle":
                    _merge_subtitle_segmentation(
                        subtitle_segmentation,
                        _subtitle_segmentation_evidence(
                            operation.get("before"), operation.get("after")
                        ),
                    )
                elif edit_type == "correct_subtitle":
                    original = str(operation.get("before") or "").strip()
                    corrected = str(operation.get("after") or "").strip()
                    if original and corrected and original != corrected:
                        subtitle_corrections.append({"original": original, "corrected": corrected})
                        subtitle_correction_count += 1
                        for pair in _extract_token_corrections(original, corrected):
                            subtitle_token_counts[pair] = subtitle_token_counts.get(pair, 0) + 1
        for row in selected:
            status = str(row["status"])
            status_counts[status] = status_counts.get(status, 0) + 1
            row_token_pairs: set[tuple[str, str]] = set()
            try:
                reasons = [str(item) for item in json.loads(row["reason_codes_json"] or "[]")]
            except json.JSONDecodeError:
                reasons = []
            for reason in reasons:
                reason_counts[reason] = reason_counts.get(reason, 0) + 1
                if reason.startswith("model_false_positive:"):
                    model_reason = reason.split(":", 1)[1].strip()
                    if model_reason:
                        model_false_positive_counts[model_reason] = (
                            model_false_positive_counts.get(model_reason, 0) + 1
                        )
            try:
                corrections = json.loads(row["subtitle_corrections_json"] or "[]")
                subtitle_correction_count += len(corrections)
                for correction in corrections:
                    if isinstance(correction, dict) and correction.get("original") and correction.get("corrected"):
                        original = str(correction["original"])
                        corrected = str(correction["corrected"])
                        subtitle_corrections.append({"original": original, "corrected": corrected})
                        row_token_pairs.update(_extract_token_corrections(original, corrected))
                        _merge_subtitle_segmentation(
                            subtitle_segmentation,
                            _subtitle_segmentation_evidence(original, corrected),
                        )
            except (KeyError, TypeError, json.JSONDecodeError):
                pass
            for pair in row_token_pairs:
                subtitle_token_counts[pair] = subtitle_token_counts.get(pair, 0) + 1
            start_text = str(row["correct_start_text"] or "").strip()
            end_text = str(row["correct_end_text"] or "").strip()
            if start_text:
                start_phrases.append(start_text)
            if end_text:
                end_phrases.append(end_text)
            candidate = candidates.get((str(row["session_id"]), str(row["candidate_id"])), {})
            if not candidate:
                candidate = artifact_candidate(str(row["session_id"]), str(row["candidate_id"]))
            category_id = str(row["category_id"] or "").strip()
            if not category_id:
                structure = candidate.get("structure") if isinstance(candidate, dict) else []
                if isinstance(structure, list) and len(structure) == 1:
                    category_id = str(structure[0])
            original_start = _optional_int(candidate.get("start_ms"))
            original_end = _optional_int(candidate.get("end_ms"))
            # Keep calibration usable after task artifacts are pruned. New
            # reviews carry the candidate boundary in the feedback row.
            if original_start is None:
                original_start = _optional_int(row["original_start_ms"])
            if original_end is None:
                original_end = _optional_int(row["original_end_ms"])
            corrected_start = _optional_int(row["correct_start_ms"])
            corrected_end = _optional_int(row["correct_end_ms"])
            try:
                visual_profile = json.loads(row["visual_profile_json"] or "{}")
            except (KeyError, TypeError, json.JSONDecodeError):
                visual_profile = {}
            # Legacy rows did not persist visual snapshots. Recover them from
            # the candidate artifact when it is still available.
            if not visual_profile and candidate:
                visual_profile = _visual_boundary_profile(
                    candidate.get("visual_events") or [],
                    corrected_start if corrected_start is not None else original_start,
                    corrected_end if corrected_end is not None else original_end,
                )
            # A satisfied review or an explicit recut range is positive visual
            # evidence. Rejected samples remain useful for boundary/text
            # calibration but must not teach the preferred opening/ending.
            if status in {"satisfied", "needs_recut"}:
                opening = visual_profile.get("opening") if isinstance(visual_profile, dict) else None
                ending = visual_profile.get("ending") if isinstance(visual_profile, dict) else None
                if isinstance(opening, dict) and opening.get("state") not in (None, "unknown"):
                    state = str(opening["state"])
                    opening_states[state] = opening_states.get(state, 0) + 1
                    quality = _optional_float(opening.get("visual_quality"))
                    if quality is not None:
                        opening_quality.append(quality)
                    visual_samples += 1
                if isinstance(ending, dict) and ending.get("state") not in (None, "unknown"):
                    state = str(ending["state"])
                    ending_states[state] = ending_states.get(state, 0) + 1
                    quality = _optional_float(ending.get("visual_quality"))
                    if quality is not None:
                        ending_quality.append(quality)
            # A product-claim review can have a deliberately extended range,
            # but that is not a boundary preference. Only boundary-oriented
            # reviews (or a range-only review with no reason code) train the
            # reusable temporal offsets.
            trains_boundary = not reasons or bool(
                {
                    "boundary_too_early", "boundary_too_late", "post_cta_filler",
                    "product_visual_mismatch",
                }.intersection(reasons)
            )
            if trains_boundary and original_start is not None and corrected_start is not None:
                start_shifts.append(corrected_start - original_start)
            if trains_boundary and original_end is not None and corrected_end is not None:
                end_shifts.append(corrected_end - original_end)
            if category_id == "product_demo" and "product_visual_mismatch" in reasons:
                product_display_samples += 1
                if original_start is not None and corrected_start is not None:
                    product_display_start_shifts.append(corrected_start - original_start)
                if original_end is not None and corrected_end is not None:
                    product_display_end_shifts.append(corrected_end - original_end)

        post_cta_count = reason_counts.get("post_cta_filler", 0)
        late_count = reason_counts.get("boundary_too_late", 0)
        early_count = reason_counts.get("boundary_too_early", 0)
        subtitle_segmentation_profile = {
            "sample_count": int(subtitle_segmentation.get("sample_count") or 0),
            "boundary_count": int(subtitle_segmentation.get("boundary_count") or 0),
            "break_before_phrases": [
                key for key, value in sorted(
                    (subtitle_segmentation.get("before_counts") or {}).items(),
                    key=lambda item: (-int(item[1] or 0), str(item[0])),
                ) if int(value or 0) > 0
            ][:40],
            "break_after_phrases": [
                key for key, value in sorted(
                    (subtitle_segmentation.get("after_counts") or {}).items(),
                    key=lambda item: (-int(item[1] or 0), str(item[0])),
                ) if int(value or 0) > 0
            ][:40],
            "preferred_connectors": [
                key for key, value in sorted(
                    (subtitle_segmentation.get("connector_counts") or {}).items(),
                    key=lambda item: (-int(item[1] or 0), str(item[0])),
                ) if int(value or 0) > 0
            ][:20],
            "line_length_median": _median_int(subtitle_segmentation.get("line_lengths") or []),
            "examples": (subtitle_segmentation.get("examples") or [])[:8],
        }
        end_shift = _median_int(end_shifts)
        start_shift = _median_int(start_shifts)
        # A reason without a manually corrected range still carries a bounded
        # signal.  It is deliberately small and can be overridden by a later
        # explicit range correction.
        if end_shift is None and (post_cta_count >= min_reason_samples or late_count >= min_reason_samples):
            end_shift = -750
        if end_shift is not None:
            end_shift = max(-3000, min(3000, end_shift))
        if start_shift is not None:
            start_shift = max(-2000, min(2000, start_shift))

        reference_preferences = self.reference_calibration(skill_id)
        return {
            "schema_version": 1,
            "sample_count": len(selected),
            "status_counts": status_counts,
            "reason_counts": dict(sorted(reason_counts.items(), key=lambda item: (-item[1], item[0]))),
            "model_false_positive_counts": dict(sorted(
                model_false_positive_counts.items(),
                key=lambda item: (-item[1], item[0]),
            )),
            "start_shift_ms": start_shift,
            "end_shift_ms": end_shift,
            "start_shift_learned": bool(start_shifts),
            "end_shift_learned": bool(end_shifts),
            "start_phrases": list(dict.fromkeys(start_phrases)),
            "end_phrases": list(dict.fromkeys(end_phrases)),
            "subtitle_correction_count": subtitle_correction_count,
            "subtitle_corrections": list({
                (item["original"], item["corrected"]): item for item in subtitle_corrections
            }.values())[:30],
            "subtitle_segmentation": subtitle_segmentation_profile,
            "learned_subtitle_corrections": [
                {"original": wrong, "corrected": right, "sample_count": count}
                for (wrong, right), count in sorted(
                    subtitle_token_counts.items(), key=lambda item: (-item[1], item[0])
                )
                if count >= _SUBTITLE_CORRECTION_MIN_SAMPLES
            ][:50],
            "hard_stop_after_cta": post_cta_count >= min_reason_samples or late_count >= min_reason_samples,
            "prefer_complete_product_flow": early_count >= min_reason_samples,
            "visual_preferences": {
                "opening_states": dict(sorted(opening_states.items(), key=lambda item: (-item[1], item[0]))),
                "ending_states": dict(sorted(ending_states.items(), key=lambda item: (-item[1], item[0]))),
                "preferred_opening_state": _most_common(opening_states),
                "preferred_ending_state": _most_common(ending_states),
                "opening_quality_median": _median_float(opening_quality),
                "ending_quality_median": _median_float(ending_quality),
                "sample_count": visual_samples,
            },
            "product_display_boundary": {
                "sample_count": product_display_samples,
                "start_shift_ms": _bounded_median(product_display_start_shifts, -3000, 3000),
                "end_shift_ms": _bounded_median(product_display_end_shifts, -5000, 5000),
                "start_shift_learned": bool(product_display_start_shifts),
                "end_shift_learned": bool(product_display_end_shifts),
                "iterative_review": True,
            },
            "plan_preferences": {
                "supplement_plan_count": supplement_plan_count,
                "preserved_structure_counts": dict(sorted(preserved_structure_counts.items(), key=lambda item: (-item[1], item[0]))),
                "preserved_content_kind_counts": dict(sorted(preserved_content_kind_counts.items(), key=lambda item: (-item[1], item[0]))),
                "edit_counts": dict(sorted(plan_edit_counts.items(), key=lambda item: (-item[1], item[0]))),
            },
            "reference_visual_preferences": reference_preferences,
            "reference_audio_preferences": reference_preferences.get("audio_preferences", {}),
            "selection_training_source": "program_reference_samples_only",
            "confidence": round(min(1.0, len(selected) / 5), 3),
        }

    def apply_feedback_calibration(
        self,
        skill: dict[str, Any],
        skill_id: str | None = None,
        *,
        limit: int | None = None,
        subject_id: str | None = None,
    ) -> dict[str, Any]:
        """Return a runtime Skill copy enriched with human calibration."""
        effective = deepcopy(skill)
        calibration = self.feedback_calibration(skill_id, limit=limit)
        effective["feedback_calibration"] = calibration
        strategy_info = self.select_strategy_for_task(
            skill_id or effective.get("skill_id") or effective.get("id"),
            calibration,
            str(subject_id or "baseline"),
        )
        effective["learning_strategy"] = {
            "active": strategy_info.get("active"),
            "candidate": strategy_info.get("candidate"),
            "selected": strategy_info.get("selected"),
            "selected_mode": strategy_info.get("selected_mode", "baseline"),
            "canary": bool(strategy_info.get("canary")),
            "sample_count": strategy_info.get("sample_count", 0),
        }
        selected_strategy = strategy_info.get("selected") or {}
        if selected_strategy.get("profile"):
            calibration["strategy_profile"] = selected_strategy["profile"]
        # The raw calibration is useful for auditing, but every legacy step
        # needs a small, role-specific view of the same paired experience.
        # Keep this snapshot in the Skill so child processes (steps 3-12) can
        # consume it without opening the SQLite database or receiving the
        # entire history in every model prompt.
        effective["experience_policy"] = _build_experience_policy(calibration)
        reference_preferences = calibration.get("reference_audio_preferences") or {}
        reference_count = int(reference_preferences.get("sample_count") or 0)
        # A paired original/finished library is stronger evidence than a raw
        # feedback count.  Once a useful local library exists, turn it into a
        # bounded fast-export policy at runtime.  This stays off for new
        # installations and never replaces technical delivery gates.
        if reference_count >= 3:
            selection = effective.setdefault("selection", {})
            selection.setdefault("experience_assisted_export", {
                "enabled": True,
                "minimum_reference_similarity": 0.60,
                "experience_weight": 0.55,
                "allow_unresolved_visual_fallback": True,
            })
        learned_start = calibration.get("start_phrases") or []
        learned_end = calibration.get("end_phrases") or []
        if learned_start:
            rules = effective.setdefault("calibration", {})
            rules["keep_anchor_phrases"] = list(dict.fromkeys(
                [*(rules.get("keep_anchor_phrases") or []), *learned_start]
            ))
        if learned_end:
            boundaries = effective.setdefault("boundary_rules", {})
            boundaries["end_anchor_phrases"] = list(dict.fromkeys(
                [*(boundaries.get("end_anchor_phrases") or []), *learned_end]
            ))
        if calibration.get("prefer_complete_product_flow") and (calibration.get("end_shift_ms") or 0) > 0:
            selection = effective.setdefault("selection", {})
            selection["preserve_continuous_product_flow"] = True
        return effective

    def feedback_hotwords(
        self,
        skill_id: str | None = None,
        *,
        base: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build safe ASR hotwords from repeatedly confirmed subtitle edits."""
        calibration = self.feedback_calibration(skill_id)
        learned = calibration.get("learned_subtitle_corrections") or []
        reviewed_phrases = calibration.get("subtitle_corrections") or []
        merged = deepcopy(base) if isinstance(base, dict) else {}
        explicit = merged.get("corrections") if isinstance(merged.get("corrections"), dict) else {}
        corrections = dict(explicit)
        terms = [str(item) for item in (merged.get("terms") or []) if str(item).strip()]
        for item in learned:
            if not isinstance(item, dict):
                continue
            wrong = str(item.get("original") or "").strip()
            right = str(item.get("corrected") or "").strip()
            if not wrong or not right or wrong in corrections:
                continue
            corrections[wrong] = right
            terms.append(right)
        for item in reviewed_phrases:
            if not isinstance(item, dict):
                continue
            original = str(item.get("original") or "").strip()
            corrected = str(item.get("corrected") or "").strip()
            contextual = _contextual_correction(original, corrected)
            if contextual and contextual[0] not in corrections:
                corrections[contextual[0]] = contextual[1]
                terms.append(contextual[1])
        if corrections:
            merged["corrections"] = corrections
        if terms:
            merged["terms"] = list(dict.fromkeys(terms))[:100]
        if learned:
            merged["learned_subtitle_corrections"] = learned
        return merged


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _optional_int(value: Any) -> int | None:
    if value in (None, ""):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _median_int(values: list[int]) -> int | None:
    return int(round(statistics.median(values))) if values else None


def _bounded_median(values: list[int], minimum: int, maximum: int) -> int | None:
    value = _median_int(values)
    return None if value is None else min(maximum, max(minimum, value))


def _median_float(values: list[float]) -> float | None:
    return round(float(statistics.median(values)), 4) if values else None


def _most_common(values: dict[str, int]) -> str | None:
    return max(values, key=lambda key: (values[key], key)) if values else None


def _visual_boundary_profile(
    events: list[dict[str, Any]], start_ms: int | None, end_ms: int | None
) -> dict[str, Any]:
    """Capture the visual evidence visible at the reviewed clip boundaries."""
    if start_ms is None or end_ms is None or end_ms <= start_ms:
        return {}
    ordered = sorted(
        (item for item in events if isinstance(item, dict)),
        key=lambda item: int(item.get("start_ms", 0)),
    )
    if not ordered:
        return {}

    def at_boundary(timestamp: int, prefer_last: bool) -> dict[str, Any] | None:
        overlapping = [
            item for item in ordered
            if int(item.get("start_ms", 0)) <= timestamp < int(item.get("end_ms", 0))
        ]
        if overlapping:
            return overlapping[-1] if prefer_last else overlapping[0]
        return min(ordered, key=lambda item: abs(int(item.get("start_ms", 0)) - timestamp))

    def compact(item: dict[str, Any] | None) -> dict[str, Any]:
        if not item:
            return {"state": "unknown"}
        return {
            "state": str(item.get("state") or "unknown"),
            "product_visible": bool(item.get("product_visible")),
            "product_display": item.get("product_display"),
            "price_visible": bool(item.get("price_visible")),
            "visual_quality": _optional_float(item.get("visual_quality")),
            "confidence": _optional_float(item.get("confidence")),
            "ocr_text": [str(value) for value in (item.get("ocr_text") or [])][:12],
        }

    return {
        "opening": compact(at_boundary(int(start_ms), False)),
        "ending": compact(at_boundary(max(int(start_ms), int(end_ms) - 1), True)),
    }


def _optional_float(value: Any) -> float | None:
    try:
        return round(float(value), 4) if value is not None else None
    except (TypeError, ValueError):
        return None
