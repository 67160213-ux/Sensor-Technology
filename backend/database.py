"""SQLite database management for participants, sessions, trials, and predictions."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

from backend.config import DB_PATH, ensure_directories


def init_db(db_path: Optional[Path] = None) -> None:
    """Initialize SQLite schema if tables do not exist."""
    ensure_directories()
    target = db_path or DB_PATH
    with sqlite3.connect(target) as conn:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS participants (
                participant_id TEXT PRIMARY KEY,
                age INTEGER,
                gender TEXT,
                notes TEXT,
                consent_given INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                participant_id TEXT NOT NULL,
                sensor_model TEXT NOT NULL,
                baud_rate INTEGER NOT NULL,
                measured_sampling_rate REAL,
                started_at TEXT NOT NULL,
                ended_at TEXT,
                notes TEXT,
                FOREIGN KEY (participant_id) REFERENCES participants(participant_id)
            );

            CREATE TABLE IF NOT EXISTS trials (
                trial_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                participant_id TEXT NOT NULL,
                stimulus_type TEXT NOT NULL,
                self_report_emotion TEXT,
                emotion_label INTEGER NOT NULL,
                label_name TEXT NOT NULL,
                raw_csv_path TEXT NOT NULL,
                start_time TEXT NOT NULL,
                end_time TEXT,
                sample_count INTEGER DEFAULT 0,
                good_signal_ratio REAL DEFAULT 0.0,
                measured_sampling_rate REAL,
                is_baseline INTEGER NOT NULL DEFAULT 0,
                FOREIGN KEY (session_id) REFERENCES sessions(session_id),
                FOREIGN KEY (participant_id) REFERENCES participants(participant_id)
            );

            CREATE TABLE IF NOT EXISTS prediction_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                participant_id TEXT,
                timestamp TEXT NOT NULL,
                prediction TEXT NOT NULL,
                confidence REAL NOT NULL,
                signal_quality TEXT NOT NULL,
                poor_signal INTEGER NOT NULL,
                model_name TEXT NOT NULL
            );
            """
        )
        conn.commit()


@contextmanager
def get_connection(db_path: Optional[Path] = None) -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection with Row factory enabled."""
    target = db_path or DB_PATH
    if not target.exists():
        init_db(target)
    conn = sqlite3.connect(target, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()
