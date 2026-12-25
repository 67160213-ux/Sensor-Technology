"""Trial and Session Manager for structured emotion induction experiments."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
import uuid

from backend.database import get_connection


class TrialManager:
    """Tracks experiment sessions and individual trials in SQLite."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = db_path

    def create_session(
        self,
        participant_id: str,
        sensor_model: str,
        baud_rate: int,
        notes: str = "",
    ) -> str:
        session_id = f"SES_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        started_at = datetime.now(timezone.utc).isoformat()
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO sessions (session_id, participant_id, sensor_model, baud_rate, started_at, notes)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (session_id, participant_id.upper(), sensor_model, baud_rate, started_at, notes),
            )
        return session_id

    def register_trial_start(
        self,
        trial_id: str,
        session_id: str,
        participant_id: str,
        stimulus_type: str,
        emotion_label: int,
        label_name: str,
        raw_csv_path: Path,
        is_baseline: bool = False,
    ) -> None:
        start_time = datetime.now(timezone.utc).isoformat()
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO trials (
                    trial_id, session_id, participant_id, stimulus_type,
                    emotion_label, label_name, raw_csv_path, start_time, is_baseline
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trial_id,
                    session_id,
                    participant_id.upper(),
                    stimulus_type,
                    emotion_label,
                    label_name,
                    str(raw_csv_path),
                    start_time,
                    1 if is_baseline else 0,
                ),
            )

    def finalize_trial(
        self,
        trial_id: str,
        sample_count: int,
        good_signal_ratio: float,
        measured_sampling_rate: float,
        self_report_emotion: Optional[str] = None,
        emotion_label: Optional[int] = None,
        label_name: Optional[str] = None,
    ) -> None:
        end_time = datetime.now(timezone.utc).isoformat()
        with get_connection(self.db_path) as conn:
            if emotion_label is not None and label_name is not None:
                conn.execute(
                    """
                    UPDATE trials
                    SET end_time = ?, sample_count = ?, good_signal_ratio = ?,
                        measured_sampling_rate = ?, self_report_emotion = ?,
                        emotion_label = ?, label_name = ?
                    WHERE trial_id = ?
                    """,
                    (
                        end_time,
                        sample_count,
                        good_signal_ratio,
                        measured_sampling_rate,
                        self_report_emotion,
                        emotion_label,
                        label_name,
                        trial_id,
                    ),
                )
            else:
                conn.execute(
                    """
                    UPDATE trials
                    SET end_time = ?, sample_count = ?, good_signal_ratio = ?,
                        measured_sampling_rate = ?, self_report_emotion = ?
                    WHERE trial_id = ?
                    """,
                    (
                        end_time,
                        sample_count,
                        good_signal_ratio,
                        measured_sampling_rate,
                        self_report_emotion,
                        trial_id,
                    ),
                )

    def list_trials(self, participant_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with get_connection(self.db_path) as conn:
            if participant_id:
                rows = conn.execute(
                    "SELECT * FROM trials WHERE participant_id = ? ORDER BY start_time DESC",
                    (participant_id.upper(),),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM trials ORDER BY start_time DESC"
                ).fetchall()
            return [dict(r) for r in rows]
