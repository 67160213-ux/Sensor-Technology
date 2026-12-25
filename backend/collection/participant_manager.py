"""Participant management backed by SQLite and CSV metadata export."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.config import METADATA_DIR
from backend.database import get_connection


class ParticipantManager:
    """Create, list, and export experiment participants."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = db_path

    def create_participant(
        self,
        participant_id: str,
        age: Optional[int] = None,
        gender: Optional[str] = None,
        notes: str = "",
        consent_given: bool = True,
    ) -> Dict[str, Any]:
        if not consent_given:
            raise ValueError("Informed consent is required before registering a participant.")

        pid = participant_id.strip().upper()
        if not pid:
            raise ValueError("participant_id cannot be empty.")

        created_at = datetime.now(timezone.utc).isoformat()
        with get_connection(self.db_path) as conn:
            existing = conn.execute(
                "SELECT * FROM participants WHERE participant_id = ?", (pid,)
            ).fetchone()
            if existing:
                return dict(existing)

            conn.execute(
                """
                INSERT INTO participants (participant_id, age, gender, notes, consent_given, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (pid, age, gender, notes, 1 if consent_given else 0, created_at),
            )
        self.export_participants_csv()
        return self.get_participant(pid)  # type: ignore[return-value]

    def get_participant(self, participant_id: str) -> Optional[Dict[str, Any]]:
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM participants WHERE participant_id = ?",
                (participant_id.strip().upper(),),
            ).fetchone()
            return dict(row) if row else None

    def list_participants(self) -> List[Dict[str, Any]]:
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM participants ORDER BY created_at DESC"
            ).fetchall()
            return [dict(r) for r in rows]

    def export_participants_csv(self) -> Path:
        METADATA_DIR.mkdir(parents=True, exist_ok=True)
        out_path = METADATA_DIR / "participants.csv"
        rows = self.list_participants()
        headers = ["participant_id", "age", "gender", "notes", "consent_given", "created_at"]
        with open(out_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=headers)
            writer.writeheader()
            for r in rows:
                writer.writerow({k: r.get(k, "") for k in headers})
        return out_path
