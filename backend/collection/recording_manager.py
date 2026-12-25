"""Recording Manager coordinating SensorConnection, RawDataCollector, and TrialManager."""

from __future__ import annotations

import logging
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from backend.collection.emotion_labeling import LABEL_FOLDERS, LABEL_NAMES, parse_label
from backend.collection.participant_manager import ParticipantManager
from backend.collection.trial_manager import TrialManager
from backend.sensor.raw_data_collector import RawDataCollector
from backend.sensor.sensor_connection import SensorConnection

logger = logging.getLogger("tgam_ai.recording")


class RecordingManager:
    """High-level coordinator for trial-based EEG data collection."""

    def __init__(
        self,
        sensor: SensorConnection,
        db_path: Optional[Path] = None,
    ) -> None:
        self.sensor = sensor
        self.collector = RawDataCollector()
        self.participants = ParticipantManager(db_path=db_path)
        self.trials = TrialManager(db_path=db_path)

        self._active_trial_id: Optional[str] = None
        self._active_session_id: Optional[str] = None
        self._active_participant_id: Optional[str] = None
        self._active_started_monotonic: Optional[float] = None
        self._target_duration_sec: Optional[float] = None
        self._active_label: Optional[int] = None

    def start_recording(
        self,
        participant_id: str,
        label: str | int,
        stimulus_type: str = "video",
        duration_sec: Optional[float] = None,
        is_baseline: bool = False,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        if self.collector.is_recording:
            raise RuntimeError("A recording trial is already in progress.")
        if not self.sensor.is_connected:
            raise RuntimeError("TGAM sensor is not connected. Connect hardware before recording.")

        pid = participant_id.strip().upper()
        if not self.participants.get_participant(pid):
            self.participants.create_participant(pid, consent_given=True)

        parsed_label = parse_label(label)
        label_name = LABEL_NAMES[parsed_label]
        folder = "baseline" if is_baseline else LABEL_FOLDERS[parsed_label]

        status = self.sensor.get_status()
        sid = session_id or self.trials.create_session(
            participant_id=pid,
            sensor_model=status.sensor_model,
            baud_rate=status.baud_rate or self.sensor.config.baud_rate,
        )
        trial_id = f"TRIAL_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"

        csv_path = self.collector.start(
            participant_id=pid,
            session_id=sid,
            trial_id=trial_id,
            label_folder=folder,
            emotion_label=parsed_label,
            label_name="BASELINE" if is_baseline else label_name,
            sensor_model=status.sensor_model,
            baud_rate=status.baud_rate or self.sensor.config.baud_rate,
            poor_signal_threshold=self.sensor.config.poor_signal_threshold,
        )

        self.trials.register_trial_start(
            trial_id=trial_id,
            session_id=sid,
            participant_id=pid,
            stimulus_type=stimulus_type,
            emotion_label=parsed_label,
            label_name="BASELINE" if is_baseline else label_name,
            raw_csv_path=csv_path,
            is_baseline=is_baseline,
        )

        self.sensor.subscribe(self.collector.record_packet)
        self._active_trial_id = trial_id
        self._active_session_id = sid
        self._active_participant_id = pid
        self._active_started_monotonic = time.monotonic()
        self._target_duration_sec = duration_sec
        self._active_label = parsed_label

        return {
            "trial_id": trial_id,
            "session_id": sid,
            "participant_id": pid,
            "label": label_name,
            "csv_path": str(csv_path),
            "target_duration_sec": duration_sec,
        }

    def stop_recording(
        self,
        confirmed_label: Optional[str | int] = None,
        self_report_emotion: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not self.collector.is_recording or self._active_trial_id is None:
            raise RuntimeError("No active recording to stop.")

        self.sensor.unsubscribe(self.collector.record_packet)

        updated_label: Optional[int] = None
        updated_name: Optional[str] = None
        if confirmed_label is not None:
            updated_label = parse_label(confirmed_label)
            updated_name = LABEL_NAMES[updated_label]

        measured_fs = self.sensor.get_measured_sampling_rate()
        meta = self.collector.stop(
            measured_sampling_rate=measured_fs,
            updated_label=updated_label,
            updated_label_name=updated_name,
        )

        self.trials.finalize_trial(
            trial_id=self._active_trial_id,
            sample_count=meta["sample_count"],
            good_signal_ratio=meta["good_signal_ratio"],
            measured_sampling_rate=measured_fs,
            self_report_emotion=self_report_emotion,
            emotion_label=updated_label,
            label_name=updated_name,
        )

        self._active_trial_id = None
        self._active_started_monotonic = None
        self._target_duration_sec = None
        return meta

    def get_status(self) -> Dict[str, Any]:
        elapsed = (
            round(time.monotonic() - self._active_started_monotonic, 1)
            if self.collector.is_recording and self._active_started_monotonic is not None
            else 0.0
        )
        remaining = (
            max(0.0, round(self._target_duration_sec - elapsed, 1))
            if self._target_duration_sec is not None and self.collector.is_recording
            else None
        )
        return {
            "is_recording": self.collector.is_recording,
            "trial_id": self._active_trial_id,
            "session_id": self._active_session_id,
            "participant_id": self._active_participant_id,
            "elapsed_sec": elapsed,
            "remaining_sec": remaining,
            "sample_count": self.collector.sample_count,
            "good_sample_count": self.collector.good_sample_count,
        }
