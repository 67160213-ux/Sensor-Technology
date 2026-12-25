"""Raw EEG CSV & Metadata Recorder (records only real sensor data)."""

from __future__ import annotations

import csv
import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from backend.config import RAW_DATA_DIR
from backend.sensor.thinkgear_parser import ThinkGearPacket

logger = logging.getLogger("tgam_ai.collector")


class RawDataCollector:
    """Thread-safe recorder that writes real-time TGAM Raw EEG & Band Power to CSV + JSON metadata."""

    CSV_HEADERS = [
        "timestamp",
        "iso_time",
        "participant_id",
        "session_id",
        "trial_id",
        "raw_eeg",
        "signal_quality",
        "attention",
        "meditation",
        "delta",
        "theta",
        "low_alpha",
        "high_alpha",
        "low_beta",
        "high_beta",
        "low_gamma",
        "mid_gamma",
    ]

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active = False
        self._file = None
        self._writer = None
        self._csv_path: Optional[Path] = None
        self._meta_path: Optional[Path] = None
        self._metadata: Dict[str, Any] = {}

        self._latest_poor_signal: int = 200
        self._latest_attention: int = 0
        self._latest_meditation: int = 0
        self._latest_bands: Dict[str, int] = {}

        self.sample_count: int = 0
        self.good_sample_count: int = 0

    @property
    def is_recording(self) -> bool:
        return self._active

    def start(
        self,
        participant_id: str,
        session_id: str,
        trial_id: str,
        label_folder: str,
        emotion_label: int,
        label_name: str,
        sensor_model: str,
        baud_rate: int,
        poor_signal_threshold: int = 50,
    ) -> Path:
        """Open CSV file and begin recording raw EEG samples."""
        with self._lock:
            if self._active:
                raise RuntimeError("Recorder is already active.")

            target_dir = RAW_DATA_DIR / participant_id / label_folder
            target_dir.mkdir(parents=True, exist_ok=True)

            self._csv_path = target_dir / f"{trial_id}.csv"
            self._meta_path = target_dir / f"{trial_id}_meta.json"

            self._file = open(self._csv_path, mode="w", newline="", encoding="utf-8")
            self._writer = csv.writer(self._file)
            self._writer.writerow(self.CSV_HEADERS)

            self.sample_count = 0
            self.good_sample_count = 0
            self._metadata = {
                "participant_id": participant_id,
                "session_id": session_id,
                "trial_id": trial_id,
                "emotion_label": emotion_label,
                "label_name": label_name,
                "sensor_model": sensor_model,
                "baud_rate": baud_rate,
                "poor_signal_threshold": poor_signal_threshold,
                "recording_start_time": datetime.now(timezone.utc).isoformat(),
                "recording_end_time": None,
                "measured_sampling_rate": 0.0,
                "sample_count": 0,
                "good_signal_ratio": 0.0,
            }
            self._active = True
            logger.info("Started raw EEG recording: %s", self._csv_path)
            return self._csv_path

    def record_packet(self, pkt: ThinkGearPacket) -> None:
        """Callback invoked by SensorConnection for each incoming ThinkGearPacket."""
        with self._lock:
            if not self._active or self._writer is None:
                return

            if pkt.poor_signal is not None:
                self._latest_poor_signal = pkt.poor_signal
            if pkt.attention is not None:
                self._latest_attention = pkt.attention
            if pkt.meditation is not None:
                self._latest_meditation = pkt.meditation
            if pkt.eeg_bands is not None:
                self._latest_bands = pkt.eeg_bands

            if pkt.raw_eeg is None:
                return

            iso_str = datetime.fromtimestamp(pkt.timestamp, tz=timezone.utc).isoformat()
            bands = self._latest_bands
            row = [
                f"{pkt.timestamp:.6f}",
                iso_str,
                self._metadata["participant_id"],
                self._metadata["session_id"],
                self._metadata["trial_id"],
                pkt.raw_eeg,
                self._latest_poor_signal,
                self._latest_attention,
                self._latest_meditation,
                bands.get("delta", 0),
                bands.get("theta", 0),
                bands.get("low_alpha", 0),
                bands.get("high_alpha", 0),
                bands.get("low_beta", 0),
                bands.get("high_beta", 0),
                bands.get("low_gamma", 0),
                bands.get("mid_gamma", 0),
            ]
            self._writer.writerow(row)
            self.sample_count += 1
            if self._latest_poor_signal <= self._metadata["poor_signal_threshold"]:
                self.good_sample_count += 1

    def stop(self, measured_sampling_rate: float = 0.0, updated_label: Optional[int] = None, updated_label_name: Optional[str] = None) -> Dict[str, Any]:
        """Finalize CSV file and write metadata JSON."""
        with self._lock:
            if not self._active:
                raise RuntimeError("Recorder is not active.")

            self._active = False
            if self._file is not None:
                self._file.flush()
                self._file.close()
                self._file = None
                self._writer = None

            ratio = (self.good_sample_count / self.sample_count) if self.sample_count > 0 else 0.0
            self._metadata["recording_end_time"] = datetime.now(timezone.utc).isoformat()
            self._metadata["measured_sampling_rate"] = measured_sampling_rate
            self._metadata["sample_count"] = self.sample_count
            self._metadata["good_signal_ratio"] = round(ratio, 4)
            if updated_label is not None:
                self._metadata["emotion_label"] = updated_label
            if updated_label_name is not None:
                self._metadata["label_name"] = updated_label_name

            if self._meta_path is not None:
                self._meta_path.write_text(json.dumps(self._metadata, indent=2), encoding="utf-8")

            logger.info(
                "Stopped recording %s (%d samples, good_ratio=%.2f)",
                self._csv_path,
                self.sample_count,
                ratio,
            )
            return dict(self._metadata)
