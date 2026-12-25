"""CLI script for trial-based Raw EEG Data Collection & Manual Labeling."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.collection.recording_manager import RecordingManager
from backend.config import load_settings
from backend.database import init_db
from backend.sensor.sensor_config import SensorConfig
from backend.sensor.sensor_connection import SensorConnection


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect Raw EEG from TGAM Sensor")
    parser.add_argument("--participant", required=True, help="Participant ID (e.g. P001)")
    parser.add_argument("--label", required=True, help="positive, negative, neutral, or baseline")
    parser.add_argument("--duration", type=float, default=60.0, help="Recording duration in seconds")
    parser.add_argument("--port", default=None, help="Serial port override")
    parser.add_argument("--baud", type=int, default=None, help="Baud rate override")
    parser.add_argument("--stimulus", default="video", help="Stimulus type (video/image/audio/rest)")
    args = parser.parse_args()

    init_db()
    settings = load_settings()
    sensor = SensorConnection(
        SensorConfig(
            port=args.port or settings.serial_port,
            baud_rate=args.baud or settings.baud_rate,
            sensor_model=settings.sensor_model,
            expected_sampling_rate=settings.expected_sampling_rate,
            poor_signal_threshold=settings.poor_signal_threshold,
        )
    )
    sensor.connect()
    rec = RecordingManager(sensor)

    is_baseline = args.label.strip().lower() == "baseline"
    label_val = "neutral" if is_baseline else args.label

    info = rec.start_recording(
        participant_id=args.participant,
        label=label_val,
        stimulus_type=args.stimulus,
        duration_sec=args.duration,
        is_baseline=is_baseline,
    )
    print(f"Started trial {info['trial_id']} -> {info['csv_path']}")

    try:
        start = time.monotonic()
        while time.monotonic() - start < args.duration:
            st = rec.get_status()
            print(
                f"\rElapsed: {st['elapsed_sec']}s / {args.duration}s | Samples: {st['sample_count']} | Good: {st['good_sample_count']}",
                end="",
                flush=True,
            )
            time.sleep(0.5)
    finally:
        print()
        self_report = input("Self-report emotion (or Enter to keep): ").strip() or None
        meta = rec.stop_recording(self_report_emotion=self_report)
        sensor.disconnect()
        print("Saved metadata:")
        print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
