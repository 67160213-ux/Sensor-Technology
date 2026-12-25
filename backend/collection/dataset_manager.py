"""Dataset Manager: converts Raw EEG CSVs into clean windowed feature datasets."""

from __future__ import annotations

import hashlib
import json
import logging
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from backend.collection.emotion_labeling import NEGATIVE, POSITIVE
from backend.config import (
    DATA_DIR,
    FEATURES_DATA_DIR,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    SystemSettings,
    load_settings,
)
from backend.features.feature_extraction import FEATURE_COLUMNS, extract_features
from backend.processing.artifact_detection import ArtifactDetector
from backend.processing.noise_filter import EEGNoiseFilter, FilterConfig
from backend.processing.segmentation import segment_signal
from backend.processing.signal_quality import assess_signal_quality

logger = logging.getLogger("tgam_ai.dataset")


class DatasetManager:
    """Builds, deduplicates, exports, and imports EEG feature datasets."""

    def __init__(self, settings: Optional[SystemSettings] = None) -> None:
        self.settings = settings or load_settings()

    def build_feature_dataset(
        self,
        raw_dir: Optional[Path] = None,
        output_csv: Optional[Path] = None,
        include_non_binary: bool = False,
    ) -> Dict[str, Any]:
        """Process all raw trial CSVs into a deduplicated feature CSV."""
        src_dir = raw_dir or RAW_DATA_DIR
        out_path = output_csv or (FEATURES_DATA_DIR / "eeg_features.csv")
        out_path.parent.mkdir(parents=True, exist_ok=True)

        csv_files = sorted(src_dir.rglob("*.csv"))
        rows: List[Dict[str, Any]] = []
        seen_hashes = set()
        skipped_trials = 0
        rejected_windows = 0

        detector = ArtifactDetector(
            amplitude_threshold=self.settings.artifact_amplitude_uv,
            poor_signal_threshold=self.settings.poor_signal_threshold,
        )

        for csv_path in csv_files:
            meta_path = csv_path.with_name(f"{csv_path.stem}_meta.json")
            if not meta_path.exists():
                continue

            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            label = int(meta.get("emotion_label", -2))
            if meta.get("label_name") == "BASELINE":
                continue
            if not include_non_binary and label not in (POSITIVE, NEGATIVE):
                continue

            df = pd.read_csv(csv_path)
            if df.empty or "raw_eeg" not in df.columns:
                skipped_trials += 1
                continue

            raw_sig = df["raw_eeg"].to_numpy(dtype=np.float64)
            poor_sig = (
                df["signal_quality"].to_numpy(dtype=np.float64)
                if "signal_quality" in df.columns
                else np.zeros_like(raw_sig)
            )
            fs = float(meta.get("measured_sampling_rate") or self.settings.expected_sampling_rate)
            if fs <= 10.0:
                fs = self.settings.expected_sampling_rate

            # Use causal filtering to match real-time Raspberry Pi inference identically
            eeg_filter = EEGNoiseFilter(
                FilterConfig(
                    sampling_rate=fs,
                    bandpass_low_hz=self.settings.bandpass_low_hz,
                    bandpass_high_hz=self.settings.bandpass_high_hz,
                    filter_order=self.settings.filter_order,
                    notch_freq_hz=self.settings.notch_freq_hz,
                    notch_quality=self.settings.notch_quality,
                )
            )
            filtered_sig = eeg_filter.filter_offline(raw_sig, zero_phase=False)

            # Save processed signal reference for positive/negative
            if label in (POSITIVE, NEGATIVE):
                folder = "positive" if label == POSITIVE else "negative"
                proc_dir = PROCESSED_DATA_DIR / folder
                proc_dir.mkdir(parents=True, exist_ok=True)
                proc_path = proc_dir / f"{meta['participant_id']}_{meta['trial_id']}_filtered.npy"
                np.save(proc_path, filtered_sig)
            else:
                proc_path = Path("")

            for win in segment_signal(
                filtered_signal=filtered_sig,
                sampling_rate=fs,
                window_seconds=self.settings.window_seconds,
                overlap=self.settings.window_overlap,
                raw_signal=raw_sig,
                poor_signal=poor_sig,
            ):
                sq = assess_signal_quality(
                    filtered_eeg=win.signal,
                    raw_eeg=win.raw_signal,
                    poor_signal_values=win.poor_signal,
                    detector=detector,
                    poor_signal_threshold=self.settings.poor_signal_threshold,
                )
                if not sq.is_usable:
                    rejected_windows += 1
                    continue

                # Prevent duplicate windows
                sig_hash = hashlib.sha256(win.signal.round(4).tobytes()).hexdigest()[:16]
                if sig_hash in seen_hashes:
                    continue
                seen_hashes.add(sig_hash)

                feats = extract_features(win.signal, sampling_rate=fs)
                ts_val = (
                    float(df["timestamp"].iloc[win.start_idx])
                    if "timestamp" in df.columns
                    else float(win.start_idx) / fs
                )

                row: Dict[str, Any] = {
                    "participant_id": meta["participant_id"],
                    "session_id": meta["session_id"],
                    "trial_id": meta["trial_id"],
                    "window_index": win.window_index,
                    "timestamp": ts_val,
                    "emotion_label": label,
                    "label_name": meta.get("label_name", ""),
                    "signal_quality": sq.status,
                    "sampling_rate": fs,
                    "raw_eeg_ref": str(csv_path),
                    "filtered_eeg_ref": str(proc_path),
                }
                for col in FEATURE_COLUMNS:
                    row[col] = feats[col]
                rows.append(row)

        out_df = pd.DataFrame(rows)
        out_df.to_csv(out_path, index=False)

        summary = {
            "output_csv": str(out_path),
            "total_windows": len(out_df),
            "participants": sorted(out_df["participant_id"].unique().tolist()) if not out_df.empty else [],
            "positive_windows": int((out_df["emotion_label"] == POSITIVE).sum()) if not out_df.empty else 0,
            "negative_windows": int((out_df["emotion_label"] == NEGATIVE).sum()) if not out_df.empty else 0,
            "rejected_windows": rejected_windows,
            "skipped_trials": skipped_trials,
        }
        logger.info("Built feature dataset: %s", summary)
        return summary

    def get_dataset_summary(self, csv_path: Optional[Path] = None) -> Dict[str, Any]:
        target = csv_path or (FEATURES_DATA_DIR / "eeg_features.csv")
        if not target.exists():
            return {"exists": False, "total_windows": 0, "participants": [], "positive_windows": 0, "negative_windows": 0}
        df = pd.read_csv(target)
        if df.empty:
            return {"exists": True, "total_windows": 0, "participants": [], "positive_windows": 0, "negative_windows": 0}
        return {
            "exists": True,
            "path": str(target),
            "total_windows": len(df),
            "participants": sorted(df["participant_id"].astype(str).unique().tolist()),
            "positive_windows": int((df["emotion_label"] == POSITIVE).sum()),
            "negative_windows": int((df["emotion_label"] == NEGATIVE).sum()),
        }

    def export_dataset_zip(self, zip_path: Path) -> Path:
        """Export features, metadata, and processed/raw structure to a portable ZIP."""
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for folder in (FEATURES_DATA_DIR, RAW_DATA_DIR):
                if folder.exists():
                    for file in folder.rglob("*"):
                        if file.is_file():
                            zf.write(file, arcname=file.relative_to(DATA_DIR))
        return zip_path

    def import_dataset_zip(self, zip_path: Path) -> int:
        """Import a dataset ZIP archive into data_collection/."""
        if not zip_path.exists():
            raise FileNotFoundError(f"ZIP file not found: {zip_path}")
        count = 0
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                target = (DATA_DIR / member.filename).resolve()
                if not str(target).startswith(str(DATA_DIR.resolve())):
                    raise ValueError(f"Unsafe path in ZIP: {member.filename}")
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member) as src, open(target, "wb") as dst:
                    dst.write(src.read())
                count += 1
        return count
