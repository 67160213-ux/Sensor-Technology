"""Single-channel EEG Artifact Detection (no ICA claims for single-channel TGAM)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np


@dataclass
class ArtifactReport:
    """Detailed artifact flags for an EEG segment."""

    has_artifact: bool
    artifact_ratio: float
    eye_blink_detected: bool
    muscle_noise_detected: bool
    head_movement_detected: bool
    flatline_or_missing: bool
    poor_electrode_contact: bool
    reasons: List[str]

    def to_dict(self) -> Dict[str, object]:
        return {
            "has_artifact": self.has_artifact,
            "artifact_ratio": round(self.artifact_ratio, 4),
            "eye_blink_detected": self.eye_blink_detected,
            "muscle_noise_detected": self.muscle_noise_detected,
            "head_movement_detected": self.head_movement_detected,
            "flatline_or_missing": self.flatline_or_missing,
            "poor_electrode_contact": self.poor_electrode_contact,
            "reasons": list(self.reasons),
        }


class ArtifactDetector:
    """Heuristic & statistical artifact detector for single-channel TGAM EEG.

    Because TGAM provides only a single forehead channel (Fp1), Independent
    Component Analysis (ICA) cannot separate spatial noise sources. Instead,
    we detect artifacts using amplitude thresholds, derivative/slew-rate jumps,
    flatline/NaN checks, high-frequency variance, and ThinkGear poor_signal.
    """

    def __init__(
        self,
        amplitude_threshold: float = 1500.0,
        blink_peak_threshold: float = 600.0,
        flatline_std_threshold: float = 1e-3,
        max_artifact_sample_ratio: float = 0.25,
        poor_signal_threshold: int = 50,
    ) -> None:
        self.amplitude_threshold = amplitude_threshold
        self.blink_peak_threshold = blink_peak_threshold
        self.flatline_std_threshold = flatline_std_threshold
        self.max_artifact_sample_ratio = max_artifact_sample_ratio
        self.poor_signal_threshold = poor_signal_threshold

    def detect(
        self,
        filtered_eeg: np.ndarray,
        raw_eeg: np.ndarray | None = None,
        poor_signal_values: np.ndarray | None = None,
    ) -> ArtifactReport:
        x = np.asarray(filtered_eeg, dtype=np.float64)
        reasons: List[str] = []

        if x.size == 0 or np.any(~np.isfinite(x)):
            return ArtifactReport(
                has_artifact=True,
                artifact_ratio=1.0,
                eye_blink_detected=False,
                muscle_noise_detected=False,
                head_movement_detected=False,
                flatline_or_missing=True,
                poor_electrode_contact=True,
                reasons=["Empty signal or NaN/Inf missing data"],
            )

        # 1. Flatline / disconnected sensor check
        flatline = float(np.std(x)) < self.flatline_std_threshold
        if flatline:
            reasons.append("Flatline / constant signal detected")

        # 2. Poor electrode contact from ThinkGear poor_signal
        poor_contact = False
        if poor_signal_values is not None and poor_signal_values.size > 0:
            bad_ratio = float(np.mean(poor_signal_values > self.poor_signal_threshold))
            if bad_ratio > 0.2:
                poor_contact = True
                reasons.append(f"Poor electrode contact ({bad_ratio*100:.1f}% samples)")

        # 3. Eye blink / large transient spike
        abs_x = np.abs(x)
        blink_mask = abs_x > self.blink_peak_threshold
        blink_detected = bool(np.mean(blink_mask) > 0.02 and np.max(abs_x) > self.blink_peak_threshold)
        if blink_detected:
            reasons.append("High-amplitude transient / possible eye blink")

        # 4. Head movement / severe saturation
        source = np.asarray(raw_eeg, dtype=np.float64) if raw_eeg is not None else x
        extreme_mask = np.abs(source) > self.amplitude_threshold
        head_movement = bool(np.mean(extreme_mask) > 0.05)
        if head_movement:
            reasons.append("Extreme amplitude / possible head movement")

        # 5. Muscle noise (EMG) via high-frequency first-difference energy ratio
        diff_std = float(np.std(np.diff(x))) if x.size > 1 else 0.0
        sig_std = float(np.std(x)) + 1e-9
        muscle_noise = bool((diff_std / sig_std) > 1.35 and sig_std > 40.0)
        if muscle_noise:
            reasons.append("Excessive high-frequency jitter / possible EMG muscle noise")

        combined_bad = blink_mask | (np.abs(x) > self.amplitude_threshold)
        artifact_ratio = float(np.mean(combined_bad))
        if flatline or poor_contact:
            artifact_ratio = max(artifact_ratio, 1.0 if flatline else 0.5)

        has_artifact = (
            flatline
            or poor_contact
            or head_movement
            or artifact_ratio > self.max_artifact_sample_ratio
        )

        return ArtifactReport(
            has_artifact=has_artifact,
            artifact_ratio=artifact_ratio,
            eye_blink_detected=blink_detected,
            muscle_noise_detected=muscle_noise,
            head_movement_detected=head_movement,
            flatline_or_missing=flatline,
            poor_electrode_contact=poor_contact,
            reasons=reasons,
        )
