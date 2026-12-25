"""Signal Quality Assessment combining ThinkGear metrics and artifact analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

from backend.processing.artifact_detection import ArtifactDetector, ArtifactReport


@dataclass
class SignalQualityResult:
    """Overall signal quality verdict for a window or recording."""

    status: str  # GOOD, FAIR, POOR, INVALID
    is_usable: bool
    score: float  # 0.0 to 1.0
    mean_poor_signal: float
    artifact_report: ArtifactReport

    def to_dict(self) -> Dict[str, object]:
        return {
            "status": self.status,
            "is_usable": self.is_usable,
            "score": round(self.score, 4),
            "mean_poor_signal": round(self.mean_poor_signal, 2),
            "artifact_report": self.artifact_report.to_dict(),
        }


def assess_signal_quality(
    filtered_eeg: np.ndarray,
    raw_eeg: np.ndarray | None = None,
    poor_signal_values: np.ndarray | None = None,
    detector: ArtifactDetector | None = None,
    poor_signal_threshold: int = 50,
) -> SignalQualityResult:
    """Evaluate whether an EEG segment is clean enough for training or prediction."""
    det = detector or ArtifactDetector(poor_signal_threshold=poor_signal_threshold)
    report = det.detect(filtered_eeg, raw_eeg=raw_eeg, poor_signal_values=poor_signal_values)

    mean_ps = (
        float(np.mean(poor_signal_values))
        if poor_signal_values is not None and poor_signal_values.size > 0
        else 0.0
    )

    if report.flatline_or_missing or mean_ps >= 180.0:
        return SignalQualityResult(
            status="INVALID",
            is_usable=False,
            score=0.0,
            mean_poor_signal=mean_ps,
            artifact_report=report,
        )

    ps_score = max(0.0, 1.0 - (mean_ps / 200.0))
    art_score = max(0.0, 1.0 - report.artifact_ratio)
    score = 0.6 * ps_score + 0.4 * art_score

    if report.has_artifact or mean_ps > poor_signal_threshold:
        status = "POOR"
        is_usable = False
    elif mean_ps == 0.0 and report.artifact_ratio < 0.05:
        status = "GOOD"
        is_usable = True
    else:
        status = "FAIR"
        is_usable = True

    return SignalQualityResult(
        status=status,
        is_usable=is_usable,
        score=score,
        mean_poor_signal=mean_ps,
        artifact_report=report,
    )
