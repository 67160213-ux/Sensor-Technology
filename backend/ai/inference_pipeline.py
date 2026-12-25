"""Single-window inference pipeline with signal quality gating and reject option."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Optional

import numpy as np

from backend.ai.model_loader import LoadedModelBundle
from backend.config import SystemSettings
from backend.features.feature_extraction import extract_features, features_to_vector
from backend.processing.artifact_detection import ArtifactDetector
from backend.processing.signal_quality import assess_signal_quality


class InferencePipeline:
    """Runs quality check, feature extraction, scaling, and calibrated prediction on one window."""

    def __init__(self, bundle: LoadedModelBundle, settings: SystemSettings) -> None:
        self.bundle = bundle
        self.settings = settings
        self.detector = ArtifactDetector(
            amplitude_threshold=settings.artifact_amplitude_uv,
            poor_signal_threshold=settings.poor_signal_threshold,
        )

    def predict_window(
        self,
        filtered_eeg: np.ndarray,
        raw_eeg: Optional[np.ndarray],
        poor_signal_values: Optional[np.ndarray],
        sampling_rate: float,
        participant_id: str = "NEW_PARTICIPANT",
    ) -> Dict[str, Any]:
        ts = datetime.now(timezone.utc).isoformat()
        sq = assess_signal_quality(
            filtered_eeg=filtered_eeg,
            raw_eeg=raw_eeg,
            poor_signal_values=poor_signal_values,
            detector=self.detector,
            poor_signal_threshold=self.settings.poor_signal_threshold,
        )

        if not sq.is_usable:
            return {
                "participant_id": participant_id,
                "prediction": "INVALID_SIGNAL",
                "confidence": 0.0,
                "prob_positive": 0.0,
                "prob_negative": 0.0,
                "signal_quality": sq.status,
                "poor_signal": round(sq.mean_poor_signal, 1),
                "reasons": sq.artifact_report.reasons,
                "timestamp": ts,
                "model_name": self.bundle.model_name,
            }

        feats = extract_features(filtered_eeg, sampling_rate=sampling_rate)
        vec = features_to_vector(feats, self.bundle.feature_columns).reshape(1, -1)
        vec_scaled = self.bundle.scaler.transform(vec)

        probs = self.bundle.model.predict_proba(vec_scaled)[0]
        prob_neg = float(probs[0])
        prob_pos = float(probs[1])
        confidence = max(prob_neg, prob_pos)

        threshold = float(self.settings.confidence_threshold)
        if confidence < threshold:
            pred_label = "UNCERTAIN"
        elif prob_pos >= prob_neg:
            pred_label = "POSITIVE"
        else:
            pred_label = "NEGATIVE"

        return {
            "participant_id": participant_id,
            "prediction": pred_label,
            "confidence": round(confidence, 4),
            "prob_positive": round(prob_pos, 4),
            "prob_negative": round(prob_neg, 4),
            "signal_quality": sq.status,
            "poor_signal": round(sq.mean_poor_signal, 1),
            "reasons": [],
            "timestamp": ts,
            "model_name": self.bundle.model_name,
        }
