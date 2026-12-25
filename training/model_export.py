"""Export trained model, scaler, feature order, metadata, and evaluation report."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib

from backend.config import SystemSettings, TRAINED_MODELS_DIR


def export_trained_artifacts(
    model: Any,
    scaler: Any,
    feature_columns: List[str],
    evaluation_report: Dict[str, Any],
    settings: SystemSettings,
    model_name: str,
    output_dir: Optional[Path] = None,
) -> Dict[str, str]:
    """Persist all artifacts required for deterministic Raspberry Pi inference."""
    target_dir = output_dir or TRAINED_MODELS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    model_path = target_dir / "emotion_model.pkl"
    scaler_path = target_dir / "scaler.pkl"
    features_path = target_dir / "feature_columns.json"
    metadata_path = target_dir / "model_metadata.json"
    report_path = target_dir / "evaluation_report.json"

    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)
    features_path.write_text(json.dumps(feature_columns, indent=2), encoding="utf-8")

    recommended_thr = evaluation_report.get("threshold_calibration", {}).get(
        "recommended_threshold", settings.confidence_threshold
    )
    metadata = {
        "model_algorithm": model_name,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "classes": {"0": "NEGATIVE", "1": "POSITIVE"},
        "num_features": len(feature_columns),
        "recommended_confidence_threshold": recommended_thr,
        "preprocessing_config": {
            "sampling_rate": settings.expected_sampling_rate,
            "bandpass_low_hz": settings.bandpass_low_hz,
            "bandpass_high_hz": settings.bandpass_high_hz,
            "filter_order": settings.filter_order,
            "notch_freq_hz": settings.notch_freq_hz,
            "notch_quality": settings.notch_quality,
            "window_seconds": settings.window_seconds,
            "window_overlap": settings.window_overlap,
        },
        "training_participants": evaluation_report.get("participants", []),
        "num_participants": evaluation_report.get("num_participants", 0),
    }

    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    report_path.write_text(json.dumps(evaluation_report, indent=2), encoding="utf-8")

    return {
        "model_path": str(model_path),
        "scaler_path": str(scaler_path),
        "feature_columns_path": str(features_path),
        "model_metadata_path": str(metadata_path),
        "evaluation_report_path": str(report_path),
    }
