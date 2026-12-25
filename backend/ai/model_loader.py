"""Loads exported ML model, scaler, feature order, and evaluation metadata."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib

from backend.config import TRAINED_MODELS_DIR

logger = logging.getLogger("tgam_ai.model_loader")


@dataclass
class LoadedModelBundle:
    """Container holding all synchronized artifacts for real-time prediction."""

    model: Any
    scaler: Any
    feature_columns: List[str]
    metadata: Dict[str, Any]
    evaluation_report: Dict[str, Any]
    model_name: str


class ModelLoader:
    """Loads and caches trained artifacts from trained_models/."""

    def __init__(self, models_dir: Optional[Path] = None) -> None:
        self.models_dir = models_dir or TRAINED_MODELS_DIR
        self.bundle: Optional[LoadedModelBundle] = None

    def load(self) -> Optional[LoadedModelBundle]:
        model_path = self.models_dir / "emotion_model.pkl"
        scaler_path = self.models_dir / "scaler.pkl"
        features_path = self.models_dir / "feature_columns.json"
        metadata_path = self.models_dir / "model_metadata.json"
        report_path = self.models_dir / "evaluation_report.json"

        if not (model_path.exists() and scaler_path.exists() and features_path.exists()):
            logger.warning("No exported model artifacts found in %s", self.models_dir)
            self.bundle = None
            return None

        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        feature_columns = json.loads(features_path.read_text(encoding="utf-8"))
        metadata = (
            json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata_path.exists()
            else {}
        )
        report = (
            json.loads(report_path.read_text(encoding="utf-8"))
            if report_path.exists()
            else {}
        )

        self.bundle = LoadedModelBundle(
            model=model,
            scaler=scaler,
            feature_columns=feature_columns,
            metadata=metadata,
            evaluation_report=report,
            model_name=str(metadata.get("model_algorithm", "emotion_model.pkl")),
        )
        logger.info("Loaded trained model '%s' (%d features)", self.bundle.model_name, len(feature_columns))
        return self.bundle
