"""End-to-end training orchestrator using Cross-Subject validation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.base import clone

from backend.collection.emotion_labeling import NEGATIVE, POSITIVE
from backend.config import FEATURES_DATA_DIR, SystemSettings, TRAINED_MODELS_DIR, load_settings
from backend.features.feature_extraction import FEATURE_COLUMNS
from backend.features.feature_scaling import EEGFeatureScaler
from training.evaluate import compute_classification_metrics
from training.model_comparison import get_candidate_models, run_cross_subject_comparison
from training.model_export import export_trained_artifacts

logger = logging.getLogger("tgam_ai.training")


def train_and_export(
    dataset_csv: Optional[Path] = None,
    model_names: Optional[List[str]] = None,
    scaler_method: str = "standard",
    output_dir: Optional[Path] = None,
    settings: Optional[SystemSettings] = None,
    progress_cb: Optional[Callable[[str, float], None]] = None,
    train_participants: Optional[List[str]] = None,
    test_participants: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Train candidate models, fit best model on training participants only, and export."""
    cfg = settings or load_settings()
    csv_path = dataset_csv or (FEATURES_DATA_DIR / "eeg_features.csv")
    if not csv_path.exists():
        raise FileNotFoundError(f"Feature dataset not found at {csv_path}")

    if progress_cb:
        progress_cb("Loading dataset...", 0.1)

    df = pd.read_csv(csv_path)
    df = df[df["emotion_label"].isin([NEGATIVE, POSITIVE])].copy()
    if df.empty:
        raise ValueError("Dataset contains no binary (POSITIVE/NEGATIVE) rows.")

    df["participant_id"] = df["participant_id"].astype(str).str.upper()

    if test_participants:
        test_set = {p.strip().upper() for p in test_participants}
        test_df = df[df["participant_id"].isin(test_set)].copy()
        train_df = df[~df["participant_id"].isin(test_set)].copy()
    else:
        test_df = pd.DataFrame()
        train_df = df

    if train_participants:
        train_set = {p.strip().upper() for p in train_participants}
        train_df = train_df[train_df["participant_id"].isin(train_set)].copy()

    if train_df.empty:
        raise ValueError("No training rows remain after filtering train/test participants.")

    feature_cols = [c for c in FEATURE_COLUMNS if c in train_df.columns]
    X = train_df[feature_cols].to_numpy(dtype=np.float64)
    y = train_df["emotion_label"].to_numpy(dtype=np.int32)
    groups = train_df["participant_id"].to_numpy()

    if len(np.unique(y)) < 2:
        raise ValueError("Both POSITIVE (1) and NEGATIVE (0) classes are required for training.")

    if progress_cb:
        progress_cb("Running Cross-Subject (LOSO) evaluation...", 0.4)

    comparison, best_report = run_cross_subject_comparison(
        X=X,
        y=y,
        groups=groups,
        feature_names=feature_cols,
        model_names=model_names,
        scaler_method=scaler_method,
    )

    best_name = best_report["model_name"]
    if progress_cb:
        progress_cb(f"Fitting final {best_name} model on all training participants...", 0.8)

    final_scaler = EEGFeatureScaler(method=scaler_method, feature_columns=feature_cols)
    X_scaled = final_scaler.fit_transform(X)
    final_model = clone(get_candidate_models()[best_name])
    final_model.fit(X_scaled, y)

    best_report["all_models_comparison"] = [
        {"model_name": r["model_name"], "overall_metrics": r["overall_metrics"]}
        for r in comparison
    ]

    if not test_df.empty:
        X_holdout = final_scaler.transform(test_df[feature_cols].to_numpy(dtype=np.float64))
        y_holdout = test_df["emotion_label"].to_numpy(dtype=np.int32)
        holdout_preds = final_model.predict(X_holdout)
        holdout_probs = final_model.predict_proba(X_holdout)[:, 1]
        best_report["holdout_test_participants"] = sorted(test_df["participant_id"].unique().tolist())
        best_report["holdout_test_metrics"] = compute_classification_metrics(
            y_holdout, holdout_preds, holdout_probs
        )

    artifacts = export_trained_artifacts(
        model=final_model,
        scaler=final_scaler,
        feature_columns=feature_cols,
        evaluation_report=best_report,
        settings=cfg,
        model_name=best_name,
        output_dir=output_dir or TRAINED_MODELS_DIR,
    )

    if progress_cb:
        progress_cb("Training and export complete.", 1.0)

    logger.info("Exported best model '%s' with F1=%.4f", best_name, best_report["overall_metrics"]["f1_score"])
    return {
        "best_model": best_name,
        "evaluation_report": best_report,
        "artifacts": artifacts,
    }
