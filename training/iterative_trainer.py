"""Iterative Training with Early Stopping when Validation Accuracy Drops."""

from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPClassifier

from backend.collection.emotion_labeling import NEGATIVE, POSITIVE
from backend.config import FEATURES_DATA_DIR, SystemSettings, TRAINED_MODELS_DIR, load_settings
from backend.features.feature_extraction import FEATURE_COLUMNS
from backend.features.feature_scaling import EEGFeatureScaler
from training.evaluate import calibrate_confidence_threshold, compute_classification_metrics
from training.model_export import export_trained_artifacts

logger = logging.getLogger("tgam_ai.iterative_trainer")


def _build_iterative_estimator(algorithm: str, step_size: int = 10, random_state: int = 42):
    if algorithm == "mlp":
        return MLPClassifier(
            hidden_layer_sizes=(64, 32),
            max_iter=1,
            warm_start=True,
            random_state=random_state,
        )
    if algorithm == "gbdt":
        return GradientBoostingClassifier(
            n_estimators=step_size,
            learning_rate=0.05,
            max_depth=3,
            warm_start=True,
            random_state=random_state,
        )
    return RandomForestClassifier(
        n_estimators=step_size,
        max_depth=10,
        warm_start=True,
        random_state=random_state,
        n_jobs=-1,
    )


def train_until_accuracy_drops(
    dataset_csv: Optional[Path] = None,
    algorithm: str = "mlp",
    max_iterations: int = 100,
    min_iterations: int = 5,
    patience: int = 2,
    min_delta: float = 0.0,
    step_size: int = 10,
    scaler_method: str = "standard",
    output_dir: Optional[Path] = None,
    settings: Optional[SystemSettings] = None,
    train_participants: Optional[List[str]] = None,
    test_participants: Optional[List[str]] = None,
    progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Iteratively train a model and stop when validation accuracy drops.

    Always restores and exports the best checkpoint observed before accuracy degraded.
    """
    cfg = settings or load_settings()
    csv_path = dataset_csv or (FEATURES_DATA_DIR / "eeg_features.csv")
    if not csv_path.exists():
        raise FileNotFoundError(f"Feature dataset not found at {csv_path}")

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
        raise ValueError("No training rows remain after filtering participants.")

    feature_cols = [c for c in FEATURE_COLUMNS if c in train_df.columns]
    X_all = train_df[feature_cols].to_numpy(dtype=np.float64)
    y_all = train_df["emotion_label"].to_numpy(dtype=np.int32)
    groups = train_df["participant_id"].to_numpy()

    unique_groups = np.unique(groups)
    if len(unique_groups) >= 2:
        gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
        tr_idx, val_idx = next(gss.split(X_all, y_all, groups))
        val_strategy = "Group-Split (Cross-Subject Validation)"
    else:
        # Single-subject blocked split per class (no random window shuffling)
        pos_idx = np.where(y_all == POSITIVE)[0]
        neg_idx = np.where(y_all == NEGATIVE)[0]
        pos_cut = max(1, int(len(pos_idx) * 0.75))
        neg_cut = max(1, int(len(neg_idx) * 0.75))
        tr_idx = np.concatenate([pos_idx[:pos_cut], neg_idx[:neg_cut]])
        val_idx = np.concatenate([pos_idx[pos_cut:], neg_idx[neg_cut:]])
        val_strategy = "Single-Subject Blocked Tail Validation"

    if len(val_idx) == 0 or len(np.unique(y_all[val_idx])) < 2:
        raise ValueError("Validation split must contain both POSITIVE and NEGATIVE samples.")

    scaler = EEGFeatureScaler(method=scaler_method, feature_columns=feature_cols)
    X_train = scaler.fit_transform(X_all[tr_idx])
    y_train = y_all[tr_idx]
    X_val = scaler.transform(X_all[val_idx])
    y_val = y_all[val_idx]

    model = _build_iterative_estimator(algorithm=algorithm, step_size=step_size)

    best_val_acc = -1.0
    best_model = None
    best_iteration = 0
    drops_in_a_row = 0
    stop_reason = "reached_max_iterations"
    history: List[Dict[str, Any]] = []

    for it in range(1, max_iterations + 1):
        if algorithm in ("rf", "gbdt") and it > 1:
            model.n_estimators += step_size  # type: ignore[attr-defined]

        model.fit(X_train, y_train)

        tr_pred = model.predict(X_train)
        val_pred = model.predict(X_val)
        tr_acc = float(accuracy_score(y_train, tr_pred))
        val_acc = float(accuracy_score(y_val, val_pred))
        val_f1 = float(f1_score(y_val, val_pred, zero_division=0))

        record = {
            "iteration": it,
            "train_accuracy": round(tr_acc, 4),
            "val_accuracy": round(val_acc, 4),
            "val_f1": round(val_f1, 4),
        }
        history.append(record)
        if progress_cb:
            progress_cb(record)

        if val_acc > best_val_acc + min_delta:
            best_val_acc = val_acc
            best_model = copy.deepcopy(model)
            best_iteration = it
            drops_in_a_row = 0
        elif val_acc < best_val_acc - min_delta and it >= min_iterations:
            drops_in_a_row += 1
            if drops_in_a_row >= patience:
                stop_reason = f"validation_accuracy_dropped (peak={best_val_acc:.4f} at iter={best_iteration}, current={val_acc:.4f})"
                logger.info("Early stopping at iteration %d: %s", it, stop_reason)
                break
        else:
            # Equal accuracy does not count as a drop, reset consecutive drop counter
            drops_in_a_row = 0

    final_model = best_model if best_model is not None else model
    val_preds_best = final_model.predict(X_val)
    val_probs_best = final_model.predict_proba(X_val)
    overall_metrics = compute_classification_metrics(y_val, val_preds_best, val_probs_best[:, 1])
    calibration = calibrate_confidence_threshold(y_val, val_probs_best)

    report: Dict[str, Any] = {
        "model_name": f"iterative_{algorithm}",
        "cv_strategy": val_strategy,
        "stop_reason": stop_reason,
        "best_iteration": best_iteration,
        "total_iterations_run": len(history),
        "best_val_accuracy": round(best_val_acc, 4),
        "num_participants": int(len(unique_groups)),
        "participants": [str(g) for g in unique_groups],
        "overall_metrics": overall_metrics,
        "threshold_calibration": calibration,
        "accuracy_history": history,
    }

    if not test_df.empty:
        X_holdout = scaler.transform(test_df[feature_cols].to_numpy(dtype=np.float64))
        y_holdout = test_df["emotion_label"].to_numpy(dtype=np.int32)
        h_preds = final_model.predict(X_holdout)
        h_probs = final_model.predict_proba(X_holdout)[:, 1]
        report["holdout_test_participants"] = sorted(test_df["participant_id"].unique().tolist())
        report["holdout_test_metrics"] = compute_classification_metrics(y_holdout, h_preds, h_probs)

    artifacts = export_trained_artifacts(
        model=final_model,
        scaler=scaler,
        feature_columns=feature_cols,
        evaluation_report=report,
        settings=cfg,
        model_name=f"iterative_{algorithm}",
        output_dir=output_dir or TRAINED_MODELS_DIR,
    )

    return {
        "best_model": f"iterative_{algorithm}",
        "best_iteration": best_iteration,
        "stop_reason": stop_reason,
        "evaluation_report": report,
        "artifacts": artifacts,
    }
