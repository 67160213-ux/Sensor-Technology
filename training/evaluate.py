"""Cross-subject evaluation metrics and confidence threshold calibration."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob_pos: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute binary emotion classification metrics including Specificity and ROC-AUC."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    roc_auc = None
    if y_prob_pos is not None and len(np.unique(y_true)) == 2:
        try:
            roc_auc = float(roc_auc_score(y_true, y_prob_pos))
        except Exception:
            roc_auc = None

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "specificity": round(specificity, 4),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "confusion_matrix": {
            "labels": ["NEGATIVE (0)", "POSITIVE (1)"],
            "matrix": [[tn, fp], [fn, tp]],
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
    }


def calibrate_confidence_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    min_threshold: float = 0.55,
    max_threshold: float = 0.85,
) -> Dict[str, Any]:
    """Find a confidence threshold on validation probabilities balancing accuracy and coverage."""
    confidences = np.max(y_prob, axis=1)
    preds = np.argmax(y_prob, axis=1)

    best_thr = 0.65
    best_score = -1.0
    best_acc = 0.0
    best_cov = 1.0

    for thr in np.arange(min_threshold, max_threshold + 0.01, 0.05):
        mask = confidences >= thr
        coverage = float(np.mean(mask))
        if coverage < 0.40:
            continue
        acc = float(accuracy_score(y_true[mask], preds[mask]))
        # Balance accuracy gain with keeping reasonable coverage
        score = acc * 0.7 + coverage * 0.3
        if score > best_score:
            best_score = score
            best_thr = round(float(thr), 2)
            best_acc = round(acc, 4)
            best_cov = round(coverage, 4)

    return {
        "recommended_threshold": best_thr,
        "accepted_accuracy": best_acc,
        "coverage": best_cov,
    }
