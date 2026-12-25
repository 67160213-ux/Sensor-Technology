"""Cross-subject model comparison for Raspberry Pi CPU deployment."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from backend.features.feature_scaling import EEGFeatureScaler
from training.evaluate import calibrate_confidence_threshold, compute_classification_metrics


def get_candidate_models(random_state: int = 42) -> Dict[str, Any]:
    """Return lightweight baseline models suitable for Raspberry Pi 4 CPU."""
    models: Dict[str, Any] = {
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=random_state),
        "random_forest": RandomForestClassifier(
            n_estimators=150, max_depth=10, random_state=random_state, n_jobs=-1
        ),
        "svm_rbf": SVC(C=1.0, kernel="rbf", probability=True, random_state=random_state),
        "knn": KNeighborsClassifier(n_neighbors=5),
    }
    try:
        from xgboost import XGBClassifier  # type: ignore

        models["xgboost"] = XGBClassifier(
            n_estimators=120,
            max_depth=4,
            learning_rate=0.08,
            eval_metric="logloss",
            random_state=random_state,
        )
    except ImportError:
        pass
    return models


def run_cross_subject_comparison(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    feature_names: List[str],
    model_names: List[str] | None = None,
    scaler_method: str = "standard",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Evaluate candidate models using Leave-One-Subject-Out (LOSO) CV.

    Strictly separates participants between Train and Test folds to prevent data leakage.
    """
    unique_groups = np.unique(groups)
    if len(unique_groups) >= 2:
        cv_strategy = "Leave-One-Subject-Out (LOSO)"
        splits = list(LeaveOneGroupOut().split(X, y, groups))
    else:
        from sklearn.model_selection import StratifiedKFold

        n_splits = min(5, int(np.min(np.bincount(y))))
        if n_splits < 2:
            raise ValueError("Not enough samples per class for single-subject validation.")
        cv_strategy = f"Single-Subject Blocked {n_splits}-Fold (No Shuffle)"
        splits = list(StratifiedKFold(n_splits=n_splits, shuffle=False).split(X, y))

    candidates = get_candidate_models()
    if model_names:
        candidates = {k: v for k, v in candidates.items() if k in model_names}
        if not candidates:
            raise ValueError(f"No valid models selected from {model_names}")

    comparison_results: List[Dict[str, Any]] = []

    for name, model_template in candidates.items():
        oof_true: List[int] = []
        oof_pred: List[int] = []
        oof_prob: List[np.ndarray] = []
        per_subject: List[Dict[str, Any]] = []

        for train_idx, test_idx in splits:
            test_subject = str(groups[test_idx[0]])
            scaler = EEGFeatureScaler(method=scaler_method, feature_columns=feature_names)
            X_train = scaler.fit_transform(X[train_idx])
            X_test = scaler.transform(X[test_idx])
            y_train, y_test = y[train_idx], y[test_idx]

            # Clone estimator cleanly
            from sklearn.base import clone

            clf = clone(model_template)
            clf.fit(X_train, y_train)
            preds = clf.predict(X_test)
            probs = clf.predict_proba(X_test)

            oof_true.extend(y_test.tolist())
            oof_pred.extend(preds.tolist())
            oof_prob.append(probs)

            fold_metrics = compute_classification_metrics(y_test, preds, probs[:, 1])
            per_subject.append({"test_participant": test_subject, **fold_metrics})

        y_true_all = np.array(oof_true)
        y_pred_all = np.array(oof_pred)
        y_prob_all = np.vstack(oof_prob)

        overall = compute_classification_metrics(y_true_all, y_pred_all, y_prob_all[:, 1])
        calibration = calibrate_confidence_threshold(y_true_all, y_prob_all)

        comparison_results.append(
            {
                "model_name": name,
                "cv_strategy": cv_strategy,
                "num_participants": int(len(unique_groups)),
                "participants": [str(g) for g in unique_groups],
                "overall_metrics": overall,
                "threshold_calibration": calibration,
                "per_subject_results": per_subject,
            }
        )

    comparison_results.sort(
        key=lambda r: (r["overall_metrics"]["f1_score"], r["overall_metrics"]["accuracy"]),
        reverse=True,
    )
    best_result = comparison_results[0]
    return comparison_results, best_result
