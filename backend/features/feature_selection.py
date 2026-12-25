"""Feature Selection utilities for EEG classification."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
from sklearn.feature_selection import SelectKBest, mutual_info_classif


def select_top_features(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: List[str],
    k: int = 15,
) -> Tuple[List[str], List[Tuple[str, float]]]:
    """Rank features using Mutual Information on training data only (prevent leakage)."""
    k_eff = min(k, len(feature_names), X.shape[1])
    selector = SelectKBest(score_func=mutual_info_classif, k=k_eff)
    selector.fit(X, y)
    scores = selector.scores_ if selector.scores_ is not None else np.zeros(len(feature_names))
    ranked = sorted(
        zip(feature_names, [float(s) for s in scores]),
        key=lambda item: item[1],
        reverse=True,
    )
    selected = [name for name, _ in ranked[:k_eff]]
    return selected, ranked
