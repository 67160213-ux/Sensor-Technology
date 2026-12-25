"""Feature Scaling wrapper preserving exact feature order."""

from __future__ import annotations

from typing import List, Optional

import numpy as np
from sklearn.preprocessing import RobustScaler, StandardScaler


class EEGFeatureScaler:
    """Consistent feature scaler for both offline training and real-time inference."""

    def __init__(self, method: str = "standard", feature_columns: Optional[List[str]] = None) -> None:
        self.method = method
        self.feature_columns = list(feature_columns) if feature_columns else []
        self.scaler = RobustScaler() if method == "robust" else StandardScaler()
        self.is_fitted = False

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        scaled = self.scaler.fit_transform(X)
        self.is_fitted = True
        return scaled

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("EEGFeatureScaler must be fitted before transform().")
        return self.scaler.transform(X)
