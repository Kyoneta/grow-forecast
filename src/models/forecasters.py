from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class NaivePersistenceModel:
    """Naive random-walk baseline that predicts zero next-day log return."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> NaivePersistenceModel:
        """No-op fit to match the scikit-learn estimator interface."""
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict 0.0 log return (next price equals previous close)."""
        return np.zeros(len(X), dtype=float)


def build_compact_ridge_v1(alpha: float = 300.0) -> Pipeline:
    """Build a standardized L2-regularized linear model for log-return forecasting.

    Strong regularization (alpha=300) prevents coefficient explosion on noisy,
    short-horizon daily market returns while preserving directional signals.
    """
    if alpha <= 0:
        raise ValueError("Ridge regularization parameter 'alpha' must be positive.")

    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=alpha)),
        ]
    )