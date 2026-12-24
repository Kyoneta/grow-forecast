from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, Ridge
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


def build_huber_challenger(
    alpha: float = 300.0,
    epsilon: float = 1.35,
    max_iter: int = 500,
) -> Pipeline:
    """Build a standardized outlier-robust linear model using Huber loss.

    Huber loss transitions from quadratic to linear penalty beyond `epsilon`
    scale units, reducing coefficient distortion from extreme crash or rebound
    days compared with standard squared-error Ridge regression.
    """
    if alpha <= 0:
        raise ValueError("Huber regularization parameter 'alpha' must be positive.")
    if epsilon <= 1.0:
        raise ValueError("Huber threshold 'epsilon' must exceed 1.0.")

    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "huber",
                HuberRegressor(alpha=alpha, epsilon=epsilon, max_iter=max_iter),
            ),
        ]
    )


def build_hgb_challenger(
    loss: Literal["absolute_error", "squared_error"] = "absolute_error",
    max_depth: int = 2,
    max_leaf_nodes: int = 4,
    min_samples_leaf: int = 30,
    learning_rate: float = 0.05,
    max_iter: int = 50,
    l2_regularization: float = 10.0,
    random_state: int = 42,
) -> HistGradientBoostingRegressor:
    """Build a heavily constrained shallow gradient boosted tree challenger.

    Tree depth, leaf count, and minimum leaf size are tightly constrained to
    limit overfitting on small (~180 to 890 row) noisy daily return series.
    """
    return HistGradientBoostingRegressor(
        loss=loss,
        max_depth=max_depth,
        max_leaf_nodes=max_leaf_nodes,
        min_samples_leaf=min_samples_leaf,
        learning_rate=learning_rate,
        max_iter=max_iter,
        l2_regularization=l2_regularization,
        early_stopping=False,
        random_state=random_state,
    )


def get_model_factory(model_name: str, alpha: float = 300.0) -> Callable[[], object]:
    """Return a zero-argument model constructor for a registered model name."""
    registry: dict[str, Callable[[], object]] = {
        "naive_persistence": NaivePersistenceModel,
        "compact_ridge_v1": lambda: build_compact_ridge_v1(alpha=alpha),
        "huber_robust": lambda: build_huber_challenger(alpha=alpha),
        "hgb_l1_shallow": lambda: build_hgb_challenger(loss="absolute_error"),
        "hgb_l2_shallow": lambda: build_hgb_challenger(loss="squared_error"),
    }
    if model_name not in registry:
        raise ValueError(
            f"Unknown model '{model_name}'. Available: {sorted(registry.keys())}"
        )
    return registry[model_name]