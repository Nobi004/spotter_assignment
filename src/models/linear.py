"""Log-space ordinary least squares estimator for feature ablation.

Used in Phase 3 to measure the *marginal value of feature groups* under a
simple, fast, interpretable model. It is intentionally not the final model
(Phase 4 compares gradient-boosted trees on the same folds).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class LogOLSRegressor:
    """``log(y) = b0 + X b`` fitted by least squares; predictions ``exp(X b)``.

    Contract: ``fit(X, y)`` / ``predict(X)`` over **already-imputed,
    already-encoded** numeric feature frames (the pipeline guarantees
    finiteness). Predictions are strictly positive by construction.
    """

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "LogOLSRegressor":
        y = np.asarray(y, dtype="float64")
        if (y <= 0).any():
            raise ValueError("log-OLS requires strictly positive targets")
        design = np.column_stack([np.ones(len(X)), X.to_numpy(dtype="float64")])
        if not np.isfinite(design).all():
            raise ValueError("feature matrix contains non-finite values (imputation missing?)")
        coef, *_ = np.linalg.lstsq(design, np.log(y), rcond=None)
        self.coef_ = coef
        self.n_features_ = X.shape[1]
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not hasattr(self, "coef_"):
            raise RuntimeError("predict called before fit")
        if X.shape[1] != self.n_features_:
            raise ValueError(
                f"expected {self.n_features_} features, got {X.shape[1]}"
            )
        design = np.column_stack([np.ones(len(X)), X.to_numpy(dtype="float64")])
        if not np.isfinite(design).all():
            raise ValueError("feature matrix contains non-finite values")
        return np.exp(design @ self.coef_)
