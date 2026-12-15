"""Baseline predictors for model comparison (mandate §7 "simple baseline").

Both implement the engine contract: ``fit(frame, y)`` / ``predict(frame)``
over raw (cleaned) fold frames, so the engine can run them unchanged
alongside later candidates.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class MeanRegressor:
    """Predicts the training-fold mean of the target.

    Minimizes RMSE among constant predictors; the sanity floor every model
    must beat. Uses nothing but ``y`` — immune to feature issues by design.
    """

    def fit(self, frame: pd.DataFrame, y: np.ndarray) -> "MeanRegressor":
        if len(y) == 0:
            raise ValueError("empty training fold")
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        if not hasattr(self, "mean_"):
            raise RuntimeError("predict called before fit")
        return np.full(len(frame), self.mean_, dtype="float64")


class LogLinearRegressor:
    """log(rate) = b0 + b1 * log(distance) + equipment dummies (+ noise).

    A deliberately transparent baseline: distance is the dominant predictor
    (corr 0.9085, audit §5.5) and the log-log form matches the near-linear
    rate-per-mile decay across distance buckets (audit §5.4).

    * ``fit`` estimates coefficients by ordinary least squares on the
      training fold only (targets enter as ``log(y)``, so y must be > 0).
    * Unseen equipment levels at predict time encode as the reference level
      (all dummies zero) — finite output, no crash.
    * Predictions are ``exp(...)`` → strictly positive, finite.
    """

    def __init__(self) -> None:
        self.levels_: list[str] = []  # non-reference dummy levels

    def _design(self, frame: pd.DataFrame) -> np.ndarray:
        distance = pd.to_numeric(frame["distance"], errors="coerce").to_numpy(dtype="float64")
        if not np.isfinite(distance).all() or (distance <= 0).any():
            raise ValueError("distance must be positive and finite for log() design")
        columns = [np.ones(len(frame)), np.log(distance)]
        equipment = frame["equipment"].astype(str).to_numpy()
        for level in self.levels_:
            columns.append((equipment == level).astype(dtype="float64"))
        return np.column_stack(columns)

    def fit(self, frame: pd.DataFrame, y: np.ndarray) -> "LogLinearRegressor":
        y = np.asarray(y, dtype="float64")
        if (y <= 0).any():
            raise ValueError("log-linear baseline requires strictly positive targets")
        levels = sorted(str(v) for v in frame["equipment"].dropna().unique())
        if not levels:
            raise ValueError("no equipment levels in training fold")
        self.levels_ = levels[1:]  # first level is the reference
        x = self._design(frame)
        coef, *_ = np.linalg.lstsq(x, np.log(y), rcond=None)
        self.coef_ = coef
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        if not hasattr(self, "coef_"):
            raise RuntimeError("predict called before fit")
        return np.exp(self._design(frame) @ self.coef_)
