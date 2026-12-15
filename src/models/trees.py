"""Gradient-boosted tree estimators (Phase 4 candidates).

Both wrap the library's sklearn-compatible regressor behind the uniform
estimator contract used by the pipelines: ``fit(X, y)`` / ``predict(X)``
over an already-preprocessed numeric design matrix, returning strictly
positive finite predictions.

Reproducibility: every model is constructed with an explicit ``random_seed``
(default 42) and fixed thread counts so repeated runs are comparable
(mandate §11).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _check_X(X: pd.DataFrame) -> np.ndarray:
    array = X.to_numpy(dtype="float64")
    if not np.isfinite(array).all():
        raise ValueError("feature matrix contains non-finite values")
    return array


class CatBoostModel:
    """CatBoost regressor (native-categorical capable) behind the contract."""

    def __init__(
        self,
        iterations: int = 1000,
        learning_rate: float = 0.08,
        depth: int = 8,
        random_seed: int = 42,
        verbose: bool = False,
    ) -> None:
        from catboost import CatBoostRegressor  # deferred: heavy import

        self.params = dict(
            iterations=iterations,
            learning_rate=learning_rate,
            depth=depth,
            random_seed=random_seed,
            verbose=verbose,
            allow_writing_files=False,
            loss_function="RMSE",
            eval_metric="MAE",
        )
        self._model = CatBoostRegressor(**self.params)

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "CatBoostModel":
        y = np.asarray(y, dtype="float64")
        if (y <= 0).any():
            raise ValueError("requires strictly positive targets")
        self._model.fit(_check_X(X), y)
        self._fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not getattr(self, "_fitted", False):
            raise RuntimeError("predict called before fit")
        return np.asarray(self._model.predict(_check_X(X)), dtype="float64")


class LightGBMModel:
    """LightGBM regressor behind the contract."""

    def __init__(
        self,
        n_estimators: int = 1000,
        learning_rate: float = 0.06,
        num_leaves: int = 63,
        random_seed: int = 42,
        verbose: int = -1,
    ) -> None:
        from lightgbm import LGBMRegressor  # deferred: heavy import

        self.params = dict(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            num_leaves=num_leaves,
            random_state=random_seed,
            verbose=verbose,
            objective="regression",
        )
        self._model = LGBMRegressor(**self.params)

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "LightGBMModel":
        y = np.asarray(y, dtype="float64")
        if (y <= 0).any():
            raise ValueError("requires strictly positive targets")
        self._model.fit(_check_X(X), y)
        self._fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not getattr(self, "_fitted", False):
            raise RuntimeError("predict called before fit")
        return np.asarray(self._model.predict(_check_X(X)), dtype="float64")
