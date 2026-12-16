"""Gradient-boosted tree estimators (Phase 4 candidates).

Both wrap the library's sklearn-compatible regressor behind the uniform
estimator contract used by the pipelines: ``fit(X, y)`` / ``predict(X)``
over a preprocessed design matrix. Categorical columns are preserved as
strings/object dtype and passed to the underlying library via its native
categorical-feature interface — they are never silently cast to continuous
float64 codes.

Reproducibility: every model is constructed with an explicit ``random_seed``
(default 42) so repeated runs are comparable (mandate §11).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd


def _validate_finite(X: pd.DataFrame) -> None:
    """Raise if any *numeric* column contains non-finite values.

    Categorical (object/string) columns are exempt — they are handled
    natively by CatBoost/LightGBM and may legitimately contain non-numeric
    placeholder values that the library interprets as its own missing
    category.
    """
    numeric = X.select_dtypes(include=[np.number])
    if not np.isfinite(numeric.to_numpy(dtype="float64")).all():
        raise ValueError("numeric feature matrix contains non-finite values")


class CatBoostModel:
    """CatBoost regressor with genuine native categorical support.

    Categorical columns are passed to ``CatBoostRegressor.fit`` via the
    ``cat_features`` parameter so CatBoost learns optimal splits over
    categories directly rather than treating integer codes as continuous
    variables. Unseen categories at prediction time are handled natively
    by CatBoost (treated as its own "missing/unknown" category).
    """

    def __init__(
        self,
        iterations: int = 1000,
        learning_rate: float = 0.08,
        depth: int = 8,
        random_seed: int = 42,
        verbose: bool = False,
        cat_features: Sequence[str] | Sequence[int] | None = None,
    ) -> None:
        from catboost import CatBoostRegressor  # deferred: heavy import

        self.cat_features = list(cat_features) if cat_features is not None else []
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

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        cat_features: Sequence[str] | Sequence[int] | None = None,
    ) -> "CatBoostModel":
        y = np.asarray(y, dtype="float64")
        if not np.isfinite(y).all():
            raise ValueError("targets must be finite")
        _validate_finite(X)
        features = list(cat_features) if cat_features is not None else self.cat_features
        self._model.fit(X, y, cat_features=features)
        self._fitted = True
        self.cat_features_ = features
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not getattr(self, "_fitted", False):
            raise RuntimeError("predict called before fit")
        _validate_finite(X)
        return np.asarray(self._model.predict(X), dtype="float64")


class LightGBMModel:
    """LightGBM regressor with genuine native categorical support.

    Categorical columns are passed to ``LGBMRegressor.fit`` via the
    ``categorical_feature`` parameter. The pipeline passes them as
    ``cat_features`` (its own naming convention), which this wrapper maps
    to LightGBM's ``categorical_feature``. Unseen categories at prediction
    time are handled by LightGBM's native categorical handling.
    """

    def __init__(
        self,
        n_estimators: int = 1000,
        learning_rate: float = 0.06,
        num_leaves: int = 63,
        random_seed: int = 42,
        verbose: int = -1,
        cat_features: Sequence[str] | Sequence[int] | None = None,
    ) -> None:
        from lightgbm import LGBMRegressor  # deferred: heavy import

        self.cat_features = list(cat_features) if cat_features is not None else []
        self.params = dict(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            num_leaves=num_leaves,
            random_state=random_seed,
            verbose=verbose,
            objective="regression",
        )
        self._model = LGBMRegressor(**self.params)

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        cat_features: Sequence[str] | Sequence[int] | None = None,
    ) -> "LightGBMModel":
        y = np.asarray(y, dtype="float64")
        if not np.isfinite(y).all():
            raise ValueError("targets must be finite")
        _validate_finite(X)
        features = list(cat_features) if cat_features is not None else self.cat_features
        self._model.fit(X, y, categorical_feature=features)
        self._fitted = True
        self.cat_features_ = features
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not getattr(self, "_fitted", False):
            raise RuntimeError("predict called before fit")
        _validate_finite(X)
        return np.asarray(self._model.predict(X), dtype="float64")
