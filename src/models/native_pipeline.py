"""Native-categorical pipeline for tree models (Phase 4).

Why a second pipeline
---------------------
:class:`src.models.pipeline.FeaturePipeline` target-encodes categoricals into
numbers — ideal for linear models. Trees (CatBoost / LightGBM) instead have
*native categorical support*: they learn optimal splits over categories
directly, which is strictly more expressive than a single monotone encoding
for 64-level ``pickup``/``delivery`` markets.

This pipeline preserves categorical columns as string/object dtype and passes
their column indices to the estimator via the library's native
categorical-feature interface (``cat_features`` for CatBoost,
``categorical_feature`` for LightGBM). They are never cast to continuous
float64 integer codes.

Leakage structure (identical guarantees to ``FeaturePipeline``):

1. ``build_features`` — stateless, row-wise pure.
2. Numeric columns: per-fold median imputation (``FoldPreprocessor`` in
   encode-free mode) — never sees the holdout.
3. Categorical columns: kept as strings, levels observed during fit recorded
   for auditing only. Unseen levels at predict time are passed through as-is;
   the underlying library handles them natively (CatBoost/LightGBM treat
   unseen categories as their own missing/unknown bucket).
4. Target: fit in log space, predict in raw space (``log_target=True``).

The estimator contract here is ``fit(X, y, cat_features=...)`` /
``predict(X)`` with ``X`` carrying numeric columns plus *string* categorical
columns.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from src.features.builders import FeatureSet, build_features
from src.features.preprocessor import FoldPreprocessor


class NativeCatPipeline:
    """build → fold-impute numerics → tree estimator with native categoricals."""

    def __init__(
        self,
        feature_set: FeatureSet,
        estimator_factory: Callable[[], object],
        log_target: bool = True,
    ) -> None:
        self.feature_set = feature_set
        self.estimator_factory = estimator_factory
        self.log_target = log_target

    # -- engine contract ---------------------------------------------------
    def fit(self, frame: pd.DataFrame, y: np.ndarray) -> "NativeCatPipeline":
        y = np.asarray(y, dtype="float64")
        if (y <= 0).any():
            raise ValueError("pipeline requires strictly positive targets")

        features = build_features(frame, self.feature_set)
        numeric = features[list(self.feature_set.numeric)]
        categorical = features[list(self.feature_set.categorical)]

        # fold-fitted imputation of numerics only (no target encoding)
        self.preprocessor_ = FoldPreprocessor(
            numeric_cols=list(self.feature_set.numeric),
            categorical_cols=[],
        ).fit(numeric, y)
        self.numeric_columns_ = self.preprocessor_.feature_names_out_

        # Record observed levels for auditing only — NOT used to encode.
        self.levels_: dict[str, list[str]] = {}
        for col in self.feature_set.categorical:
            self.levels_[col] = sorted(
                str(v) for v in categorical[col].dropna().unique()
            )

        X_num = self.preprocessor_.transform(numeric)[self.numeric_columns_]

        # Keep categorical columns as pandas ``category`` dtype for native
        # handling by CatBoost and LightGBM. Both libraries support
        # CategoricalDtype natively and treat unseen categories as their own
        # missing/unknown bucket at prediction time.
        X_cat = categorical.astype("category")
        for col in X_cat.columns:
            X_cat[col] = X_cat[col].cat.add_categories("__missing__").fillna("__missing__")

        X = pd.concat([X_num, X_cat], axis=1)
        numeric_arr = X_num.to_numpy(dtype="float64")
        if not np.isfinite(numeric_arr).all():
            raise ValueError("preprocessed numeric features contain non-finite values")

        # Categorical column indices in the concatenated X (after numerics).
        cat_feature_indices = list(range(len(self.numeric_columns_), len(X.columns)))

        self.estimator_ = self.estimator_factory().fit(
            X, np.log(y) if self.log_target else y,
            cat_features=cat_feature_indices,
        )
        self.input_columns_ = list(X.columns)
        self.cat_feature_indices_ = cat_feature_indices
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        if not hasattr(self, "estimator_"):
            raise RuntimeError("predict called before fit")

        features = build_features(frame, self.feature_set)
        X_num = self.preprocessor_.transform(
            features[list(self.feature_set.numeric)]
        )[self.numeric_columns_]

        X_cat = features[list(self.feature_set.categorical)].astype("category")
        for col in X_cat.columns:
            X_cat[col] = X_cat[col].cat.add_categories("__missing__").fillna("__missing__")

        X = pd.concat([X_num, X_cat], axis=1)[self.input_columns_]

        raw = np.asarray(self.estimator_.predict(X), dtype="float64")
        pred = np.exp(raw) if self.log_target else raw
        if not np.isfinite(pred).all():
            raise ValueError("pipeline produced non-finite predictions")
        return pred
