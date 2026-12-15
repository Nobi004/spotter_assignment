"""Native-categorical pipeline for tree models (Phase 4).

Why a second pipeline
---------------------
:class:`src.models.pipeline.FeaturePipeline` target-encodes categoricals into
numbers — ideal for linear models. Trees (CatBoost / LightGBM) instead have
*native categorical support*: they learn optimal splits over categories
directly, which is strictly more expressive than a single monotone encoding
for 64-level ``pickup``/``delivery`` markets.

Leakage structure (identical guarantees to ``FeaturePipeline``):

1. ``build_features`` — stateless, row-wise pure.
2. Numeric columns: per-fold median imputation (``FoldPreprocessor`` in
   encode-free mode) — never sees the holdout.
3. Categorical columns: fold-fitted level→code mapping. Levels are taken
   from the **training fold only**; unseen levels at predict time map to a
   dedicated ``unseen_code`` so inference never crashes and never learns
   from holdout labels.
4. Target: fit in log space, predict in raw space (``log_target=True``).

The estimator contract here is ``fit(X, y)`` / ``predict(X)`` with ``X``
carrying numeric columns plus *pre-coded integer* categorical columns.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from src.features.builders import FeatureSet, build_features
from src.features.preprocessor import FoldPreprocessor


class NativeCatPipeline:
    """build → fold-impute numerics + fold-code categoricals → tree estimator."""

    def __init__(
        self,
        feature_set: FeatureSet,
        estimator_factory: Callable[[], object],
        log_target: bool = True,
    ) -> None:
        self.feature_set = feature_set
        self.estimator_factory = estimator_factory
        self.log_target = log_target

    # -- helpers -----------------------------------------------------------
    def _fit_codes(self, categories: pd.DataFrame) -> dict[str, dict[str, int]]:
        mapping: dict[str, dict[str, int]] = {}
        for col in self.feature_set.categorical:
            levels = sorted(str(v) for v in categories[col].dropna().unique())
            mapping[col] = {level: i for i, level in enumerate(levels)}
        return mapping

    def _apply_codes(self, categories: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=categories.index)
        for col in self.feature_set.categorical:
            level_to_code = self.codes_[col]
            unseen_code = len(level_to_code)  # dedicated bucket, never a level
            out[col] = (
                categories[col]
                .astype(str)
                .map(level_to_code)
                .fillna(unseen_code)
                .astype("int64")
            )
        return out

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

        # fold-fitted category codes (train levels only)
        self.codes_ = self._fit_codes(categorical)

        X_num = self.preprocessor_.transform(numeric)[self.numeric_columns_]
        X_cat = self._apply_codes(categorical)
        X = pd.concat([X_num, X_cat], axis=1)
        if not np.isfinite(X.to_numpy(dtype="float64")).all():
            raise ValueError("preprocessed features contain non-finite values")

        self.estimator_ = self.estimator_factory().fit(
            X, np.log(y) if self.log_target else y
        )
        self.input_columns_ = list(X.columns)
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        if not hasattr(self, "estimator_"):
            raise RuntimeError("predict called before fit")

        features = build_features(frame, self.feature_set)
        X_num = self.preprocessor_.transform(
            features[list(self.feature_set.numeric)]
        )[self.numeric_columns_]
        X_cat = self._apply_codes(features[list(self.feature_set.categorical)])
        X = pd.concat([X_num, X_cat], axis=1)[self.input_columns_]

        raw = np.asarray(self.estimator_.predict(X), dtype="float64")
        pred = np.exp(raw) if self.log_target else raw
        if not np.isfinite(pred).all():
            raise ValueError("pipeline produced non-finite predictions")
        return pred
