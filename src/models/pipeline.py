"""FeaturePipeline: deterministic builder + fold-fitted preprocessor + estimator.

Implements the temporal-validation engine contract (``fit(frame, y)`` /
``predict(frame)``) so any model can be compared on identical folds.

Leakage structure:

1. ``build_features`` — stateless, row-wise pure (Phase 3 design).
2. ``FoldPreprocessor`` — **fit on the training fold only**: imputation
   medians and smoothed target encodings never see the holdout.
   Target encodings are computed in the estimator's objective space
   (``log(y)`` here, since the estimator models log-rate — D13).
3. Estimator — fit on the preprocessed training fold only.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from src.features.builders import FeatureSet, build_features
from src.features.preprocessor import FoldPreprocessor


class FeaturePipeline:
    """Bundle (build → fold-preprocess → estimate) under the engine contract."""

    def __init__(
        self,
        feature_set: FeatureSet,
        estimator_factory: Callable[[], object],
        smoothing: float = 20.0,
        target_space: str = "log",
    ) -> None:
        if target_space not in ("log", "raw"):
            raise ValueError("target_space must be 'log' or 'raw'")
        self.feature_set = feature_set
        self.estimator_factory = estimator_factory
        self.smoothing = smoothing
        self.target_space = target_space

    def _encoding_target(self, y: np.ndarray) -> np.ndarray:
        return np.log(y) if self.target_space == "log" else y

    def fit(self, frame: pd.DataFrame, y: np.ndarray) -> "FeaturePipeline":
        y = np.asarray(y, dtype="float64")
        if (y <= 0).any():
            raise ValueError("pipeline requires strictly positive targets")

        features = build_features(frame, self.feature_set)
        self.preprocessor_ = FoldPreprocessor(
            numeric_cols=list(self.feature_set.numeric),
            categorical_cols=list(self.feature_set.categorical),
            smoothing=self.smoothing,
        ).fit(features, self._encoding_target(y))
        self.input_columns_ = self.preprocessor_.feature_names_out_

        X = self.preprocessor_.transform(features)[self.input_columns_]
        if not np.isfinite(X.to_numpy(dtype="float64")).all():
            raise ValueError("preprocessed training features contain non-finite values")
        self.estimator_ = self.estimator_factory().fit(X, y)
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        if not hasattr(self, "preprocessor_"):
            raise RuntimeError("predict called before fit")
        features = build_features(frame, self.feature_set)
        X = self.preprocessor_.transform(features)[self.input_columns_]
        pred = np.asarray(self.estimator_.predict(X), dtype="float64")
        if not np.isfinite(pred).all():
            raise ValueError("pipeline produced non-finite predictions")
        return pred
