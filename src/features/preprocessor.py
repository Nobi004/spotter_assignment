"""Fold-fitted preprocessing: median imputation + smoothed target encoding.

Design constraints (mandate §4):

* **All learned state is fit on the training portion of a split only** —
  call ``fit(train_frame, y_train)`` inside each validation fold, then
  ``transform`` both train and holdout with that state. The holdout can
  never influence its own preprocessing.
* **Unseen categorical levels are safe**: any level not seen during ``fit``
  (including NaN) encodes to the global target mean — no exception, no NaN.
* **Train/inference parity**: ``transform`` is a pure function of the fitted
  state; the same row produces identical output regardless of which frame it
  arrives in (tested in ``tests/test_preprocessor.py``).

Target encoding uses additive (Laplace-style) smoothing toward the global
mean; pass the *log* target when the experiment models ``log(posted_rate)``
so encodings live in the same space as the model objective.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

_MISSING_CATEGORY = "__MISSING__"


class FoldPreprocessor:
    """Median imputation for numerics + smoothed target encoding for cats.

    Parameters
    ----------
    numeric_cols:
        Columns to impute with the *training-fold* median. Nullable numerics
        in this project: ``weight``, ``market_index``.
    categorical_cols:
        Columns to target-encode. Encoded values are written to
        ``{col}__te``; the raw column is left untouched so native-categorical
        models (e.g. CatBoost) can use it directly.
    smoothing:
        Strength of smoothing toward the global target mean. Encodings with
        few observations shrink to the mean (``strength`` pseudo-counts).
    """

    def __init__(
        self,
        numeric_cols: list[str],
        categorical_cols: list[str],
        smoothing: float = 20.0,
    ) -> None:
        self.numeric_cols = list(numeric_cols)
        self.categorical_cols = list(categorical_cols)
        self.smoothing = float(smoothing)
        self._fitted = False

    # -- fitting ----------------------------------------------------------

    def fit(self, frame: pd.DataFrame, target: pd.Series | np.ndarray) -> "FoldPreprocessor":
        y = np.asarray(target, dtype="float64")
        if len(y) != len(frame):
            raise ValueError(f"target length {len(y)} != frame length {len(frame)}")
        if not np.isfinite(y).all():
            raise ValueError("target contains non-finite values")

        self.global_target_mean_ = float(y.mean())

        self.numeric_medians_: dict[str, float] = {}
        for col in self.numeric_cols:
            if col not in frame.columns:
                raise ValueError(f"numeric column '{col}' missing from frame")
            observed = pd.to_numeric(frame[col], errors="coerce").dropna()
            if observed.empty:
                raise ValueError(
                    f"cannot impute '{col}': no observed values in the training fold"
                )
            self.numeric_medians_[col] = float(observed.median())

        self.target_encodings_: dict[str, pd.Series] = {}
        for col in self.categorical_cols:
            if col not in frame.columns:
                raise ValueError(f"categorical column '{col}' missing from frame")
            categories = frame[col].astype("object").fillna(_MISSING_CATEGORY)
            grouped = (
                pd.DataFrame({"cat": categories.to_numpy(), "y": y})
                .groupby("cat")["y"]
                .agg(["sum", "count"])
            )
            encoded = (grouped["sum"] + self.smoothing * self.global_target_mean_) / (
                grouped["count"] + self.smoothing
            )
            self.target_encodings_[col] = encoded

        self._fitted = True
        return self

    # -- transforming -----------------------------------------------------

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        if not self._fitted:
            raise RuntimeError("FoldPreprocessor.transform called before fit")
        out = frame.copy()

        for col in self.numeric_cols:
            values = pd.to_numeric(out[col], errors="coerce")
            out[col] = values.fillna(self.numeric_medians_[col])

        for col in self.categorical_cols:
            keys = out[col].astype("object").fillna(_MISSING_CATEGORY)
            encoded = (
                keys.map(self.target_encodings_[col])
                .astype("float64")
                .fillna(self.global_target_mean_)  # unseen levels -> global mean
            )
            out[f"{col}__te"] = encoded

        return out

    def fit_transform(
        self, frame: pd.DataFrame, target: pd.Series | np.ndarray
    ) -> pd.DataFrame:
        return self.fit(frame, target).transform(frame)

    @property
    def feature_names_out_(self) -> list[str]:
        """Numeric (imputed) + encoded columns guaranteed finite after transform."""
        if not self._fitted:
            raise RuntimeError("not fitted")
        return sorted(
            set(self.numeric_cols + [f"{c}__te" for c in self.categorical_cols])
        )
