"""Fold-fitted preprocessing: median imputation + smoothed target encoding.

Design constraints (mandate §4):

* **All learned state is fit on the training portion of a split only** —
  call ``fit(train_frame, y_train)`` inside each validation fold, then
  ``transform`` both train and holdout with that state. The holdout can
  never influence its own preprocessing.
* **No target leakage from own row**: when generating encodings for training
  rows, use ``fit_transform_cv`` (cross-fitting) so each row's encoding is
  computed from targets in *other* cross-fit folds, never its own target.
  Full-fit statistics are stored by ``fit`` for transforming validation data.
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
        """Fit on the full frame and store statistics.

        These full-fit statistics are used for transforming validation data
        (where no leakage concern exists) and for imputing numerics.
        Categorical encodings stored here are *not* used for training-row
        transforms — use :meth:`fit_transform_cv` for that.
        """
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

    # -- transforming (full-fit statistics, no leakage for validation) ----

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Transform using full-fit statistics.

        Safe for validation/holdout data because those rows never contributed
        to the fitted statistics. Do **not** use for training rows — that
        would let each row's own target influence its encoding.
        """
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

    # -- cross-fitted transform (training rows, no own-target leakage) ----

    def fit_transform_cv(
        self,
        frame: pd.DataFrame,
        target: pd.Series | np.ndarray,
        n_folds: int = 5,
        random_seed: int = 42,
    ) -> pd.DataFrame:
        """Cross-fitted target encoding for training rows.

        The frame is split into ``n_folds`` random partitions. For each
        partition, encodings are fit on the *other* partitions only and used
        to transform the held-out partition. No row's own target ever enters
        its own encoding. Full-fit statistics (medians, global mean) are also
        stored by calling :meth:`fit` on the full frame, so :meth:`transform`
        can be used later for validation data.

        Parameters
        ----------
        frame:
            Training frame (same rows as ``target``).
        target:
            Target values aligned with ``frame`` rows.
        n_folds:
            Number of cross-fit partitions. Must be >= 2.
        random_seed:
            Seed for the random partition shuffle.

        Returns
        -------
        DataFrame with imputed numerics and cross-fitted ``{col}__te`` columns.
        """
        if n_folds < 2:
            raise ValueError("n_folds must be >= 2 for cross-fitting")

        y = np.asarray(target, dtype="float64")
        if len(y) != len(frame):
            raise ValueError(f"target length {len(y)} != frame length {len(frame)}")
        if not np.isfinite(y).all():
            raise ValueError("target contains non-finite values")

        # Store full-fit statistics for later validation transforms.
        self.fit(frame, target)

        n = len(frame)
        indices = np.arange(n)
        rng = np.random.default_rng(random_seed)
        rng.shuffle(indices)

        fold_size = n // n_folds
        out = frame.copy()

        # Initialize encoded columns with the global mean.
        encoded_cols: dict[str, np.ndarray] = {
            col: np.full(n, self.global_target_mean_, dtype="float64")
            for col in self.categorical_cols
        }

        for fold in range(n_folds):
            start = fold * fold_size
            end = (fold + 1) * fold_size if fold < n_folds - 1 else n
            val_idx = indices[start:end]
            train_idx = np.concatenate([indices[:start], indices[end:]])

            # Fit on the *other* folds only — held-out fold's targets are excluded.
            sub_frame = frame.iloc[train_idx]
            sub_target = y[train_idx]

            sub_pre = FoldPreprocessor(
                self.numeric_cols, self.categorical_cols, self.smoothing
            )
            sub_pre.fit(sub_frame, sub_target)

            # Transform the held-out fold using statistics that exclude it.
            sub_out = sub_pre.transform(frame.iloc[val_idx])
            for col in self.categorical_cols:
                encoded_cols[col][val_idx] = sub_out[f"{col}__te"].to_numpy(dtype="float64")

        # Impute numerics using full-fit medians (no target involved).
        for col in self.numeric_cols:
            values = pd.to_numeric(out[col], errors="coerce")
            out[col] = values.fillna(self.numeric_medians_[col])

        # Write cross-fitted encodings.
        for col in self.categorical_cols:
            out[f"{col}__te"] = encoded_cols[col]

        return out

    def fit_transform(
        self, frame: pd.DataFrame, target: pd.Series | np.ndarray
    ) -> pd.DataFrame:
        """Full-fit transform (DEPRECATED for training data).

        Use :meth:`fit_transform_cv` for training rows to avoid own-target
        leakage. This method is retained for validation/holdout transforms
        where the rows did not contribute to the fitted statistics.
        """
        return self.fit(frame, target).transform(frame)

    @property
    def feature_names_out_(self) -> list[str]:
        """Numeric (imputed) + encoded columns guaranteed finite after transform."""
        if not self._fitted:
            raise RuntimeError("not fitted")
        return sorted(
            set(self.numeric_cols + [f"{c}__te" for c in self.categorical_cols])
        )
