"""Generic temporal-validation engine.

Runs any sklearn-like predictor (``fit(frame, y)`` / ``predict(frame)``)
over pre-defined :class:`~src.validation.splits.TemporalSplit` folds.

Leakage guarantees provided here:

* each fold gets a **fresh** model instance (no state carries across folds),
* the model only ever sees the fold's training window (``split.apply``
  already proved it strictly precedes the validation window),
* predictions must be finite and strictly positive — the same constraint the
  scorer enforces — so a degenerate model fails during validation, not at
  submission time.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from src.validation.metrics import compute_metrics
from src.validation.splits import TemporalSplit


@dataclass
class FoldResult:
    """Metrics + provenance for one model on one fold."""

    model: str
    fold: str
    train_start: str
    train_end: str
    val_start: str
    val_end: str
    n_train: int
    n_val: int
    metrics: dict[str, float]
    fit_seconds: float = 0.0
    predict_seconds: float = 0.0
    y_true: np.ndarray = field(repr=False, default=None)
    y_pred: np.ndarray = field(repr=False, default=None)

    def to_record(self) -> dict:
        """Flat dict for CSV export (drops arrays)."""
        rec = {
            "model": self.model,
            "fold": self.fold,
            "train_start": self.train_start,
            "train_end": self.train_end,
            "val_start": self.val_start,
            "val_end": self.val_end,
            "n_train": self.n_train,
            "n_val": self.n_val,
            "fit_seconds": round(self.fit_seconds, 3),
            "predict_seconds": round(self.predict_seconds, 4),
        }
        rec.update(self.metrics)
        return rec


def run_temporal_validation(
    model_name: str,
    model_factory: Callable[[], object],
    frame: pd.DataFrame,
    splits: list[TemporalSplit],
    target: str = "posted_rate",
) -> list[FoldResult]:
    """Fit/predict/evaluate ``model_factory()`` on every fold."""
    results: list[FoldResult] = []
    for split in splits:
        train, val = split.apply(frame)
        model = model_factory()  # fresh state per fold
        y_train = train[target].to_numpy(dtype="float64")
        if not np.isfinite(y_train).all() or (y_train <= 0).any():
            raise ValueError(f"fold '{split.name}': invalid training targets")

        t0 = time.perf_counter()
        model.fit(train, y_train)
        fit_seconds = time.perf_counter() - t0

        t0 = time.perf_counter()
        y_pred = np.asarray(model.predict(val), dtype="float64")
        predict_seconds = time.perf_counter() - t0

        if not np.isfinite(y_pred).all():
            raise ValueError(
                f"model '{model_name}' fold '{split.name}': non-finite predictions"
            )
        if (y_pred <= 0).any():
            raise ValueError(
                f"model '{model_name}' fold '{split.name}': non-positive predictions "
                "(the scorer rejects these)"
            )

        y_true = val[target].to_numpy(dtype="float64")
        desc = split.describe()
        results.append(
            FoldResult(
                model=model_name,
                fold=str(desc["fold"]),
                train_start=str(desc["train_start"]),
                train_end=str(desc["train_end"]),
                val_start=str(desc["val_start"]),
                val_end=str(desc["val_end"]),
                n_train=len(train),
                n_val=len(val),
                metrics=compute_metrics(y_true, y_pred),
                fit_seconds=fit_seconds,
                predict_seconds=predict_seconds,
                y_true=y_true,
                y_pred=y_pred,
            )
        )
    return results


def results_to_frame(results: list[FoldResult]) -> pd.DataFrame:
    """Fold results as a DataFrame (one row per model × fold)."""
    return pd.DataFrame([r.to_record() for r in results])
