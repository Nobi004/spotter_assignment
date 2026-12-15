"""Engine tests: fold isolation, prediction constraints, result records."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.loaders import load_train
from src.validation.engine import results_to_frame, run_temporal_validation
from src.validation.splits import make_splits


class _Constant:
    def __init__(self, value: float = 100.0) -> None:
        self.value = value

    def fit(self, frame: pd.DataFrame, y: np.ndarray) -> "_Constant":
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return np.full(len(frame), self.value)


class _Recorder:
    """Records the exact training window it was fit on."""

    def fit(self, frame: pd.DataFrame, y: np.ndarray) -> "_Recorder":
        self.max_train_date = frame["date"].max()
        self.n_train = len(frame)
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return np.full(len(frame), 1000.0)


def test_fresh_model_instance_per_fold():
    train = load_train()
    splits = make_splits(train)
    created: list[int] = []

    def factory():
        created.append(1)
        return _Constant()

    run_temporal_validation("const", factory, train, splits)
    assert len(created) == len(splits)


def test_model_never_sees_validation_period():
    train = load_train()
    splits = make_splits(train)
    seen: list[pd.Timestamp] = []

    class _Peek(_Constant):
        def fit(self, frame, y):
            seen.append(frame["date"].max())
            return super().fit(frame, y)

    run_temporal_validation("peek", _Peek, train, splits)
    assert len(seen) == len(splits)
    for split, max_train_date in zip(splits, seen):
        assert max_train_date < split.val_start, split.name


def test_non_positive_predictions_are_rejected():
    train = load_train()
    splits = make_splits(train)[:1]
    with pytest.raises(ValueError, match="non-positive"):
        run_temporal_validation("bad", lambda: _Constant(-5.0), train, splits)


def test_non_finite_predictions_are_rejected():
    train = load_train()
    splits = make_splits(train)[:1]

    class _NaN(_Constant):
        def predict(self, frame):
            pred = super().predict(frame)
            pred[0] = np.nan
            return pred

    with pytest.raises(ValueError, match="non-finite"):
        run_temporal_validation("nan", _NaN, train, splits)


def test_results_carry_boundaries_counts_and_metrics():
    train = load_train()
    splits = make_splits(train)
    results = run_temporal_validation("rec", _Recorder, train, splits)
    assert len(results) == len(splits)

    for result, split in zip(results, splits):
        tr, va = split.apply(train)
        assert result.n_train == len(tr)
        assert result.n_val == len(va)
        if split.name == "primary":
            assert result.train_end == "2025-08-31"
            assert result.val_start == "2025-09-01"
        for key in ("mae", "rmse", "r2", "mae_log"):
            assert key in result.metrics

    frame = results_to_frame(results)
    assert list(frame.columns) == [
        "model", "fold", "train_start", "train_end", "val_start", "val_end",
        "n_train", "n_val", "fit_seconds", "predict_seconds",
        "mae", "rmse", "r2", "mae_log",
    ]
    assert len(frame) == len(splits)
    # arrays must not leak into the exported frame
    assert "y_true" not in frame.columns and "y_pred" not in frame.columns
