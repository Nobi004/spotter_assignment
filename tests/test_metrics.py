"""Metric computation and error-slice tests (mandate §5 reporting)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.loaders import load_train
from src.validation.metrics import compute_metrics, error_slices


def test_metrics_known_values():
    # hand-computed: errors = [0, 0, 1] -> mae=1/3, rmse=sqrt(1/3),
    # ss_res=1, ss_tot=(1-2)^2+(2-2)^2+(3-2)^2=2 -> r2=1-1/2=0.5
    m = compute_metrics([1.0, 2.0, 3.0], [1.0, 2.0, 4.0])
    assert m["mae"] == pytest.approx(1.0 / 3.0)
    assert m["rmse"] == pytest.approx(np.sqrt(1.0 / 3.0))
    assert m["r2"] == pytest.approx(0.5)
    assert m["mae_log"] == pytest.approx(abs(np.log(3.0) - np.log(4.0)) / 3.0)


def test_metrics_perfect_prediction():
    y = np.array([100.0, 200.0, 300.0])
    m = compute_metrics(y, y.copy())
    assert m["mae"] == 0.0
    assert m["rmse"] == 0.0
    assert m["r2"] == pytest.approx(1.0)
    assert m["mae_log"] == 0.0


def test_metrics_reject_shape_mismatch():
    with pytest.raises(ValueError, match="shape mismatch"):
        compute_metrics([1.0, 2.0], [1.0])


def test_metrics_reject_non_finite_predictions():
    with pytest.raises(ValueError, match="non-finite"):
        compute_metrics([1.0, 2.0], [1.0, np.nan])


def test_error_slices_partition_all_rows():
    train = load_train()
    subset = train.iloc[:2000].reset_index(drop=True)
    y = subset["posted_rate"].to_numpy()
    pred = y * 1.05 + 10.0  # deterministic fake predictions
    slices = error_slices(y, pred, subset)

    assert len(slices[slices["slice"] == "overall"]) == 1
    assert int(slices[slices["slice"] == "overall"]["n"].iloc[0]) == 2000

    # each partition must cover every row exactly once
    for partition in ("equipment", "distance_band", "month"):
        part = slices[slices["slice"] == partition]
        assert int(part["n"].sum()) == 2000, partition

    # high-value slice = top 5% of this fold's targets
    high = slices[slices["slice"] == "high_value"]
    expected = int((y >= np.quantile(y, 0.95)).sum())
    assert int(high["n"].iloc[0]) == expected
    assert high["mean_true"].iloc[0] > slices[slices["slice"] == "overall"]["mean_true"].iloc[0]


def test_error_slices_detect_overprediction_direction():
    train = load_train()
    subset = train.iloc[:500].reset_index(drop=True)
    y = subset["posted_rate"].to_numpy()
    slices = error_slices(y, y + 100.0, subset)  # always +100
    overall = slices[slices["slice"] == "overall"].iloc[0]
    assert overall["bias"] == pytest.approx(100.0)
    assert overall["mae"] == pytest.approx(100.0)


def test_error_slices_reject_length_mismatch():
    train = load_train().iloc[:100]
    with pytest.raises(ValueError, match="rows but predictions"):
        # arrays agree with each other but not with the slicing frame
        error_slices(np.ones(100), np.ones(100), train.iloc[:50])
    with pytest.raises(ValueError, match="shape mismatch"):
        error_slices(train["posted_rate"].to_numpy(), np.ones(50), train)
