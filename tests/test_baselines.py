"""Baseline model tests (mandate §7: simple baselines, reliable inference)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.loaders import load_train
from src.models.baselines import LogLinearRegressor, MeanRegressor
from src.validation.metrics import compute_metrics
from src.validation.splits import make_splits


def _synth(n=600, seed=7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    distance = rng.uniform(80, 3000, n)
    equipment = rng.choice(["Dry Van", "Reefer", "Flatbed"], n)
    equip_effect = {"Dry Van": 0.0, "Reefer": 0.12, "Flatbed": -0.08}
    log_rate = (
        np.log(1.6)
        + 0.97 * np.log(distance)
        + np.array([equip_effect[e] for e in equipment])
        + rng.normal(0, 0.01, n)
    )
    return pd.DataFrame(
        {
            "distance": distance,
            "equipment": equipment,
            "posted_rate": np.exp(log_rate),
        }
    )


# -- MeanRegressor ---------------------------------------------------------

def test_mean_regressor_predicts_training_mean():
    frame = _synth()
    y = frame["posted_rate"].to_numpy()
    model = MeanRegressor().fit(frame, y)
    pred = model.predict(frame)
    assert np.allclose(pred, y.mean())
    assert (pred > 0).all()


def test_mean_regressor_uses_only_provided_fold():
    frame = _synth()
    train, val = make_splits(load_train())[0].apply(load_train())
    model = MeanRegressor().fit(train, train["posted_rate"].to_numpy())
    # mean of the training window, NOT of the full dataset
    expected = train["posted_rate"].mean()
    full = load_train()["posted_rate"].mean()
    assert expected != full
    assert model.mean_ == pytest.approx(expected)
    assert (model.predict(val) == expected).all()


def test_mean_regressor_predict_before_fit_raises():
    with pytest.raises(RuntimeError, match="before fit"):
        MeanRegressor().predict(_synth())


# -- LogLinearRegressor ----------------------------------------------------

def test_log_linear_recovers_synthetic_log_linear_relationship():
    frame = _synth()
    y = frame["posted_rate"].to_numpy()
    model = LogLinearRegressor().fit(frame, y)
    pred = model.predict(frame)
    assert (pred > 0).all()
    assert np.isfinite(pred).all()
    # near-perfect recovery of the data-generating process
    assert compute_metrics(y, pred)["r2"] > 0.999


def test_log_linear_handles_unseen_equipment():
    frame = _synth()
    model = LogLinearRegressor().fit(frame, frame["posted_rate"].to_numpy())
    unseen = pd.DataFrame(
        {"distance": [360.0, 1200.0], "equipment": ["Tanker", "Tanker"]}
    )
    pred = model.predict(unseen)
    assert np.isfinite(pred).all()
    assert (pred > 0).all()


def test_log_linear_predict_before_fit_raises():
    with pytest.raises(RuntimeError, match="before fit"):
        LogLinearRegressor().predict(_synth())


def test_log_linear_rejects_nonpositive_targets():
    frame = _synth(50)
    y = frame["posted_rate"].to_numpy()
    y[0] = -1.0
    with pytest.raises(ValueError, match="positive targets"):
        LogLinearRegressor().fit(frame, y)


def test_log_linear_rejects_nonpositive_distance():
    frame = _synth(50)
    model = LogLinearRegressor().fit(frame, frame["posted_rate"].to_numpy())
    bad = frame.copy()
    bad.loc[0, "distance"] = 0.0
    with pytest.raises(ValueError, match="positive"):
        model.predict(bad)


def test_log_linear_is_deterministic():
    frame = _synth()
    y = frame["posted_rate"].to_numpy()
    a = LogLinearRegressor().fit(frame, y).predict(frame)
    b = LogLinearRegressor().fit(frame, y).predict(frame)
    assert np.array_equal(a, b)
