"""Fold-fitted preprocessing tests (mandate §12: missing values, unseen
categoricals, feature consistency between training and inference)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.loaders import load_train
from src.features.cleaning import clean_frame
from src.features.preprocessor import FoldPreprocessor

NUMERIC = ["weight", "market_index"]
CATEGORICAL = ["pickup", "delivery", "equipment"]


def _frame(weights, cats, market=None) -> pd.DataFrame:
    n = len(weights)
    return pd.DataFrame(
        {
            "weight": weights,
            "market_index": market if market is not None else [1.0] * n,
            "pickup": cats,
            "delivery": ["X"] * n,
            "equipment": ["Dry Van"] * n,
        }
    )


# -- fold isolation (no leakage from holdout into preprocessing) ----------

def test_imputer_uses_training_fold_only():
    train = _frame([10.0, 20.0, 30.0, 40.0], ["A", "A", "B", "B"])
    holdout = _frame([100.0, 200.0, np.nan, 300.0], ["A", "B", "A", "B"])

    pre = FoldPreprocessor(NUMERIC, CATEGORICAL).fit(train, np.array([1.0, 2.0, 3.0, 4.0]))
    assert pre.numeric_medians_["weight"] == 25.0       # train median, NOT holdout's 200

    transformed = pre.transform(holdout)
    assert transformed.loc[2, "weight"] == 25.0         # imputed from train state only
    # holdout's own (different) statistics never leak into the transform
    assert holdout["weight"].median() == 200.0


def test_encoding_is_fit_on_training_fold_only():
    train = _frame([1.0, 1.0, 1.0, 1.0], ["A", "A", "B", "B"])
    y_train = np.array([100.0, 100.0, 300.0, 300.0])
    pre = FoldPreprocessor(NUMERIC, CATEGORICAL, smoothing=0.0).fit(train, y_train)
    enc = pre.target_encodings_["pickup"]
    assert enc["A"] == pytest.approx(100.0)
    assert enc["B"] == pytest.approx(300.0)


# -- unseen categories -----------------------------------------------------

def test_unseen_category_encodes_to_global_mean():
    train = _frame([1.0, 2.0], ["Dry Van", "Reefer"])
    pre = FoldPreprocessor(NUMERIC, CATEGORICAL, smoothing=20.0).fit(
        train, np.array([1000.0, 2000.0])
    )
    unseen = _frame([50.0], ["Flatbed"])  # never observed during fit
    out = pre.transform(unseen)
    value = out.loc[0, "pickup__te"]
    assert np.isfinite(value)
    assert value == pytest.approx(pre.global_target_mean_)
    # delivery/equipment also unseen -> global mean, still finite
    assert np.isfinite(out.loc[0, "delivery__te"])
    assert np.isfinite(out.loc[0, "equipment__te"])


def test_missing_category_encodes_to_finite_value():
    train = _frame([1.0, 2.0], ["A", "B"])
    pre = FoldPreprocessor(NUMERIC, CATEGORICAL).fit(train, np.array([10.0, 20.0]))
    missing_cat = _frame([5.0], [np.nan])
    out = pre.transform(missing_cat)
    assert np.isfinite(out.loc[0, "pickup__te"])


# -- train/inference consistency ------------------------------------------

def test_same_row_transforms_identically_in_any_frame():
    """Feature consistency between training and inference (mandate §12)."""
    train = _frame(
        [10.0, 20.0, 30.0, np.nan],
        ["A", "A", "B", "B"],
        market=[1.0, 1.1, 1.2, np.nan],
    )
    pre = FoldPreprocessor(NUMERIC, CATEGORICAL).fit(
        train, np.array([100.0, 120.0, 300.0, 320.0])
    )

    # the identical row, arriving in a training-shaped frame vs a
    # production-shaped frame, must produce identical features
    row = _frame([25.0], ["B"], market=[1.05])
    in_isolation = pre.transform(row)
    batched = pre.transform(pd.concat([train, row], ignore_index=True))
    pd.testing.assert_series_equal(
        in_isolation.iloc[0],
        batched.iloc[-1],
        check_names=False,
    )


def test_transform_before_fit_raises():
    with pytest.raises(RuntimeError, match="before fit"):
        FoldPreprocessor(NUMERIC, CATEGORICAL).transform(_frame([1.0], ["A"]))


def test_fit_deterministic():
    train = _frame([10.0, 20.0, 30.0], ["A", "B", "B"])
    y = np.array([1.0, 2.0, 3.0])
    a = FoldPreprocessor(NUMERIC, CATEGORICAL).fit(train, y)
    b = FoldPreprocessor(NUMERIC, CATEGORICAL).fit(train, y)
    assert a.numeric_medians_ == b.numeric_medians_
    for col in CATEGORICAL:
        pd.testing.assert_series_equal(a.target_encodings_[col], b.target_encodings_[col])


# -- error handling --------------------------------------------------------

def test_target_length_mismatch_raises():
    train = _frame([1.0, 2.0], ["A", "B"])
    with pytest.raises(ValueError, match="target length"):
        FoldPreprocessor(NUMERIC, CATEGORICAL).fit(train, np.array([1.0]))


def test_nonfinite_target_raises():
    train = _frame([1.0, 2.0], ["A", "B"])
    with pytest.raises(ValueError, match="non-finite"):
        FoldPreprocessor(NUMERIC, CATEGORICAL).fit(train, np.array([1.0, np.nan]))


def test_all_missing_numeric_in_training_fold_raises():
    train = _frame([np.nan, np.nan], ["A", "B"])
    with pytest.raises(ValueError, match="no observed values"):
        FoldPreprocessor(NUMERIC, CATEGORICAL).fit(train, np.array([1.0, 2.0]))


# -- end-to-end on real data ---------------------------------------------

def test_real_pipeline_produces_finite_features():
    train = clean_frame(load_train())
    pre = FoldPreprocessor(["weight", "market_index"], CATEGORICAL)
    out = pre.fit_transform(
        train, np.log10(train["posted_rate"].to_numpy(dtype="float64"))
    )
    for col in pre.feature_names_out_:
        assert np.isfinite(out[col].to_numpy(dtype="float64")).all(), col
    assert out["weight"].min() >= 0
