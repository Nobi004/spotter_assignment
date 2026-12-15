"""Invalid-weight and missing-value handling tests (mandate §12)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.loaders import load_december, load_train, load_validation
from src.features.cleaning import (
    DataQualityError,
    clean_frame,
    clean_weight,
    validate_cleaned,
)


# -- synthetic unit tests -------------------------------------------------

def test_negative_weight_becomes_nan_with_indicator(synth_train):
    cleaned = clean_weight(synth_train)
    assert pd.isna(cleaned.loc[1, "weight"])          # raw -47500
    assert bool(cleaned.loc[1, "weight_invalid"])     # flagged invalid
    assert not bool(cleaned.loc[1, "weight_missing"]) # present, just invalid


def test_negative_weight_is_never_absoluted(synth_train):
    cleaned = clean_weight(synth_train)
    # the raw value was -47500; abs() would have produced +47500
    assert not (cleaned["weight"] == 47500.0).any()
    assert (cleaned["weight"].dropna() >= 0).all()


def test_missing_weight_flagged_and_preserved(synth_train):
    cleaned = clean_weight(synth_train)
    assert pd.isna(cleaned.loc[2, "weight"])          # raw NaN
    assert bool(cleaned.loc[2, "weight_missing"])
    assert not bool(cleaned.loc[2, "weight_invalid"])


def test_valid_weights_untouched(synth_train):
    cleaned = clean_weight(synth_train)
    for idx in (0, 3, 4, 5):
        assert cleaned.loc[idx, "weight"] == synth_train.loc[idx, "weight"]
        assert not bool(cleaned.loc[idx, "weight_invalid"])
        assert not bool(cleaned.loc[idx, "weight_missing"])


def test_cleaning_does_not_mutate_input(synth_train):
    original = synth_train.copy(deep=True)
    clean_frame(synth_train)
    pd.testing.assert_frame_equal(synth_train, original)


def test_market_index_indicator_added(synth_train):
    cleaned = clean_frame(synth_train)
    assert bool(cleaned.loc[1, "market_index_missing"])   # raw NaN
    assert not bool(cleaned.loc[0, "market_index_missing"])


def test_validate_cleaned_rejects_surviving_negative(synth_train):
    dirty = clean_frame(synth_train)
    dirty.loc[0, "weight"] = -5.0
    with pytest.raises(DataQualityError, match="negative weight"):
        validate_cleaned(dirty)


def test_indicator_must_be_bool(synth_train):
    dirty = clean_frame(synth_train)
    dirty["weight_invalid"] = dirty["weight_invalid"].astype(int)
    with pytest.raises(DataQualityError, match="must be bool"):
        validate_cleaned(dirty)


def test_december_weights_pass_cleaning_unchanged():
    december = load_december()
    cleaned = clean_weight(december)
    assert (cleaned["weight"] == 32000).all()
    assert not cleaned["weight_invalid"].any()
    assert not cleaned["weight_missing"].any()


# -- real-data anchors (counts measured in docs/DATA_AUDIT.md §5.1–5.2) ---

def test_real_train_weight_counts_match_audit():
    cleaned = clean_frame(load_train())
    assert int(cleaned["weight_invalid"].sum()) == 292   # negative raw weights
    assert int(cleaned["weight_missing"].sum()) == 300   # originally absent
    assert int(cleaned["market_index_missing"].sum()) == 374
    assert (cleaned["weight"].dropna() >= 0).all()


def test_real_validation_weight_counts_match_audit():
    cleaned = clean_frame(load_validation())
    assert int(cleaned["weight_invalid"].sum()) == 145
    assert int(cleaned["weight_missing"].sum()) == 165
    assert int(cleaned["market_index_missing"].sum()) == 249
    assert (cleaned["weight"].dropna() >= 0).all()


def test_targets_on_invalid_weight_rows_are_untouched():
    """Cleaning must never touch the target (mandate §4)."""
    raw = load_train()
    cleaned = clean_frame(raw)
    pd.testing.assert_series_equal(
        cleaned["posted_rate"], raw["posted_rate"], check_names=False
    )
    # rows with invalid weights keep their ordinary targets (audit §5.2)
    invalid_rows = cleaned[cleaned["weight_invalid"]]
    assert len(invalid_rows) == 292
    assert np.isfinite(invalid_rows["posted_rate"]).all()
    assert (invalid_rows["posted_rate"] > 0).all()
