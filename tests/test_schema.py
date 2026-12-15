"""Schema validation tests (mandate §12: dataset schema validation)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.loaders import (
    load_december,
    load_template,
    load_train,
    load_validation,
)
from src.data.validation import (
    SchemaError,
    validate_template_alignment,
    validate_train,
    validate_validation,
)


# -- real files -----------------------------------------------------------

def test_real_files_load_and_validate():
    train = load_train()
    validation = load_validation()
    template = load_template()
    december = load_december()

    assert train.shape == (48_000, 14)
    assert validation.shape == (12_000, 13)
    assert template.shape == (12_000, 2)
    assert december.shape == (31, 7)
    # dates normalized to datetime64 by the loaders
    assert np.issubdtype(train["date"].dtype, np.datetime64)
    assert np.issubdtype(validation["date"].dtype, np.datetime64)
    assert np.issubdtype(december["date"].dtype, np.datetime64)


def test_real_temporal_split_is_clean():
    train = load_train()
    validation = load_validation()
    assert train["date"].max() < validation["date"].min()
    assert str(train["date"].min().date()) == "2025-01-01"
    assert str(validation["date"].max().date()) == "2025-12-31"


def test_template_matches_validation_ids_in_order():
    template = load_template()
    validation = load_validation()
    validate_template_alignment(template, validation)  # must not raise
    assert (template["load_id"].to_numpy() == validation["load_id"].to_numpy()).all()


# -- contract violations on synthetic frames ------------------------------

def test_wrong_column_order_rejected(synth_train):
    shuffled = synth_train[list(reversed(synth_train.columns))]
    with pytest.raises(SchemaError, match="wrong order"):
        validate_train(shuffled)


def test_missing_column_rejected(synth_train):
    with pytest.raises(SchemaError, match="missing=\\['posted_rate'\\]"):
        validate_train(synth_train.drop(columns=["posted_rate"]))


def test_extra_column_rejected(synth_validation):
    polluted = synth_validation.assign(leak_column=1.0)
    with pytest.raises(SchemaError, match="leak_column"):
        validate_validation(polluted)


def test_duplicate_ids_rejected(synth_validation):
    bad = synth_validation.copy()
    bad.loc[1, "load_id"] = bad.loc[0, "load_id"]
    with pytest.raises(SchemaError, match="duplicate"):
        validate_validation(bad)


def test_wrong_id_pattern_rejected(synth_validation):
    bad = synth_validation.copy()
    bad.loc[0, "load_id"] = "XX-000001"
    with pytest.raises(SchemaError, match="pattern"):
        validate_validation(bad)


def test_malformed_date_rejected(synth_validation):
    bad = synth_validation.copy()
    bad.loc[0, "date"] = "31-12-2025"
    with pytest.raises(SchemaError, match="YYYY-MM-DD"):
        validate_validation(bad)


def test_non_numeric_distance_rejected(synth_validation):
    bad = synth_validation.copy()
    bad["distance"] = bad["distance"].astype(object)
    bad.loc[0, "distance"] = "about 300"
    with pytest.raises(SchemaError, match="non-numeric"):
        validate_validation(bad)


def test_infinite_coordinate_rejected(synth_validation):
    bad = synth_validation.copy()
    bad.loc[0, "pickup_lat"] = np.inf
    with pytest.raises(SchemaError, match="infinite"):
        validate_validation(bad)


def test_nonpositive_distance_rejected(synth_validation):
    bad = synth_validation.copy()
    bad.loc[0, "distance"] = -10.0
    with pytest.raises(SchemaError, match="non-positive 'distance'"):
        validate_validation(bad)


def test_null_required_column_rejected(synth_validation):
    bad = synth_validation.copy()
    bad.loc[0, "quote_signal"] = np.nan
    with pytest.raises(SchemaError, match="quote_signal"):
        validate_validation(bad)


def test_nonpositive_target_rejected(synth_train):
    bad = synth_train.copy()
    bad.loc[0, "posted_rate"] = -5.0
    with pytest.raises(SchemaError, match="non-positive 'posted_rate'"):
        validate_train(bad)


def test_template_alignment_order_mismatch_rejected(synth_validation):
    template = pd.DataFrame(
        {
            "load_id": synth_validation["load_id"].tolist()[::-1],
            "predicted_rate": [1.0] * len(synth_validation),
        }
    )
    with pytest.raises(SchemaError, match="mismatch at row 0"):
        validate_template_alignment(template, synth_validation)


def test_validators_do_not_mutate_input(synth_validation):
    original = synth_validation.copy(deep=True)
    validate_validation(synth_validation)
    pd.testing.assert_frame_equal(synth_validation, original)
