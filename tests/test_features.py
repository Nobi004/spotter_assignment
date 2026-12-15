"""Feature engineering tests (mandate §6 + §12: feature consistency,
availability at inference time, no leakage)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.loaders import load_december, load_train, load_validation
from src.features.builders import (
    BASE_SET,
    DECEMBER_SET,
    FEATURE_REGISTRY,
    MAIN_ONLY_SOURCES,
    MAIN_SET,
    FeatureSet,
    build_features,
)
from src.features.cleaning import clean_frame, clean_weight
from src.models.linear import LogOLSRegressor
from src.models.pipeline import FeaturePipeline
from src.validation.engine import run_temporal_validation
from src.validation.splits import make_splits


# -- registry gates --------------------------------------------------------

def test_every_declared_feature_is_registered():
    for feature_set in (MAIN_SET, DECEMBER_SET, BASE_SET):
        for col in feature_set.all_columns:
            assert col in FEATURE_REGISTRY, f"{feature_set.name}: {col}"


def test_december_set_is_main_set_minus_main_only_sources():
    assert set(MAIN_SET.numeric) - set(DECEMBER_SET.numeric) == set(MAIN_ONLY_SOURCES)
    assert set(DECEMBER_SET.numeric) <= set(MAIN_SET.numeric)
    assert DECEMBER_SET.categorical == MAIN_SET.categorical


def test_availability_gates_match_sets():
    for name, spec in FEATURE_REGISTRY.items():
        if name in DECEMBER_SET.all_columns:
            assert "december" in spec.available_for, name
        if name in MAIN_SET.all_columns:
            assert "main" in spec.available_for, name
        # main-only features must not claim December availability
        if spec.available_for == frozenset({"main"}):
            assert name not in DECEMBER_SET.all_columns, name


def test_registry_documents_every_feature():
    for spec in FEATURE_REGISTRY.values():
        assert spec.rationale.strip(), spec.name
        assert spec.leak_note.strip(), spec.name
        assert spec.sources, spec.name


def test_identifiers_and_target_never_in_features():
    for feature_set in (MAIN_SET, DECEMBER_SET):
        assert "load_id" not in feature_set.all_columns
        assert "posted_rate" not in feature_set.all_columns
        assert "date" not in feature_set.all_columns  # only date-* derivatives


# -- builder behavior ------------------------------------------------------

def test_build_matches_feature_set_order_on_real_train():
    train = clean_frame(load_train())
    features = build_features(train, MAIN_SET)
    assert list(features.columns) == list(MAIN_SET.all_columns)
    assert len(features) == len(train)


def test_build_on_validation_and_december():
    validation = clean_frame(load_validation())
    dec = clean_weight(load_december())

    fv = build_features(validation, MAIN_SET)
    assert list(fv.columns) == list(MAIN_SET.all_columns)

    fd = build_features(dec, DECEMBER_SET)
    assert list(fd.columns) == list(DECEMBER_SET.all_columns)
    assert len(fd) == 31
    numeric = fd[list(DECEMBER_SET.numeric)].to_numpy(dtype="float64")
    assert np.isfinite(numeric).all()


def test_row_wise_purity_no_cross_row_information():
    """A feature's value must not depend on which other rows are present."""
    train = clean_frame(load_train())
    full = build_features(train, MAIN_SET)
    subset = build_features(train.iloc[:1000], MAIN_SET)
    pd.testing.assert_frame_equal(full.iloc[:1000], subset)


def test_date_features_hand_checked():
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2025-12-25", "2025-01-01"]),
            "distance": [360.0, 100.0],
        }
    )
    date_only = FeatureSet(
        "dates",
        ("day_of_week", "day_of_year", "month", "doy_sin", "doy_cos"),
        (),
    )
    feats = build_features(frame, date_only)
    assert feats.loc[0, "day_of_week"] == 3.0     # Thursday
    assert feats.loc[1, "day_of_week"] == 2.0     # Wednesday
    assert feats.loc[0, "day_of_year"] == 359.0   # Dec 25, non-leap year
    assert feats.loc[1, "day_of_year"] == 1.0
    assert feats.loc[0, "month"] == 12.0
    doy = np.array([359.0, 1.0])
    np.testing.assert_allclose(feats["doy_sin"], np.sin(2 * np.pi * doy / 365.0))
    np.testing.assert_allclose(feats["doy_cos"], np.cos(2 * np.pi * doy / 365.0))


def test_derived_values_hand_checked(synth_train):
    cleaned = clean_frame(synth_train)
    feats = build_features(cleaned, MAIN_SET)
    # interaction = distance * cleaned weight (NaN where weight invalid/missing)
    assert feats.loc[0, "distance_x_weight"] == pytest.approx(360.0 * 32000.0)
    assert np.isnan(feats.loc[1, "distance_x_weight"])      # invalid weight
    assert np.isnan(feats.loc[2, "log_weight"])             # missing weight
    assert feats.loc[0, "log_weight"] == pytest.approx(np.log1p(32000.0))
    assert feats.loc[0, "log_distance"] == pytest.approx(np.log(360.0))
    # indicators are model-ready floats in the feature frame
    assert feats["weight_invalid"].dtype == np.float64
    assert feats.loc[1, "weight_invalid"] == 1.0


def test_nan_policy_validation_features():
    validation = clean_frame(load_validation())
    feats = build_features(validation, MAIN_SET)
    nan_cols = set(feats.columns[feats.isna().any()])
    # only columns whose *sources* are nullable may contain NaN
    assert nan_cols <= {"weight", "log_weight", "distance_x_weight", "market_index"}
    # indicators themselves are always defined
    for col in ("weight_invalid", "weight_missing", "market_index_missing"):
        assert not feats[col].isna().any()


def test_building_main_set_on_december_frame_fails_loudly():
    dec = clean_weight(load_december())
    with pytest.raises(ValueError, match="market_index"):
        build_features(dec, MAIN_SET)


def test_building_without_cleaning_fails_loudly():
    raw = load_train()
    with pytest.raises(ValueError, match="clean_frame"):
        build_features(raw, MAIN_SET)


def test_undeclared_feature_set_rejected():
    bogus = FeatureSet("bogus", ("not_a_feature",), ())
    with pytest.raises(ValueError, match="undeclared"):
        build_features(clean_frame(load_train()), bogus)


def test_log_distance_requires_positive_distance():
    frame = pd.DataFrame({"date": pd.to_datetime(["2025-01-01"]), "distance": [0.0]})
    with pytest.raises(ValueError, match="positive distance"):
        build_features(frame, FeatureSet("d", ("log_distance",), ()))


# -- pipeline + engine integration ----------------------------------------

def test_pipeline_end_to_end_on_primary_fold():
    train = clean_frame(load_train())
    primary = make_splits(train)[:1]
    results = run_temporal_validation(
        "linear:main",
        lambda: FeaturePipeline(MAIN_SET, LogOLSRegressor),
        train,
        primary,
    )
    metrics = results[0].metrics
    assert metrics["r2"] > 0.75
    assert metrics["mae"] < 300.0
    assert np.isfinite(results[0].y_pred).all()
    assert (results[0].y_pred > 0).all()


def test_pipeline_predict_before_fit_raises():
    with pytest.raises(RuntimeError, match="before fit"):
        FeaturePipeline(BASE_SET, LogOLSRegressor).predict(clean_frame(load_train()))


def test_pipeline_prediction_is_row_consistent():
    """Same row -> same prediction regardless of batching (train/inference parity)."""
    train = clean_frame(load_train())
    pipeline = FeaturePipeline(MAIN_SET, LogOLSRegressor).fit(
        train.iloc[:5000], train.iloc[:5000]["posted_rate"].to_numpy()
    )
    row = train.iloc[[7000]]
    alone = pipeline.predict(row)
    batched = pipeline.predict(train.iloc[6995:7010])
    position = list(range(6995, 7010)).index(7000)
    np.testing.assert_allclose(alone[0], batched[position], rtol=1e-12)


def test_december_pipeline_predicts_31_positive_values():
    """December-compatible set: fit on development data, score December inputs."""
    train = clean_frame(load_train())
    dec = clean_weight(load_december())
    pipeline = FeaturePipeline(DECEMBER_SET, LogOLSRegressor).fit(
        train, train["posted_rate"].to_numpy()
    )
    pred = pipeline.predict(dec)
    assert pred.shape == (31,)
    assert np.isfinite(pred).all()
    assert (pred > 0).all()
    # variation must come from the date: all other inputs are constant
    assert pred.std() > 0.0
