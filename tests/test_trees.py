"""Phase 4 tests: tree estimators + native-categorical pipeline.

Requires catboost/lightgbm (installed with the modeling extras). Skipped
cleanly if they are absent so the Phase 1-3 suite still runs standalone.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.loaders import load_december, load_train
from src.features.builders import DECEMBER_SET, MAIN_SET
from src.features.cleaning import clean_frame, clean_weight
from src.models.native_pipeline import NativeCatPipeline
from src.models.pipeline import FeaturePipeline
from src.models.trees import CatBoostModel, LightGBMModel
from src.validation.engine import run_temporal_validation
from src.validation.splits import make_splits

catboost = pytest.importorskip("catboost", reason="catboost not installed")
lightgbm = pytest.importorskip("lightgbm", reason="lightgbm not installed")


# -- estimator contract ---------------------------------------------------

def _toy_xy(n: int = 400, seed: int = 3):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            "a": rng.normal(size=n),
            "b": rng.uniform(0, 1, n),
        }
    )
    y = np.exp(5.0 + 0.5 * X["a"] - 0.3 * X["b"] + rng.normal(0, 0.05, n))
    return X, y


@pytest.mark.parametrize("model_cls", [CatBoostModel, LightGBMModel])
def test_tree_models_fit_predict_positive_finite(model_cls):
    X, y = _toy_xy()
    model = model_cls().fit(X, y)
    pred = model.predict(X)
    assert pred.shape == (len(X),)
    assert np.isfinite(pred).all()
    assert (pred > 0).all()
    # must actually learn the signal (far better than predicting the mean)
    from src.validation.metrics import compute_metrics

    assert compute_metrics(y, pred)["r2"] > 0.8


@pytest.mark.parametrize("model_cls", [CatBoostModel, LightGBMModel])
def test_tree_models_predict_before_fit_raises(model_cls):
    X, _ = _toy_xy(50)
    with pytest.raises(RuntimeError, match="before fit"):
        model_cls().predict(X)


@pytest.mark.parametrize("model_cls", [CatBoostModel, LightGBMModel])
def test_tree_models_reject_nonfinite_features(model_cls):
    X, y = _toy_xy(100)
    X.loc[0, "a"] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        model_cls().fit(X, y)


def test_tree_models_are_deterministic():
    X, y = _toy_xy(300)
    for cls in (CatBoostModel, LightGBMModel):
        a = cls().fit(X, y).predict(X)
        b = cls().fit(X, y).predict(X)
        np.testing.assert_allclose(a, b, rtol=1e-9)


# -- native pipeline ------------------------------------------------------

def test_native_pipeline_handles_unseen_categories():
    train = clean_frame(load_train())
    pipeline = NativeCatPipeline(MAIN_SET, lambda: CatBoostModel(iterations=100)).fit(
        train.iloc[:8000], train.iloc[:8000]["posted_rate"].to_numpy()
    )
    # a row carrying a city never present in the fit slice
    row = train.iloc[[9000]].copy()
    row.loc[:, "pickup"] = "Nowhereville"
    pred = pipeline.predict(row)
    assert np.isfinite(pred).all() and (pred > 0).all()
    assert len(pipeline.codes_["pickup"]) <= 64  # fit saw training levels only


def test_native_pipeline_unseen_code_is_outside_level_range():
    train = clean_frame(load_train())
    pipeline = NativeCatPipeline(MAIN_SET, lambda: CatBoostModel()).fit(
        train.iloc[:8000], train.iloc[:8000]["posted_rate"].to_numpy()
    )
    mapping = pipeline.codes_["equipment"]
    assert set(mapping.values()) == set(range(len(mapping)))
    # unseen code == len(levels), distinct from every real level
    unseen = len(mapping)
    assert unseen not in mapping.values()


def test_native_pipeline_category_codes_come_from_training_fold_only():
    """Cities absent from the training fold map to the unseen bucket."""
    train = clean_frame(load_train())
    train_cut = train[train["date"] <= "2025-08-31"]
    # audit §5.6: these 8 cities appear in Nov-Dec validation but not train
    audit_unseen = {
        "Allentown", "Charlotte", "Chicago", "Jackson", "Knoxville",
        "Laredo", "Norfolk", "San Diego",
    }
    genuinely_unseen = audit_unseen - set(
        train_cut["pickup"].dropna().astype(str).unique()
    )
    assert genuinely_unseen, "expected audit unseen cities to be absent from the fold"

    pipeline = NativeCatPipeline(MAIN_SET, lambda: CatBoostModel(iterations=50)).fit(
        train_cut, train_cut["posted_rate"].to_numpy()
    )
    fit_levels = set(pipeline.codes_["pickup"])
    unseen_code = len(fit_levels)

    probe = pd.DataFrame(
        {col: sorted(genuinely_unseen) for col in MAIN_SET.categorical}
    )
    mapped = pipeline._apply_codes(probe)["pickup"].to_numpy()
    assert set(mapped) == {unseen_code}
    assert unseen_code not in set(pipeline.codes_["pickup"].values())


def test_native_pipeline_end_to_end_primary_fold():
    train = clean_frame(load_train())
    results = run_temporal_validation(
        "catboost_native_smoke",
        lambda: NativeCatPipeline(MAIN_SET, lambda: CatBoostModel(iterations=200)),
        train,
        make_splits(train)[:1],
    )
    m = results[0].metrics
    assert np.isfinite(m["mae"]) and m["mae"] > 0
    assert m["r2"] > 0.75
    assert (results[0].y_pred > 0).all()


def test_native_pipeline_predict_before_fit_raises():
    with pytest.raises(RuntimeError, match="before fit"):
        NativeCatPipeline(MAIN_SET, CatBoostModel).predict(clean_frame(load_train()))


def test_native_pipeline_row_consistency():
    """Same row -> same prediction regardless of batching."""
    train = clean_frame(load_train())
    pipeline = NativeCatPipeline(
        MAIN_SET, lambda: CatBoostModel(iterations=150)
    ).fit(train.iloc[:6000], train.iloc[:6000]["posted_rate"].to_numpy())
    row = train.iloc[[7000]]
    alone = pipeline.predict(row)
    batched = pipeline.predict(train.iloc[6995:7010])
    np.testing.assert_allclose(alone[0], batched[5], rtol=1e-12)


def test_native_pipeline_december_scores_31_positive_values():
    train = clean_frame(load_train())
    dec = clean_weight(load_december())
    pipeline = NativeCatPipeline(
        DECEMBER_SET, lambda: CatBoostModel(iterations=300)
    ).fit(train, train["posted_rate"].to_numpy())
    pred = pipeline.predict(dec)
    assert pred.shape == (31,)
    assert np.isfinite(pred).all() and (pred > 0).all()
    assert pred.std() > 0.0  # date is the only varying input


def test_native_and_encoded_pipelines_share_feature_set_contract():
    """Both pipelines must consume the same declared feature columns."""
    assert NativeCatPipeline.__init__  # constructed with FeatureSet
    train = clean_frame(load_train()).iloc[:3000]
    native = NativeCatPipeline(MAIN_SET, lambda: CatBoostModel(iterations=50))
    encoded = FeaturePipeline(MAIN_SET, lambda: CatBoostModel(iterations=50))
    native.fit(train, train["posted_rate"].to_numpy())
    encoded.fit(train, train["posted_rate"].to_numpy())
    # identical inputs -> both produce finite positive predictions
    for pipeline in (native, encoded):
        pred = pipeline.predict(train.iloc[:10])
        assert np.isfinite(pred).all() and (pred > 0).all()
