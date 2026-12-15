"""Temporal split tests (mandate §12: train/validation temporal ordering)."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.loaders import load_train
from src.validation.splits import (
    PRIMARY_SPLIT,
    ROLLING_SPLITS,
    TemporalSplit,
    make_splits,
)

EXPECTED_FOLDS = ["primary", "roll_1", "roll_2", "roll_3"]


def test_primary_split_boundaries_are_exact():
    assert PRIMARY_SPLIT == (
        "2025-01-01", "2025-08-31", "2025-09-01", "2025-10-31"
    )


def test_split_list_order_and_count():
    train = load_train()
    splits = make_splits(train)
    assert [s.name for s in splits] == EXPECTED_FOLDS


def test_every_fold_is_strictly_chronological():
    train = load_train()
    for split in make_splits(train):
        tr, va = split.apply(train)
        assert tr["date"].max() < va["date"].min(), split.name
        # no training row ever sits inside or after the validation window
        assert (tr["date"] < split.val_start).all(), split.name
        # and no validation row predates the window
        assert (va["date"] >= split.val_start).all(), split.name
        assert (va["date"] <= split.val_end).all(), split.name


def test_fold_counts_match_independent_masking():
    train = load_train()
    for split in make_splits(train):
        tr, va = split.apply(train)
        exp_tr = ((train["date"] >= pd.Timestamp("2025-01-01"))
                  & (train["date"] <= split.train_end)).sum()
        exp_va = ((train["date"] >= split.val_start)
                  & (train["date"] <= split.val_end)).sum()
        assert len(tr) == exp_tr
        assert len(va) == exp_va
        assert len(tr) + len(va) <= len(train)


def test_primary_fold_is_an_eight_month_history_predicting_two_months():
    train = load_train()
    split = make_splits(train)[0]
    tr, va = split.apply(train)
    assert split.train_end == pd.Timestamp("2025-08-31")
    assert split.val_start == pd.Timestamp("2025-09-01")
    assert split.val_end == pd.Timestamp("2025-10-31")
    # mirrors the final task: ~8 months history -> next 2 months
    assert len(tr) == int((train["date"] <= pd.Timestamp("2025-08-31")).sum())
    assert len(va) == int(((train["date"] >= pd.Timestamp("2025-09-01"))
                           & (train["date"] <= pd.Timestamp("2025-10-31"))).sum())


def test_rolling_folds_predict_windows_inside_the_development_period():
    train = load_train()
    for bounds, split in zip(ROLLING_SPLITS, make_splits(train)[1:]):
        assert split.val_end <= pd.Timestamp("2025-09-30")
        assert split.train_end < split.val_start
        assert str(split.val_start.date()) == bounds[2]


def test_split_construction_rejects_overlapping_boundaries():
    with pytest.raises(ValueError, match="strictly ordered"):
        TemporalSplit(
            "bad",
            pd.Timestamp("2025-01-01"),
            pd.Timestamp("2025-09-30"),  # train ends after val starts
            pd.Timestamp("2025-09-01"),
            pd.Timestamp("2025-10-31"),
        )


def test_apply_rejects_empty_validation_window():
    train = load_train()
    split = TemporalSplit(
        "empty_val",
        pd.Timestamp("2025-01-01"),
        pd.Timestamp("2025-01-31"),
        pd.Timestamp("2026-01-01"),  # ordered, but no data exists in 2026
        pd.Timestamp("2026-01-31"),
    )
    with pytest.raises(ValueError, match="empty validation"):
        split.apply(train)


def test_apply_rejects_empty_training_window():
    frame = pd.DataFrame({"date": pd.to_datetime(["2025-06-01", "2025-06-15"])})
    split = TemporalSplit(
        "no_train_rows",
        pd.Timestamp("2026-01-01"),  # ordered, but no data exists in 2026
        pd.Timestamp("2026-01-31"),
        pd.Timestamp("2026-02-01"),
        pd.Timestamp("2026-02-28"),
    )
    with pytest.raises(ValueError, match="empty training"):
        split.apply(frame)
