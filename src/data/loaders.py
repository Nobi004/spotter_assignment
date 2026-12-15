"""Loaders for the assessment CSVs: read + validate + normalize.

Row-count and ID-range expectations come from the Phase 0 audit and the
provided scorer contract (audit §2, §3). All loaders are read-only with
respect to the files on disk.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data.validation import (
    validate_december,
    validate_template,
    validate_template_alignment,
    validate_train,
    validate_validation,
)

# repo root = src/data/loaders.py -> parents[2]
DATA_DIR = Path(__file__).resolve().parents[2] / "data"

# Measured file sizes (audit §3); the scorer independently requires 12,000.
EXPECTED_TRAIN_ROWS = 48_000
EXPECTED_VALIDATION_ROWS = 12_000
EXPECTED_DECEMBER_ROWS = 31


def _resolve(path: str | Path | None, filename: str) -> Path:
    return Path(path) if path is not None else DATA_DIR / filename


def _check_rows(df: pd.DataFrame, expected: int, name: str) -> None:
    if len(df) != expected:
        raise ValueError(f"{name}: expected {expected:,} rows, found {len(df):,}")


def load_train(path: str | Path | None = None) -> pd.DataFrame:
    """Development data: 48,000 labeled loads, 2025-01-01..2025-10-31."""
    resolved = _resolve(path, "train_test.csv")
    df = validate_train(pd.read_csv(resolved))
    _check_rows(df, EXPECTED_TRAIN_ROWS, "train")
    return df


def load_validation(path: str | Path | None = None) -> pd.DataFrame:
    """Final validation data: 12,000 unlabeled loads, 2025-11-01..2025-12-31."""
    resolved = _resolve(path, "validation.csv")
    df = validate_validation(pd.read_csv(resolved))
    _check_rows(df, EXPECTED_VALIDATION_ROWS, "validation")
    return df


def load_template(path: str | Path | None = None) -> pd.DataFrame:
    """Prediction template whose row order and IDs must be preserved."""
    resolved = _resolve(path, "validation_predictions_template.csv")
    df = validate_template(pd.read_csv(resolved))
    _check_rows(df, EXPECTED_VALIDATION_ROWS, "template")
    return df


def load_december(path: str | Path | None = None) -> pd.DataFrame:
    """December chart inputs: 31 fixed-shape rows, only ``date`` varies."""
    resolved = _resolve(path, "december_chart_inputs.csv")
    df = validate_december(pd.read_csv(resolved))
    _check_rows(df, EXPECTED_DECEMBER_ROWS, "december")
    return df


def load_all() -> dict[str, pd.DataFrame]:
    """Load every assessment file, cross-validate, and return them by name."""
    train = load_train()
    validation = load_validation()
    template = load_template()
    december = load_december()
    validate_template_alignment(template, validation)
    return {
        "train": train,
        "validation": validation,
        "template": template,
        "december": december,
    }
