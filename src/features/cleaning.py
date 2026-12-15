"""Cleaning transforms for the Spotter datasets.

Material decisions (full justifications in ``docs/DECISIONS.md``):

* **Negative weights are invalid measurements**, not small positive weights:
  they are set to NaN and flagged with ``weight_invalid``. They are never
  converted with ``abs()`` and their rows are never dropped (the target on
  those rows is ordinary — audit §5.2).
* **Missingness is preserved** through indicators (``weight_missing``,
  ``market_index_missing``) before any imputation happens downstream.
* Cleaning is a pure function: inputs are never mutated.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.validation import DataQualityError


def clean_weight(frame: pd.DataFrame) -> pd.DataFrame:
    """Set invalid (negative) weights to NaN and add weight indicators.

    Returns a copy with:

    - ``weight``: original value, but negative values replaced by NaN
      (never ``abs()``),
    - ``weight_invalid``: True where the raw weight was negative,
    - ``weight_missing``: True where the raw weight was absent (NaN).
    """
    out = frame.copy()
    raw = pd.to_numeric(out["weight"], errors="coerce")
    invalid = raw < 0  # NaN comparisons yield False — correct semantics
    missing = raw.isna()
    out["weight_invalid"] = invalid.to_numpy(dtype=bool)
    out["weight_missing"] = missing.to_numpy(dtype=bool)
    out["weight"] = raw.mask(invalid)
    return out


def add_market_index_indicator(frame: pd.DataFrame) -> pd.DataFrame:
    """Flag rows where ``market_index`` was absent (audit §5.1: 374/249)."""
    out = frame.copy()
    out["market_index_missing"] = out["market_index"].isna().to_numpy(dtype=bool)
    return out


def validate_cleaned(frame: pd.DataFrame) -> None:
    """Post-cleaning invariants — catches buggy transforms, not raw data."""
    weight = frame["weight"].to_numpy(dtype="float64", na_value=np.nan)
    if not (np.isnan(weight) | np.isfinite(weight)).all():
        raise DataQualityError("weight contains infinities after cleaning")
    if (weight < 0).any():  # NaN comparisons yield False
        raise DataQualityError(
            f"{int((weight < 0).sum())} negative weight(s) survived cleaning"
        )
    for col in ("weight_invalid", "weight_missing", "market_index_missing"):
        if col in frame.columns and frame[col].dtype != bool:
            raise DataQualityError(f"indicator '{col}' must be bool, got {frame[col].dtype}")


def clean_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Full cleaning pipeline for development/validation frames."""
    out = clean_weight(frame)
    out = add_market_index_indicator(out)
    validate_cleaned(out)
    return out
