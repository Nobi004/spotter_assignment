"""Schema contracts and frame validators for the Spotter assessment datasets.

Every expectation encoded here was *measured* during the Phase 0 audit and is
documented in ``docs/DATA_AUDIT.md``. Validators never silently coerce bad
data into something plausible: violations raise :class:`SchemaError` or
:class:`DataQualityError` with an explicit message.

Public validators return a normalized copy (``date`` parsed to datetime64,
numeric strings coerced) and never mutate the input frame.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd


class SchemaError(ValueError):
    """Raised when a dataset violates its structural schema contract."""


class DataQualityError(ValueError):
    """Raised when a value violates a measured data-quality invariant."""


# ---------------------------------------------------------------------------
# Column contracts (exact order matters — the scorer enforces it for outputs,
# and the audit verified identical order for inputs).
# ---------------------------------------------------------------------------

TRAIN_COLUMNS = [
    "load_id", "pickup", "delivery", "pickup_lat", "pickup_lon",
    "delivery_lat", "delivery_lon", "distance", "equipment", "weight",
    "date", "market_index", "quote_signal", "posted_rate",
]

VALIDATION_COLUMNS = [
    "load_id", "pickup", "delivery", "pickup_lat", "pickup_lon",
    "delivery_lat", "delivery_lon", "distance", "equipment", "weight",
    "date", "market_index", "quote_signal",
]

TEMPLATE_COLUMNS = ["load_id", "predicted_rate"]

DECEMBER_COLUMNS = [
    "pickup", "delivery", "distance", "equipment", "weight", "date",
    "predicted_rate",
]

NUMERIC_COLUMNS = [
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
    "distance", "weight", "market_index", "quote_signal",
]
TRAIN_NUMERIC_COLUMNS = NUMERIC_COLUMNS + ["posted_rate"]

CATEGORICAL_COLUMNS = ["pickup", "delivery", "equipment"]

# Columns that must never be null (measured: zero missing in train+validation).
# `weight` and `market_index` are the only nullable numerics (audit §5.1);
# `predicted_rate` is nullable only in template/December *inputs*.
REQUIRED_NON_NULL = [
    "load_id", "pickup", "delivery", "equipment", "date", "distance",
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
    "quote_signal",
]

TRAIN_ID_PATTERN = re.compile(r"TR-\d{6}")
VALIDATION_ID_PATTERN = re.compile(r"TE-\d{6}")


# ---------------------------------------------------------------------------
# Field-level checks
# ---------------------------------------------------------------------------

def validate_columns(df: pd.DataFrame, expected: list[str], name: str) -> None:
    if df.columns.has_duplicates:
        raise SchemaError(f"{name}: duplicate column names present")
    if list(df.columns) != list(expected):
        missing = [c for c in expected if c not in df.columns]
        extra = [c for c in df.columns if c not in expected]
        note = " (columns present but in the wrong order)" if not missing and not extra else ""
        raise SchemaError(
            f"{name}: column contract violated — missing={missing}, extra={extra}{note}"
        )


def validate_ids(df: pd.DataFrame, name: str, pattern: re.Pattern[str]) -> None:
    ids = df["load_id"]
    if ids.isna().any():
        raise SchemaError(f"{name}: load_id contains {int(ids.isna().sum())} null value(s)")
    if ids.duplicated().any():
        raise SchemaError(f"{name}: load_id contains {int(ids.duplicated().sum())} duplicate(s)")
    bad = ~ids.astype(str).str.fullmatch(pattern.pattern)
    if bad.any():
        raise SchemaError(
            f"{name}: {int(bad.sum())} load_id value(s) do not match pattern "
            f"'{pattern.pattern}' (example: {ids[bad].iloc[0]!r})"
        )


def validate_no_nulls(df: pd.DataFrame, columns: list[str], name: str) -> None:
    for col in columns:
        n = int(df[col].isna().sum())
        if n:
            raise SchemaError(f"{name}: required column '{col}' has {n} null value(s)")


def validate_numeric(df: pd.DataFrame, columns: list[str], name: str) -> None:
    """Coerce numeric strings; reject unparseable values and infinities."""
    for col in columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            coerced = pd.to_numeric(df[col], errors="coerce")
            bad = coerced.isna() & df[col].notna()
            if bad.any():
                raise SchemaError(
                    f"{name}: column '{col}' has {int(bad.sum())} non-numeric "
                    f"value(s) (example: {df.loc[bad, col].iloc[0]!r})"
                )
            df[col] = coerced
        values = df[col].to_numpy(dtype="float64", na_value=np.nan)
        if np.isinf(values).any():
            raise SchemaError(f"{name}: column '{col}' contains infinite values")


def validate_dates(df: pd.DataFrame, name: str) -> pd.Series:
    parsed = pd.to_datetime(df["date"], format="%Y-%m-%d", errors="coerce")
    if parsed.isna().any():
        bad = df.loc[parsed.isna(), "date"].iloc[0]
        raise SchemaError(
            f"{name}: {int(parsed.isna().sum())} unparseable date value(s); "
            f"expected strict YYYY-MM-DD (example: {bad!r})"
        )
    return parsed


def validate_value_ranges(
    df: pd.DataFrame, name: str, *, with_target: bool = False
) -> None:
    """Range checks from measured data (audit §3, §5.1, §5.5)."""
    for lat_col in ("pickup_lat", "delivery_lat"):
        if not df[lat_col].between(-90.0, 90.0).all():
            raise SchemaError(f"{name}: column '{lat_col}' outside latitude range [-90, 90]")
    for lon_col in ("pickup_lon", "delivery_lon"):
        if not df[lon_col].between(-180.0, 180.0).all():
            raise SchemaError(f"{name}: column '{lon_col}' outside longitude range [-180, 180]")
    if not (df["distance"] > 0).all():
        n = int((df["distance"] <= 0).sum())
        raise SchemaError(f"{name}: {n} non-positive 'distance' value(s)")
    if with_target:
        y = df["posted_rate"]
        if y.isna().any():
            raise SchemaError(f"{name}: target 'posted_rate' has {int(y.isna().sum())} null(s)")
        if not np.isfinite(y.to_numpy(dtype="float64")).all():
            raise SchemaError(f"{name}: target 'posted_rate' contains non-finite values")
        if (y <= 0).any():
            raise SchemaError(f"{name}: {(y <= 0).sum()} non-positive 'posted_rate' value(s)")


# ---------------------------------------------------------------------------
# Frame validators (return a normalized copy)
# ---------------------------------------------------------------------------

def validate_train(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    validate_columns(out, TRAIN_COLUMNS, "train")
    validate_ids(out, "train", TRAIN_ID_PATTERN)
    validate_no_nulls(out, REQUIRED_NON_NULL + ["posted_rate"], "train")
    validate_numeric(out, TRAIN_NUMERIC_COLUMNS, "train")
    out["date"] = validate_dates(out, "train")
    validate_value_ranges(out, "train", with_target=True)
    return out


def validate_validation(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    validate_columns(out, VALIDATION_COLUMNS, "validation")
    validate_ids(out, "validation", VALIDATION_ID_PATTERN)
    validate_no_nulls(out, REQUIRED_NON_NULL, "validation")
    validate_numeric(out, NUMERIC_COLUMNS, "validation")
    out["date"] = validate_dates(out, "validation")
    validate_value_ranges(out, "validation", with_target=False)
    return out


def validate_template(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    validate_columns(out, TEMPLATE_COLUMNS, "template")
    validate_ids(out, "template", VALIDATION_ID_PATTERN)
    validate_numeric(out, ["predicted_rate"], "template")
    return out


def validate_december(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    validate_columns(out, DECEMBER_COLUMNS, "december")
    validate_no_nulls(
        out, ["pickup", "delivery", "distance", "equipment", "weight", "date"],
        "december",
    )
    validate_numeric(out, ["distance", "weight", "predicted_rate"], "december")
    out["date"] = validate_dates(out, "december")
    if not (out["distance"] > 0).all():
        raise SchemaError("december: non-positive 'distance' value(s)")
    if out["date"].duplicated().any():
        raise SchemaError("december: duplicate dates present")
    return out


def validate_template_alignment(template: pd.DataFrame, validation: pd.DataFrame) -> None:
    """Template must carry exactly the validation IDs in the same order."""
    if len(template) != len(validation):
        raise SchemaError(
            f"alignment: template has {len(template)} rows, validation has {len(validation)}"
        )
    t = template["load_id"].astype(str).to_numpy()
    v = validation["load_id"].astype(str).to_numpy()
    if not (t == v).all():
        first = int(np.argmax(t != v))
        raise SchemaError(
            f"alignment: template/validation load_id mismatch at row {first} "
            f"({t[first]!r} != {v[first]!r})"
        )
