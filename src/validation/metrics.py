"""Regression metrics and error-slice analysis for temporal validation.

All metrics are computed on the **raw dollar scale** unless suffixed
``_log`` (natural-log space). ``r2`` is the standard
``1 - SS_res / SS_tot`` coefficient of determination against the evaluated
fold's own targets.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Distance bands used throughout the audit (audit §5.4) — keep identical so
# reported slices are comparable across phases. Final +inf edge guarantees
# no row is silently dropped from the band slices.
DISTANCE_BANDS = [0, 250, 500, 1000, 1500, 2000, 2500, 3500, np.inf]
DISTANCE_LABELS = [
    "0-250", "250-500", "500-1000", "1000-1500",
    "1500-2000", "2000-2500", "2500-3500", "3500+",
]


def _as_arrays(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    t = np.asarray(y_true, dtype="float64")
    p = np.asarray(y_pred, dtype="float64")
    if t.shape != p.shape:
        raise ValueError(f"shape mismatch: y_true {t.shape} vs y_pred {p.shape}")
    if not np.isfinite(t).all():
        raise ValueError("y_true contains non-finite values")
    if not np.isfinite(p).all():
        raise ValueError("y_pred contains non-finite values")
    return t, p


def compute_metrics(y_true, y_pred) -> dict[str, float]:
    """MAE, RMSE, R² on raw scale + MAE in log space."""
    t, p = _as_arrays(y_true, y_pred)
    error = p - t
    mae = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(np.mean(error**2)))
    ss_res = float(np.sum(error**2))
    ss_tot = float(np.sum((t - t.mean()) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    if (t > 0).all() and (p > 0).all():
        mae_log = float(np.mean(np.abs(np.log(t) - np.log(p))))
    else:
        mae_log = float("nan")
    return {"mae": mae, "rmse": rmse, "r2": r2, "mae_log": mae_log}


def _slice_row(label: str, group: str, t: np.ndarray, p: np.ndarray) -> dict:
    if len(t) == 0:
        return {}
    error = p - t
    return {
        "slice": label,
        "group": group,
        "n": int(len(t)),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "bias": float(np.mean(error)),          # mean(pred - true): >0 = overprediction
        "mean_true": float(t.mean()),
        "mean_pred": float(p.mean()),
    }


def error_slices(y_true, y_pred, frame: pd.DataFrame) -> pd.DataFrame:
    """Error breakdown: overall, equipment, distance band, month, high-value.

    ``frame`` must be the validation frame the predictions belong to (it
    supplies ``equipment``, ``distance``, ``date`` for slicing).
    High-value loads = top 5% of *this fold's* targets (documented threshold;
    raw targets are heavily skewed, audit §5.3).
    """
    t, p = _as_arrays(y_true, y_pred)
    if len(frame) != len(t):
        raise ValueError(f"frame has {len(frame)} rows but predictions have {len(t)}")

    rows: list[dict] = []
    rows.append(_slice_row("overall", "all", t, p))

    for col, label in (("equipment", "equipment"), ("distance", "distance_band")):
        if col not in frame.columns:
            continue
        if col == "distance":
            groups = pd.cut(
                frame[col], bins=DISTANCE_BANDS, labels=DISTANCE_LABELS,
                right=True, include_lowest=True,
            )
        else:
            groups = frame[col]
        if isinstance(groups.dtype, pd.CategoricalDtype):
            levels: list = [
                lv for lv in groups.cat.categories if (groups == lv).any()
            ]  # keep the defined interval order
        else:
            levels = sorted(pd.unique(groups.dropna()), key=str)
        for level in levels:
            mask = (groups == level).to_numpy()
            rows.append(_slice_row(label, str(level), t[mask], p[mask]))

    if "date" in frame.columns:
        months = frame["date"].dt.to_period("M").astype(str)
        for month in sorted(months.unique()):
            mask = (months == month).to_numpy()
            rows.append(_slice_row("month", month, t[mask], p[mask]))

    threshold = float(np.quantile(t, 0.95))
    high = t >= threshold
    if high.any():
        rows.append(_slice_row("high_value", f"top5pct (y >= {threshold:.2f})", t[high], p[high]))

    return pd.DataFrame([r for r in rows if r])
