"""Run baseline models through temporal validation (Phase 2).

Usage (from the repository root):

    python scripts/run_validation.py

Outputs:
    reports/baseline_results.csv      one row per model x fold (metrics + boundaries)
    reports/baseline_slices.csv       error slices for each model on the primary fold
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.loaders import load_train  # noqa: E402
from src.features.cleaning import clean_frame  # noqa: E402
from src.models.baselines import LogLinearRegressor, MeanRegressor  # noqa: E402
from src.validation import (  # noqa: E402
    error_slices,
    make_splits,
    results_to_frame,
    run_temporal_validation,
)

REPORTS = Path(__file__).resolve().parents[1] / "reports"


def main() -> int:
    train = clean_frame(load_train())
    splits = make_splits(train)

    print("Temporal splits (expanding window, strict past-only):")
    for split in splits:
        tr, va = split.apply(train)
        d = split.describe()
        print(
            f"  {d['fold']:<8} train {d['train_start']}..{d['train_end']} "
            f"({len(tr):>5,} rows)  ->  val {d['val_start']}..{d['val_end']} "
            f"({len(va):>5,} rows)"
        )

    all_results = []
    for name, factory in (
        ("mean_baseline", MeanRegressor),
        ("log_linear_baseline", LogLinearRegressor),
    ):
        all_results.extend(run_temporal_validation(name, factory, train, splits))

    results_df = results_to_frame(all_results)
    REPORTS.mkdir(exist_ok=True)
    results_df.to_csv(REPORTS / "baseline_results.csv", index=False)

    print("\nMetrics (raw scale unless noted):")
    display = results_df.copy()
    for col in ("mae", "rmse", "r2", "mae_log"):
        display[col] = display[col].map(lambda v: f"{v:,.4f}")
    print(display[
        ["model", "fold", "n_train", "n_val", "mae", "rmse", "r2", "mae_log"]
    ].to_string(index=False))

    # Error slices for the primary fold (the split that mirrors the final task)
    slice_frames = []
    for result in all_results:
        if result.fold != "primary":
            continue
        _, val = splits[0].apply(train)
        slices = error_slices(result.y_true, result.y_pred, val)
        slices.insert(0, "model", result.model)
        slice_frames.append(slices)
    slices_df = pd.concat(slice_frames, ignore_index=True)
    slices_df.to_csv(REPORTS / "baseline_slices.csv", index=False)

    print("\nPrimary-fold slices (log_linear_baseline):")
    show = slices_df[slices_df["model"] == "log_linear_baseline"].copy()
    for col in ("mae", "rmse", "bias", "mean_true", "mean_pred"):
        show[col] = show[col].map(lambda v: f"{v:,.2f}")
    print(show[["slice", "group", "n", "mae", "rmse", "bias", "mean_true", "mean_pred"]].to_string(index=False))

    print(f"\nWrote {REPORTS / 'baseline_results.csv'}")
    print(f"Wrote {REPORTS / 'baseline_slices.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
