"""Model comparison on the four temporal folds (Phase 4).

Candidates (all on identical folds, identical feature set ``main``):

* ``log_linear_baseline`` / ``mean_baseline`` — Phase 2 reference points,
  re-run here so every row of ``reports/experiment_results.csv`` comes from
  one execution.
* ``catboost_native``     — CatBoost with native categorical columns
  (``NativeCatPipeline``), log-target fit, **tuned config selected by
  ``scripts/tune_trees.py``** (see D19 for the selection protocol).
* ``lightgbm_native``     — LightGBM with fold-coded categoricals,
  log-target fit, same tuning protocol.
* ``catboost_encoded``    — CatBoost on the target-encoded numeric matrix
  (``FeaturePipeline``) — isolates the value of native categoricals.

Usage (from the repository root):

    python scripts/compare_models.py

Output: reports/experiment_results.csv (one row per model x fold, incl.
fit/predict seconds) + reports/primary_fold_slices.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.loaders import load_train  # noqa: E402
from src.features.builders import MAIN_SET  # noqa: E402
from src.features.cleaning import clean_frame  # noqa: E402
from src.models.baselines import LogLinearRegressor, MeanRegressor  # noqa: E402
from src.models.native_pipeline import NativeCatPipeline  # noqa: E402
from src.models.pipeline import FeaturePipeline  # noqa: E402
from src.models.trees import CatBoostModel, LightGBMModel  # noqa: E402
from src.validation import (  # noqa: E402
    error_slices,
    make_splits,
    results_to_frame,
    run_temporal_validation,
)

REPORTS = Path(__file__).resolve().parents[1] / "reports"

CANDIDATES = [
    ("mean_baseline", lambda: MeanRegressor()),
    ("log_linear_baseline", lambda: LogLinearRegressor()),
    (
        "catboost_native",
        lambda: NativeCatPipeline(
            MAIN_SET,
            lambda: CatBoostModel(
                iterations=1000, learning_rate=0.05, depth=6
            ),
        ),
    ),
    (
        "lightgbm_native",
        lambda: NativeCatPipeline(
            MAIN_SET,
            lambda: LightGBMModel(
                n_estimators=1000, learning_rate=0.05, num_leaves=31
            ),
        ),
    ),
    (
        "catboost_encoded",
        lambda: FeaturePipeline(
            MAIN_SET,
            lambda: CatBoostModel(
                iterations=1000, learning_rate=0.05, depth=6
            ),
        ),
    ),
]


def main() -> int:
    train = clean_frame(load_train())
    splits = make_splits(train)

    all_results = []
    for name, factory in CANDIDATES:
        print(f"running {name} ...", flush=True)
        all_results.extend(run_temporal_validation(name, factory, train, splits))

    results = results_to_frame(all_results)
    REPORTS.mkdir(exist_ok=True)
    results.to_csv(REPORTS / "experiment_results.csv", index=False)

    mae = results.pivot(index="model", columns="fold", values="mae")
    order = [n for n, _ in CANDIDATES]
    mae = mae.reindex(order)[["primary", "roll_1", "roll_2", "roll_3"]]
    mae["mean_mae"] = mae.mean(axis=1)
    print("\nMAE by model x fold:")
    print(mae.round(2).to_string())

    r2 = results.pivot(index="model", columns="fold", values="r2").reindex(order)
    print("\nR2 by model x fold:")
    print(r2.round(4).to_string())

    print("\nFit / predict seconds (mean across folds):")
    timing = (
        results.groupby("model")[["fit_seconds", "predict_seconds"]]
        .mean()
        .reindex(order)
    )
    print(timing.round(3).to_string())

    # Error slices for the primary fold — the split mirroring the final task
    _, val = splits[0].apply(train)
    slice_frames = []
    for result in all_results:
        if result.fold != "primary":
            continue
        slices = error_slices(result.y_true, result.y_pred, val)
        slices.insert(0, "model", result.model)
        slice_frames.append(slices)
    pd.concat(slice_frames, ignore_index=True).to_csv(
        REPORTS / "primary_fold_slices.csv", index=False
    )

    print(f"\nWrote {REPORTS / 'experiment_results.csv'}")
    print(f"Wrote {REPORTS / 'primary_fold_slices.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
