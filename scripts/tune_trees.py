"""Modest, documented hyperparameter search for the tree candidates (Phase 4).

Motivation: ``scripts/compare_models.py`` showed default-hyperparameter
trees *losing* to the log-linear baseline (mean MAE 147.05 vs 163.84).
Default settings are not a fair verdict on gradient boosting, so this
script searches a small, pre-declared grid and reports **every** run.

Selection protocol (stated plainly, with its limitation):

* The grid is evaluated on the same four temporal folds used everywhere
  else. Selection therefore optimizes those folds — the reported numbers
  are mildly optimistic for the chosen configuration (a form of
  selection-on-test). This is disclosed in ``docs/DECISIONS.md`` (D19)
  rather than hidden; the final model is still validated end-to-end on
  the untouched Nov-Dec ``validation`` file in Phase 6, which is never
  used for selection.
* Grid is deliberately small (8 configs x 2 models x 4 folds) to limit
  that optimism.

Usage (from the repository root):

    python scripts/tune_trees.py

Output: reports/tuning_results.csv (one row per config x model x fold).
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.loaders import load_train  # noqa: E402
from src.features.builders import MAIN_SET  # noqa: E402
from src.features.cleaning import clean_frame  # noqa: E402
from src.models.native_pipeline import NativeCatPipeline  # noqa: E402
from src.models.trees import CatBoostModel, LightGBMModel  # noqa: E402
from src.validation import make_splits, results_to_frame, run_temporal_validation  # noqa: E402

REPORTS = Path(__file__).resolve().parents[1] / "reports"

# Pre-declared grid (see module docstring) — 8 configs.
CATBOOST_GRID = [
    dict(iterations=1000, learning_rate=0.05, depth=6),
    dict(iterations=1000, learning_rate=0.08, depth=6),
    dict(iterations=1000, learning_rate=0.05, depth=8),
    dict(iterations=1000, learning_rate=0.10, depth=8),
    dict(iterations=2000, learning_rate=0.04, depth=6),
    dict(iterations=2000, learning_rate=0.05, depth=8),
    dict(iterations=500,  learning_rate=0.10, depth=6),
    dict(iterations=500,  learning_rate=0.15, depth=5),
]

LIGHTGBM_GRID = [
    dict(n_estimators=1000, learning_rate=0.05, num_leaves=31),
    dict(n_estimators=1000, learning_rate=0.06, num_leaves=63),
    dict(n_estimators=1000, learning_rate=0.08, num_leaves=127),
    dict(n_estimators=2000, learning_rate=0.04, num_leaves=31),
    dict(n_estimators=2000, learning_rate=0.05, num_leaves=63),
    dict(n_estimators=500,  learning_rate=0.10, num_leaves=31),
    dict(n_estimators=500,  learning_rate=0.15, num_leaves=15),
    dict(n_estimators=1500, learning_rate=0.06, num_leaves=63),
]


def _config_id(params: dict) -> str:
    return "-".join(f"{k}{v}" for k, v in sorted(params.items()))


def main() -> int:
    train = clean_frame(load_train())
    splits = make_splits(train)

    all_results = []
    for model_name, grid, model_cls in (
        ("catboost_native", CATBOOST_GRID, CatBoostModel),
        ("lightgbm_native", LIGHTGBM_GRID, LightGBMModel),
    ):
        for params in grid:
            cid = _config_id(params)
            print(f"running {model_name} [{cid}] ...", flush=True)
            factory = lambda p=params, cls=model_cls: NativeCatPipeline(  # noqa: E731
                MAIN_SET, lambda: cls(**p)
            )
            tagged = run_temporal_validation(
                f"{model_name}|{cid}", factory, train, splits
            )
            all_results.extend(tagged)

    results = results_to_frame(all_results)
    # run_temporal_validation stored "model|config" in the model column; split it
    results[["model", "config"]] = results["model"].str.split(
        "|", regex=False, expand=True
    )

    REPORTS.mkdir(exist_ok=True)
    results.to_csv(REPORTS / "tuning_results.csv", index=False)

    per_fold = results.pivot_table(
        index=["model", "config"], columns="fold", values="mae", aggfunc="first"
    )
    summary = per_fold.copy()
    summary["mean_mae"] = per_fold.mean(axis=1)
    summary = summary.reset_index().sort_values(["model", "mean_mae"])

    print("\nBest config per model (by mean MAE across the 4 folds):")
    for model_name, grp in summary.groupby("model"):
        best = grp.iloc[0]
        print(
            f"  {model_name}: {best['config']}  "
            f"mean_mae={best['mean_mae']:.2f}  primary={best['primary']:.2f}"
        )

    print("\nFull summary (MAE by fold):")
    print(summary.round(2).to_string(index=False))
    print(f"\nWrote {REPORTS / 'tuning_results.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
