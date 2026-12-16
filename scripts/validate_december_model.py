"""Validate the December-compatible feature set (Phase 5).

The December inputs lack ``pickup_lat/lon``, ``delivery_lat/lon``,
``market_index`` and ``quote_signal`` (audit §7), so the December model must
be trained with the ``december`` feature set. That restriction has a *cost*
— the model loses features that helped on the main set — and this script
measures that cost honestly on the same four temporal folds used everywhere
else, with the estimator configuration held fixed (CatBoost, tuned params
from D19).

Two candidates:

* ``main_catboost``    — MAIN_SET, the Phase 4 reference (same config),
* ``december_catboost``— DECEMBER_SET, what the December model will be.

The gap between them is the price of the December schema. Nothing here
touches the real December inputs or the Nov–Dec validation file.

Usage (from the repository root):

    python scripts/validate_december_model.py

Output: reports/december_model_results.csv (one row per feature set x fold)
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.loaders import load_train  # noqa: E402
from src.features.builders import DECEMBER_SET, MAIN_SET  # noqa: E402
from src.features.cleaning import clean_frame  # noqa: E402
from src.models.native_pipeline import NativeCatPipeline  # noqa: E402
from src.models.trees import CatBoostModel  # noqa: E402
from src.validation import (  # noqa: E402
    make_splits,
    results_to_frame,
    run_temporal_validation,
)

REPORTS = Path(__file__).resolve().parents[1] / "reports"

# Tuned configuration selected in Phase 4 (D19) — held fixed so the only
# variable between the two candidates is the feature set.
CATBOOST_PARAMS = dict(iterations=1000, learning_rate=0.05, depth=6)


def _factory(feature_set):
    return lambda: NativeCatPipeline(
        feature_set, lambda: CatBoostModel(**CATBOOST_PARAMS)
    )


def main() -> int:
    train = clean_frame(load_train())
    splits = make_splits(train)

    all_results = []
    for name, feature_set in (
        ("main_catboost", MAIN_SET),
        ("december_catboost", DECEMBER_SET),
    ):
        print(f"running {name} ({len(feature_set.all_columns)} features) ...",
              flush=True)
        all_results.extend(
            run_temporal_validation(name, _factory(feature_set), train, splits)
        )

    results = results_to_frame(all_results)
    REPORTS.mkdir(exist_ok=True)
    results.to_csv(REPORTS / "december_model_results.csv", index=False)

    mae = results.pivot(index="model", columns="fold", values="mae")
    mae = mae.reindex(["main_catboost", "december_catboost"])[
        ["primary", "roll_1", "roll_2", "roll_3"]
    ]
    mae["mean_mae"] = mae.mean(axis=1)
    print("\nMAE by feature set (identical CatBoost config, 4 folds):")
    print(mae.round(2).to_string())

    gap = mae.loc["december_catboost", "mean_mae"] - mae.loc["main_catboost", "mean_mae"]
    pct = 100.0 * gap / mae.loc["main_catboost", "mean_mae"]
    print(
        f"\nDecember-schema cost: mean MAE {gap:+.2f} ({pct:+.2f}%) vs main set "
        f"-> {mae.loc['december_catboost', 'mean_mae']:.2f} "
        f"vs {mae.loc['main_catboost', 'mean_mae']:.2f}"
    )

    r2 = results.pivot(index="model", columns="fold", values="r2").reindex(
        ["main_catboost", "december_catboost"]
    )
    print("\nR2 by feature set:")
    print(r2.round(4).to_string())

    print(f"\nWrote {REPORTS / 'december_model_results.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
