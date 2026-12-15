"""Feature-group ablation under chronological validation (Phase 3).

Measures the marginal value of each feature group on top of a minimal base
(log distance + equipment) using a fixed log-OLS estimator on the four
temporal folds from Phase 2. Groups are added one at a time; the final row
("main") uses the full main feature set.

Usage (from the repository root):

    python scripts/ablate_features.py

Output: reports/feature_ablation.csv (one row per feature set x fold)
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.loaders import load_train  # noqa: E402
from src.features.builders import (  # noqa: E402
    CATEGORICAL,
    DATE_FEATURES,
    GEO_FEATURES,
    MAIN_NUMERIC,
    MAIN_SET,
    MARKET_FEATURES,
    WEIGHT_FEATURES,
    FeatureSet,
)
from src.features.cleaning import clean_frame  # noqa: E402
from src.models.linear import LogOLSRegressor  # noqa: E402
from src.models.pipeline import FeaturePipeline  # noqa: E402
from src.validation import make_splits, results_to_frame, run_temporal_validation  # noqa: E402

REPORTS = Path(__file__).resolve().parents[1] / "reports"

BASE_NUMERIC = ("log_distance",)


def _set(name: str, *groups: tuple[str, ...]) -> FeatureSet:
    numeric: list[str] = list(BASE_NUMERIC)
    for group in groups:
        numeric.extend(c for c in group if c not in numeric)
    return FeatureSet(name, tuple(numeric), CATEGORICAL)


ABLATION_SETS = [
    _set("base"),
    _set("base_date", DATE_FEATURES),
    _set("base_weight", WEIGHT_FEATURES),
    _set("base_geo", GEO_FEATURES),
    _set("base_market", MARKET_FEATURES),
    MAIN_SET,
]


def main() -> int:
    train = clean_frame(load_train())
    splits = make_splits(train)

    all_results = []
    for feature_set in ABLATION_SETS:
        factory = lambda fs=feature_set: FeaturePipeline(  # noqa: E731
            fs, LogOLSRegressor
        )
        all_results.extend(
            run_temporal_validation(f"linear:{feature_set.name}", factory, train, splits)
        )

    results = results_to_frame(all_results)
    REPORTS.mkdir(exist_ok=True)
    results.to_csv(REPORTS / "feature_ablation.csv", index=False)

    pivot = results.pivot(index="model", columns="fold", values="mae")
    pivot = pivot.reindex([f"linear:{s.name}" for s in ABLATION_SETS])
    pivot.columns = [f"mae_{c}" for c in pivot.columns]
    pivot["mae_mean"] = pivot.mean(axis=1)
    print("MAE by feature set (log-OLS, four temporal folds):")
    print(pivot.round(2).to_string())

    pivot_r2 = results.pivot(index="model", columns="fold", values="r2")
    pivot_r2 = pivot_r2.reindex([f"linear:{s.name}" for s in ABLATION_SETS])
    print("\nR2 by feature set:")
    print(pivot_r2.round(4).to_string())

    print(f"\nWrote {REPORTS / 'feature_ablation.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
