"""Final inference: train the selected models on ALL training data and emit
the two required submission artifacts.

Produces:

1. ``validation_predictions.csv`` — 12,000 rows, ``load_id,predicted_rate``,
   template order preserved, scored by ``score.py``.
2. ``reports/december_predictions.csv`` — 31 fixed December rows with
   ``predicted_rate`` filled in, ready for ``score.py --december-predictions``.

Original assessment inputs (including ``data/december_chart_inputs.csv``) are
never modified. December predictions are written to a separate output file.

Usage (from the repository root):

    python scripts/run_inference.py

The script trains:

* the **main model** (CatBoost native-categorical, ``MAIN_SET``,
  tuned config from Phase 4) on all 48,000 training rows, then predicts the
  12,000 validation loads.
* the **December model** (CatBoost native-categorical, ``DECEMBER_SET``,
  same tuned config) on all 48,000 training rows, then predicts the 31
  fixed December inputs (only ``date`` varies).

Both models use ``log_target=True`` (fit in log space, exponentiate at
predict time) so every prediction is strictly positive and finite — the
scorer's contract.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.loaders import (  # noqa: E402
    EXPECTED_DECEMBER_ROWS,
    EXPECTED_VALIDATION_ROWS,
    load_december,
    load_template,
    load_train,
    load_validation,
)
from src.features.builders import DECEMBER_SET, MAIN_SET  # noqa: E402
from src.features.cleaning import clean_frame, clean_weight  # noqa: E402
from src.models.native_pipeline import NativeCatPipeline  # noqa: E402
from src.models.trees import CatBoostModel  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = REPO_ROOT / "reports"
PREDICTIONS_OUT = REPO_ROOT / "validation_predictions.csv"
DECEMBER_PREDICTIONS_OUT = REPORTS_DIR / "december_predictions.csv"

# Tuned configuration selected in Phase 4 (see scripts/tune_trees.py + D19).
# Held fixed for both the main and December models so the only difference
# between them is the feature set.
CATBOOST_PARAMS = dict(iterations=1000, learning_rate=0.05, depth=6, random_seed=42)


def _factory(feature_set) -> NativeCatPipeline:
    return NativeCatPipeline(
        feature_set, lambda: CatBoostModel(**CATBOOST_PARAMS), log_target=True
    )


def train_and_predict_main() -> pd.DataFrame:
    """Train the main model on all training data; predict validation loads.

    Returns a DataFrame with ``load_id`` (from the template, in template
    order) and ``predicted_rate``.
    """
    print("Loading data ...", flush=True)
    train = clean_frame(load_train())
    validation = clean_frame(load_validation())
    template = load_template()

    y_train = train["posted_rate"].to_numpy(dtype="float64")
    print(
        f"  train={len(train):,} rows  validation={len(validation):,} rows  "
        f"template={len(template):,} rows",
        flush=True,
    )

    print("Fitting main model (CatBoost native, MAIN_SET) on all training data ...",
          flush=True)
    pipeline = _factory(MAIN_SET)
    pipeline.fit(train, y_train)

    print("Predicting validation rates ...", flush=True)
    y_pred = pipeline.predict(validation)

    # Pre-flight asserts (mandate §6 Phase 6).
    assert len(y_pred) == EXPECTED_VALIDATION_ROWS, f"expected {EXPECTED_VALIDATION_ROWS} predictions, got {len(y_pred)}"
    assert np.isfinite(y_pred).all(), "non-finite predictions produced"
    assert (y_pred > 0).all(), "non-positive predictions produced"

    out = pd.DataFrame(
        {
            "load_id": template["load_id"].astype(str).to_numpy(),
            "predicted_rate": y_pred,
        }
    )
    # Guarantee exact column order and no index column.
    out = out[["load_id", "predicted_rate"]]
    return out


def train_and_predict_december() -> pd.DataFrame:
    """Train the December model on all training data; predict 31 December inputs.

    Returns a copy of the December inputs frame with ``predicted_rate`` filled
    in, in the original column order. The original ``data/december_chart_inputs.csv``
    is read-only — predictions are written separately by the caller.
    """
    print("Loading data ...", flush=True)
    train = clean_frame(load_train())
    december = clean_weight(load_december())

    y_train = train["posted_rate"].to_numpy(dtype="float64")
    print(f"  train={len(train):,} rows  december={len(december):,} rows", flush=True)

    print("Fitting December model (CatBoost native, DECEMBER_SET) on all training data ...",
          flush=True)
    pipeline = _factory(DECEMBER_SET)
    pipeline.fit(train, y_train)

    print("Predicting December rates ...", flush=True)
    y_pred = pipeline.predict(december)

    assert len(y_pred) == EXPECTED_DECEMBER_ROWS, f"expected {EXPECTED_DECEMBER_ROWS} predictions, got {len(y_pred)}"
    assert np.isfinite(y_pred).all(), "non-finite December predictions produced"
    assert (y_pred > 0).all(), "non-positive December predictions produced"
    assert y_pred.std() > 0.0, "December predictions are constant (date should drive variation)"

    out = december.copy()
    out["predicted_rate"] = y_pred
    # Original column order: pickup, delivery, distance, equipment, weight, date, predicted_rate
    dec_cols = ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]
    out = out[dec_cols]
    return out


def main() -> int:
    REPORTS_DIR.mkdir(exist_ok=True)

    predictions = train_and_predict_main()
    predictions.to_csv(PREDICTIONS_OUT, index=False)
    print(f"\nWrote {PREDICTIONS_OUT} ({len(predictions):,} rows)")

    december = train_and_predict_december()
    december.to_csv(DECEMBER_PREDICTIONS_OUT, index=False)
    print(f"Wrote {DECEMBER_PREDICTIONS_OUT} ({len(december):,} rows)")
    print(
        f"  (original assessment input data/december_chart_inputs.csv is unchanged)"
    )

    # Final sanity: re-read and verify the predictions file matches the scorer contract.
    check = pd.read_csv(PREDICTIONS_OUT)
    assert list(check.columns) == ["load_id", "predicted_rate"]
    assert len(check) == EXPECTED_VALIDATION_ROWS
    assert check["predicted_rate"].notna().all()
    assert (check["predicted_rate"] > 0).all()
    print("\nAll pre-flight checks passed. Run score.py to validate against the scorer:")
    print(
        f"  python score.py --predictions {PREDICTIONS_OUT} "
        f"--december-predictions {DECEMBER_PREDICTIONS_OUT}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
