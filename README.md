# Spotter ML Engineer Assessment — Freight Rate Prediction

Predict `posted_rate` for 12,000 validation loads (2025-11-01 … 2025-12-31)
using 48,000 training loads (2025-01-01 … 2025-10-31), plus a December chart
from 31 fixed-shape inputs.

## Repository layout

```
spotter_assignment/
├── data/                      # assessment CSVs (read-only, SHA-256 verified, TRACKED)
├── src/                       # source code (loaders, cleaning, features, models, validation)
├── scripts/                   # entry points: audit, validation, tuning, comparison, inference
├── tests/                     # pytest suite (mandate §12)
├── reports/                   # experiment results, fold slices, candidate_december.png (TRACKED)
├── docs/                      # DATA_AUDIT.md, IMPLEMENTATION_PLAN.md, DECISIONS.md, ASSESSMENT_README.md
├── score.py                   # provided scorer (unmodified, TRACKED)
├── scorer_requirements.txt    # scorer dependency pin (TRACKED)
├── requirements.txt           # full solution dependencies (TRACKED)
├── validation_predictions.csv # final artifact: 12,000 rows, load_id,predicted_rate (TRACKED)
├── .gitignore                 # models/, scorer_results/, reports/tmp/ ignored
└── README.md                  # this file
```

## Installation

```bash
python -m pip install -r requirements.txt
```

Requires Python 3.11+. The modeling dependencies (`catboost`, `lightgbm`,
`scikit-learn`) are installed from `requirements.txt`; `scikit-learn` is
a listed dependency but unused by the final pipeline (pure pandas/numpy +
CatBoost).

## Reproduction commands (all run from the repository root)

### 1. Validate data

```bash
python scripts/validate_data.py
```

Loads and schema-checks all four assessment datasets (train, validation,
template, December inputs). Exit code 0 = all contracts pass.

### 2. Run the test suite

```bash
python -m pytest tests -q
```

### 3. Temporal validation (baselines, Phase 2)

```bash
python scripts/run_validation.py
```

Outputs: `reports/baseline_results.csv`, `reports/baseline_slices.csv`.

### 4. Tree-model hyperparameter tuning (Phase 4)

```bash
python scripts/tune_trees.py
```

Output: `reports/tuning_results.csv`.

### 5. Full model comparison (Phase 4)

```bash
python scripts/compare_models.py
```

Outputs: `reports/experiment_results.csv`, `reports/primary_fold_slices.csv`.

### 6. December feature-set validation (Phase 5)

```bash
python scripts/validate_december_model.py
```

Output: `reports/december_model_results.csv`.

### 7. Final inference + submission artifacts (Phase 6)

```bash
python scripts/run_inference.py
```

Trains the selected model (CatBoost native-categorical, tuned config) on all
48,000 training rows and writes:

- `validation_predictions.csv` — 12,000 rows, `load_id,predicted_rate`,
  template order preserved.
- `data/december_chart_inputs.csv` — 31 December rows with `predicted_rate`
  filled in.

### 8. Validate against the scorer + generate December chart

```bash
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

Validates both artifacts against the scorer contract and writes
`scorer_results/candidate_december.png` (the December chart). A copy is kept
at `reports/candidate_december.png` for the report.

## Final artifacts

| Artifact | Location | Description |
|---|---|---|
| Validation predictions | `validation_predictions.csv` | 12,000 rows, `load_id,predicted_rate`, scorer-validated |
| December chart inputs | `data/december_chart_inputs.csv` | 31 rows, `predicted_rate` filled, scorer-validated |
| December chart | `reports/candidate_december.png` | Copy of `scorer_results/candidate_december.png` |
| Experiment results | `reports/experiment_results.csv` | MAE/RMSE/R² for all models × all 4 temporal folds |
| Baseline results | `reports/baseline_results.csv` | Mean + log-linear baselines × 4 folds |
| December model results | `reports/december_model_results.csv` | Main vs December feature set × 4 folds |
| Tuning results | `reports/tuning_results.csv` | All 8 configs × 2 models × 4 folds |

## Model selection

The selected model for final inference is **`catboost_native`**
(CatBoost with native categorical columns, log-target fit):

| Model | Mean MAE | Primary-fold MAE | Primary-fold R² |
|---|---|---|---|
| catboost_native (selected) | **142.39** | 124.74 | 0.8249 |
| log-linear baseline | 147.05 | 134.70 | 0.8242 |
| lightgbm_native | 170.17 | 142.26 | 0.8228 |
| catboost_encoded | 218.28 | 137.52 | 0.8186 |
| mean baseline | 1,171.73 | 1,178.80 | ~0.000 |

Mean MAE is averaged across the four temporal folds
(primary + 3 rolling-origin). Full per-fold numbers in
`reports/experiment_results.csv`.

The December chart uses a separate model trained on the
`DECEMBER_SET` feature subset (the columns available in the December
inputs: no lat/lon, market_index, or quote_signal). Its mean MAE across
the four folds is 160.87 vs 142.39 for the main set — a ~13% cost from
the December schema gap, documented in `reports/december_model_results.csv`.

## Documentation

- `docs/DATA_AUDIT.md` — Phase 0 audit findings (measured, not fabricated)
- `docs/IMPLEMENTATION_PLAN.md` — phase-by-phase plan + git tracking policy
- `docs/DECISIONS.md` — cleaning/modeling decisions D1–D24 with justifications
- `docs/ASSESSMENT_README.md` — original assessment instructions
- `reports/candidate_december.png` — December chart embedded in the report

## Notes

- All reported metrics come from actual runs; nothing is hardcoded or
  fabricated (mandate).
- The assessment PDF (`Freight_Rate_ML_Assessment.pdf`) referenced by the
  original README was not found in the materials; requirements were sourced
  from the provided `score.py`, the assessment README, and the mandate.
- `validation_predictions.csv` and `data/december_chart_inputs.csv` are
  tracked in git; fitted model artifacts (`models/`, `*.joblib`, `*.cbm`)
  and scorer output (`scorer_results/`) are gitignored as regenerable.