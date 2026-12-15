# Implementation Plan — Spotter ML Engineer Assessment

**Created:** 2026-12-15 (Phase 0 deliverable, alongside [`DATA_AUDIT.md`](DATA_AUDIT.md))
**Status:** approved baseline plan — updated as phases complete; no model training has happened yet at the time of initial writing.

All design decisions below derive from measured findings in `DATA_AUDIT.md`. Numbers quoted there were produced by the executed audit scripts in `scripts/audit/`.

---

## 1. Target repository layout

```text
spotter_assignment/
├── data/                      # assessment CSVs — read-only copies, SHA-256 verified (TRACKED)
├── src/
│   ├── data/                  # loaders + schema/quality validation
│   ├── features/              # cleaning (negative weight → NaN + indicator), feature builders,
│   │                          #   fold-fitted imputers/encoders (unseen-safe)
│   ├── validation/            # chronological holdout + rolling-origin splits, metrics
│   ├── models/                # baselines, CatBoost, alternative tree model
│   ├── inference/             # final 12k predictions + December-compatible predictions
│   └── reporting/             # report assets, chart embedding
├── scripts/
│   ├── audit/                 # Phase 0 read-only audit scripts (TRACKED)
│   ├── run_experiment.py      # model comparison CLI → reports/experiment_results.csv
│   ├── run_inference.py       # final validation_predictions.csv + december predictions
│   └── make_report.py         # report figure/report generation helpers
├── configs/                   # experiment config (splits, seeds, model params)
├── docs/                      # DATA_AUDIT.md, IMPLEMENTATION_PLAN.md, ASSESSMENT_README.md,
│                              #   decisions log (TRACKED)
├── reports/                   # experiment_results.csv, fold metrics, figures (TRACKED;
│                              #   only reports/tmp/ is ignored)
├── models/                    # fitted final models (IGNORED — regenerable artifacts)
├── tests/                     # pytest suite (TRACKED)
├── score.py                   # provided scorer, unmodified (TRACKED)
├── scorer_requirements.txt    # scorer's own dependency pin (TRACKED)
├── requirements.txt           # full solution deps incl. scorer ranges (TRACKED)
├── README.md                  # setup + exact reproduction commands (TRACKED)
└── validation_predictions.csv # final artifact (TRACKED)
```

### Git tracking policy

| Tracked in git | Ignored via `.gitignore` |
|---|---|
| `data/` (assessment inputs, 7.6 MB total — well under GitHub limits) | `.venv/`, `__pycache__/`, `*.pyc` |
| `docs/` (audit, plan, assessment README) | `models/` (fitted artifacts — regenerable) |
| `scripts/`, `src/`, `configs/`, `tests/` | `*.pkl`, `*.joblib`, `*.cbm` |
| `reports/` outputs (except `reports/tmp/`) | `reports/tmp/`, `*.log` |
| `score.py`, `requirements.txt`, `README.md` | `scorer_results/` (scorer output — regenerable) |
| `validation_predictions.csv` | `.env` |

Generated, regenerable artifacts stay ignored; everything needed to reproduce them is tracked. Nothing in the plan's tracked set is currently excluded by `.gitignore` (verified with `git check-ignore`).

---

## 2. Phase-by-phase plan

### Phase 1 — Preprocessing & data validation (mandate §4)
- **Negative weights** (292 train / 145 validation): → NaN + `weight_invalid` indicator. Never `abs()`, never silently dropped.
- **Missingness indicators**: `weight_missing`, `market_index_missing` (300/374 train rows; indicators preserved because missingness may carry signal).
- **Imputation**: median (or fold-fitted statistic) learned **only on the training portion of each split**.
- **Unseen categoricals**: 8 validation-only cities (Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk, San Diego) → encoding must map unknown levels safely (target encoding fitted per fold with smoothing, or native categorical handling with an explicit "unknown" bucket).
- **Numeric range validation**: weight ∈ [0, 47,500] after cleaning; distance > 0; date parses; assert no unexpected columns.
- **Extreme targets**: investigated in audit (§5.4) → kept; model on log(target) given skew 1.90 → log-skew −0.49.
- Every material decision logged in `docs/DECISIONS.md` with justification.

### Phase 2 — Temporal validation (mandate §5)
- **Primary chronological holdout:** train ≤ **2025-08-31** → validate **2025-09-01 … 2025-10-31** (2-month forward window mirroring the final Nov–Dec 2-month gap; zero overlap possible by construction).
- **Rolling-origin folds** (past-only fitting): e.g. ≤05-31→06/07, ≤06-30→07/08, ≤07-31→08/09 — exact boundaries and sample counts recorded per fold.
- Every fold: imputers/encoders/feature statistics fit on the fold's training window only; no future observations in any historical aggregate.
- **Reported metrics:** MAE, RMSE, R² (raw scale), plus log-scale MAE; slices by equipment, distance band, top-value loads (≥ p99), and month.
- **Justification:** the final task predicts Nov–Dec from Jan–Oct data — forward-chaining over the same year is the only available approximation; no prior-year data exists (audit §4).

### Phase 3 — Feature engineering (mandate §6)
Candidate features, each gated by availability-at-inference / leak review / chronological usefulness (audit §6):
- `log1p(distance)`, distance bands, distance² effects (distance corr 0.9085 — dominant).
- Equipment (3 levels, no unseen values).
- `weight` cleaned + log1p + invalid/missing indicators.
- Pickup/delivery geography: city encodings (unseen-safe) + lat/lon where available (main model only).
- `market_index`, `quote_signal` (main model only — absent from December inputs; within-band target corr 0.04–0.10 → weak but available; ranges compressed in validation — monitored).
- Date-derived: day-of-week, day-of-year, month, is-holiday-ish flags (available everywhere including December).
- Interactions: equipment × distance, equipment × weight.
- **Excluded:** `load_id` (corr 0.99998 with date — time-proxy identifier), any full-sample statistics.

### Phase 4 — Model experimentation (mandate §7)
- **Baseline A:** mean predictor (fold mean). **Baseline B:** log-linear regression on distance + equipment.
- **Candidate 1:** CatBoost (native categoricals, log-target).
- **Candidate 2:** alternative tree model — LightGBM if wheel installable on this box; otherwise `HistGradientBoostingRegressor` (sklearn) as the second GBDT.
- Identical folds, identical features, seeds fixed in `configs/`; runtime recorded; sensitivity to missing/invalid data and error behavior on expensive loads evaluated.
- Results → **`reports/experiment_results.csv`** (machine-readable, actually executed — nothing hardcoded).

### Phase 5 — December chart pipeline (mandate §8)
- December inputs provide only `pickup, delivery, distance, equipment, weight, date` (audit §7) → main model cannot score them.
- Build a **feature-compatible model** (common subset + date features), validated on the same chronological folds using only common features; use it only if measured metrics are defensible; otherwise justify an alternative explicitly.
- All non-date inputs are constant → chart variation comes from date-derived features only (documented).
- Output must be finite, positive, 31 rows, original column order → rendered **only** via `score.py`.

### Phase 6 — Final inference & submission validation (mandate §6/§9)
- Fill `data/validation_predictions_template.csv` in place → `validation_predictions.csv` (template order preserved).
- Pre-flight asserts: 12,000 rows; exactly `load_id,predicted_rate`; ID set/order equality with template; no nulls/dupes; all finite; all > 0; no index column; no rounding.
- Run `python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv` against the real artifact; resolve every failure; keep `scorer_results/` output.

### Phase 7 — Documentation & report (mandate §10)
- `README.md`: setup, install, train/validate, final-prediction, December-chart, report commands (all tested).
- PDF/DOCX report: problem, EDA, quality remediation, features, validation methodology + exact splits, model comparison (executed numbers only), selection reasoning, limitations, embedded `candidate_december.png`.
- pytest suite (mandate §12): schema validation, invalid-weight handling, missing-value handling, unseen categories, temporal ordering, train/inference feature parity, output schema, ID integrity/order, positive-finite constraints — run and outcomes reported.

---

## 3. Known risks carried forward

1. Missing `Freight_Rate_ML_Assessment.pdf` (audit §8) — requirements sourced only from README + scorer + mandate.
2. 8 unseen validation cities; compressed `market_index`/`quote_signal` ranges in validation.
3. No prior-year data → December seasonality uncertain; holiday-period shift uncalibrated (no overlap window).
4. December schema gap → separate validated model required.
5. Scorer's strict column-order/positivity contract (audit §2).
