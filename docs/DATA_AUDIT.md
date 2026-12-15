# Phase 0 — Repository & Dataset Audit

**Status:** complete (no model training has occurred at the time of writing)
**Audit date:** 2026-12-15
**Environment:** Windows 11, Python 3.11.9 (`.venv`), pandas 2.3.3, numpy 2.4.6, matplotlib 3.11.2
**Method:** every number below was produced by executed inspection scripts (`audit.py`, `audit_deep.py`, `audit3.py`) against the actual files. Nothing is assumed or carried over from prior discussions.

---

## 1. Repository state

| Item | Finding |
|---|---|
| Git branch | `main`, working tree clean at start, 1 local commit ahead of origin (`.gitignore`) |
| Tracked files at start | `.gitattributes`, `.gitignore` only |
| Assessment materials in repo | **Absent at start.** No README, no `score.py`, no data |
| Assessment materials located | `C:\Users\User\Downloads\assessment.zip` (SHA-verified copies now in `data/`) |
| README reference `Freight_Rate_ML_Assessment.pdf` | **Missing** — referenced by `readme.md.txt` but not present in the zip, repo, Downloads, Desktop, Documents, or temp. Instructions in this audit are based on `readme.md.txt` + `score.py` only. |
| Loom submission (2–3 min) | Human task; not reproducible from the repository. Flagged for the submitter. |

### 1.1 File naming inconsistency (normalized, originals preserved)

The zip uses hyphenated names; the bundled README references underscored paths (`data/train_test.csv`, etc.):

| Zip original | Normalized repo path (used by code/README) |
|---|---|
| `train-test.csv` | `data/train_test.csv` |
| `validation.csv` | `data/validation.csv` (name unchanged) |
| `validation-predictions-template.csv` | `data/validation_predictions_template.csv` |
| `december-chart-inputs.csv` | `data/december_chart_inputs.csv` |
| `score.py.txt` | `score.py` (repo root, as README commands assume) |
| `readme.md.txt` | `docs/ASSESSMENT_README.md` |
| `requirements.txt` (scorer deps) | `scorer_requirements.txt` |

Hyphenated copies also exist in `data/` (placed before this session's copies; treated as user work, retained). **All copies verified byte-identical (SHA-256) to the zip originals.** The zip in Downloads was not modified.

---

## 2. Scorer contract (`score.py`) — exact requirements

Measured from the actual scorer source:

**Main predictions (`--predictions`):**
- Exactly 2 columns, exact order: `load_id`, `predicted_rate`.
- Exactly **12,000 rows**.
- `load_id`: no nulls, no duplicates, must equal the set `{TE-000001 … TE-012000}` exactly (missing/extra IDs → failure).
- `predicted_rate`: must coerce to numeric, be all finite, and be **> 0** (any ≤ 0 → failure).
- Row order is *not* checked by the scorer, but the template order must be preserved per the README/mandate.

**December file (`--december-predictions`):**
- Exactly 7 columns, exact order: `pickup, delivery, distance, equipment, weight, date, predicted_rate`.
- Exactly 31 rows, one per day `2025-12-01 … 2025-12-31`, no duplicate dates, dates parseable.
- `pickup == "Lexington"`, `delivery == "Fort Wayne"`, `distance == 360`, `equipment == "Dry Van"`, `weight == 32000` for all rows.
- `predicted_rate` numeric, finite, > 0.
- Output: `scorer_results/candidate_december.png` (default `--output-dir scorer_results`).
- Scorer prints validation results only — it does **not** compute accuracy (stated: "Final validation metrics are calculated by Spotter after submission").

**Scorer dependencies** (`scorer_requirements.txt`): `matplotlib>=3.8,<4`, `numpy>=1.26,<3`, `pandas>=2.0,<3`.

---

## 3. Dataset inventory & schemas

| File | Rows × Cols | Columns |
|---|---|---|
| `data/train_test.csv` | **48,000 × 14** | `load_id, pickup, delivery, pickup_lat, pickup_lon, delivery_lat, delivery_lon, distance, equipment, weight, date, market_index, quote_signal, posted_rate` |
| `data/validation.csv` | **12,000 × 13** | same minus `posted_rate` |
| `data/validation_predictions_template.csv` | **12,000 × 2** | `load_id, predicted_rate` (all `predicted_rate` = NaN) |
| `data/december_chart_inputs.csv` | **31 × 7** | `pickup, delivery, distance, equipment, weight, date, predicted_rate` (all NaN) |

- Validation columns ⊂ train columns; the only difference is the absence of the target.
- **No duplicate full rows** in train or validation.
- `load_id` unique in all files; train IDs `TR-000001…TR-048000`, validation IDs `TE-000001…TE-012000`.
- Validation IDs == template IDs (same set **and same order**); validation ID set matches the scorer's expected set exactly (0 missing, 0 extra).

### 3.1 dtypes
Train/validation: `load_id, pickup, delivery, equipment, date` are strings; `pickup_lat, pickup_lon, delivery_lat, delivery_lon, distance, weight, market_index, quote_signal, posted_rate` are float64. December: `distance, weight` int64, rest as above. `date` strings are uniformly `YYYY-MM-DD` (length 10, zero malformed, zero with time components — verified; a `09:00:00` seen during audit was a datetime-mean artifact, all timestamps are midnight).

---

## 4. Temporal structure (critical for validation design)

| Dataset | Date range | Unique dates | Ordering |
|---|---|---|---|
| train | **2025-01-01 → 2025-10-31** | 304 (= every calendar day in range) | sorted ascending by date; `load_id` monotonic with date (corr(id, date) = **0.99998**) |
| validation | **2025-11-01 → 2025-12-31** | 61 (= every calendar day in range) | sorted ascending; corr(id, date) = 0.99983 |
| december chart | 2025-12-01 → 2025-12-31 | 31 | daily, in order |

- **The final validation period is strictly, chronologically later than the development period** — zero date overlap (train max 2025-10-31, validation min 2025-11-01).
- Monthly row counts are balanced: train ≈ 4,337–5,036/month; validation 5,836 (Nov) + 6,164 (Dec).
- December chart dates are a subset of validation December dates (validation has 6,164 December rows over all 31 days).
- **No year-over-year history exists** (only Jan–Oct 2025), so December seasonality cannot be learned from same-period prior-year data; only within-year trends + date-derived features are available.

---

## 5. Data-quality findings (measured)

### 5.1 Missing values
| Column | Train missing | Validation missing | Joint pattern |
|---|---|---|---|
| `weight` | **300** (0.625%) | **165** (1.375%) | weight & market_index missingness ≈ independent (only 1 train row has both missing) |
| `market_index` | **374** (0.779%) | **249** (2.075%) | target mean for market_index-missing rows (2,392) ≈ overall (2,374) → missingness not target-informative |
| all other columns | 0 | 0 | — |

### 5.2 Negative weights (invalid measurements)
- Train: **292** negative weights (0.61%); validation: **145** (1.21%).
- Range −47,500 … −5,000. **13 train / 4 validation rows are exactly −47,500** while **1,191 train / 297 validation rows are exactly +47,500** → the measurement is clamped at ±47,500 lb; negatives are a sign-error/measurement artifact, not real loads.
- Rows with negative weight have an ordinary target distribution (mean 2,390 vs 2,374 overall) → the **target is fine; only the weight feature is invalid**.
- Decision (documented for Phase 1): treat negative weight as **missing + invalid indicator**, never `abs()`, never silently dropped.

### 5.3 Target (`posted_rate`, train only)
- count 48,000, no negatives/zeros/non-finite.
- min **57.22**, p1 327.17, median 2,030.76, p99 5,972.83, p99.9 12,854.56, max **25,533.00**; mean 2,373.98, std 1,486.49.
- skew **1.90**, kurtosis **13.28** → strongly right-skewed; **log-target skew −0.49, kurtosis 0.14** → log transform nearly normalizes it.
- Target never missing.

### 5.4 Extreme targets — investigated, not removed
- The 48 rows ≥ p99.9 are dominated by **long-haul (1,750–3,130 mi) Dry Van/Reefer** loads — expensive but structurally plausible (rate rises monotonically with distance: bucket means 490 → 5,359 across 0–2,500+ mi).
- Rate-per-mile extremes: max **14.13 $/mi** (short 98–315 mi Reefer/Flatbed runs, e.g. Chattanooga→Atlanta 98.4 mi @ $1,386), min **0.33 $/mi** (2,500+ mi runs, e.g. Buffalo→Bakersfield 2,536 mi @ $846). Heavy noise in **both** tails.
- Decision: **keep all rows**; model on log(target); perform explicit error analysis on high-value loads (mandate §5). No clipping of legitimate expensive loads.

### 5.5 Distance vs geography
- `distance` 70.0 – 3,439.8 mi (train), 70.0 – 3,325.7 (validation); no missing; `distance ≥ haversine` for **every** row (0 violations) → distances are internally consistent.
- distance/haversine ratio: median 1.18, min 1.06, max **9.63** — the max occurs on New Orleans↔Shreveport pairs where haversine is only 7.3 mi but `distance` is clamped at the 70 mi floor. 22 rows have ratio > 2, 214 rows > 1.5. These are short-haul data quirks; `distance` remains the authoritative feature (corr 0.9085 with target — by far the dominant predictor).
- City↔coordinates are perfectly consistent (each city has exactly 1 lat/lon in train).

### 5.6 Categoricals & unseen values
- `equipment`: 3 levels (`Dry Van` 27,202 / `Reefer` 12,045 / `Flatbed` 8,753); **no unseen levels** in validation or December.
- `pickup`/`delivery`: 64 cities in train, **72 in validation → 8 unseen cities**: Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk, San Diego (170–195 rows each). They also introduce 8 new lat/lon values. **Unseen-category-safe encoding required.**
- December cities (Lexington, Fort Wayne) **both exist in train**; the Lexington→Fort Wayne lane has **32 train rows** with distances 346.3–384.5 mi (so the fixed 360 mi is in-lane), mean posted rate $857, mostly Dry Van (21/32).

### 5.7 Duplicates on business key
- 1 pair duplicates `(pickup, delivery, date, equipment, weight)` with different targets; **0 duplicate feature vectors** when all predictors included → no dedup needed.

### 5.8 `market_index` & `quote_signal`
- Both present in validation → **available at inference time for the main prediction task** (not leakage for that task), but **absent from December inputs**.
- `market_index`: strong seasonal drift by month (mean 0.927 Jan → 1.301 May → 0.958 Oct), lag-1 autocorrelation of daily mean **0.927**, yet varies *within* a day (all 304 dates have > 1 distinct value). Range train [0.676, 1.468] vs validation [0.724, 1.099] — **validation values are compressed relative to train** (shift worth monitoring).
- `quote_signal`: per-load, all 304 dates have > 1 distinct value; range train [0.69, 3.61] vs validation [1.23, 2.90] — validation range is narrower on both sides.
- Leakage probe: within-distance-band correlation with target is small (quote_signal ≈ 0.04, market_index ≈ 0.10) → **no evidence either column is a disguised target**. Both are weak marginal predictors (raw corr with target: −0.040 and +0.034).

### 5.9 Target drift across time
Monthly target means are stable: 2,256 (Jan) → 2,497 (Jun) → 2,379 (Oct); std ≈ 1,320–1,530. No catastrophic drift inside train, but validation covers Nov–Dec (holiday period) with **no overlapping window** to calibrate against.

---

## 6. Leakage analysis (design constraints for later phases)

| Column | Available at inference? | Leak risk | Decision |
|---|---|---|---|
| `posted_rate` | no (target) | — | excluded from features |
| `load_id` | yes, but **encodes time order** (corr 0.99998 with date) and is a per-row identifier | using it as a feature = proxy for row order/period, unstable across ID schemes (TR vs TE) | **never a feature** |
| `date` | yes (present in all inputs) | none if only *past*-derived aggregates are used | allowed; date-derived features only; any rolling/statistical features must be **past-only** (no future folds) |
| `market_index`, `quote_signal` | yes for main validation; **no for December** | weak target correlation; not leaky, but schema-incompatible for December | allowed in the main model; excluded from the December-compatible feature set |
| lat/lon, pickup, delivery | yes for main; lat/lon **absent** for December | none | main model yes; December model uses city names only |
| Anything computed from full data (global target stats, full-sample encodings) | — | classic leakage | fit **inside each training fold only** |

---

## 7. December chart schema gap (mandate §8)

December inputs provide only `pickup, delivery, distance, equipment, weight, date` (+ empty `predicted_rate`):
- **Missing vs train:** `pickup_lat/lon`, `delivery_lat/lon`, `market_index`, `quote_signal`, `load_id`.
- All non-date fields are **constant** across the 31 rows → the chart's variation can come only from `date`-derived features (day-of-week, day-of-year, etc.). A model without date features would output a flat line (valid for the scorer, but uninformative).
- **Consequence:** the full-feature main model cannot score December rows. Plan (Phase 5): a **separately validated feature-compatible model** trained/evaluated on the common feature subset, with its chronological performance measured and reported before use.

---

## 8. Ambiguities / missing materials (explicit)

1. **`Freight_Rate_ML_Assessment.pdf` is referenced but missing** — searched repo, zip, and common user directories. All requirements in this solution derive from `docs/ASSESSMENT_README.md` + `score.py` + the engineering mandate.
2. **Scorer computes no accuracy metric** — Spotter scores offline; our reported MAE/RMSE/R² come from our own chronological validation.
3. **No prior-year data** → December seasonality is inherently uncertain; limitation to be stated in the report.
4. **Loom video** is a human deliverable, not reproducible here.
5. Hyphenated duplicate CSVs in `data/` appeared mid-audit (11:11 PM) before this session's copies (11:18 PM) — treated as user work, retained, verified identical.

---

## 9. Proposed implementation plan

The full phase-by-phase plan (Phases 1–7), target repository layout, and git tracking policy live in **[`IMPLEMENTATION_PLAN.md`](IMPLEMENTATION_PLAN.md)** — kept separate from this audit so this document remains a pure record of measured findings.

**Summary:** (1) preprocessing with negative-weight → NaN + indicators and fold-fitted imputation/encoding; (2) chronological validation — primary holdout train ≤ 2025-08-31 → 2025-09-01…10-31 plus rolling-origin folds, past-only fitting; (3) defensible feature set excluding `load_id`; (4) baselines + CatBoost + one alternative GBDT compared on identical folds → `reports/experiment_results.csv`; (5) separately validated December feature-compatible model; (6) template-preserving inference with full artifact assertions + `score.py`; (7) README, tests, and PDF/DOCX report embedding `candidate_december.png`.

**Risks already identified:** unseen cities in validation; narrower `market_index`/`quote_signal` ranges in validation; no prior-year December data; holiday-period shift with no overlap window; December feature gap; scorer's strict column-order contract.
