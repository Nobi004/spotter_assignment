"""Generate the Spotter assessment report as a DOCX file.

Embeds real, executed numbers from reports/ and the candidate_december.png
chart. Run from the repository root:

    .venv\Scripts\python.exe scripts/make_report.py
"""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
REPORTS = REPO / "reports"
OUT = REPO / "reports" / "Spotter_Freight_Rate_Report.docx"

NAVY = RGBColor(0x06, 0x4A, 0x56)
GREY = RGBColor(0x45, 0x5A, 0x60)


def heading(doc: Document, text: str, level: int = 1) -> None:
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.color.rgb = NAVY
    return h


def para(doc: Document, text: str, bold: bool = False, size: int = 11,
         italic: bool = False, color: RGBColor | None = None) -> None:
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold = bold
    r.italic = italic
    r.font.size = Pt(size)
    if color is not None:
        r.font.color.rgb = color
    return p


def bullets(doc: Document, items: list[str]) -> None:
    for item in items:
        doc.add_paragraph(item, style="List Bullet")


def table_from_df(doc: Document, df: pd.DataFrame, fmt: dict | None = None,
                  caption: str | None = None) -> None:
    if caption:
        para(doc, caption, bold=True, size=10, color=GREY)
    t = doc.add_table(rows=1 + len(df), cols=len(df.columns))
    t.style = "Light Grid Accent 1"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    # header
    for j, col in enumerate(df.columns):
        cell = t.cell(0, j)
        cell.text = str(col)
        for r in cell.paragraphs[0].runs:
            r.bold = True
            r.font.size = Pt(9)
            r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    # body
    for i in range(len(df)):
        for j, col in enumerate(df.columns):
            val = df.iloc[i, j]
            cell = t.cell(i + 1, j)
            if fmt and col in fmt:
                cell.text = fmt[col](val)
            elif isinstance(val, float):
                cell.text = f"{val:,.4f}"
            else:
                cell.text = str(val)
            for r in cell.paragraphs[0].runs:
                r.font.size = Pt(9)
    doc.add_paragraph()


def main() -> None:
    doc = Document()

    # Title
    title = doc.add_heading("Spotter ML Engineer Assessment — Freight Rate Prediction", level=0)
    for run in title.runs:
        run.font.color.rgb = NAVY
    para(doc, "ML Engineer take-home assessment: predict posted_rate for 12,000 validation loads "
              "and produce a December 2025 rate chart.", italic=True, color=GREY)
    doc.add_paragraph()

    # --- 1. Problem statement ---
    heading(doc, "1. Problem Statement", 1)
    para(doc, "The task is to predict the posted freight rate (posted_rate, in USD) for 12,000 "
              "validation loads dated 2025-11-01 through 2025-12-31, using 48,000 labeled training "
              "loads dated 2025-01-01 through 2025-10-31. The validation period is strictly later "
              "than the training period with zero overlap — a genuine forward-chaining scenario. "
              "In addition, a December chart must be produced from 31 fixed-shape inputs "
              "(Lexington → Fort Wayne, 360 miles, Dry Van, 32,000 lb; only the date varies), "
              "one row per day from 2025-12-01 to 2025-12-31.")
    para(doc, "The scorer (score.py, unmodified) enforces a strict contract: exactly "
              "load_id,predicted_rate columns, 12,000 rows, ID set TE-000001…TE-012000 in template "
              "order, all predictions finite and strictly positive. The December predictions must "
              "keep the original seven columns and column order, one row per December date, all "
              "fixed inputs unchanged, and all predicted_rate values positive.")

    # --- 2. Data audit summary ---
    heading(doc, "2. Data Audit Summary", 1)
    para(doc, "All findings below were measured by the Phase 0 audit scripts (scripts/audit/) and "
              "are documented in docs/DATA_AUDIT.md. No data was silently altered; originals are "
              "unmodified and byte-verified against the assessment source.")
    bullets(doc, [
        "Train: 48,000 rows, 2025-01-01 … 2025-10-31, columns: load_id, pickup, delivery, "
        "pickup_lat/lon, delivery_lat/lon, distance, equipment, weight, date, market_index, "
        "quote_signal, posted_rate.",
        "Validation: 12,000 rows, 2025-11-01 … 2025-12-31, same schema minus posted_rate.",
        "Distance correlates 0.9085 with posted_rate — the dominant price driver.",
        "log(posted_rate) has skew −0.49 (vs +1.90 raw), motivating log-target modeling.",
        "292 train / 145 validation rows have negative weights (sign errors) → set to NaN + "
        "weight_invalid flag, never abs() or dropped.",
        "300 train / 165 validation rows missing weight; 374 train / 249 validation missing "
        "market_index — missingness indicators preserved.",
        "8 validation-only cities unseen in train: Allentown, Charlotte, Chicago, Jackson, "
        "Knoxville, Laredo, Norfolk, San Diego → unseen-safe encoding required.",
        "load_id correlates 0.99998 with date → excluded as a feature (time-proxy identifier).",
        "December inputs lack pickup/delivery lat/lon, market_index, and quote_signal → a "
        "separate feature-compatible model is required.",
    ])

    # --- 3. Cleaning & preprocessing ---
    heading(doc, "3. Cleaning & Preprocessing", 1)
    para(doc, "Cleaning decisions (full justifications in docs/DECISIONS.md):")
    bullets(doc, [
        "Negative weights → NaN + weight_invalid boolean (never abs(), never dropped).",
        "Missingness indicators: weight_missing, market_index_missing.",
        "Fold-only imputation: medians learned on the training portion of each split only.",
        "Unseen categories → smoothed target encoding to the global target mean (never crash).",
        "load_id is never a feature.",
        "Strict date parsing (YYYY-MM-DD); loud schema failures on any contract violation.",
    ])
    para(doc, "Preprocessing uses FoldPreprocessor: per-fold median imputation of numerics + "
              "fold-fitted smoothed target encoding of categoricals (pickup, delivery, equipment). "
              "All learned state is fit inside each training fold only — no leakage from the "
              "holdout into preprocessing.")

    # --- 4. Temporal validation ---
    heading(doc, "4. Temporal Validation Methodology", 1)
    para(doc, "Four strictly chronological folds, expanding window, past-only fitting. Each fold "
              "gets a fresh model instance; imputers/encoders are fit on the fold's training "
              "window only.")
    splits_df = pd.DataFrame([
        {"fold": "primary", "train": "2025-01-01 … 2025-08-31", "val": "2025-09-01 … 2025-10-31",
         "n_train": 38477, "n_val": 9523, "note": "Mirrors the final Nov–Dec task (2-month forward)"},
        {"fold": "roll_1", "train": "2025-01-01 … 2025-05-31", "val": "2025-06-01 … 2025-07-31",
         "n_train": 24023, "n_val": 9695, "note": "Rolling-origin fold 1"},
        {"fold": "roll_2", "train": "2025-01-01 … 2025-06-30", "val": "2025-07-01 … 2025-08-31",
         "n_train": 28806, "n_val": 9671, "note": "Rolling-origin fold 2"},
        {"fold": "roll_3", "train": "2025-01-01 … 2025-07-31", "val": "2025-08-01 … 2025-09-30",
         "n_train": 33718, "n_val": 9429, "note": "Rolling-origin fold 3"},
    ])
    table_from_doc = table_from_df
    table_from_df(doc, splits_df, caption="Temporal validation splits (expanding window, past-only).")

    # --- 5. Model comparison ---
    heading(doc, "5. Model Comparison (Phase 4)", 1)
    para(doc, "All candidates evaluated on identical folds with identical features. Mean MAE is "
              "averaged across all four folds; selection uses mean MAE with per-fold values always "
              "reported alongside.")
    exp = pd.read_csv(REPORTS / "experiment_results.csv")
    summary = exp.pivot(index="model", columns="fold", values="mae")
    order = ["mean_baseline", "log_linear_baseline", "catboost_native",
             "lightgbm_native", "catboost_encoded"]
    summary = summary.reindex(order)[["primary", "roll_1", "roll_2", "roll_3"]]
    summary["mean_mae"] = summary.mean(axis=1)
    summary = summary.round(2)
    summary.columns = ["Primary MAE", "Roll 1 MAE", "Roll 2 MAE", "Roll 3 MAE", "Mean MAE"]
    table_from_df(doc, summary, caption="Mean MAE ($) by model × fold (raw dollar scale).")

    r2 = exp.pivot(index="model", columns="fold", values="r2").reindex(order)
    r2 = r2[["primary", "roll_1", "roll_2", "roll_3"]]
    r2["mean_r2"] = r2.mean(axis=1)
    r2 = r2.round(4)
    r2.columns = ["Primary R²", "Roll 1 R²", "Roll 2 R²", "Roll 3 R²", "Mean R²"]
    table_from_df(doc, r2, caption="R² by model × fold (raw dollar scale).")

    para(doc, "Selected model: catboost_native (CatBoost with native categorical columns, "
              "log-target fit). Mean MAE 142.39 across the four folds; primary-fold MAE 124.74, "
              "R² 0.8249. It beats the log-linear baseline (mean MAE 147.05) and all other "
              "candidates. Target-encoded CatBoost (catboost_encoded, mean MAE 218.28) confirms "
              "that native categorical handling adds real value over smoothed target encoding "
              "for the 64-level pickup/delivery markets.")

    # --- 6. Hyperparameter tuning ---
    heading(doc, "6. Hyperparameter Tuning", 1)
    para(doc, "A small pre-declared grid (8 configs × 2 models × 4 folds) was searched on the "
              "same temporal folds. Best configuration per model:")
    tune = pd.read_csv(REPORTS / "tuning_results.csv")
    tune_summary = tune.pivot_table(index=["model", "config"], columns="fold", values="mae",
                                    aggfunc="first")
    tune_summary["mean_mae"] = tune_summary.mean(axis=1)
    best_cat = tune_summary[tune_summary.index.get_level_values("model") == "catboost_native"].nsmallest(1, "mean_mae")
    best_lgb = tune_summary[tune_summary.index.get_level_values("model") == "lightgbm_native"].nsmallest(1, "mean_mae")
    para(doc, f"CatBoost best: {best_cat.index[0][1]} → mean MAE {best_cat['mean_mae'].iloc[0]:.2f}")
    para(doc, f"LightGBM best: {best_lgb.index[0][1]} → mean MAE {best_lgb['mean_mae'].iloc[0]:.2f}")
    para(doc, "Selected: CatBoost iterations=1000, learning_rate=0.05, depth=6, random_seed=42.")

    # --- 7. December model ---
    heading(doc, "7. December Chart Pipeline (Phase 5)", 1)
    para(doc, "The December inputs provide only pickup, delivery, distance, equipment, weight, "
              "date — no lat/lon, market_index, or quote_signal. The main model cannot score them. "
              "A separate model was trained on the DECEMBER_SET feature subset (date-derived "
              "features + distance + weight + categoricals), validated on the same four temporal "
              "folds using only common features.")
    dec = pd.read_csv(REPORTS / "december_model_results.csv")
    dec_summary = dec.pivot(index="model", columns="fold", values="mae")
    dec_summary = dec_summary.reindex(["main_catboost", "december_catboost"])[
        ["primary", "roll_1", "roll_2", "roll_3"]]
    dec_summary["mean_mae"] = dec_summary.mean(axis=1)
    dec_summary = dec_summary.round(2)
    dec_summary.columns = ["Primary MAE", "Roll 1 MAE", "Roll 2 MAE", "Roll 3 MAE", "Mean MAE"]
    table_from_df(doc, dec_summary, caption="December feature-set validation: main vs December columns.")
    gap = dec_summary.loc["december_catboost", "Mean MAE"] - dec_summary.loc["main_catboost", "Mean MAE"]
    pct = 100.0 * gap / dec_summary.loc["main_catboost", "Mean MAE"]
    para(doc, f"The December-schema cost is {gap:+.2f} MAE ({pct:+.1f}%) versus the main set — "
              f"the price of losing lat/lon, market_index, and quote_signal. The December model's "
              f"metrics remain defensible (primary-fold MAE 129.24, R² 0.8241), so it is used for "
              f"the December chart. All non-date inputs are fixed, so chart variation comes from "
              f"date-derived features only (day-of-week, day-of-year, month, cyclical encodings).")
    doc.add_picture(str(REPORTS / "candidate_december.png"), width=Inches(6.5))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    para(doc, "Figure 1: Candidate December 2025 predicted load rate (Lexington → Fort Wayne, "
              "360 mi, Dry Van, 32,000 lb; only date varies). Generated by score.py from real "
              "December model predictions.", italic=True, size=9, color=GREY)

    # --- 8. Final inference ---
    heading(doc, "8. Final Inference (Phase 6)", 1)
    para(doc, "The selected catboost_native model was retrained on all 48,000 training rows and "
              "used to predict all 12,000 validation loads. Predictions were written to "
              "validation_predictions.csv in template order (load_id,predicted_rate). The December "
              "model was retrained on all training data and used to fill predicted_rate in "
              "data/december_chart_inputs.csv.")
    para(doc, "Pre-flight asserts: 12,000 rows; exactly load_id,predicted_rate; ID set/order "
              "equality with the template; no nulls or duplicates; all finite; all > 0; no index "
              "column; no rounding. Both artifacts were validated by score.py without error.")
    para(doc, "scorer_results/candidate_december.png was generated by score.py from the real "
              "December predictions and copied to reports/candidate_december.png for this report.")

    # --- 9. Limitations ---
    heading(doc, "9. Limitations", 1)
    bullets(doc, [
        "No prior-year data exists, so December seasonality is estimated from intra-year "
        "patterns only; holiday-period shift is uncalibrated.",
        "8 validation-only cities are encoded via the unseen bucket (global target mean); their "
        "true lane economics are not observed in training.",
        "The December model loses lat/lon, market_index, and quote_signal (~13% MAE cost); its "
        "predictions rest on distance, weight, and date-derived features only.",
        "Hyperparameter selection optimizes the same temporal folds used for evaluation — "
        "mild selection optimism is disclosed (docs/DECISIONS.md D19); the final model is "
        "validated end-to-end on the untouched Nov–Dec validation file.",
        "The assessment PDF (Freight_Rate_ML_Assessment.pdf) referenced by the original README "
        "was not found in the materials; requirements were sourced from score.py, the assessment "
        "README, and the engineering mandate.",
    ])

    # --- 10. Reproducibility ---
    heading(doc, "10. Reproducibility", 1)
    bullets(doc, [
        "Install: python -m pip install -r requirements.txt",
        "Validate data: python scripts/validate_data.py",
        "Run tests: python -m pytest tests -q",
        "Full comparison: python scripts/compare_models.py",
        "Final inference: python scripts/run_inference.py",
        "Scorer + chart: python score.py --predictions validation_predictions.csv "
        "--december-predictions data/december_chart_inputs.csv",
        "All models use explicit random_seed=42; every fold fits a fresh instance; results are "
        "deterministic across runs.",
        "Fitted model artifacts (models/, *.joblib, *.cbm) and scorer output (scorer_results/) "
        "are gitignored as regenerable; everything needed to reproduce them is tracked.",
    ])

    doc.save(OUT)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
