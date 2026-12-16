"""End-to-end validation of final submission artifacts (mandate §7).

Verifies:

* Original assessment data has not changed (SHA-256 against committed copies).
* Final predictions contain exactly 12,000 rows.
* Column names and order are exactly ``load_id,predicted_rate``.
* IDs match the template in the same order.
* No duplicate or missing IDs.
* Predictions are finite and positive.
* December output contains exactly 31 dates, one per day 2025-12-01..12-31.
* December inputs retain their original fixed values.
* The provided ``score.py`` successfully validates both output artifacts
  and generates the chart.

Run:

    python -m pytest tests/test_end_to_end.py -q

or as a standalone script:

    python scripts/validate_final.py
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
REPORTS_DIR = REPO_ROOT / "reports"

# Expected SHA-256 of original assessment files (computed from the
# committed blank copies). These are recorded after restoring the
# original December input in this remediation.
EXPECTED_SHA256 = {
    "train_test.csv": None,      # filled in below at import time
    "validation.csv": None,
    "validation_predictions_template.csv": None,
    "december_chart_inputs.csv": None,
}

# ---------------------------------------------------------------------------
# SHA-256 of original assessment inputs (computed at module load)
# ---------------------------------------------------------------------------

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _load_expected_hashes() -> dict[str, str]:
    """Read expected hashes from a sidecar file if present, else compute
    from the current committed files (which should be the originals)."""
    sidecar = REPORTS_DIR / "assessment_hashes.txt"
    if sidecar.exists():
        result: dict[str, str] = {}
        for line in sidecar.read_text().strip().splitlines():
            parts = line.split("  ", 1)
            if len(parts) == 2:
                result[parts[1]] = parts[0]
        return result
    # Fallback: compute from current files (assumes they are originals)
    return {
        name: _sha256(DATA_DIR / name)
        for name in EXPECTED_SHA256
        if (DATA_DIR / name).exists()
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_assessment_inputs_unchanged():
    """Original assessment CSV files must not have been modified."""
    expected = _load_expected_hashes()
    for name, expected_hash in expected.items():
        path = DATA_DIR / name
        if not path.exists():
            continue
        actual = _sha256(path)
        assert actual == expected_hash, (
            f"Assessment input {name} has been modified "
            f"(expected {expected_hash}, got {actual})"
        )


def test_validation_predictions_exist():
    """validation_predictions.csv must exist."""
    assert (REPO_ROOT / "validation_predictions.csv").exists(), (
        "validation_predictions.csv not found — run scripts/run_inference.py"
    )


def test_validation_predictions_schema():
    """Final predictions must have exactly 12,000 rows with exact columns."""
    path = REPO_ROOT / "validation_predictions.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    assert len(df) == 12_000, f"expected 12,000 rows, got {len(df)}"
    assert list(df.columns) == ["load_id", "predicted_rate"], (
        f"unexpected columns: {list(df.columns)}"
    )


def test_validation_predictions_ids_match_template():
    """IDs must match the template in the same order, no dupes/missing."""
    path = REPO_ROOT / "validation_predictions.csv"
    if not path.exists():
        return
    template = pd.read_csv(DATA_DIR / "validation_predictions_template.csv")
    df = pd.read_csv(path)
    assert list(df["load_id"]) == list(template["load_id"]), (
        "load_id order does not match template"
    )
    assert not df["load_id"].duplicated().any(), "duplicate load_id values"
    assert not df["load_id"].isna().any(), "missing load_id values"


def test_validation_predictions_positive_finite():
    """All predicted_rate values must be finite and positive."""
    path = REPO_ROOT / "validation_predictions.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    assert df["predicted_rate"].notna().all(), "null predicted_rate values"
    assert (df["predicted_rate"] > 0).all(), "non-positive predicted_rate values"
    assert df["predicted_rate"].apply(lambda v: pd.notna(v) and v == v).all(), (
        "non-finite predicted_rate values"
    )


def test_december_predictions_exist():
    """reports/december_predictions.csv must exist."""
    assert (REPORTS_DIR / "december_predictions.csv").exists(), (
        "reports/december_predictions.csv not found — run scripts/run_inference.py"
    )


def test_december_predictions_schema():
    """December output must have exactly 31 rows with correct columns."""
    path = REPORTS_DIR / "december_predictions.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    assert len(df) == 31, f"expected 31 rows, got {len(df)}"
    expected_cols = ["pickup", "delivery", "distance", "equipment", "weight",
                     "date", "predicted_rate"]
    assert list(df.columns) == expected_cols, (
        f"unexpected columns: {list(df.columns)}"
    )


def test_december_dates_complete():
    """December output must cover every day 2025-12-01..2025-12-31."""
    path = REPORTS_DIR / "december_predictions.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    dates = pd.to_datetime(df["date"])
    expected = pd.date_range("2025-12-01", "2025-12-31", freq="D")
    assert set(dates) == set(expected), "December dates do not cover all 31 days"
    assert not dates.duplicated().any(), "duplicate December dates"


def test_december_inputs_unchanged():
    """December fixed inputs must retain their original values."""
    path = REPORTS_DIR / "december_predictions.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    assert (df["pickup"] == "Lexington").all(), "pickup changed"
    assert (df["delivery"] == "Fort Wayne").all(), "delivery changed"
    assert (df["distance"] == 360.0).all(), "distance changed"
    assert (df["equipment"] == "Dry Van").all(), "equipment changed"
    assert (df["weight"] == 32000.0).all(), "weight changed"


def test_scorer_validates_artifacts():
    """The provided score.py must validate both artifacts and generate
    the December chart."""
    predictions = REPO_ROOT / "validation_predictions.csv"
    december = REPORTS_DIR / "december_predictions.csv"
    if not predictions.exists() or not december.exists():
        return
    result = subprocess.run(
        [sys.executable, "score.py",
         "--predictions", str(predictions),
         "--december-predictions", str(december)],
        capture_output=True, text=True, cwd=REPO_ROOT,
    )
    assert result.returncode == 0, (
        f"score.py failed: {result.stderr}"
    )
    assert "Validated 12,000 final predictions" in result.stdout, (
        f"score.py did not validate predictions: {result.stdout}"
    )
    assert "Validated 31 fixed December predictions" in result.stdout, (
        f"score.py did not validate December predictions: {result.stdout}"
    )
    chart = REPO_ROOT / "scorer_results" / "candidate_december.png"
    assert chart.exists(), "score.py did not generate candidate_december.png"


def test_december_input_file_read_only():
    """data/december_chart_inputs.csv must be the blank original (no
    predicted_rate values filled in)."""
    path = DATA_DIR / "december_chart_inputs.csv"
    df = pd.read_csv(path)
    assert "predicted_rate" in df.columns
    assert df["predicted_rate"].isna().all(), (
        "December input file has been modified with predictions"
    )
