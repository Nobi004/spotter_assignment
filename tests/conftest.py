"""Shared fixtures: repo paths + a synthetic frame exercising every schema edge."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATA_DIR = ROOT / "data"


@pytest.fixture()
def synth_train() -> pd.DataFrame:
    """Small but schema-complete development frame (6 rows).

    Includes one negative weight, one missing weight, one missing
    market_index, and a valid target — covering the audit's data-quality
    cases in miniature.
    """
    return pd.DataFrame(
        {
            "load_id": [f"TR-{i:06d}" for i in range(1, 7)],
            "pickup": ["Lexington", "Atlanta", "Phoenix", "Reno", "Boston", "Tulsa"],
            "delivery": ["Fort Wayne", "Nashville", "Charleston", "Hartford", "Buffalo", "Houston"],
            "pickup_lat": [38.04, 33.75, 33.45, 39.53, 42.36, 36.15],
            "pickup_lon": [-84.50, -84.39, -112.07, -119.81, -71.06, -95.99],
            "delivery_lat": [41.08, 36.16, 32.78, 41.76, 42.89, 29.76],
            "delivery_lon": [-85.14, -86.78, -79.94, -72.67, -78.88, -95.36],
            "distance": [360.0, 213.5, 1850.0, 2894.3, 239.6, 747.0],
            "equipment": ["Dry Van", "Reefer", "Dry Van", "Dry Van", "Flatbed", "Reefer"],
            "weight": [32000.0, -47500.0, np.nan, 26000.0, 18000.0, 41000.0],
            "date": ["2025-01-05", "2025-03-12", "2025-05-20", "2025-06-30", "2025-08-15", "2025-10-01"],
            "market_index": [1.01, np.nan, 1.22, 0.95, 0.88, 1.10],
            "quote_signal": [2.01, 1.87, 2.33, 1.72, 2.45, 1.95],
            "posted_rate": [856.59, 645.41, 3522.92, 969.83, 599.74, 1704.12],
        }
    )


@pytest.fixture()
def synth_validation(synth_train: pd.DataFrame) -> pd.DataFrame:
    """Same schema minus the target; one unseen pickup city."""
    frame = synth_train.drop(columns=["posted_rate"]).copy()
    frame["load_id"] = [f"TE-{i:06d}" for i in range(1, 7)]
    frame.loc[0, "pickup"] = "Allentown"  # unseen in training data
    return frame
