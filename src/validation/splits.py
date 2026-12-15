"""Chronological (temporal) validation splits for the Spotter datasets.

Why this strategy approximates the final prediction scenario
-----------------------------------------------------------
The final task predicts ``posted_rate`` for loads dated **2025-11-01 ..
2025-12-31** using development data that ends **2025-10-31** — a two-month
forward horizon with zero overlap (audit §4). The primary split reproduces
exactly that shape:

    train 2025-01-01 .. 2025-08-31  →  validate 2025-09-01 .. 2025-10-31

i.e. fit on ~8 months of history, predict the next 2 months, same calendar
year, no future information anywhere in training. Rolling-origin folds
(2-month forward windows at earlier cut-offs) check that results are not an
artifact of one particular boundary. Limitations (no prior-year data,
holiday-period shift) are stated in ``docs/DATA_AUDIT.md`` §4/§8.

Invariants enforced by :meth:`TemporalSplit.apply`:

* training rows strictly precede the validation window
  (``train.date.max() < val.date.min()``),
* both windows are non-empty,
* split boundaries are ordered at construction time.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

# Expanding-window splits: (train_start, train_end, val_start, val_end).
# Primary = mirror of the final 2-month task; rolling = 2-month windows
# at earlier cut-offs (plan, IMPLEMENTATION_PLAN.md §2 Phase 2).
PRIMARY_SPLIT = ("2025-01-01", "2025-08-31", "2025-09-01", "2025-10-31")

ROLLING_SPLITS = [
    ("2025-01-01", "2025-05-31", "2025-06-01", "2025-07-31"),
    ("2025-01-01", "2025-06-30", "2025-07-01", "2025-08-31"),
    ("2025-01-01", "2025-07-31", "2025-08-01", "2025-09-30"),
]


@dataclass(frozen=True)
class TemporalSplit:
    """A strictly ordered train→validation time window pair."""

    name: str
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    val_start: pd.Timestamp
    val_end: pd.Timestamp

    def __post_init__(self) -> None:
        if not self.train_start <= self.train_end < self.val_start <= self.val_end:
            raise ValueError(
                f"split '{self.name}' boundaries are not strictly ordered: "
                f"train [{self.train_start.date()}..{self.train_end.date()}] "
                f"val [{self.val_start.date()}..{self.val_end.date()}]"
            )

    @classmethod
    def from_iso(cls, name: str, bounds: tuple[str, str, str, str]) -> "TemporalSplit":
        ts = [pd.Timestamp(b) for b in bounds]
        return cls(name, *ts)

    def apply(self, frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return (train, val) window slices with temporal invariants checked."""
        if "date" not in frame.columns:
            raise ValueError("frame must contain a 'date' column")
        train = frame[(frame["date"] >= self.train_start) & (frame["date"] <= self.train_end)]
        val = frame[(frame["date"] >= self.val_start) & (frame["date"] <= self.val_end)]
        if train.empty:
            raise ValueError(f"split '{self.name}': empty training window")
        if val.empty:
            raise ValueError(f"split '{self.name}': empty validation window")
        if train["date"].max() >= val["date"].min():
            raise ValueError(
                f"split '{self.name}' leaks future data: "
                f"train max {train['date'].max().date()} >= "
                f"val min {val['date'].min().date()}"
            )
        return train, val

    def describe(self) -> dict[str, object]:
        return {
            "fold": self.name,
            "train_start": str(self.train_start.date()),
            "train_end": str(self.train_end.date()),
            "val_start": str(self.val_start.date()),
            "val_end": str(self.val_end.date()),
        }


def make_splits(frame: pd.DataFrame) -> list[TemporalSplit]:
    """Primary split first, then rolling-origin splits (expanding window)."""
    splits = [TemporalSplit.from_iso("primary", PRIMARY_SPLIT)]
    for i, bounds in enumerate(ROLLING_SPLITS, start=1):
        splits.append(TemporalSplit.from_iso(f"roll_{i}", bounds))
    for split in splits:
        split.apply(frame)  # fail fast on empty windows / bad boundaries
    return splits
