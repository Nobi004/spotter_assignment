"""Load and validate every assessment dataset; print a summary.

Usage (from the repository root):

    python scripts/validate_data.py

Exit code 0 = all schema/quality contracts pass; non-zero = a contract was
violated (message on stderr).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.loaders import load_all  # noqa: E402
from src.features.cleaning import clean_frame  # noqa: E402


def main() -> int:
    frames = load_all()
    train = clean_frame(frames["train"])
    validation = clean_frame(frames["validation"])

    print("All assessment datasets passed schema + quality validation.\n")
    for name, frame in frames.items():
        span = ""
        if "date" in frame.columns:
            span = f"  dates {frame['date'].min().date()} .. {frame['date'].max().date()}"
        print(f"  {name:<11} {frame.shape[0]:>6,} rows x {frame.shape[1]:>2} cols{span}")

    print("\nCleaning summary (train / validation):")
    for label, frame in (("train", train), ("validation", validation)):
        print(
            f"  {label:<11} weight_invalid={int(frame['weight_invalid'].sum()):>4}"
            f"  weight_missing={int(frame['weight_missing'].sum()):>4}"
            f"  market_index_missing={int(frame['market_index_missing'].sum()):>4}"
        )

    print("\nTarget (train): min=%.2f  mean=%.2f  max=%.2f" % (
        train["posted_rate"].min(),
        train["posted_rate"].mean(),
        train["posted_rate"].max(),
    ))
    return 0


if __name__ == "__main__":
    sys.exit(main())
