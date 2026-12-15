"""Phase 0: repository & dataset audit. Read-only inspection of assessment CSVs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[2] / "data"

FILES = {
    "train": BASE / "train_test.csv",
    "validation": BASE / "validation.csv",
    "template": BASE / "validation_predictions_template.csv",
    "december": BASE / "december_chart_inputs.csv",
}


def describe(name: str, df: pd.DataFrame) -> None:
    print("=" * 80)
    print(f"[{name}] shape={df.shape}")
    print(f"columns={list(df.columns)}")
    print(f"dtypes:\n{df.dtypes.to_string()}")
    print(f"missing per column:\n{df.isna().sum().to_string()}")
    dup_rows = df.duplicated().sum()
    print(f"duplicate full rows: {dup_rows}")
    for col in df.columns:
        s = df[col]
        nuniq = s.nunique(dropna=True)
        print(f"  col={col!r} nunique={nuniq}")
        if nuniq <= 25:
            print(f"    value_counts: {s.value_counts(dropna=False).head(30).to_dict()}")
    num = df.select_dtypes(include=[np.number])
    if not num.empty:
        print("numeric describe:")
        print(num.describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).T.to_string())
    for col in df.columns:
        if df[col].dtype == object:
            lens = df[col].astype(str).str.len()
            print(f"  str len {col}: min={lens.min()} max={lens.max()}")


def main() -> None:
    frames = {}
    for name, path in FILES.items():
        print("#" * 80)
        print(f"FILE: {path}  exists={path.is_file()}  bytes={path.stat().st_size if path.is_file() else 'NA'}")
        df = pd.read_csv(path)
        frames[name] = df
        describe(name, df)

    train, val, tmpl, dec = frames["train"], frames["validation"], frames["template"], frames["december"]

    print("=" * 80)
    print("SCHEMA COMPARISON")
    print(f"train cols      : {list(train.columns)}")
    print(f"validation cols : {list(val.columns)}")
    print(f"template cols   : {list(tmpl.columns)}")
    print(f"december cols   : {list(dec.columns)}")
    print(f"train == validation cols: {list(train.columns) == list(val.columns)}")
    print(f"val minus train: {set(val.columns) - set(train.columns)}")
    print(f"train minus val: {set(train.columns) - set(val.columns)}")

    print("=" * 80)
    print("ID CHECKS")
    print(f"train load_id unique: {train['load_id'].is_unique if 'load_id' in train else 'NO load_id col'}")
    print(f"val load_id unique: {val['load_id'].is_unique}")
    print(f"template load_id unique: {tmpl['load_id'].is_unique}")
    print(f"val ids == template ids (set): {set(val['load_id']) == set(tmpl['load_id'])}")
    print(f"val ids in template same order: {(val['load_id'].values == tmpl['load_id'].values).all()}")
    print(f"template head:\n{tmpl.head(10).to_string()}")
    print(f"template id range: {tmpl['load_id'].iloc[0]} .. {tmpl['load_id'].iloc[-1]}")
    print(f"template predicted_rate nulls: {tmpl['predicted_rate'].isna().sum()}")

    # ID pattern check against scorer expectation TE-000001..TE-012000
    expected = {f"TE-{i:06d}" for i in range(1, 12001)}
    got = set(val["load_id"].astype(str))
    print(f"val ids match scorer expected set: {got == expected}; missing={len(expected - got)}, extra={len(got - expected)}")

    # Date ranges
    print("=" * 80)
    print("DATE RANGES")
    for name, df in frames.items():
        for col in df.columns:
            if "date" in col.lower() or col.lower() in ("pickup_date", "delivery_date", "created_at"):
                d = pd.to_datetime(df[col], errors="coerce")
                print(f"{name}.{col}: min={d.min()} max={d.max()} nulls={d.isna().sum()} nunique={d.nunique()}")

    # Target distribution
    print("=" * 80)
    print("TARGET (train)")
    if "posted_rate" in train.columns:
        t = train["posted_rate"]
        print(t.describe(percentiles=[0.001, 0.01, 0.05, 0.95, 0.99, 0.999]).to_string())
        print(f"negatives: {(t < 0).sum()}  zeros: {(t == 0).sum()}  non-finite: {(~np.isfinite(t)).sum()}")
        print(f"skew={t.skew():.3f} kurtosis={t.kurtosis():.3f}")

    # Weight checks
    print("=" * 80)
    print("WEIGHT CHECKS")
    for name, df in frames.items():
        if "weight" in df.columns:
            w = pd.to_numeric(df["weight"], errors="coerce")
            print(f"{name}: negatives={(w < 0).sum()} zeros={(w == 0).sum()} nulls={w.isna().sum()} min={w.min()} max={w.max()}")

    # categorical overlap
    print("=" * 80)
    print("CATEGORICAL OVERLAP (train vs validation vs december)")
    cat_cols = [c for c in train.columns if train[c].dtype == object and c != "load_id"]
    for c in cat_cols:
        if c in val.columns:
            tr, va = set(train[c].dropna()), set(val[c].dropna())
            print(f"{c}: train={len(tr)} val={len(va)} val_unseen={len(va - tr)} train_unseen={len(tr - va)}")
    # December specifics
    print("=" * 80)
    print("DECEMBER INPUTS")
    print(dec.to_string())

    # numeric columns overlap
    print("=" * 80)
    print("NUMERIC COLUMN RANGES: train vs validation")
    for c in train.select_dtypes(include=[np.number]).columns:
        if c in val.columns and c != "load_id":
            print(f"{c}: train[{train[c].min()}, {train[c].max()}] val[{val[c].min()}, {val[c].max()}]")


if __name__ == "__main__":
    main()

