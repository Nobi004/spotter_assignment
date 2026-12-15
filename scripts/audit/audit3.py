"""Phase 0 audit part 3: rate-per-mile, distance anomalies, feature availability for December."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[2] / "data"
train = pd.read_csv(BASE / "train_test.csv", parse_dates=["date"])
val = pd.read_csv(BASE / "validation.csv", parse_dates=["date"])

print("== rate per mile ==")
train["rpm"] = train["posted_rate"] / train["distance"]
print(train["rpm"].describe(percentiles=[0.001, 0.01, 0.5, 0.99, 0.999]).to_string())
print("\ntop 10 rpm rows:")
print(train.nlargest(10, "rpm")[["load_id","pickup","delivery","distance","equipment","weight","date","posted_rate","rpm"]].to_string(index=False))
print("\nbottom 10 rpm rows:")
print(train.nsmallest(10, "rpm")[["load_id","pickup","delivery","distance","equipment","weight","date","posted_rate","rpm"]].to_string(index=False))

print("\n== rpm by equipment x distance bucket ==")
train["dist_bin"] = pd.cut(train["distance"], [0,250,500,1000,1500,2000,2500,3500])
print(train.groupby(["equipment","dist_bin"], observed=True)["rpm"].agg(["count","mean","std","min","max"]).head(30).to_string())

def hav(lat1, lon1, lat2, lon2):
    R = 3958.8
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2-lat1); dl = np.radians(lon2-lon1)
    a = np.sin(dp/2)**2 + np.cos(p1)*np.cos(p2)*np.sin(dl/2)**2
    return 2*R*np.arcsin(np.sqrt(a))

train["hav"] = hav(train["pickup_lat"], train["pickup_lon"], train["delivery_lat"], train["delivery_lon"])
train["ratio"] = train["distance"] / train["hav"]
print("\n== distance/haversine ratio extremes (routing anomalies) ==")
print(train.nlargest(8, "ratio")[["load_id","pickup","delivery","distance","hav","ratio","posted_rate"]].to_string(index=False))
print("rows with ratio > 2:", (train["ratio"] > 2).sum())
print("rows with ratio > 1.5:", (train["ratio"] > 1.5).sum())

print("\n== December feature availability ==")
common = ["pickup","delivery","distance","equipment","weight","date"]
train_common = ["pickup","delivery","distance","equipment","weight","date"]
print("December columns only provide:", common)
print("Train columns NOT available for December: lat/lon, market_index, quote_signal")
# What would a common-feature model see? Lexington/Fort Wayne exist in train:
lf = train[(train["pickup"]=="Lexington") & (train["delivery"]=="Fort Wayne")]
print(f"\nLexington->Fort Wayne train rows: {len(lf)}")
if len(lf):
    print(lf[["distance","equipment","weight","date","market_index","quote_signal","posted_rate"]].describe(include='all').to_string())
lf2 = train[(train["pickup"]=="Lexington") | (train["delivery"]=="Fort Wayne")]
print("rows touching Lexington:", len(lf2))
# distances for that lane
print("distinct distances on LX->FW lane:", lf["distance"].nunique() if len(lf) else 0, "min/max:", (lf["distance"].min(), lf["distance"].max()) if len(lf) else None)

print("\n== distance distribution: does 360 fall inside train range for Lexington area? ==")
near = train[(train["distance"]>=300)&(train["distance"]<=420)]
print("train rows with distance 300-420:", len(near))

print("\n== does validation have quote_signal/market_index for all rows? (yes, with missing) ==")
print("val market_index missing:", val["market_index"].isna().sum(), "of", len(val))
print("val December rows market_index missing:", val[val["date"].dt.month==12]["market_index"].isna().sum())

print("\n== month-of-year coverage: any December 2024 or earlier data? ==")
print("train date min/max:", train["date"].min(), train["date"].max())
print("unique train dates:", train["date"].nunique(), "expected days Jan1-Oct31:", (pd.Timestamp("2025-10-31")-pd.Timestamp("2025-01-01")).days+1)

print("\n== target distribution shape for modeling decision ==")
print("posted_rate skew:", train["posted_rate"].skew(), "log skew:", np.log(train["posted_rate"]).skew())
print("posted_rate kurtosis:", train["posted_rate"].kurtosis(), "log kurtosis:", np.log(train["posted_rate"]).kurtosis())

# check if quote_signal/market_index could be derived from date (i.e., look-ahead)
print("\n== can market_index/quote_signal be predicted from date alone? (leakage probe) ==")
byd = train.groupby("date").agg(mi=("market_index","mean"), qs=("quote_signal","mean"))
print(byd.head())
print("autocorr mi lag1:", byd["mi"].autocorr(1))

# Is quote_signal perhaps derived from posted_rate (leakage)? test correlation within narrow distance bands
train["db"] = pd.qcut(train["distance"], 40)
within = train.groupby("db", observed=True).apply(
    lambda g: pd.Series({"corr_qs_rate": g["quote_signal"].corr(g["posted_rate"]) if len(g)>10 else np.nan,
                          "corr_mi_rate": g["market_index"].corr(g["posted_rate"]) if len(g)>10 else np.nan}),
    include_groups=False)
print("within-distance-band correlation of quote_signal with rate: mean=%.3f median=%.3f" % (within["corr_qs_rate"].mean(), within["corr_qs_rate"].median()))
print("within-distance-band correlation of market_index with rate: mean=%.3f median=%.3f" % (within["corr_mi_rate"].mean(), within["corr_mi_rate"].median()))

