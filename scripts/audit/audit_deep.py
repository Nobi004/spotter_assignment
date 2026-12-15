"""Phase 0 deeper audit: leakage, ordering, target extremes, December compatibility."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[2] / "data"
train = pd.read_csv(BASE / "train_test.csv", parse_dates=["date"])
val = pd.read_csv(BASE / "validation.csv", parse_dates=["date"])
dec = pd.read_csv(BASE / "december_chart_inputs.csv", parse_dates=["date"])

print("== ID vs date ordering ==")
print("train load_id sequential from:", train['load_id'].iloc[0], "to", train['load_id'].iloc[-1])
tr = train.copy()
tr['id_num'] = tr['load_id'].str.extract(r'(\d+)').astype(int)
print("train id_num monotonic increasing:", tr['id_num'].is_monotonic_increasing)
print("train id_num min/max:", tr['id_num'].min(), tr['id_num'].max())
# correlation between id and date
print("corr(id_num, date ordinal) train:", np.corrcoef(tr['id_num'], tr['date'].map(pd.Timestamp.toordinal))[0,1])
print("train sorted by date?", tr['date'].is_monotonic_increasing)
# date counts per month
print("\ntrain rows per month:")
print(tr.groupby(tr['date'].dt.to_period('M')).size().to_string())
print("\nvalidation rows per month:")
print(val.groupby(val['date'].dt.to_period('M')).size().to_string())

va = val.copy()
va['id_num'] = va['load_id'].str.extract(r'(\d+)').astype(int)
print("val id_num min/max:", va['id_num'].min(), va['id_num'].max())
print("corr(id_num, date ordinal) val:", np.corrcoef(va['id_num'], va['date'].map(pd.Timestamp.toordinal))[0,1])
print("val sorted by date?", va['date'].is_monotonic_increasing)

print("\n== correlations with target (Pearson) ==")
num = tr.select_dtypes(include=[np.number]).drop(columns=['id_num'])
print(num.corr(numeric_only=True)['posted_rate'].sort_values(ascending=False).to_string())

print("\n== target extremes ==")
q999 = tr['posted_rate'].quantile(0.999)
ext = tr[tr['posted_rate'] >= q999].sort_values('posted_rate', ascending=False)
print(f"rows >= p99.9 ({q999:.1f}): {len(ext)}")
print(ext[['load_id','pickup','delivery','distance','equipment','weight','date','market_index','quote_signal','posted_rate']].head(25).to_string(index=False))
print("\ntop-20 rate per distance bucket:")
tr['dist_bin'] = pd.cut(tr['distance'], [0,250,500,1000,1500,2000,2500,3500])
print(tr.groupby('dist_bin', observed=True)['posted_rate'].agg(['count','mean','max']).to_string())
print("\nrate by equipment:")
print(tr.groupby('equipment')['posted_rate'].agg(['count','mean','std','min','max']).to_string())

print("\n== negative / missing weight detail ==")
neg = tr[tr['weight'] < 0]
print(f"train negative weight rows: {len(neg)}; posted_rate describe for those:")
print(neg['posted_rate'].describe().to_string())
print("negative weight value distribution (top):")
print(neg['weight'].value_counts().head(10).to_string())
print("negative weights: are they exactly mirrored positive values?")
print("min/max of negative:", neg['weight'].min(), neg['weight'].max())
miss = tr[tr['weight'].isna()]
print(f"train missing-weight rows: {len(miss)}; posted_rate mean={miss['posted_rate'].mean():.1f} vs overall {tr['posted_rate'].mean():.1f}")
valneg = val[val['weight'] < 0]
print(f"val negative weight rows: {len(valneg)}; val missing-weight rows: {val['weight'].isna().sum()}")

print("\n== market_index missingness ==")
print("train market_index missing:", tr['market_index'].isna().sum())
print("corr of missingness with target: ", tr.loc[tr['market_index'].isna(),'posted_rate'].mean(), "vs", tr.loc[tr['market_index'].notna(),'posted_rate'].mean())
print("val market_index missing:", val['market_index'].isna().sum())
# does market_index vary only by date?
g = tr.dropna(subset=['market_index']).groupby('date')['market_index'].nunique()
print("dates with >1 distinct market_index:", (g > 1).sum(), "of", len(g))
g2 = tr.dropna(subset=['market_index']).groupby('date')['market_index'].agg(['min','max','mean','count'])
print(g2.tail(10).to_string())
print("market_index by month mean:")
print(tr.groupby(tr['date'].dt.to_period('M'))['market_index'].agg(['mean','count']).to_string())

print("\n== quote_signal per date ==")
g3 = tr.groupby('date')['quote_signal'].nunique()
print("dates with >1 distinct quote_signal:", (g3 > 1).sum(), "of", len(g3))

print("\n== geography: cities ==")
train_cities = set(tr['pickup']) | set(tr['delivery'])
val_cities = set(val['pickup']) | set(val['delivery'])
print("train cities:", len(train_cities), "val cities:", len(val_cities))
print("val-only cities:", sorted(val_cities - train_cities))
print("dec pickup/delivery in train:", dec['pickup'].unique()[0] in train_cities, dec['delivery'].unique()[0] in train_cities)
# lat/lon consistency: is city -> fixed lat/lon?
city_map = tr.groupby('pickup').agg(lat=('pickup_lat','nunique'), lon=('pickup_lon','nunique'))
print("cities with >1 lat:", (city_map['lat']>1).sum(), "with >1 lon:", (city_map['lon']>1).sum())
# lat/lon range for val-only cities
for c in sorted(val_cities - train_cities):
    sub = val[(val['pickup']==c) | (val['delivery']==c)]
    print(f"  {c}: rows={len(sub)} lat range=({sub['pickup_lat'].min() if (val['pickup']==c).any() else 'NA'})")
# new lat values in val
print("val pickup_lat values not in train:", sorted(set(val['pickup_lat']) - set(tr['pickup_lat'])))
print("val delivery_lat values not in train:", sorted(set(val['delivery_lat']) - set(tr['delivery_lat'])))

print("\n== distance vs haversine ==")
def hav(lat1, lon1, lat2, lon2):
    R = 3958.8
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2-lat1); dl = np.radians(lon2-lon1)
    a = np.sin(dp/2)**2 + np.cos(p1)*np.cos(p2)*np.sin(dl/2)**2
    return 2*R*np.arcsin(np.sqrt(a))
tr['hav'] = hav(tr['pickup_lat'], tr['pickup_lon'], tr['delivery_lat'], tr['delivery_lon'])
ratio = tr['distance'] / tr['hav'].replace(0, np.nan)
print(ratio.describe().to_string())
print("rows where distance < hav (impossible if direct):", (tr['distance'] < tr['hav'] - 1).sum())

print("\n== duplicates on business key (pickup,delivery,date,equipment,weight) ==")
key = ['pickup','delivery','date','equipment','weight']
print("train dup on key:", tr.duplicated(key).sum())
print("train dup excluding id/target:", tr.duplicated(['pickup','delivery','date','equipment','distance','weight','market_index','quote_signal']).sum())

print("\n== target vs quote_signal relation ==")
print("corr log(target) vs quote_signal:", np.corrcoef(np.log(tr['posted_rate']), tr['quote_signal'])[0,1])
# check if posted_rate ~ f(quote_signal) tightly (possible synthetic leak)
sub = tr.dropna(subset=['market_index'])
print("corr log(target) vs market_index:", np.corrcoef(np.log(sub['posted_rate']), sub['market_index'])[0,1])
print("sample rows:")
print(sub[['distance','equipment','weight','market_index','quote_signal','posted_rate']].head(15).to_string(index=False))

print("\n== val vs train temporal gap ==")
print("train max date:", tr['date'].max(), "val min date:", val['date'].min())
print("december dates subset of val december range:", set(dec['date']).issubset(set(val[val['date']>='2025-12-01']['date'])))
dec_rows_val = val[val['date'].dt.month==12]
print("val December rows:", len(dec_rows_val), "unique dates:", dec_rows_val['date'].nunique())

print("\n== missingness pattern (weight & market_index joint) ==")
print(pd.crosstab(tr['weight'].isna(), tr['market_index'].isna()))
print("val:")
print(pd.crosstab(val['weight'].isna(), val['market_index'].isna()))

print("\n== weight == +-47500 clamps? ==")
print("train weight == 47500:", (tr['weight']==47500).sum(), " == -47500:", (tr['weight']==-47500).sum())
print("val weight == 47500:", (val['weight']==47500).sum(), " == -47500:", (val['weight']==-47500).sum())

print("\n== target by month (drift check) ==")
print(tr.groupby(tr['date'].dt.to_period('M'))['posted_rate'].agg(['count','mean','std']).to_string())

