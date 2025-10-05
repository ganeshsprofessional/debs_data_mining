#!/usr/bin/env python3
"""
preprocess_debs.py
Input: CSV with no header (ts,index,mf01,mf02,mf03,pc13,...)
Outputs:
 - debs_agg_numeric.csv  (1s aggregated numeric features)
 - debs_agg_nominal.csv  (same, but numeric values binned into Low/Med/High and booleans as strings)
Usage:
 python3 preprocess_debs.py debs_sample.csv
"""

import sys
import pandas as pd
import numpy as np

if len(sys.argv) < 2:
    print("Usage: python3 preprocess_debs.py debs_sample.csv")
    sys.exit(1)

input_csv = sys.argv[1]

# COLUMN INDICES (0-based) chosen for demo (change if your file differs)
# 0: ts, 1: index, 2: mf01, 3: mf02, 4: mf03, 5: pc13, 8: pc25, 11: res, 12-17: bm05..bm10
usecols = [0,1,2,3,4,5,8,11,12,13,14,15,16,17]
colnames = ['ts','index','mf01','mf02','mf03','pc13','pc25','res','bm05','bm06','bm07','bm08','bm09','bm10']

print("Reading", input_csv, " (this may take a while for large samples)...")
df = pd.read_csv(input_csv, header=None, usecols=usecols, names=colnames, dtype=str)

# Convert numeric columns to numeric dtype (coerce errors => NaN)
num_cols = ['mf01','mf02','mf03','pc13','pc25','res']
for c in num_cols:
    df[c] = pd.to_numeric(df[c].str.strip(), errors='coerce')

# Convert boolean columns (strings like '0'/'1') to ints
bool_cols = ['bm05','bm06','bm07','bm08','bm09','bm10']
for c in bool_cols:
    df[c] = pd.to_numeric(df[c].str.strip(), errors='coerce').fillna(0).astype(int)

# Parse timestamp and sort
df['ts'] = pd.to_datetime(df['ts'], errors='coerce')
df = df.dropna(subset=['ts'])
df = df.sort_values('ts')

# Resample/aggregate to 1-second windows
agg_dict = {c:'mean' for c in num_cols}
agg_dict.update({c:'max' for c in bool_cols})   # for booleans: if any true in window => 1
print("Aggregating to 1-second windows...")
df_agg = df.set_index('ts').resample('1S').agg(agg_dict)

# drop windows with no data
df_agg = df_agg.dropna(how='any')

# Save numeric file (for clustering / classification)
df_agg.to_csv('debs_agg_numeric.csv')
print("Wrote debs_agg_numeric.csv (rows: {})".format(len(df_agg)))

# Create nominal (binned) version for association rules
df_nom = df_agg.copy()

# Bin numeric columns into 3 quantile bins Low/Med/High. If qcut fails (too many identical values),
# fallback to equal-width cut.
labels = ['Low','Med','High']
for c in num_cols:
    try:
        df_nom[c + '_bin'] = pd.qcut(df_nom[c], q=3, labels=labels, duplicates='drop')
    except Exception:
        df_nom[c + '_bin'] = pd.cut(df_nom[c], bins=3, labels=labels)

# Keep only the binned columns + boolean columns as strings (so WEKA treats them as nominal)
out_cols = [c + '_bin' for c in num_cols] + bool_cols
out = df_nom[out_cols].copy()
for c in bool_cols:
    out[c] = out[c].astype(int).astype(str)

# Save nominal CSV
out.to_csv('debs_agg_nominal.csv', index=True)
print("Wrote debs_agg_nominal.csv (rows: {})".format(len(out)))
print("Done. Files created: debs_agg_numeric.csv, debs_agg_nominal.csv")
