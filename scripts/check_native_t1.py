"""
Print native T1 late height and late slope, 
by position (own check).
"""

import sys

import pandas as pd



f0 = pd.read_csv(sys.argv[1])
t1 = f0[f0["tone"] == "T1"].copy()
print("tone_code examples:", t1["tone_code"].unique()[:10])

# single-syllable words have no "+" in tone_code
mono = ~t1["tone_code"].astype(str).str.contains("+", regex=False)
t1["place"] = t1["position"].astype(str)
t1.loc[mono, "place"] = "mono"

# late height: mean of points 6-10, st re ref_hz (Xu & Wang, 2001: target is reached late)
t1["late_high_st"] = t1[[f"st_{k}" for k in range(6, 11)]].mean(axis=1)

# late slope: point 10 minus point 6 (own choice); negative = falling
t1["late_slope_st"] = t1["st_10"] - t1["st_6"]

cols = ["late_high_st", "late_slope_st"]
print(t1.groupby("place")[cols].agg(["count", "mean", "std", "min"]).round(1))
print()
print(t1.groupby(["tone_code", "position"])[cols].mean().round(1))
