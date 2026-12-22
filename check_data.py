#!/usr/bin/env python3
"""Quick data-quality report for the downloaded S&P 500 series."""
import pandas as pd, numpy as np

df = pd.read_csv("/home/xiaoping/Regime Aging and Tail Crashes/data/sp500_daily.csv",
                 parse_dates=["date"]).set_index("date").sort_index()
r = np.log(df["close"]).diff().dropna()
print("rows:", len(df), "| period:", df.index[0].date(), "->", df.index[-1].date())
print("returns:", len(r))
print("mean daily ret: %.6f | std daily: %.5f" % (r.mean(), r.std()))
print("skew: %.3f | excess kurtosis: %.2f" % (r.skew(), r.kurtosis()))
print("worst day: %.4f on %s" % (r.min(), r.idxmin().date()))
print("best  day: %.4f on %s" % (r.max(), r.idxmax().date()))
print("negatives: %d / %d" % ((r < 0).sum(), len(r)))
print("annualized vol: %.3f" % (r.std() * np.sqrt(252)))
