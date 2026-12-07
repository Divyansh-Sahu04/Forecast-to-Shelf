"""Step 2 - ABC/XYZ segmentation of the 80 SKU-store series.

ABC = how much revenue the series brings (importance).
XYZ = how predictable its weekly demand is (coefficient of variation).
Uses the 52 weeks before the simulation, so segments are known on day one.
"""
import numpy as np
import pandas as pd

import config as C

X_MAX_CV = 0.20   # steady weekly demand  -> "basics"
Y_MAX_CV = 0.35   # moderate swings; above this = volatile (Z)


def main():
    d = pd.read_parquet(C.PROCESSED / "daily.parquet")
    h = d[(d.day < C.SIM_START) & (d.day >= C.SIM_START - 364)].copy()
    h["revenue"] = h.units * h.sell_price
    h["week"] = (h.day - h.day.min()) // 7

    seg = h.groupby("series").agg(item_id=("item_id", "first"), store_id=("store_id", "first"),
                                  dept_id=("dept_id", "first"), revenue=("revenue", "sum"),
                                  units=("units", "sum"))
    weekly = h.groupby(["series", "week"]).units.sum().unstack()
    seg["weekly_cv"] = weekly.std(axis=1) / weekly.mean(axis=1)

    seg = seg.sort_values("revenue", ascending=False)
    seg["revenue_share_cum"] = seg.revenue.cumsum() / seg.revenue.sum()
    seg["abc"] = np.select([seg.revenue_share_cum <= 0.80, seg.revenue_share_cum <= 0.95],
                           ["A", "B"], "C")
    seg["xyz"] = np.select([seg.weekly_cv <= X_MAX_CV, seg.weekly_cv <= Y_MAX_CV], ["X", "Y"], "Z")
    seg["segment"] = seg.abc + seg.xyz
    seg["target_csl"] = seg.segment.map(C.SERVICE_LEVELS)
    seg.to_csv(C.TABLES / "segments.csv")

    matrix = pd.crosstab(seg.abc, seg.xyz, margins=True)
    rev = pd.crosstab(seg.abc, seg.xyz, values=seg.revenue, aggfunc="sum", normalize=True)
    print("Series per segment:\n", matrix, "\n\nRevenue share per segment:\n", (rev * 100).round(1))
    matrix.to_csv(C.TABLES / "segment_matrix.csv")


if __name__ == "__main__":
    main()
