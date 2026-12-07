"""Step 1 - load M5, choose stores and items, build one tidy daily table.

Item choice uses ONLY data from before the simulation window, so nothing about
the test period leaks into which items were picked.
"""
import numpy as np
import pandas as pd

import config as C


def load_sales() -> pd.DataFrame:
    sales = pd.read_csv(C.RAW / "sales_train_evaluation.csv")
    sales = sales[sales.store_id.isin(C.STORES)]
    keep = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]
    day_cols = [f"d_{i}" for i in range(C.HISTORY_START, C.LAST_DAY + 1)]
    long = sales[keep + day_cols].melt(id_vars=keep, var_name="d", value_name="units")
    long["day"] = long["d"].str[2:].astype(int)
    return long.drop(columns="d")


def load_calendar() -> pd.DataFrame:
    cal = pd.read_csv(C.RAW / "calendar.csv", parse_dates=["date"])
    cal = cal.sort_values("date").reset_index(drop=True)
    cal["day"] = cal.index + 1          # d_1 = 2011-01-29, one row per consecutive day
    cal["is_event"] = cal["event_name_1"].notna().astype(int)
    return cal[["day", "date", "wm_yr_wk", "wday", "month", "year", "is_event",
                "snap_CA", "snap_TX", "snap_WI"]]


def load_prices(items) -> pd.DataFrame:
    chunks = []
    for ch in pd.read_csv(C.RAW / "sell_prices.csv", chunksize=2_000_000):
        chunks.append(ch[ch.store_id.isin(C.STORES) & ch.item_id.isin(items)])
    return pd.concat(chunks)


def longest_zero_run(units: pd.Series) -> int:
    z = (units.values == 0).astype(int)
    best = cur = 0
    for v in z:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def choose_items(df: pd.DataFrame) -> pd.DataFrame:
    """Pick 10 stable basics and 10 strongly seasonal items, all high-volume in every store."""
    pre = df[df.day < C.SIM_START - C.VALID_DAYS]           # selection data ends before validation
    pre = pre[pre.day >= C.SIM_START - C.VALID_DAYS - 2 * 364]  # last two full years

    per_store = pre.groupby(["item_id", "store_id"]).units.mean().unstack()
    high_volume = per_store[(per_store >= C.MIN_DAILY_UNITS).all(axis=1)].index

    # Long runs of zero sales on a high-volume item mean it was off the shelf (outage or
    # delisting), so sales stop being a fair measure of demand. Keep only items that sold
    # continuously in every store before the simulation window.
    pre_all = df[(df.day < C.SIM_START) & (df.day >= C.SIM_START - C.VALID_DAYS - 2 * 364)]
    runs = (pre_all[pre_all.item_id.isin(high_volume)]
            .groupby(["item_id", "store_id"]).units.apply(longest_zero_run).unstack())
    continuous = runs[(runs < C.MAX_ZERO_RUN).all(axis=1)].index
    pre = pre[pre.item_id.isin(continuous)]
    per_store = per_store.loc[continuous]

    # Descriptive stats only; the segmentation step does the classifying.
    agg = pre.groupby(["item_id", "month"]).units.mean().unstack()
    season_idx = (agg.max(axis=1) - agg.min(axis=1)) / agg.mean(axis=1)
    stats = pd.DataFrame({
        "units_per_day_4_stores": per_store.sum(axis=1),
        "season_idx": season_idx,
        "longest_zero_run": runs.loc[continuous].max(axis=1),
    })
    stats["cat_id"] = pre.groupby("item_id").cat_id.first()
    stats["dept_id"] = pre.groupby("item_id").dept_id.first()
    return stats.sort_values("units_per_day_4_stores", ascending=False).head(C.N_ITEMS)


def main():
    print("Loading sales ...")
    df = load_sales()
    cal = load_calendar()
    df = df.merge(cal, on="day", how="left")
    chosen = choose_items(df)
    chosen.to_csv(C.TABLES / "chosen_items.csv")
    print(chosen.round(2).to_string())

    df = df[df.item_id.isin(chosen.index)].copy()
    df["snap"] = np.select(
        [df.state_id == "CA", df.state_id == "TX", df.state_id == "WI"],
        [df.snap_CA, df.snap_TX, df.snap_WI])
    df = df.drop(columns=["snap_CA", "snap_TX", "snap_WI"])

    prices = load_prices(chosen.index)
    df = df.merge(prices, on=["store_id", "item_id", "wm_yr_wk"], how="left")
    df["sell_price"] = df.groupby(["store_id", "item_id"]).sell_price.transform(
        lambda s: s.ffill().bfill())

    # Before an item launches in a store, M5 shows zeros with no price: drop those rows.
    df = df[df.sell_price.notna()]
    df["series"] = df.item_id + "__" + df.store_id
    df = df.sort_values(["series", "day"]).reset_index(drop=True)
    df.to_parquet(C.PROCESSED / "daily.parquet", index=False)
    print(f"Saved {df.series.nunique()} SKU-store series, {len(df):,} rows, "
          f"days {df.day.min()}-{df.day.max()} ({df.date.min().date()} to {df.date.max().date()})")


if __name__ == "__main__":
    main()
