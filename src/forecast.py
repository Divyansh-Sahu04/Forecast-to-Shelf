"""Step 3 - forecast the quantity a store orders against: demand over the next 10 days.

On every ordering day t the store needs demand for t .. t+9 (7-day review + 3-day lead time).
This model predicts that 10-day total directly, using only what the store knows on day t:

  recent sales     averages over the last 7 / 14 / 28 / 56 / 91 days, volatility, trend
  last year        sales in the same 10-day window 52 weeks earlier, and year-on-year growth
  the coming days  number of weekend days, event days and SNAP days in the window,
                   and the PLANNED shelf price vs the recent price (promotions are planned ahead)
  identity         store, item, department, month

Benchmarks, built from exactly the same information:
  ma28     10 x the trailing 28-day average  (what a store's rule of thumb is built on)
  snaive   sales on the same ten weekdays two weeks earlier

Outputs
  window_forecasts.parquet  one row per series x ordering day (validation + simulation)
  forecast_error.csv        per-series std of 10-day forecast error, measured BEFORE the
                            simulation, which sizes safety stock
  accuracy.csv              WAPE and bias of each forecaster on the weekly ordering days
"""
import lightgbm as lgb
import numpy as np
import pandas as pd

import config as C

P = C.PROTECTION
FEATURES = ["store_id", "item_id", "dept_id", "month", "start_wday",
            "m7", "m14", "m28", "m56", "m91", "sd28", "trend_7_28", "trend_28_91",
            "ly_window", "ly_growth", "n_weekend", "n_event", "n_snap",
            "price_now", "price_vs_recent", "price_rel"]
CATS = ["store_id", "item_id", "dept_id"]


def build_origins(d: pd.DataFrame) -> pd.DataFrame:
    """One row per series and possible ordering day t, all features as known on day t."""
    d = d.sort_values(["series", "day"]).copy()
    out = []
    for s, g in d.groupby("series", sort=False):
        g = g.reset_index(drop=True)
        u = g.units
        past = u.shift(1)                                   # sales up to t-1 only
        f = pd.DataFrame({"series": s, "day": g.day, "date": g.date})
        for k in (7, 14, 28, 56, 91):
            f[f"m{k}"] = past.rolling(k).mean()
        f["sd28"] = past.rolling(28).std()
        f["trend_7_28"] = f.m7 / (f.m28 + 0.1)
        f["trend_28_91"] = f.m28 / (f.m91 + 0.1)
        fwd = lambda x: x[::-1].rolling(P).sum()[::-1]      # sum over t .. t+9
        # Same window one year (52 weeks) earlier, and growth vs a year ago.
        f["ly_window"] = fwd(u).shift(364)
        f["ly_growth"] = f.m28 / (past.rolling(28).mean().shift(364) + 0.1)
        wknd = g.wday.isin([1, 2]).astype(int)                # M5: wday 1 = Saturday, 2 = Sunday
        f["n_weekend"] = fwd(wknd)
        f["n_event"] = fwd(g.is_event)
        f["n_snap"] = fwd(g.snap)
        planned = g.sell_price[::-1].rolling(P).mean()[::-1]  # planned shelf price in the window
        f["price_now"] = planned
        f["price_vs_recent"] = planned / g.sell_price.shift(1).rolling(28).mean()
        f["price_rel"] = planned / g.sell_price.mean()
        f["start_wday"] = g.wday
        f["month"] = g.month
        f["target"] = fwd(u)                                  # demand over t .. t+9
        f["store_id"], f["item_id"], f["dept_id"] = g.store_id[0], g.item_id[0], g.dept_id[0]
        out.append(f)
    o = pd.concat(out, ignore_index=True)
    for c in CATS:
        o[c] = o[c].astype("category")
    o["ma28"] = o.m28 * P
    o["snaive"] = (d.groupby("series").units.shift(14)          # t-14 .. t-5
                   .groupby(d.series).transform(lambda x: x[::-1].rolling(P).sum()[::-1])
                   .values)
    return o


def fit(train, valid=None, rounds=None):
    params = dict(objective="tweedie", tweedie_variance_power=1.2, learning_rate=0.03,
                  num_leaves=31, min_data_in_leaf=100, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                  seed=C.SEED, verbose=-1)
    dtr = lgb.Dataset(train[FEATURES], train.target, categorical_feature=CATS)
    if valid is not None:
        dva = lgb.Dataset(valid[FEATURES], valid.target, categorical_feature=CATS)
        return lgb.train(params, dtr, 3000, valid_sets=[dva],
                         callbacks=[lgb.early_stopping(100, verbose=False)])
    return lgb.train(params, dtr, rounds)


def main():
    d = pd.read_parquet(C.PROCESSED / "daily.parquet")
    o = build_origins(d)
    o = o[o.day >= C.HISTORY_START + 364 + 28].dropna(subset=["ly_growth", "m91"])

    valid_start = C.SIM_START - C.VALID_DAYS
    # A training row's target reaches 9 days ahead, so stop training origins 10 days early.
    train = o[o.day <= valid_start - P]
    valid = o[(o.day >= valid_start) & (o.day <= C.SIM_START - P)]
    sim = o[(o.day >= C.SIM_START) & (o.day <= C.LAST_DAY)].copy()

    m_valid = fit(train, valid)
    best = m_valid.best_iteration
    valid = valid.assign(lgbm=np.clip(m_valid.predict(valid[FEATURES], num_iteration=best), 0, None))

    m_final = fit(o[o.day <= C.SIM_START - P], rounds=best)
    sim["lgbm"] = np.clip(m_final.predict(sim[FEATURES]), 0, None)

    # Safety stock inputs: forecast error each method showed BEFORE the simulation.
    err = pd.DataFrame({
        f"sigma10_{k}": (valid.target - valid[k]).groupby(valid.series.astype(str)).std()
        for k in ("ma28", "lgbm")})
    err.index.name = "series"
    err.to_csv(C.TABLES / "forecast_error.csv")

    keep = ["series", "day", "date", "target", "ma28", "snaive", "lgbm"]
    pd.concat([valid[keep].assign(window="valid"), sim[keep].assign(window="sim")]) \
      .to_parquet(C.PROCESSED / "window_forecasts.parquet", index=False)

    # Accuracy on the weekly ordering days of the simulation (complete windows only).
    od = sim[((sim.day - C.SIM_START) % C.REVIEW_PERIOD == 0) & sim.target.notna()]
    rows = []
    for k in ("ma28", "snaive", "lgbm"):
        e = od.target - od[k]
        rows.append({"forecaster": k, "WAPE_10day": e.abs().sum() / od.target.sum(),
                     "bias_pct": -e.sum() / od.target.sum() * 100})
    acc = pd.DataFrame(rows).set_index("forecaster")
    acc.to_csv(C.TABLES / "accuracy.csv")
    vb = {k: (valid.target - valid[k]).abs().sum() / valid.target.sum() for k in ("ma28", "lgbm")}
    print(f"rounds {best} | validation WAPE  lgbm {vb['lgbm']:.3f}  ma28 {vb['ma28']:.3f}")
    print("Simulation accuracy on weekly ordering days:\n", acc.round(3))

    imp = pd.Series(m_final.feature_importance("gain"), index=FEATURES)
    imp = (imp / imp.sum()).sort_values(ascending=False).rename("gain_share")
    imp.to_csv(C.TABLES / "feature_importance.csv")
    print("Top features:\n", imp.head(8).round(3))


if __name__ == "__main__":
    main()
