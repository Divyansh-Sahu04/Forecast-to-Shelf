"""Step 4 - replay 26 weeks of real demand through competing replenishment policies.

Mechanics (same for every policy)
  * each store reviews every SKU once a week and orders; the order lands 3 days later
  * a day's demand is that day's actual M5 sales; demand that finds an empty shelf is lost
  * every policy starts with a full shelf at its own target level and nothing in transit

Policies
  current      min/max in weeks of cover from the trailing 4-week average, same for every SKU
               (reorder below 1.5 weeks, order back up to 2.5 weeks)
  ma28_err     order-up-to S = 10-day forecast + z* x measured forecast error, where z* is the
               cost-optimal service level (newsvendor critical ratio); forecast = the same
               trailing average the current rule uses               -> "fix the rule"
  lgbm_err     the same rule with the LightGBM 10-day forecast      -> "fix rule + forecast"
  lgbm_abcxyz  lgbm_err but with the textbook ABC/XYZ service-level matrix instead of z*
               (tested alternative)
  lgbm_eoq     lgbm_err, but small orders are batched: reorder below s, order up to s + EOQ
               (only used in the order-handling-cost sensitivity)

Comparisons
  frontier       each policy across a range of settings: fill rate for each inventory level
  decomposition  inventory each policy needs to match today's fill rate, read off the
                 frontiers, separating the value of the rule from the value of the forecast
  cost           lost margin + holding cost + order handling, for several per-line costs
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

import config as C
from prepare_data import longest_zero_run

SIM_OUTAGE_RUN = 14   # a 2-week zero streak inside the test window = outage; series excluded


def load_inputs():
    d = pd.read_parquet(C.PROCESSED / "daily.parquet")
    wf = pd.read_parquet(C.PROCESSED / "window_forecasts.parquet")
    seg = pd.read_csv(C.TABLES / "segments.csv", index_col="series")
    err = pd.read_csv(C.TABLES / "forecast_error.csv", index_col="series")

    runs = d[d.day >= C.SIM_START].groupby("series").units.apply(longest_zero_run)
    excluded = runs[runs >= SIM_OUTAGE_RUN]
    series = sorted(set(seg.index) - set(excluded.index))

    first = C.SIM_START - C.CURRENT_RULE_LOOKBACK      # history for the trailing average
    days = np.arange(first, C.LAST_DAY + 1)
    h = d[d.series.isin(series) & (d.day >= first)]
    units = h.pivot(index="series", columns="day", values="units").loc[series, days].to_numpy()
    price = h.pivot(index="series", columns="day", values="sell_price").loc[series, days].to_numpy()

    w = wf[(wf.window == "sim") & wf.series.isin(series)]
    sim_days = np.arange(C.SIM_START, C.LAST_DAY + 1)
    # On the last ordering day the model's 10-day window runs past the data; carry the
    # previous day's forecast forward there (the trailing average is always defined).
    fc = {k: w.pivot(index="series", columns="day", values=k).reindex(index=series, columns=sim_days)
                 .ffill(axis=1).to_numpy() for k in ("ma28", "lgbm")}

    # Inputs for EOQ: last year's demand and unit cost, known before the simulation.
    pre = d[(d.day < C.SIM_START) & (d.day >= C.SIM_START - 364) & d.series.isin(series)]
    annual_units = pre.groupby("series").units.sum().loc[series].to_numpy()
    unit_cost = pre.groupby("series").sell_price.mean().loc[series].to_numpy() * (1 - C.GROSS_MARGIN)

    return dict(series=series, units=units, price=price, fc=fc, seg=seg.loc[series],
                err=err.loc[series], offset=C.CURRENT_RULE_LOOKBACK, excluded=excluded,
                annual_units=annual_units, unit_cost=unit_cost)


def eoq(inp, order_cost):
    """Economic order quantity per series, in units."""
    return np.sqrt(2 * inp["annual_units"] * order_cost / (C.ANNUAL_HOLDING_RATE * inp["unit_cost"]))


def run_policy(inp, policy, z=None, min_weeks=None, max_weeks=None, batch=None):
    """Simulate one policy on every series at once; returns per-series results."""
    units, price, off = inp["units"], inp["price"], inp["offset"]
    n, n_sim = units.shape[0], units.shape[1] - off
    arrivals = np.zeros((n, n_sim + C.LEAD_TIME + 1))
    rec = {k: np.zeros(n) for k in ("demand", "sales", "lost", "lost_value", "inv_value_days",
                                    "inv_units_days", "orders", "stockout_days")}

    def levels(t, col):
        """(reorder level, order-up-to level) on ordering day t."""
        if policy == "current":
            avg = units[:, col - C.CURRENT_RULE_LOOKBACK:col].mean(axis=1)
            return avg * 7 * min_weeks, avg * 7 * max_weeks
        key = "ma28" if policy.startswith("ma28") else "lgbm"
        s = inp["fc"][key][:, t] + z * inp["err"][f"sigma10_{key}"].to_numpy()
        return s, s + (batch if batch is not None else 0)

    on_hand = np.ceil(levels(0, off)[1])               # start with a full shelf at target
    trace = np.zeros((n, n_sim))                        # end-of-day stock, for charts
    for t in range(n_sim):
        col = off + t
        on_hand += arrivals[:, t]
        if t % C.REVIEW_PERIOD == 0:
            low, up = levels(t, col)
            position = on_hand + arrivals[:, t + 1:].sum(axis=1)
            q = np.where(position < low, np.ceil(np.maximum(up - position, 0)), 0)
            arrivals[:, t + C.LEAD_TIME] += q
            rec["orders"] += q > 0
        dem = units[:, col]
        sold = np.minimum(on_hand, dem)
        on_hand -= sold
        rec["demand"] += dem
        rec["sales"] += sold
        rec["lost"] += dem - sold
        rec["lost_value"] += (dem - sold) * price[:, col]
        rec["stockout_days"] += dem > sold
        rec["inv_units_days"] += on_hand
        trace[:, t] = on_hand
        rec["inv_value_days"] += on_hand * price[:, col] * (1 - C.GROSS_MARGIN)

    out = pd.DataFrame(rec, index=inp["series"])
    out["avg_inventory_value"] = out.inv_value_days / n_sim
    out["lost_margin"] = out.lost_value * C.GROSS_MARGIN
    out["holding_cost"] = out.inv_value_days * C.ANNUAL_HOLDING_RATE / 365
    out.attrs["on_hand"] = trace
    return out


def summarise(df: pd.DataFrame, n_sim: int) -> pd.Series:
    return pd.Series({
        "fill_rate_pct": df.sales.sum() / df.demand.sum() * 100,
        "lost_units": df.lost.sum(),
        "lost_sales_value": df.lost_value.sum(),
        "avg_inventory_value": df.avg_inventory_value.sum(),
        "days_of_cover": df.inv_units_days.sum() / df.demand.sum(),
        "stockout_day_pct": df.stockout_days.sum() / (len(df) * n_sim) * 100,
        "order_lines": df.orders.sum(),
        "lost_margin": df.lost_margin.sum(),
        "holding_cost": df.holding_cost.sum(),
    })


def interp(frontier, x_col, x, y_col):
    f = frontier.sort_values(x_col)
    if not f[x_col].min() <= x <= f[x_col].max():
        raise ValueError(f"{x_col}={x:.2f} is outside the frontier; widen the settings grid")
    return float(np.interp(x, f[x_col], f[y_col]))


def cost_optimal_csl() -> float:
    """Newsvendor critical ratio for one weekly cycle, per $1 of shelf price.

    Under-stocking one unit loses its margin; over-stocking it costs one week of holding.
    Both scale with price, so every item gets the same target here."""
    underage = C.GROSS_MARGIN
    overage = (1 - C.GROSS_MARGIN) * C.ANNUAL_HOLDING_RATE * C.REVIEW_PERIOD / 365
    return underage / (underage + overage)


def main():
    inp = load_inputs()
    n_sim = inp["units"].shape[1] - inp["offset"]
    print(f"Simulating {len(inp['series'])} series over {n_sim} days. Excluded (outage in test window):")
    print(inp["excluded"].to_string())
    inp["excluded"].rename("zero_run_days").to_csv(C.TABLES / "excluded_series.csv")

    # --- 1. Headline policies -------------------------------------------------
    n = len(inp["series"])
    csl_star = cost_optimal_csl()
    z_star = np.full(n, norm.ppf(csl_star))
    seg_z = norm.ppf(inp["seg"].target_csl.to_numpy())
    print(f"\nCost-optimal cycle service level {csl_star:.4f}  (z = {z_star[0]:.2f})")
    runs = {
        "current": run_policy(inp, "current", min_weeks=C.CURRENT_RULE_MIN_WEEKS,
                              max_weeks=C.CURRENT_RULE_MAX_WEEKS),
        "ma28_err": run_policy(inp, "ma28_err", z=z_star),
        "lgbm_err": run_policy(inp, "lgbm_err", z=z_star),
        "lgbm_abcxyz": run_policy(inp, "lgbm_abcxyz", z=seg_z),
    }
    headline = pd.DataFrame({k: summarise(v, n_sim) for k, v in runs.items()}).T
    headline.index.name = "policy"
    headline.to_csv(C.TABLES / "headline.csv")
    pd.Series({"cost_optimal_csl": csl_star, "z": z_star[0]}).to_csv(C.TABLES / "service_target.csv",
                                                                    header=["value"])
    print("\nHeadline (26 weeks, 4 stores, 78 SKU-stores):\n", headline.round(1).to_string())
    traces = pd.concat({k: pd.DataFrame(v.attrs["on_hand"], index=inp["series"],
                                        columns=range(C.SIM_START, C.LAST_DAY + 1))
                        for k, v in runs.items()}, names=["policy", "series"])
    traces.columns = traces.columns.astype(str)
    traces.to_parquet(C.PROCESSED / "stock_traces.parquet")

    # --- 2. Breakdowns: by demand pattern, segment and store -------------------
    rows = []
    for pol in runs:
        r = runs[pol].join(inp["seg"][["segment", "xyz", "abc", "store_id"]])
        for key in ("xyz", "abc", "segment", "store_id"):
            for grp, g in r.groupby(key):
                rows.append({"policy": pol, "group_by": key, "group": grp,
                             "n_series": len(g), **summarise(g, n_sim).to_dict()})
    pd.DataFrame(rows).to_csv(C.TABLES / "breakdown.csv", index=False)

    # --- 3. Frontiers ----------------------------------------------------------
    fr = []
    for z in np.round(np.arange(-0.5, 4.51, 0.25), 2):
        for pol in ("ma28_err", "lgbm_err"):
            s = summarise(run_policy(inp, pol, z=np.full(n, z)), n_sim)
            fr.append({"policy": pol, "setting": z, **s.to_dict()})
    for mx in np.round(np.arange(1.5, 4.01, 0.25), 2):
        s = summarise(run_policy(inp, "current", min_weeks=mx - 1.0, max_weeks=mx), n_sim)
        fr.append({"policy": "current", "setting": mx, **s.to_dict()})
    frontier = pd.DataFrame(fr)
    frontier.to_csv(C.TABLES / "frontier.csv", index=False)

    # --- 4. Decomposition at today's service level -----------------------------
    cur = headline.loc["current"]
    ma = frontier[frontier.policy == "ma28_err"]
    lg = frontier[frontier.policy == "lgbm_err"]
    # (a) Same service as today: how much inventory does each new rule need?
    inv_ma = interp(ma, "fill_rate_pct", cur.fill_rate_pct, "avg_inventory_value")
    inv_lg = interp(lg, "fill_rate_pct", cur.fill_rate_pct, "avg_inventory_value")
    # (b) Same inventory as today: how many sales would each new rule still lose?
    lost_ma = interp(ma, "avg_inventory_value", cur.avg_inventory_value, "lost_units")
    lost_lg = interp(lg, "avg_inventory_value", cur.avg_inventory_value, "lost_units")
    # (c) Value of the forecast alone, at the inventory the recommended rule actually holds.
    inv_new = headline.loc["lgbm_err", "avg_inventory_value"]
    lost_ma_new = interp(ma, "avg_inventory_value", inv_new, "lost_units")
    lost_lg_new = interp(lg, "avg_inventory_value", inv_new, "lost_units")
    # (d) Tested alternative: ABC/XYZ matrix vs a single target, at the matrix's inventory.
    inv_abc = headline.loc["lgbm_abcxyz", "avg_inventory_value"]
    lost_single_at_abc = interp(lg, "avg_inventory_value", inv_abc, "lost_units")
    decomp = pd.Series({
        "current_fill_rate_pct": cur.fill_rate_pct,
        "current_inventory": cur.avg_inventory_value,
        "inventory_rule_fix_only": inv_ma,
        "inventory_rule_fix_plus_ml": inv_lg,
        "inventory_cut_rule_fix_pct": (1 - inv_ma / cur.avg_inventory_value) * 100,
        "inventory_cut_total_pct": (1 - inv_lg / cur.avg_inventory_value) * 100,
        "share_of_cut_from_rule_pct": (cur.avg_inventory_value - inv_ma)
                                      / (cur.avg_inventory_value - inv_lg) * 100,
        "current_lost_units": cur.lost_units,
        "lost_units_rule_fix_at_current_inventory": lost_ma,
        "lost_units_rule_fix_plus_ml_at_current_inventory": lost_lg,
        "lost_units_ma_at_recommended_inventory": lost_ma_new,
        "lost_units_lgbm_at_recommended_inventory": lost_lg_new,
        "forecast_cut_in_lost_units_at_equal_inventory_pct": (1 - lost_lg_new / lost_ma_new) * 100,
        "abcxyz_lost_units": headline.loc["lgbm_abcxyz", "lost_units"],
        "single_target_lost_units_at_abcxyz_inventory": lost_single_at_abc,
        "abcxyz_extra_lost_units_pct":
            (headline.loc["lgbm_abcxyz", "lost_units"] / lost_single_at_abc - 1) * 100,
    })
    decomp.to_csv(C.TABLES / "decomposition.csv", header=["value"])
    print("\nDecomposition:\n", decomp.round(2).to_string())

    # --- 5. Order-handling cost sensitivity -------------------------------------
    cost_rows = []
    for k in C.ORDER_COST_SCENARIOS:
        batched = summarise(run_policy(inp, "lgbm_eoq", z=z_star, batch=eoq(inp, k)), n_sim)
        for name, s in [*headline.drop(index="lgbm_abcxyz").iterrows(), ("lgbm_eoq", batched)]:
            cost_rows.append({"cost_per_order_line": k, "policy": name,
                              "fill_rate_pct": s.fill_rate_pct,
                              "avg_inventory_value": s.avg_inventory_value,
                              "order_lines": s.order_lines, "lost_margin": s.lost_margin,
                              "holding_cost": s.holding_cost,
                              "order_cost": s.order_lines * k,
                              "total_cost": s.lost_margin + s.holding_cost + s.order_lines * k})
    cost = pd.DataFrame(cost_rows)
    cost.to_csv(C.TABLES / "cost_sensitivity.csv", index=False)
    h = headline
    breakeven = ((h.loc["current", "lost_margin"] + h.loc["current", "holding_cost"])
                 - (h.loc["lgbm_err", "lost_margin"] + h.loc["lgbm_err", "holding_cost"])) \
                / (h.loc["lgbm_err", "order_lines"] - h.loc["current", "order_lines"])
    pd.Series({"breakeven_cost_per_line_weekly_vs_current": breakeven}) \
      .to_csv(C.TABLES / "breakeven.csv", header=["value"])
    print(f"\nWeekly ordering beats the current rule on total cost while handling < ${breakeven:.2f}/line")
    print(cost.pivot(index="policy", columns="cost_per_order_line", values="total_cost").round(0))


if __name__ == "__main__":
    main()
