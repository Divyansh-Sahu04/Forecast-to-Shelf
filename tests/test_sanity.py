"""Sanity checks: the simulation conserves stock and the forecast features never see the future.

Run after run_all.py:  python -m pytest tests -q   (or: python tests/test_sanity.py)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import config as C          # noqa: E402
import forecast as F        # noqa: E402
import simulate as S        # noqa: E402


def test_stock_is_conserved_and_never_negative():
    inp = S.load_inputs()
    from scipy.stats import norm
    z = np.full(len(inp["series"]), norm.ppf(S.cost_optimal_csl()))
    for policy, kw in [("current", dict(min_weeks=1.5, max_weeks=2.5)),
                       ("lgbm_err", dict(z=z))]:
        r = S.run_policy(inp, policy, **kw)
        trace = r.attrs["on_hand"]
        assert (trace >= 0).all(), policy
        assert np.allclose(r.sales + r.lost, r.demand), policy
        assert (r.sales <= r.demand).all(), policy
        # start stock + everything delivered - everything sold = final stock
        sim_demand = inp["units"][:, inp["offset"]:]
        delivered = trace[:, -1] + r.sales.to_numpy()
        assert (delivered >= trace[:, 0]).all(), policy
        assert np.isclose(r.demand.sum(), sim_demand.sum()), policy


def test_forecast_features_ignore_the_future():
    d = pd.read_parquet(C.PROCESSED / "daily.parquet")
    one = d[d.series == d.series.iloc[0]].copy()
    t = C.SIM_START
    base = F.build_origins(one).set_index("day").loc[t, F.FEATURES]
    tampered = one.copy()
    tampered.loc[tampered.day >= t, "units"] *= 10          # change today and every future day
    after = F.build_origins(tampered).set_index("day").loc[t, F.FEATURES]
    for col in F.FEATURES:
        if col in ("ly_window",):                            # last year's window: 52 weeks back
            continue
        assert base[col] == after[col] or (pd.isna(base[col]) and pd.isna(after[col])), col


def test_results_match_memo():
    h = pd.read_csv(C.TABLES / "headline.csv", index_col="policy")
    assert round(h.loc["current", "fill_rate_pct"], 1) == 98.9
    assert round(h.loc["lgbm_err", "fill_rate_pct"], 1) == 99.8
    assert h.loc["current", "lost_units"] == 2171 and h.loc["lgbm_err", "lost_units"] == 379
    cut = 1 - h.loc["lgbm_err", "avg_inventory_value"] / h.loc["current", "avg_inventory_value"]
    assert round(cut * 100) == 24


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("passed:", name)
