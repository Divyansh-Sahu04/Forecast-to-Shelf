"""Step 5 - charts for the README and the recommendation memo."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C

# Reference categorical palette, fixed order: identity follows the policy everywhere.
COLORS = {"current": "#257de0", "ma28_err": "#f47230", "lgbm_err": "#00b894"}
LABELS = {"current": "Current rule (weeks of cover)",
          "ma28_err": "Rule fix (same simple forecast)",
          "lgbm_err": "Rule fix + ML forecast"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titleweight": "bold", "axes.titlesize": 12, "axes.titlecolor": TEXT,
    "axes.titlelocation": "left", "figure.dpi": 150, "savefig.bbox": "tight",
    "legend.frameon": False,
})


def money(x, _=None):
    return f"${x/1000:g}k" if abs(x) >= 1000 else f"${x:.0f}"


def money1(x):
    return f"${x/1000:.1f}k"


def frontier_chart(fr, head):
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for pol in ("current", "ma28_err", "lgbm_err"):
        f = fr[fr.policy == pol].sort_values("avg_inventory_value")
        f = f[f.fill_rate_pct >= 95]
        ax.plot(f.avg_inventory_value, f.fill_rate_pct, color=COLORS[pol], lw=2,
                label=LABELS[pol])
        p = head.loc[pol]
        ax.scatter(p.avg_inventory_value, p.fill_rate_pct, s=70, color=COLORS[pol],
                   edgecolor="white", linewidth=2, zorder=5)
    cur = head.loc["current"]
    ax.annotate("Today", (cur.avg_inventory_value, cur.fill_rate_pct),
                xytext=(10, -14), textcoords="offset points", color=TEXT, fontsize=9)
    rec = head.loc["lgbm_err"]
    ax.annotate("Recommended", (rec.avg_inventory_value, rec.fill_rate_pct),
                xytext=(-20, 10), textcoords="offset points", color=TEXT, fontsize=9)
    ax.set_xlabel("Average inventory held (at cost)")
    ax.set_ylabel("Fill rate (% of demand served)")
    ax.xaxis.set_major_formatter(money)
    ax.set_ylim(95, 100.2)
    ax.set_title("Same shelf availability, far less stock", pad=22)
    ax.text(0, 1.02, "Each line = one policy across settings; up and to the left is better",
            transform=ax.transAxes, color=MUTED, fontsize=9)
    ax.legend(loc="lower right")
    fig.savefig(C.FIGURES / "1_frontier.png")
    plt.close(fig)


def decomposition_chart(dec):
    vals = [dec["current_inventory"], dec["inventory_rule_fix_only"], dec["inventory_rule_fix_plus_ml"]]
    pols = ["current", "ma28_err", "lgbm_err"]
    fig, ax = plt.subplots(figsize=(8, 3.0))
    y = np.arange(3)[::-1]
    ax.barh(y, vals, color=[COLORS[p] for p in pols], height=0.55)
    for yi, v, p in zip(y, vals, pols):
        cut = "" if p == "current" else f"  (−{(1 - v / vals[0]) * 100:.0f}%)"
        ax.text(v + 120, yi, money1(v) + cut, va="center", color=TEXT, fontsize=10)
    ax.set_yticks(y, [LABELS[p] for p in pols])
    ax.tick_params(axis="y", length=0, labelcolor=TEXT)
    ax.xaxis.set_major_formatter(money)
    ax.set_xlim(0, vals[0] * 1.25)
    ax.grid(axis="y", visible=False)
    ax.set_title(f"Inventory needed to keep today's {dec['current_fill_rate_pct']:.1f}% fill rate", pad=22)
    ax.text(0, 1.03, f"{dec['share_of_cut_from_rule_pct']:.0f}% of the saving comes from the rule, "
            "the rest from the better forecast", transform=ax.transAxes, color=MUTED, fontsize=9)
    fig.savefig(C.FIGURES / "2_where_the_saving_comes_from.png")
    plt.close(fig)


def pattern_chart(bd):
    b = bd[(bd.group_by == "xyz") & bd.policy.isin(["current", "lgbm_err"])]
    names = {"X": "Steady\n(X)", "Y": "Moderate\n(Y)", "Z": "Volatile\n(Z)"}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    x = np.arange(3)
    w = 0.36
    for ax, metric, title, fmt in [
            (axes[0], "days_of_cover", "Stock held (days of cover)", "{:.1f}"),
            (axes[1], "lost_units", "Sales lost (units, 26 weeks)", "{:,.0f}")]:
        for i, pol in enumerate(["current", "lgbm_err"]):
            v = b[b.policy == pol].set_index("group").loc[["X", "Y", "Z"], metric]
            bars = ax.bar(x + (i - 0.5) * (w + 0.02), v, w, color=COLORS[pol], label=LABELS[pol])
            for r, val in zip(bars, v):
                ax.text(r.get_x() + r.get_width() / 2, r.get_height(), fmt.format(val),
                        ha="center", va="bottom", fontsize=8.5, color=TEXT)
        ax.set_xticks(x, [names[k] for k in "XYZ"])
        ax.tick_params(axis="x", length=0, labelcolor=TEXT)
        ax.grid(axis="x", visible=False)
        ax.set_title(title, fontsize=11)
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, -0.22), ncol=2)
    fig.suptitle("One rule for every item over-stocks the steady ones and under-protects the volatile ones",
                 x=0.01, ha="left", fontsize=11.5, fontweight="bold", color=TEXT, y=1.03)
    fig.savefig(C.FIGURES / "3_by_demand_pattern.png")
    plt.close(fig)


def trace_chart(traces, daily, head_series):
    s = head_series
    d = daily[(daily.series == s) & (daily.day >= C.SIM_START)].set_index("day")
    dates = pd.to_datetime(d.date)
    fig, axes = plt.subplots(2, 1, figsize=(9, 5), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1.4]})
    axes[0].bar(dates, d.units, color="#9c9c9c", width=0.8)
    axes[0].set_title(f"{s.replace('__', ' in store ')}: daily demand")
    for pol in ("current", "lgbm_err"):
        axes[1].plot(dates, traces.loc[(pol, s)].values, color=COLORS[pol], lw=1.6,
                     label=LABELS[pol])
    axes[1].axhline(0, color=MUTED, lw=1)
    axes[1].set_title("Units on the shelf at the end of each day")
    axes[1].legend(loc="upper left", ncol=2)
    fig.align_ylabels()
    fig.savefig(C.FIGURES / "4_stock_trace_example.png")
    plt.close(fig)


def main():
    fr = pd.read_csv(C.TABLES / "frontier.csv")
    head = pd.read_csv(C.TABLES / "headline.csv", index_col="policy")
    dec = pd.read_csv(C.TABLES / "decomposition.csv", index_col=0)["value"]
    bd = pd.read_csv(C.TABLES / "breakdown.csv")
    traces = pd.read_parquet(C.PROCESSED / "stock_traces.parquet")
    daily = pd.read_parquet(C.PROCESSED / "daily.parquet")

    frontier_chart(fr, head)
    decomposition_chart(dec)
    pattern_chart(bd)

    # Example: the series where the current rule ran empty most often.
    empty_days = (traces.loc["current"] == 0).sum(axis=1)
    trace_chart(traces, daily, empty_days.idxmax())
    print("Charts written; trace example:", empty_days.idxmax(), "empty days", empty_days.max(),
          "vs new rule", int((traces.loc[("lgbm_err", empty_days.idxmax())] == 0).sum()))


if __name__ == "__main__":
    main()
