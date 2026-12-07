# Forecast to Shelf: store replenishment that holds less stock and loses fewer sales

A retail-operations case study on real Walmart store data (Kaggle M5). It asks a store-management question, not a modelling one:

> *Stores reorder with a simple "weeks of cover" rule. Would a forecast-driven rule keep shelves fuller with less inventory, and how much of the gain comes from the forecast itself?*

**[Read the one-page recommendation memo](MEMO.md)**

## Results at a glance

26 weeks of real daily demand (Nov 2015 – May 2016) across 4 stores in 3 states and 20 high-volume items, replayed through each policy with weekly ordering and a 3-day lead time:

| | Current rule | Recommended rule |
|---|---|---|
| Fill rate | 98.9% | **99.8%** |
| Sales lost to empty shelves | 2,171 units | **379 units (-83%)** |
| Average inventory (at cost) | $10.1k | **$7.6k (-24%)** |
| Days of cover | 9.2 | **7.1** |

![Frontier](outputs/figures/1_frontier.png)

**Three findings that matter more than the model score:**

1. **The rule matters more than the algorithm.** At today's service level, fixing the replenishment rule alone cuts inventory by 38%. The ML forecast adds 3 more points, so 93% of the saving comes from the rule.
2. **One rule for every item is the root cause.** Uniform cover over-stocks steady items and starves volatile ones. Volatile items were 22% of series but caused 49% of lost sales.
3. **The textbook answer underperformed.** A standard ABC/XYZ service-level matrix lost 12.5% more sales than a single cost-based target at the same inventory.

![Saving](outputs/figures/2_where_the_saving_comes_from.png)
![By pattern](outputs/figures/3_by_demand_pattern.png)

## How it works

| Step | Script | What it does |
|---|---|---|
| 1 | `prepare_data.py` | Picks 4 stores and the 20 highest-volume items that **sold continuously** before the test window. Long zero-sales streaks on a fast seller mean an outage, not zero demand. |
| 2 | `segment.py` | ABC (revenue) × XYZ (weekly demand volatility) segmentation, using only the year before the test. |
| 3 | `forecast.py` | Forecasts the quantity an order must cover, **total demand over the next 10 days**, using only information available on the ordering day. LightGBM is benchmarked against a 28-day trailing average and a seasonal-naive forecast. |
| 4 | `simulate.py` | Day-by-day lost-sales simulation of each policy, plus efficiency frontiers, a rule-vs-forecast decomposition and order-handling cost sensitivity. |
| 5 | `report.py` | Charts. |

**Policies compared**
- **Current rule:** reorder when stock is below 1.5 weeks of the trailing 4-week average, then top up to 2.5 weeks. The same for every item.
- **Rule fix:** order up to (10-day forecast + z × measured 10-day forecast error), using the *same* trailing average as the forecast.
- **Rule fix + ML (recommended):** the same rule with the LightGBM forecast.
- **ABC/XYZ matrix:** the recommended rule with segment-specific service levels (tested alternative).

The service target comes from the economics, not a guess. Under-stocking a unit loses its 40% margin, while over-stocking it costs one week of holding (25% a year on cost). That gives a newsvendor critical ratio of 99.3%, the same for every item because margins are similar.

![Example](outputs/figures/4_stock_trace_example.png)
*One volatile item in Texas: the current rule ran out on 17 days; the recommended rule never did.*

## Design decisions worth defending

- **Fair benchmarks.** The trailing-average benchmark uses the freshest 28 days, as a store manager would. An earlier version fed the ML model 14-day-old data, which hid most of its advantage.
- **Accuracy where decisions happen.** Daily error is noisy, and orders are placed on 10-day totals. On that measure the ML forecast is 7% more accurate (WAPE 0.153 vs 0.165) and almost unbiased (-0.2% vs +3.0%).
- **Compare at equal inventory.** Fill rate can always be bought with more stock, so policies are compared on frontiers, never on a single setting.
- **No look-ahead.** Item choice, segments and safety-stock sizing use only data from before the test window. Forecast inputs are lagged to the ordering day.

## Limitations, stated plainly

- **Sales understate demand** on days the real store was out of stock, so lost sales under every policy are underestimated. Two series with outages of 14 days or more inside the test window were excluded.
- **Order handling cost is unknown.** The recommended rule places 54% more order lines. It beats the current rule on total cost while handling stays below $2.24 per line. Above that, EOQ batching (also simulated) wins on cost but holds more stock.
- **Single-echelon.** Only the store is modelled, not the distribution centre, and the model is trained once before the test rather than retrained weekly.
- **Grocery data, not apparel.** The method carries over (steady core items vs volatile ones), but apparel adds sizes, colours and short seasons.

## Run it

```bash
pip install -r requirements.txt
# Put the M5 CSVs (calendar.csv, sales_train_evaluation.csv, sell_prices.csv) in data/raw/
# from https://www.kaggle.com/competitions/m5-forecasting-accuracy/data
python run_all.py          # about 1 minute; writes outputs/tables and outputs/figures
```

All assumptions (stores, lead time, margins, holding rate, rule settings) live in `src/config.py`.

## Credits

The simulation approach was inspired by Samir Saci's retail inventory tutorials ([inventory-deterministic](https://github.com/samirsaci/inventory-deterministic), [inventory-periodic](https://github.com/samirsaci/inventory-periodic)). Evaluating forecasts by their inventory impact follows *Beyond Accuracy: Evaluating Forecasting Models by Multi-Echelon Inventory Cost* ([arXiv 2603.16815](https://arxiv.org/abs/2603.16815)). Data: M5 Forecasting competition (Walmart via Kaggle).
