# Recommendation memo: replace "weeks of cover" with forecast-driven replenishment

**To:** Head of Store Operations (case exercise)  **From:** Divyansh Sahu  **Data:** Walmart M5, 4 stores × 20 high-volume items, 26 weeks (Nov 2015 – May 2016)

## Recommendation

Replace the uniform "reorder below 1.5 weeks of cover, top up to 2.5 weeks" rule with a weekly order-up-to rule. The order covers the next 10 days of **forecast** demand plus a safety buffer **sized from each item's measured forecast error**, at one cost-based service target. Pilot it in two stores for eight weeks before rolling it out.

## What the simulation shows

Replaying 26 weeks of real daily demand through both rules, with the same weekly review and 3-day delivery lead time:

| | Current rule | Recommended rule | Change |
|---|---|---|---|
| Fill rate (share of demand served) | 98.9% | 99.8% | +0.9 pts |
| Sales lost to empty shelves | 2,171 units | 379 units | **-83%** |
| Average inventory (at cost) | $10.1k | $7.6k | **-24%** |
| Days of cover | 9.2 | 7.1 | -2.1 days |
| Order lines placed | 1,255 | 1,936 | +54% |

The same rule can be tuned to keep today's 98.9% fill rate with **41% less inventory**.

## Why the current rule fails

It holds the same ~9 days of cover for every item. Steady items don't need that much, while volatile items need more. Volatile items made up 22% of series but **49% of all lost sales** under the current rule. The new rule moves stock from where it isn't needed to where it is: steady items drop from 9.1 to 6.0 days of cover, volatile items rise from 9.8 to 11.0 days, and lost sales on volatile items fall from 1,054 to 100 units.

## Where the value comes from

**93% of the inventory saving comes from fixing the rule, not from machine learning.** The rule alone, using the same trailing-average forecast stores already use, cuts inventory 38% at today's service level. The ML forecast adds the last 3 points, and at equal inventory it cuts lost sales by a further 38%. Its forecast error is 7% lower (WAPE 0.153 vs 0.165), with almost no bias (-0.2% vs +3.0%). **Fix the rule first; the model is an upgrade, not the starting point.**

I also tested the textbook ABC/XYZ service-level matrix. At the same inventory it lost **12.5% more** sales than a single target, because it gives the lowest protection to volatile items, which is exactly where sales are lost.

## Risks and open questions

- **Handling workload.** Weekly ordering adds 54% more order lines. It still wins on total cost while handling costs less than **$2.24 per line**. If handling costs more, batching small orders (EOQ) cuts cost further but holds more stock. The first thing to measure in the pilot is the real handling cost per line.
- **Sales are not demand.** Past stock-outs hide true demand, so the gains are likely understated. Two series with long outages were excluded.
- **Assumptions:** 40% gross margin and 25% annual holding cost, giving a cost-optimal service target of 99.3%. Ordering is on a fixed weekly delivery.

## Next steps

1. **Pilot:** 2 stores × 8 weeks, matched against 2 control stores, with on-shelf availability measured by store checks rather than sales.
2. **Measure handling cost per order line**, then choose between weekly orders and EOQ batching.
3. **Extend to size-level items:** core sizes behave like steady items, while edge sizes and new colours behave like volatile ones.
