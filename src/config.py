"""Shared settings for the Forecast-to-Shelf project.

Every business assumption lives here so it can be challenged and changed in one place.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "outputs" / "figures"
TABLES = ROOT / "outputs" / "tables"
for p in (PROCESSED, FIGURES, TABLES):
    p.mkdir(parents=True, exist_ok=True)

# --- Scope -----------------------------------------------------------------
# Four stores in three states, so store-to-store differences show up.
STORES = ["CA_1", "CA_3", "TX_1", "WI_1"]
N_ITEMS = 20           # highest-volume items that stayed on shelf continuously in every store
MIN_DAILY_UNITS = 2.0  # an item must sell >= this per store-day on average to count as high-volume
MAX_ZERO_RUN = 7       # a zero-sales streak this long on a high-volume item = off the shelf, not low demand

# --- Time windows (M5 days d_1 ... d_1941, last day 2016-05-22) -----------
SIM_DAYS = 182                      # 26-week replenishment simulation (the "test" period)
LAST_DAY = 1941
SIM_START = LAST_DAY - SIM_DAYS + 1  # first simulated day
VALID_DAYS = 91                      # 13 weeks just before the simulation, used to size forecast error
HISTORY_START = 1000                 # ignore the earliest years (store ramp-up, sparse items)

# --- Replenishment mechanics ----------------------------------------------
REVIEW_PERIOD = 7   # stores order once a week
LEAD_TIME = 3       # days from order to shelf (DC -> store)
PROTECTION = REVIEW_PERIOD + LEAD_TIME  # an order must cover review period + lead time

# "Current rule" that a typical store uses today: min/max in weeks of cover,
# based on the trailing 4-week average and the same for every item.
CURRENT_RULE_LOOKBACK = 28
CURRENT_RULE_MIN_WEEKS = 1.5   # reorder when stock position < 1.5 weeks of average sales
CURRENT_RULE_MAX_WEEKS = 2.5   # ...and order back up to 2.5 weeks of cover

# --- Economics (assumptions, stated in the memo) ---------------------------
GROSS_MARGIN = 0.40            # unit cost = 60% of shelf price
ANNUAL_HOLDING_RATE = 0.25     # capital, space, shrink, obsolescence: 25% of cost per year
# Handling cost per SKU-store order line is NOT known for this data. Stores already get a
# weekly truck, so the main comparison treats an extra line as nearly free and the cost
# analysis tests a range instead of assuming one number.
ORDER_COST_SCENARIOS = [0.25, 0.5, 1.0, 2.0]

# --- Segment-based service-level targets (cycle service level) ------------
# ABC = revenue importance, XYZ = demand predictability.
SERVICE_LEVELS = {
    "AX": 0.98, "AY": 0.97, "AZ": 0.95,
    "BX": 0.97, "BY": 0.95, "BZ": 0.92,
    "CX": 0.95, "CY": 0.92, "CZ": 0.90,
}

SEED = 42
