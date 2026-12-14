"""Chapter 20 -- the order extracts behind Lacteos del Bajio's database.

Four CSV files, as the ERP would export them, from which Code Example 20.1
builds a DuckDB database:

  ch20_customers.csv  the 20 customers, with channel and region
  ch20_orders.csv     units ordered by customer, product line and week,
                      January 2021 to March 2026; units shipped from 2026
  ch20_calendar.csv   promotion, Semana Santa and Pascua weeks by product line
  ch20_plan.csv       the weekly drinkable-yogurt production plan of 2026

Weekly totals by product line reproduce the Chapter 10 series (and the
eight weeks of Chapter 18) unit for unit. Six more weeks, to 30 March 2026,
continue each line's AR(1) noise with a new seed, as ch18_extend_data.py did.
The 2026 yogurt plan orders the slide-8 quantile (0.409) of each week's
forecast until 23 February and the service level of Chapter 19 (0.65) from
2 March; shortages are
shared across customers in proportion to their orders.
Run from the repository root:  python scripts/ch20_generate_data.py
Reads  data/lacteos_weekly_demand.csv, data/ch18_new_weeks.csv
Writes data/ch20_customers.csv, data/ch20_orders.csv, data/ch20_calendar.csv,
       data/ch20_plan.csv
"""
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm
from statsmodels.tsa.statespace.sarimax import SARIMAX

sys.path.insert(0, str(Path(__file__).parent))
import ch10_generate_data as g  # noqa: E402

warnings.filterwarnings("ignore")
DATA = Path("data")
SEED = 20261017 + 20
LAST = "2026-03-30"
SWITCH = "2026-03-02"          # first week planned with the 0.65 rule
RULE, LEVEL, HORIZON = 0.409, 0.65, 2

# ---------------------------------------------------------------- customers
CUSTOMERS = [
    # id, name, channel, region, share of volume
    ("C01", "Supermercados Cumbre", "supermarket", "Queretaro", 0.300),
    ("C02", "Hiper Comercial del Centro", "supermarket", "Guanajuato", 0.090),
    ("C03", "Mercados La Huerta", "supermarket", "San Luis Potosi", 0.060),
    ("C04", "Tiendas Punto Rapido", "convenience", "Queretaro", 0.080),
    ("C05", "Minisuper El Faro", "convenience", "Guanajuato", 0.040),
    ("C06", "Distribuidora Lerma", "wholesale", "Guanajuato", 0.050),
    ("C07", "Abarrotes Mayoristas del Bajio", "wholesale", "Guanajuato", 0.045),
    ("C08", "Comercializadora Sierra Gorda", "wholesale", "Queretaro", 0.035),
    ("C09", "Distribuidora Potosina", "wholesale", "San Luis Potosi", 0.035),
    ("C10", "Grupo Abastos Aguascalientes", "wholesale", "Aguascalientes", 0.030),
    ("C11", "Distribuidora Moreliana", "wholesale", "Michoacan", 0.030),
    ("C12", "Mayoreo Celaya", "wholesale", "Guanajuato", 0.025),
    ("C13", "Surtidora Irapuato", "wholesale", "Guanajuato", 0.030),
    ("C14", "Ruta Queretaro Norte", "route", "Queretaro", 0.025),
    ("C15", "Ruta Queretaro Sur", "route", "Queretaro", 0.025),
    ("C16", "Ruta Leon", "route", "Guanajuato", 0.020),
    ("C17", "Ruta Celaya", "route", "Guanajuato", 0.020),
    ("C18", "Ruta San Juan del Rio", "route", "Queretaro", 0.020),
    ("C19", "Ruta San Luis", "route", "San Luis Potosi", 0.020),
    ("C20", "Ruta Aguascalientes", "route", "Aguascalientes", 0.020),
]
cust = pd.DataFrame(CUSTOMERS, columns=["customer_id", "customer_name",
                                        "channel", "region", "share"])
assert abs(cust["share"].sum() - 1) < 1e-9

# --------------------------------------------- extend every line to March
noise = {}
ar1 = g.ar1
def recording_ar1(n, phi, sd, rng):
    x = ar1(n, phi, sd, rng)
    noise[len(noise)] = x
    return x
g.ar1 = recording_ar1
with tempfile.TemporaryDirectory() as tmp:
    g.main(f"{tmp}/demand.csv", f"{tmp}/index.csv")
g.ar1 = ar1
names = list(g.LINES)
noise = {names[i]: x for i, x in noise.items()}

hist = pd.read_csv(DATA / "lacteos_weekly_demand.csv", parse_dates=["week_start"])
ch18 = pd.read_csv(DATA / "ch18_new_weeks.csv", parse_dates=["week_start"])

# AR state of yogurt at 16 Feb 2026, as ch18_extend_data.py built it
base, gr, a1, ph1, a2, dec, ss, pas, summ, lift, phi, sd = g.LINES["drinkable_yogurt"]
r18 = np.random.default_rng(20261017 + 18)
r18.integers(3, 8)
x = noise["drinkable_yogurt"][-1]
for e in r18.normal(0, sd, 8):
    x = phi * x + e
state = {"drinkable_yogurt": x}

rng = np.random.default_rng(SEED)
new_frames = [ch18]
for name, (base, gr, a1, ph1, a2, dec, ss, pas, summ, lift, phi, sd) in g.LINES.items():
    if name == "drinkable_yogurt":
        weeks = pd.date_range("2026-02-23", LAST, freq="W-MON")
        t0 = g.N_WEEKS + 8
        x = state[name]
    else:
        weeks = pd.date_range("2025-12-29", LAST, freq="W-MON")
        t0 = g.N_WEEKS
        x = noise[name][-1]
    n = len(weeks)
    t = np.arange(t0, t0 + n) / 52.18
    angle = 2 * np.pi * weeks.dayofyear / 365.25
    santa = (weeks == pd.Timestamp("2026-03-30")).astype(int)   # Easter 5 Apr
    end = weeks + pd.Timedelta(days=6)
    december = ((weeks.month == 12) & (end >= pd.Timestamp("2025-12-08"))).astype(int)
    promo = np.zeros(n, dtype=int)
    if name == "drinkable_yogurt":
        promo[2] = 1                                     # week of 9 March
    else:
        promo[int(rng.integers(3, n - 2))] = 1
    ar = []
    for e in rng.normal(0, sd, n):
        x = phi * x + e
        ar.append(x)
    post = np.r_[0, promo[:-1]] * (1 - promo)
    log_y = (np.log(base) + gr * t + a1 * np.sin(angle + ph1) + a2 * np.sin(2 * angle)
             + dec * december + ss * santa + lift * promo - 0.06 * post + np.array(ar))
    new_frames.append(pd.DataFrame({
        "week_start": weeks, "product_line": name,
        "units": np.round(np.exp(log_y)).astype(int), "promo": promo,
        "semana_santa": santa, "pascua": 0}))
weekly = pd.concat([hist] + new_frames, ignore_index=True)
weekly = weekly.sort_values(["product_line", "week_start"]).reset_index(drop=True)
assert not weekly.duplicated(["product_line", "week_start"]).any()

# -------------------------------------- 2026 yogurt plan and shipments
y = weekly[weekly["product_line"] == "drinkable_yogurt"].set_index("week_start")


def two_week_forecast(df, target):
    """Rolling two-week-ahead forecast of Code Example 10.25 for one week."""
    df = df.loc[:target]
    ly = np.log(df["units"]).asfreq("W-MON")
    angle = 2 * np.pi * ly.index.dayofyear / 365.25
    X = pd.DataFrame({**{f"sin{k}": np.sin(k * angle) for k in range(1, 5)},
                      **{f"cos{k}": np.cos(k * angle) for k in range(1, 5)}},
                     index=ly.index)
    X = X.join(df[["promo", "semana_santa", "pascua"]])
    X.insert(0, "years", np.arange(len(X)) / 52)
    X = sm.add_constant(X)
    origin = len(ly) - 1 - HORIZON
    fit = SARIMAX(ly.iloc[:origin + 1], order=(1, 0, 0),
                  exog=X.iloc[:origin + 1]).fit(disp=False, method="powell",
                                                maxiter=5000)
    step = fit.get_forecast(HORIZON, exog=X.iloc[origin + 1:])
    return step.predicted_mean.iloc[-1], step.se_mean.iloc[-1]


plan_weeks = pd.date_range("2026-01-05", LAST, freq="W-MON")
rows = []
for w in plan_weeks:
    mu, sigma = two_week_forecast(y, w)
    level = RULE if w < pd.Timestamp(SWITCH) else LEVEL
    planned = int(round(np.exp(mu + norm.ppf(level) * sigma)))
    rows.append({"week_start": w.date(), "product_line": "drinkable_yogurt",
                 "forecast_median": int(round(np.exp(mu))),
                 "planned_units": planned, "service_level": level})
plan = pd.DataFrame(rows)

# ------------------------------------------------- orders by customer
orders = []
for (line, w), units in weekly.set_index(["product_line", "week_start"])["units"].items():
    sh = rng.dirichlet(cust["share"].to_numpy() * 3000)
    orders.append(pd.DataFrame({"week_start": w.date(), "customer_id": cust["customer_id"],
                                "product_line": line,
                                "units_ordered": rng.multinomial(units, sh)}))
orders = pd.concat(orders, ignore_index=True)
orders["units_shipped"] = pd.array([pd.NA] * len(orders), dtype="Int64")

in26 = pd.to_datetime(orders["week_start"]) >= pd.Timestamp("2026-01-05")
pl = plan.set_index("week_start")["planned_units"]
for (line, w), grp in orders[in26].groupby(["product_line", "week_start"]):
    total = grp["units_ordered"].sum()
    if line == "drinkable_yogurt":
        cap = pl.loc[w]
    else:
        cap = int(total * rng.uniform(0.985, 1.0))
        cap = total if rng.random() < 0.6 else cap
    fill = min(1.0, cap / total)
    orders.loc[grp.index, "units_shipped"] = np.floor(grp["units_ordered"] * fill).astype(int)

cust.drop(columns="share").to_csv(DATA / "ch20_customers.csv", index=False)
orders.to_csv(DATA / "ch20_orders.csv", index=False)
plan.to_csv(DATA / "ch20_plan.csv", index=False)
events = weekly[["week_start", "product_line", "promo", "semana_santa", "pascua"]].copy()
events["week_start"] = events["week_start"].dt.date
events.to_csv(DATA / "ch20_calendar.csv", index=False)

# --------------------------------------------------------------- checks
check = orders.groupby(["product_line", "week_start"])["units_ordered"].sum()
w = weekly.assign(week_start=weekly["week_start"].dt.date).set_index(
    ["product_line", "week_start"])["units"]
assert (check.sort_index() == w.sort_index()).all()
print("orders", orders.shape, "plan", plan.shape)
print(plan.to_string(index=False))
