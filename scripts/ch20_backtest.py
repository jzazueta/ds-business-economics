"""Chapter 20 -- the backtest behind the April update of Tomas's deck.

Reruns the rolling two-week-ahead forecast of Code Example 10.25 for the
51 weeks to 30 March 2026, on weekly totals summed from the order extract,
exactly as scripts/ch18_backtest.py does for the Chapter 18 deck.
Run from the repository root:  python scripts/ch20_backtest.py
Reads  data/ch20_orders.csv, data/lacteos_weekly_demand.csv, data/ch18_new_weeks.csv
Writes data/ch20_backtest_2026-03.csv
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")
DATA, HORIZON, LAST = Path("data"), 2, "2026-03-30"

o = pd.read_csv(DATA / "ch20_orders.csv", parse_dates=["week_start"])
o = o[o["product_line"] == "drinkable_yogurt"]
units = o.groupby("week_start")["units_ordered"].sum()
cal = pd.concat([pd.read_csv(DATA / f, parse_dates=["week_start"])
                 for f in ["lacteos_weekly_demand.csv", "ch18_new_weeks.csv"]])
cal = cal[cal["product_line"] == "drinkable_yogurt"].set_index("week_start")
flags = cal[["promo", "semana_santa", "pascua"]].reindex(units.index)
# The six new weeks: promotion on 9 March, Semana Santa on 30 March
flags.loc["2026-02-23":] = 0
flags.loc["2026-03-09", "promo"] = 1
flags.loc["2026-03-30", "semana_santa"] = 1
full = flags.assign(units=units)

y = np.log(full["units"]).asfreq("W-MON")
angle = 2 * np.pi * y.index.dayofyear / 365.25
X = pd.DataFrame({**{f"sin{k}": np.sin(k * angle) for k in range(1, 5)},
                  **{f"cos{k}": np.cos(k * angle) for k in range(1, 5)}},
                 index=y.index)
X = X.join(full[["promo", "semana_santa", "pascua"]].astype(float))
X.insert(0, "years", np.arange(len(X)) / 52)
X = sm.add_constant(X)
weeks = y.index[-51:]
mu, sigma = [], []
for week in weeks:
    target = y.index.get_loc(week)
    origin = target - HORIZON
    fit = SARIMAX(y.iloc[:origin + 1], order=(1, 0, 0),
                  exog=X.iloc[:origin + 1]).fit(disp=False, method="powell", maxiter=5000)
    step = fit.get_forecast(HORIZON, exog=X.iloc[origin + 1:target + 1])
    mu.append(step.predicted_mean.iloc[-1])
    sigma.append(step.se_mean.iloc[-1])
bt = pd.DataFrame({"actual": full["units"].loc[weeks].values, "mu": mu, "sigma": sigma,
                   "naive": full["units"].shift(52).loc[weeks].values}, index=weeks)
bt.index.name = "week_start"
bt.to_csv(DATA / "ch20_backtest_2026-03.csv")
print(bt.index[0].date(), "to", bt.index[-1].date())
