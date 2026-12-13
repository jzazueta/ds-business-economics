"""Chapter 18 -- the two backtests behind Tomas's deck.

Reruns the rolling two-week-ahead forecast of Code Example 10.25 (calendar
regression with AR(1) errors) for the 51 weeks of 2025 and for the 51 weeks
to 16 February 2026, and adds last year's volume for each week as the
current-practice benchmark.
Run from the repository root:  python scripts/ch18_backtest.py
Reads  data/lacteos_weekly_demand.csv, data/ch18_new_weeks.csv
Writes data/ch18_backtest_2025.csv, data/ch18_backtest_2026-02.csv
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")
DATA, HORIZON = Path("data"), 2

d = pd.read_csv(DATA / "lacteos_weekly_demand.csv", parse_dates=["week_start"])
d = d[d["product_line"] == "drinkable_yogurt"]
new = pd.read_csv(DATA / "ch18_new_weeks.csv", parse_dates=["week_start"])
full = pd.concat([d, new]).set_index("week_start")


def backtest(last):
    df = full.loc[:last]
    y = np.log(df["units"]).asfreq("W-MON")
    angle = 2 * np.pi * y.index.dayofyear / 365.25
    X = pd.DataFrame({**{f"sin{k}": np.sin(k * angle) for k in range(1, 5)},
                      **{f"cos{k}": np.cos(k * angle) for k in range(1, 5)}},
                     index=y.index)
    X = X.join(df[["promo", "semana_santa", "pascua"]])
    X.insert(0, "years", np.arange(len(X)) / 52)
    X = sm.add_constant(X)
    weeks = y.index[-51:]
    mu, sigma = [], []
    for week in weeks:
        target = y.index.get_loc(week)
        origin = target - HORIZON
        fit = SARIMAX(y.iloc[:origin + 1], order=(1, 0, 0),
                      exog=X.iloc[:origin + 1]).fit(disp=False, method="powell",
                                                    maxiter=5000)
        step = fit.get_forecast(HORIZON, exog=X.iloc[origin + 1:target + 1])
        mu.append(step.predicted_mean.iloc[-1])
        sigma.append(step.se_mean.iloc[-1])
    return pd.DataFrame({"actual": df["units"].loc[weeks].values, "mu": mu,
                         "sigma": sigma,
                         "naive": df["units"].shift(52).loc[weeks].values},
                        index=weeks)


for last, name in [("2025-12-22", "ch18_backtest_2025.csv"),
                   ("2026-02-16", "ch18_backtest_2026-02.csv")]:
    bt = backtest(last)
    bt.to_csv(DATA / name)
    print(name, bt.index[0].date(), "to", bt.index[-1].date())
