"""Generate the Lacteos del Bajio weekly demand dataset for Chapter 10.

Run from the repository root: python scripts/ch10_generate_data.py
Writes lacteos_weekly_demand.csv and consumer_spending_index.csv.

Weekly shipments (units) of four product lines, January 2021 to December 2025.
Deterministic: the same seed always produces the same file.

Components, all built on the log scale (so seasonal effects are multiplicative):
  - level and mild upward trend (different by line)
  - annual seasonality from two Fourier harmonics
  - December lift (weeks overlapping 8 Dec - 31 Dec)
  - Semana Santa and Pascua weeks, which move with Easter
  - school summer break (flavored milk only)
  - promotion weeks (about eight a year), with a small post-promotion dip
  - AR(1) noise
"""
import numpy as np
import pandas as pd

SEED = 20261017
N_WEEKS = 260
START = "2021-01-04"  # first Monday of 2021

EASTER = {2021: "2021-04-04", 2022: "2022-04-17", 2023: "2023-04-09",
          2024: "2024-03-31", 2025: "2025-04-20"}

# name: (base units, annual growth, amp1, phase1, amp2, december, santa, pascua,
#        summer, promo lift, AR phi, noise sd)
LINES = {
    "drinkable_yogurt": (18000, 0.080, 0.10, 0.6, 0.04, 0.10, -0.18, -0.10, -0.06, 0.28, 0.80, 0.035),
    "fresh_cream":      (9500,  0.030, 0.05, 2.0, 0.02, 0.30,  0.04,  0.00,  0.00, 0.22, 0.45, 0.050),
    "panela_cheese":    (7200,  0.045, 0.04, 1.2, 0.02, 0.08,  0.25,  0.05,  0.00, 0.20, 0.50, 0.050),
    "flavored_milk":    (12500, 0.020, 0.08, 0.3, 0.03, 0.02, -0.22, -0.15, -0.20, 0.30, 0.60, 0.055),
}


def calendar():
    weeks = pd.date_range(START, periods=N_WEEKS, freq="W-MON")
    cal = pd.DataFrame({"week_start": weeks})
    end = weeks + pd.Timedelta(days=6)

    easter = pd.to_datetime(pd.Series(cal["week_start"].dt.year.map(EASTER)))
    # Holy Week runs Monday-Sunday ending on Easter; Pascua is the week after.
    holy_monday = easter - pd.Timedelta(days=6)
    cal["semana_santa"] = (cal["week_start"] == holy_monday).astype(int)
    cal["pascua"] = (cal["week_start"] == holy_monday + pd.Timedelta(days=7)).astype(int)

    dec_start = pd.to_datetime(cal["week_start"].dt.year.astype(str) + "-12-08")
    cal["december"] = ((end >= dec_start) & (cal["week_start"].dt.month == 12)).astype(int)

    doy = cal["week_start"].dt.dayofyear
    cal["summer_break"] = ((cal["week_start"].dt.month == 7) |
                           ((cal["week_start"].dt.month == 8) & (cal["week_start"].dt.day < 20))).astype(int)
    cal["t_years"] = np.arange(N_WEEKS) / 52.18
    cal["angle"] = 2 * np.pi * doy / 365.25
    return cal


def promotions(cal, rng):
    """About eight promotion weeks a year, never in December or Semana Santa."""
    promo = np.zeros(N_WEEKS, dtype=int)
    for year in range(2021, 2026):
        idx = cal.index[(cal["week_start"].dt.year == year) &
                        (cal["december"] == 0) & (cal["semana_santa"] == 0) &
                        (cal["pascua"] == 0)].to_numpy()
        picked = []
        while len(picked) < 8:
            c = rng.choice(idx)
            if all(abs(c - p) >= 3 for p in picked):
                picked.append(c)
        promo[picked] = 1
    return promo


def ar1(n, phi, sd, rng):
    e = rng.normal(0, sd, n)
    x = np.zeros(n)
    x[0] = e[0] / np.sqrt(1 - phi ** 2)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x


def consumer_index(rng, n_months=60, drift=0.004, sd=0.008):
    """Monthly consumer-spending index, 100 in Jan 2021: a random walk with drift
    in logs, generated independently of every demand series."""
    steps = rng.normal(drift, sd, n_months - 1)
    level = 100 * np.exp(np.r_[0, np.cumsum(steps)])
    return pd.DataFrame({"month": pd.date_range(START[:7], periods=n_months, freq="MS").date,
                         "consumer_spending_index": level.round(2)})


def main(path="lacteos_weekly_demand.csv", index_path="consumer_spending_index.csv"):
    rng = np.random.default_rng(SEED)
    cal = calendar()
    frames = []
    for name, (base, g, a1, ph1, a2, dec, ss, pas, summ, lift, phi, sd) in LINES.items():
        promo = promotions(cal, rng)
        post = np.r_[0, promo[:-1]] * (1 - promo)  # week after a promotion
        log_y = (np.log(base) + g * cal["t_years"]
                 + a1 * np.sin(cal["angle"] + ph1) + a2 * np.sin(2 * cal["angle"])
                 + dec * cal["december"] + ss * cal["semana_santa"]
                 + pas * cal["pascua"] + summ * cal["summer_break"]
                 + lift * promo - 0.06 * post
                 + ar1(N_WEEKS, phi, sd, rng))
        frames.append(pd.DataFrame({
            "week_start": cal["week_start"].dt.date,
            "product_line": name,
            "units": np.round(np.exp(log_y)).astype(int),
            "promo": promo,
            "semana_santa": cal["semana_santa"],
            "pascua": cal["pascua"],
        }))
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(path, index=False)
    consumer_index(np.random.default_rng(SEED + 1)).to_csv(index_path, index=False)
    return df


if __name__ == "__main__":
    d = main()
    print(d.shape)
    print(d.groupby("product_line")["units"].describe().round(0))
