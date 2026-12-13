"""Chapter 18 -- eight more weeks of drinkable-yogurt shipments.

Extends the Chapter 10 series from 29 December 2025 to 16 February 2026
without changing any of its 260 weeks: the Chapter 10 generator is rerun
as is, its AR(1) noise for drinkable yogurt is recorded, and the new weeks
continue that noise with a separate seed.
Run from the repository root:  python scripts/ch18_extend_data.py
Writes data/ch18_new_weeks.csv (same columns as lacteos_weekly_demand.csv).
"""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import ch10_generate_data as g

NEW_WEEKS, SEED = 8, 20261017 + 18

# Rerun Chapter 10 and keep the yogurt noise path
noise = {}
ar1 = g.ar1
def recording_ar1(n, phi, sd, rng):
    x = ar1(n, phi, sd, rng)
    noise.setdefault("yogurt", x)       # yogurt is the first line
    return x
g.ar1 = recording_ar1
with tempfile.TemporaryDirectory() as tmp:       # the rerun writes scratch copies
    g.main(f"{tmp}/demand.csv", f"{tmp}/index.csv")
g.ar1 = ar1

base, gr, a1, ph1, a2, dec, ss, pas, summ, lift, phi, sd = g.LINES["drinkable_yogurt"]
rng = np.random.default_rng(SEED)
weeks = pd.date_range("2025-12-29", periods=NEW_WEEKS, freq="W-MON")
t = np.arange(g.N_WEEKS, g.N_WEEKS + NEW_WEEKS) / 52.18
angle = 2 * np.pi * weeks.dayofyear / 365.25
december = ((weeks.month == 12) & (weeks + pd.Timedelta(days=6) >= pd.Timestamp("2025-12-08"))).astype(int)
promo = np.zeros(NEW_WEEKS, dtype=int)
promo[int(rng.integers(3, NEW_WEEKS))] = 1        # one promotion, never in December
x, e = noise["yogurt"][-1], rng.normal(0, sd, NEW_WEEKS)
ar = []
for k in range(NEW_WEEKS):
    x = phi * x + e[k]; ar.append(x)
post = np.r_[0, promo[:-1]] * (1 - promo)
log_y = (np.log(base) + gr * t + a1 * np.sin(angle + ph1) + a2 * np.sin(2 * angle)
         + dec * december + lift * promo - 0.06 * post + np.array(ar))
new = pd.DataFrame({"week_start": weeks.date, "product_line": "drinkable_yogurt",
                    "units": np.round(np.exp(log_y)).astype(int), "promo": promo,
                    "semana_santa": 0, "pascua": 0})
new.to_csv(Path("data") / "ch18_new_weeks.csv", index=False)
print(new)
