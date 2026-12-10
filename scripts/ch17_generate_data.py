"""Chapter 17 -- seeded synthetic company data for Totopos La Sierra.

Reads the real price series in data/ch17_commodity_prices.csv and writes:
  data/ch17_inputs.csv           bill of materials, per kg of finished chips
  data/ch17_purchase_prices.csv  monthly price Totopos paid for each input (MXN)
  data/ch17_suppliers.csv        supplier attributes
  data/ch17_deliveries.csv       one row per scheduled delivery, 2018-01 .. last month
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 1717
DATA = Path("data")
rng = np.random.default_rng(SEED)

prices = pd.read_csv(DATA / "ch17_commodity_prices.csv",
                     parse_dates=["month"], index_col="month")
fx = prices["usd_mxn"]

# ---------------------------------------------------------------- inputs
# qty: units of input per kg of chips. Base prices are set by the formulas
# below; the table documents the commodity link and currency of each input.
inputs = pd.DataFrame([
    ("corn",      "kg",    1.10,  "corn_usd_t",     "USD"),
    ("oil",       "kg",    0.25,  "soyoil_usd_t",   "USD"),
    ("gas",       "MMBtu", 0.0035, "gas_usd_mmbtu", "USD"),
    ("film",      "kg",    0.040, "resin_ppi",      "USD"),
    ("freight",   "kg",    1.00,  "diesel_usd_gal", "MXN"),
    ("labor_ovh", "kg",    1.00,  None,             "MXN"),
], columns=["input", "unit", "qty_per_kg", "linked_series", "currency"])


def lagmix(s: pd.Series, weights) -> pd.Series:
    """Weighted mix of current and lagged values (contract pass-through)."""
    return sum(w * s.shift(k) for k, w in enumerate(weights))


def noisy(s: pd.Series, sd: float) -> pd.Series:
    return s * np.exp(rng.normal(0, sd, len(s)))


paid = pd.DataFrame(index=prices.index)
# corn: delivered = world price + fixed basis (freight, handling), forward-bought
paid["corn"] = noisy(lagmix((prices.corn_usd_t + 85) * fx / 1000,
                            [0.10, 0.30, 0.35, 0.25]), 0.015)
paid["oil"] = noisy(lagmix((prices.soyoil_usd_t + 180) * fx / 1000,
                           [0.30, 0.50, 0.20]), 0.020)
# gas: spot-indexed, Henry Hub plus transport to Chihuahua
paid["gas"] = noisy((prices.gas_usd_mmbtu + 1.6) * fx, 0.030)
ppi19 = prices.resin_ppi["2019"].mean()
paid["film"] = noisy(lagmix(2.4 * prices.resin_ppi / ppi19 * fx,
                            [0.0, 0.20, 0.40, 0.40]), 0.020)
# freight: domestic carriers, Mexican diesel prices are smoothed -> partial pass-through
d19 = prices.diesel_usd_gal["2019"].mean()
fx19 = fx["2019"].mean()
paid["freight"] = noisy(0.80 * lagmix((prices.diesel_usd_gal * fx / (d19 * fx19)) ** 0.35,
                                      [0.6, 0.4]), 0.015)
years = (prices.index.year - 2019) + (prices.index.month - 1) / 12
paid["labor_ovh"] = noisy(pd.Series(6.0 * 1.05 ** years, index=prices.index), 0.010)
paid = paid.dropna().round(4)
paid.index.name = "month"

# ---------------------------------------------------------------- suppliers
suppliers = pd.DataFrame([
    # id, name, input, size, cross_border, gas_intensive, single_source, deliveries/month
    ("S01", "Granos del Bravo",            "corn", "large", 1, 0, 0, 8),
    ("S02", "Comercializadora Delicias",   "corn", "small", 0, 0, 0, 8),
    ("S03", "Harinas del Norte",           "corn", "large", 0, 1, 0, 4),
    ("S04", "Aceites Monterrey",           "oil",  "large", 0, 1, 0, 6),
    ("S05", "Refinadora Paso del Norte",   "oil",  "small", 1, 1, 0, 6),
    ("S06", "Empaques Flexibles de Juarez", "film", "small", 1, 1, 1, 4),
    ("S07", "PoliFilm del Norte",          "film", "large", 0, 1, 1, 4),
    ("S08", "Cartones Chihuahua",          "cartons", "small", 0, 1, 1, 4),
    ("S09", "Sazonadores del Norte",       "seasoning", "small", 0, 0, 1, 4),
], columns=["supplier_id", "supplier_name", "input", "size", "cross_border",
            "gas_intensive", "single_source", "deliveries_per_month"])

# ---------------------------------------------------------------- deliveries
gas_ratio = prices.gas_usd_mmbtu / prices.gas_usd_mmbtu.shift(1).rolling(12).mean()
diesel_ratio = prices.diesel_usd_gal / prices.diesel_usd_gal.shift(1).rolling(12).mean()
months = prices.loc["2018-01":].index

rows = []
for m in months:
    g, dz = gas_ratio[m], diesel_ratio[m]
    for s in suppliers.itertuples():
        small = s.size == "small"
        stress = max(0.0, g - 1.35)               # threshold: gas 35% above its trend
        logit = (-3.1 + 0.6 * small + 0.4 * s.cross_border
                 + 1.2 * (dz - 1) + 0.3 * (m.month == 12)
                 + s.gas_intensive * stress * (5.0 if small else 1.0))
        p_late = 1 / (1 + np.exp(-logit))
        for k in range(s.deliveries_per_month):
            day = int(1 + k * 28 / s.deliveries_per_month + rng.integers(0, 3))
            late = rng.random() < p_late
            if late:
                # stressed late deliveries run longer
                mean_days = 2.0 + (8.0 * stress * s.gas_intensive * (2 if small else 1))
                days_late = 3 + int(rng.gamma(2.0, mean_days / 2.0))
            else:
                days_late = int(rng.integers(0, 3))  # 0-2 days counts as on time
            rows.append((s.supplier_id, m.strftime("%Y-%m"),
                         (m + pd.Timedelta(days=day - 1)).strftime("%Y-%m-%d"),
                         days_late))

deliveries = pd.DataFrame(rows, columns=["supplier_id", "month",
                                         "scheduled_date", "days_late"])
deliveries.insert(0, "delivery_id", [f"D{i:05d}" for i in range(1, len(deliveries) + 1)])

DATA.mkdir(exist_ok=True)
inputs.to_csv(DATA / "ch17_inputs.csv", index=False)
paid.to_csv(DATA / "ch17_purchase_prices.csv")
suppliers.to_csv(DATA / "ch17_suppliers.csv", index=False)
deliveries.to_csv(DATA / "ch17_deliveries.csv", index=False)

if __name__ == "__main__":
    print(paid.shape, suppliers.shape, deliveries.shape)
    print("late share:", (deliveries.days_late >= 3).mean().round(4))
