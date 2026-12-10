"""Chapter 17 -- pull the real commodity and exchange-rate series.

Run once in Colab (or any machine with internet). Writes
data/ch17_commodity_prices.csv: one row per month, 2015-01 onward.

Sources
- FRED keyless CSV endpoint (no API key needed):
    PMAIZMTUSDM      global price of maize, USD per metric ton (IMF)
    PSOILUSDM        global price of soybean oil, USD per metric ton (IMF)
    MHHNGSP          Henry Hub natural gas spot, USD per MMBtu (EIA)
    PCU325211325211  PPI, plastics material and resin manufacturing (BLS)
    GASDESW          US No. 2 diesel retail price, USD per gallon, weekly (EIA)
- Frankfurter (ECB reference rates), USD->MXN, daily, averaged by month
"""
from io import StringIO
from pathlib import Path

import pandas as pd
import requests

START = "2015-01-01"
OUT = Path("data/ch17_commodity_prices.csv")

FRED_SERIES = {
    "PMAIZMTUSDM": "corn_usd_t",
    "PSOILUSDM": "soyoil_usd_t",
    "MHHNGSP": "gas_usd_mmbtu",
    "PCU325211325211": "resin_ppi",
    "GASDESW": "diesel_usd_gal",
}


def fred_series(series_id: str) -> pd.Series:
    """Download one FRED series as a monthly-average pandas Series."""
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv"
    r = requests.get(url, params={"id": series_id, "cosd": START}, timeout=60)
    r.raise_for_status()
    df = pd.read_csv(StringIO(r.text))
    date_col = df.columns[0]                      # 'observation_date' or 'DATE'
    df[date_col] = pd.to_datetime(df[date_col])
    values = pd.to_numeric(df[series_id], errors="coerce")  # '.' marks missing
    s = pd.Series(values.values, index=df[date_col])
    return s.resample("MS").mean()                # weekly diesel -> monthly


def frankfurter_usd_mxn() -> pd.Series:
    """Daily USD->MXN from Frankfurter, averaged to month starts."""
    end = pd.Timestamp.today().strftime("%Y-%m-%d")
    url = f"https://api.frankfurter.dev/v1/{START}..{end}"
    r = requests.get(url, params={"base": "USD", "symbols": "MXN"}, timeout=60)
    r.raise_for_status()
    rates = r.json()["rates"]
    s = pd.Series({pd.Timestamp(d): v["MXN"] for d, v in rates.items()})
    return s.sort_index().resample("MS").mean()


def main() -> None:
    cols = {name: fred_series(sid) for sid, name in FRED_SERIES.items()}
    cols["usd_mxn"] = frankfurter_usd_mxn()
    prices = pd.DataFrame(cols)
    prices.index.name = "month"
    prices = prices.dropna()                      # keep months where all exist
    OUT.parent.mkdir(exist_ok=True)
    prices.round(4).to_csv(OUT)
    print(prices.shape)
    print(prices.loc["2020-12":"2021-04"])
    print(prices.tail(3))


if __name__ == "__main__":
    main()
