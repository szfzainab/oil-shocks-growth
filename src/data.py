"""Download raw public data and build the analysis panel.

Sources (all open, version-controlled on GitHub):
  * WTI and Brent crude spot prices, monthly (EIA via datahub.io) -> datasets/oil-prices
  * US consumer-price inflation, annual (World Bank WDI)       -> datasets/inflation
  * Real GDP, oil consumption & production by country (OWID, from the
    Maddison Project and the Energy Institute Statistical Review) -> owid/energy-data
"""
from __future__ import annotations

from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC = ROOT / "data" / "raw", ROOT / "data" / "processed"

SOURCES = {
    "wti-monthly.csv": "https://raw.githubusercontent.com/datasets/oil-prices/main/data/wti-monthly.csv",
    "brent-monthly.csv": "https://raw.githubusercontent.com/datasets/oil-prices/main/data/brent-monthly.csv",
    "inflation-consumer.csv": "https://raw.githubusercontent.com/datasets/inflation/main/data/inflation-consumer.csv",
    "owid-energy-data.csv": "https://raw.githubusercontent.com/owid/energy-data/master/owid-energy-data.csv",
}

PRE_SAMPLE = (1980, 1986)   # import dependence measured BEFORE the estimation window
SAMPLE = (1988, 2022)       # first year with full lags .. last year of real GDP data
MIN_PRESAMPLE_OIL_TWH = 10  # drop micro-states with negligible oil use


def download(force: bool = False) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        path = RAW / name
        if force or not path.exists():
            print(f"downloading {name} ...")
            urllib.request.urlretrieve(url, path)


def us_cpi_index() -> pd.Series:
    """US CPI level (2010 = 100) built by chaining annual inflation rates."""
    inf = pd.read_csv(RAW / "inflation-consumer.csv")
    us = inf[inf["Country Code"] == "USA"].set_index("Year")["Inflation"].sort_index()
    level = (1 + us / 100).cumprod()
    return 100 * level / level.loc[2010]


def oil_shocks(benchmark: str = "wti") -> pd.DataFrame:
    """Annual real Brent price and two shock measures.

    d_oil : 100 x log change in the real oil price (symmetric shock)
    nopi  : Hamilton (1996, 2003) net oil price increase: how far (in log points x100)
            this year's real price exceeds its maximum over the previous 3 years,
            zero otherwise. Captures the idea that only *surprising* increases matter.
    """
    b = pd.read_csv(RAW / f"{benchmark}-monthly.csv", parse_dates=["Date"])
    full_years = b.groupby(b.Date.dt.year).size().loc[lambda s: s == 12].index
    b = b[b.Date.dt.year.isin(full_years)]          # annual means from complete years only
    nominal = b.groupby(b.Date.dt.year)["Price"].mean()
    cpi = us_cpi_index()
    real = (nominal / cpi * 100).dropna()
    lr = 100 * np.log(real)
    out = pd.DataFrame({"real_oil": real, "d_oil": lr.diff()})
    prev_max = lr.shift(1).rolling(3, min_periods=3).max()
    out["nopi"] = (lr - prev_max).clip(lower=0)
    out.index.name = "year"
    return out


def build_panel() -> pd.DataFrame:
    e = pd.read_csv(RAW / "owid-energy-data.csv",
                    usecols=["country", "year", "iso_code", "gdp", "population",
                             "oil_consumption", "oil_production"])
    e = e[e.iso_code.notna() & ~e.iso_code.str.startswith("OWID", na=False)]

    pre = e[e.year.between(*PRE_SAMPLE)].groupby("iso_code")[["oil_consumption", "oil_production"]].mean()
    pre = pre.dropna(subset=["oil_consumption"])
    pre = pre[pre.oil_consumption >= MIN_PRESAMPLE_OIL_TWH]
    pre["oil_production"] = pre["oil_production"].fillna(0)
    # Net import dependence: +1 = imports all oil it uses, 0 = self-sufficient, <0 = net exporter.
    pre["import_dep"] = ((pre.oil_consumption - pre.oil_production) / pre.oil_consumption).clip(-1, 1)
    pre["importer"] = (pre.import_dep > 0).astype(int)

    g = e[e.iso_code.isin(pre.index)].sort_values(["iso_code", "year"]).copy()
    g["lgdp"] = 100 * np.log(g.gdp)
    g["growth"] = g.groupby("iso_code").lgdp.diff()
    g = g.merge(pre[["import_dep", "importer"]], left_on="iso_code", right_index=True)
    g = g.merge(oil_shocks("wti"), left_on="year", right_index=True, how="left")
    brent = oil_shocks("brent").add_suffix("_brent")
    g = g.merge(brent[["d_oil_brent", "nopi_brent"]], left_on="year", right_index=True, how="left")
    g = g[g.year.between(SAMPLE[0] - 3, SAMPLE[1])]
    g = g[["country", "iso_code", "year", "lgdp", "growth", "import_dep", "importer",
           "real_oil", "d_oil", "nopi", "d_oil_brent", "nopi_brent"]].dropna(subset=["lgdp"])
    PROC.mkdir(parents=True, exist_ok=True)
    g.to_csv(PROC / "panel.csv", index=False)
    return g


if __name__ == "__main__":
    download()
    p = build_panel()
    print(f"panel: {p.iso_code.nunique()} countries, {p.year.min()}-{p.year.max()}, {len(p)} rows")
