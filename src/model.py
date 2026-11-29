"""Panel local projections (Jorda 2005) of cumulative GDP growth on oil price shocks.

For horizons h = 0..H we estimate

  y_{i,t+h} - y_{i,t-1} = a_i^h + b^h S_t + c^h (S_t x M_i)
                          + sum_{l=1..2} [ r_l^h g_{i,t-l} + q_l^h S_{t-l} + k_l^h S_{t-l} M_i ] + e

y   = 100 x log real GDP, g = annual growth, S = oil shock, M = net oil import dependence
(pre-sample 1980-86, in [-1, 1]).

Two specifications:
  "pooled":  as above.  b^h is the response of a self-sufficient economy (M = 0);
             b^h + c^h the response of a full importer (M = 1).
  "year_fe": adds year fixed effects. b^h is absorbed, but c^h, the *differential*
             importer-vs-exporter response, is identified purely from cross-country
             variation within a year, so it is robust to any shock common to all
             countries (global recessions, financial crises, world demand).

Standard errors are two-way clustered by country and year (Cameron, Gelbach & Miller
2011), because the shock is common to all countries in a year.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

WAR_ECONOMIES = ["IRQ", "KWT"]   # GDP paths dominated by the 1990-91 and 2003 wars


def prepare(panel: pd.DataFrame, shock: str, H: int, exclude=WAR_ECONOMIES) -> pd.DataFrame:
    d = panel[~panel.iso_code.isin(exclude or [])].sort_values(["iso_code", "year"]).copy()
    grp = d.groupby("iso_code")
    d["S"] = d[shock]
    d["SM"] = d.S * d.import_dep
    for l in (1, 2):
        d[f"g_l{l}"] = grp.growth.shift(l)
        d[f"S_l{l}"] = grp.S.shift(l)
        d[f"SM_l{l}"] = grp.SM.shift(l)
    base = grp.lgdp.shift(1)
    for h in range(H + 1):
        d[f"y_h{h}"] = grp.lgdp.shift(-h) - base
    return d


def _within(df: pd.DataFrame, cols: list[str], by: list[str]) -> pd.DataFrame:
    """Absorb fixed effects (alternating projections; exact for one-way)."""
    out = df[cols].copy()
    for _ in range(200 if len(by) > 1 else 1):
        prev = out.to_numpy().copy()
        for b in by:
            out = out - out.groupby(df[b]).transform("mean")
        if np.max(np.abs(out.to_numpy() - prev)) < 1e-10:
            break
    return out


TRANSITION_ECONOMIES = ["AZE", "BLR", "BGR", "CZE", "EST", "HUN", "KAZ", "LVA", "LTU",
                        "POL", "ROU", "RUS", "SVK", "TKM", "UKR", "UZB"]


def local_projections(panel: pd.DataFrame, shock: str = "nopi", H: int = 4,
                      spec: str = "pooled", exclude=WAR_ECONOMIES,
                      years: tuple[int, int] = (1990, 2022),
                      dep: str = "import_dep") -> pd.DataFrame:
    panel = panel.assign(import_dep=panel[dep])
    d = prepare(panel, shock, H, exclude)
    if spec == "pooled":
        controls = ["g_l1", "g_l2", "S_l1", "S_l2", "SM_l1", "SM_l2"]
        rhs = ["S", "SM"] + controls
    else:  # common shock and its lags are absorbed by the year effects
        controls = ["g_l1", "g_l2", "SM_l1", "SM_l2"]
        rhs = ["SM"] + controls
    fe = ["iso_code"] if spec == "pooled" else ["iso_code", "year"]
    rows = []
    for h in range(H + 1):
        y = f"y_h{h}"
        s = d[d.year.between(*years)].dropna(subset=[y, "S", "SM"] + controls)
        w = _within(s, [y] + rhs, fe)
        groups = np.column_stack([pd.factorize(s.iso_code)[0], pd.factorize(s.year)[0]])
        fit = sm.OLS(w[y].to_numpy(), w[rhs].to_numpy()).fit(
            cov_type="cluster", cov_kwds={"groups": groups})
        res = dict(zip(rhs, fit.params)), dict(zip(rhs, fit.bse))
        V = pd.DataFrame(fit.cov_params(), index=rhs, columns=rhs)
        row = {"h": h, "n": int(fit.nobs), "countries": s.iso_code.nunique(),
               "c": res[0]["SM"], "c_se": res[1]["SM"]}
        if spec == "pooled":
            b, bse = res[0]["S"], res[1]["S"]
            imp = b + row["c"]
            imp_se = float(np.sqrt(V.loc["S", "S"] + V.loc["SM", "SM"] + 2 * V.loc["S", "SM"]))
            exp_ = b - row["c"]
            exp_se = float(np.sqrt(V.loc["S", "S"] + V.loc["SM", "SM"] - 2 * V.loc["S", "SM"]))
            row.update(b=b, b_se=bse, importer=imp, importer_se=imp_se,
                       exporter=exp_, exporter_se=exp_se)
        rows.append(row)
    return pd.DataFrame(rows)


def shock_sd(panel: pd.DataFrame, shock: str, years=(1990, 2022)) -> float:
    s = panel.drop_duplicates("year").set_index("year")[shock].loc[years[0]:years[1]]
    return float(s.std())
