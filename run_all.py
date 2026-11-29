"""One command reproduces every number, table and figure in the paper.

    python run_all.py            # uses cached raw data if present
    python run_all.py --refresh  # re-downloads raw data first
"""
from pathlib import Path
import sys
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from data import download, build_panel                      # noqa: E402
from model import (local_projections, shock_sd, prepare, _within,  # noqa: E402
                   WAR_ECONOMIES, TRANSITION_ECONOMIES)

ROOT = Path(__file__).resolve().parent
FIG, TAB = ROOT / "results" / "figures", ROOT / "results" / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

# Journal style: serif type, boxed axes, inward ticks, no fill-heavy gridlines.
BLUE, ORANGE, GREY, INK, INK2 = "#00897b", "#c2410c", "#9e9e9e", "#1c1c1c", "#4a4a4a"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 10,
    "mathtext.fontset": "dejavuserif",
    "axes.edgecolor": INK, "axes.linewidth": 0.8, "axes.labelcolor": INK, "xtick.color": INK,
    "ytick.color": INK, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True, "axes.titleweight": "normal",
    "axes.titlecolor": INK, "axes.titlesize": 10.5, "axes.grid": False,
    "legend.frameon": False, "savefig.bbox": "tight",
})
Z = 1.645  # 90% bands, the convention in the local-projection literature


def main(refresh: bool = False) -> dict:
    download(force=refresh)
    panel = build_panel()
    panel["imp_bin"] = panel.importer * 2 - 1
    sd = shock_sd(panel, "nopi")
    H = 4
    stats = {"shock_sd_nopi": sd, "shock_sd_doil": shock_sd(panel, "d_oil")}

    # ---------- Figure 1: the oil price and the shock series ----------
    yr = panel.drop_duplicates("year").set_index("year").sort_index().loc[1987:2022]
    fig, ax = plt.subplots(2, 1, figsize=(8, 5.2), sharex=True,
                           gridspec_kw={"height_ratios": [1.3, 1]})
    ax[0].plot(yr.index, yr.real_oil, color=INK, lw=2)
    ax[0].set(title="Real WTI oil price (2010 US$ per barrel)", ylabel="US$")
    ax[1].bar(yr.index, yr.nopi.fillna(0), color=ORANGE, width=0.7)
    ax[1].set(title="Hamilton net oil price increase (shock, log points)", ylabel="log pts")
    ax[1].set_ylim(0, 42)
    for y, lab in [(1990, "Gulf War"), (2006, "2004-08 boom"), (2022, "Ukraine war")]:
        ax[1].annotate(lab, (y, 36 if y == 2006 else yr.nopi.fillna(0).get(y, 0) + 2),
                       ha="right" if y == 2022 else "center", fontsize=8, color=INK2)
    fig.savefig(FIG / "fig1_oil_shocks.png", dpi=170)
    plt.close(fig)

    # ---------- Main estimates ----------
    pooled = local_projections(panel, "nopi", H, "pooled")
    yfe = local_projections(panel, "nopi", H, "year_fe")
    pooled.to_csv(TAB / "lp_pooled_nopi.csv", index=False)
    yfe.to_csv(TAB / "lp_yearfe_nopi.csv", index=False)

    # Figure 2: importers vs exporters, response to a 1-s.d. shock
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=False)
    a = ax[0]
    for key, col, lab in [("exporter", ORANGE, "Net exporter (M = -1)"),
                          ("importer", BLUE, "Full importer (M = +1)")]:
        m, s = pooled[key] * sd, pooled[f"{key}_se"] * sd
        a.fill_between(pooled.h, m - Z * s, m + Z * s, color=col, alpha=0.12, lw=0)
        a.plot(pooled.h, m - Z * s, color=col, lw=0.8, ls=":")
        a.plot(pooled.h, m + Z * s, color=col, lw=0.8, ls=":")
        a.plot(pooled.h, m, color=col, lw=2, marker="s" if key == "importer" else "D", ms=5, label=lab)
    a.axhline(0, color=GREY, lw=0.8, ls="--")
    a.set(title="GDP response to a 1-s.d. oil shock", xlabel="Years after shock",
          ylabel="% change in real GDP", xticks=range(H + 1))
    a.legend(frameon=False, loc="upper left")
    a = ax[1]
    m, s = 2 * yfe.c * sd, 2 * yfe.c_se * sd
    a.fill_between(yfe.h, m - Z * s, m + Z * s, color=BLUE, alpha=0.12, lw=0)
    a.plot(yfe.h, m - Z * s, color=BLUE, lw=0.8, ls=":")
    a.plot(yfe.h, m + Z * s, color=BLUE, lw=0.8, ls=":")
    a.plot(yfe.h, m, color=BLUE, lw=2, marker="s", ms=5, label="Importer minus exporter")
    a.axhline(0, color=GREY, lw=0.8, ls="--")
    a.set(title="Importer minus exporter (year FE)", xlabel="Years after shock",
          ylabel="Percentage points", xticks=range(H + 1))
    a.legend(frameon=False, loc="lower left")
    fig.savefig(FIG / "fig2_importers_vs_exporters.png", dpi=170)
    plt.close(fig)

    # ---------- Robustness (h = 4 differential, year-FE spec) ----------
    specs = {
        "Baseline (NOPI, WTI)": dict(shock="nopi"),
        "Symmetric shock: 100 x d log real price": dict(shock="d_oil"),
        "Brent instead of WTI": dict(shock="nopi_brent"),
        "Include Iraq and Kuwait": dict(shock="nopi", exclude=[]),
        "Drop 16 transition economies": dict(shock="nopi", exclude=WAR_ECONOMIES + TRANSITION_ECONOMIES),
        "Binary importer dummy (+1 / -1)": dict(shock="nopi", dep="imp_bin"),
        "Shocks from 2000 onward only": dict(shock="nopi", years=(2000, 2022)),
    }
    rob = []
    for name, kw in specs.items():
        r = local_projections(panel, H=H, spec="year_fe", **kw).iloc[-1]
        k = shock_sd(panel, kw["shock"])
        rob.append({"specification": name, "gap_pp_per_sd": 2 * r.c * k, "se": 2 * r.c_se * k,
                    "t": r.c / r.c_se, "obs": int(r.n), "countries": int(r.countries)})
    rob = pd.DataFrame(rob)
    rob.to_csv(TAB / "robustness.csv", index=False)

    # ---------- Placebo: does the FUTURE shock "predict" PAST growth? ----------
    d = prepare(panel, "nopi", 0)
    d = d.sort_values(["iso_code", "year"])
    d["pre_growth"] = d.groupby("iso_code").lgdp.shift(1) - d.groupby("iso_code").lgdp.shift(4)
    s = d[d.year.between(1990, 2022)].dropna(subset=["pre_growth", "SM"])
    w = _within(s, ["pre_growth", "SM"], ["iso_code", "year"])
    g = np.column_stack([pd.factorize(s.iso_code)[0], pd.factorize(s.year)[0]])
    pf = sm.OLS(w.pre_growth.to_numpy(), w[["SM"]].to_numpy()).fit(
        cov_type="cluster", cov_kwds={"groups": g})
    stats["placebo_gap_pp_per_sd"] = float(2 * pf.params[0] * sd)
    stats["placebo_se"] = float(2 * pf.bse[0] * sd)
    stats["placebo_t"] = float(pf.tvalues[0])

    # ---------- Headline numbers ----------
    last = pooled.iloc[-1]
    stats.update({
        "countries": int(yfe.countries.iloc[0]), "obs_h0": int(yfe.n.iloc[0]),
        "exporter_h4_pct": float(last.exporter * sd), "exporter_h4_se": float(last.exporter_se * sd),
        "importer_h4_pct": float(last.importer * sd), "importer_h4_se": float(last.importer_se * sd),
        "gap_h4_pp": float(2 * yfe.c.iloc[-1] * sd), "gap_h4_se": float(2 * yfe.c_se.iloc[-1] * sd),
        "gap_h0_pp": float(2 * yfe.c.iloc[0] * sd), "gap_h0_se": float(2 * yfe.c_se.iloc[0] * sd),
    })
    (TAB / "headline.json").write_text(json.dumps(stats, indent=2))
    macro = {"ShockSD": f"{sd:.1f}", "NCountries": str(stats["countries"]),
             "NObs": str(stats["obs_h0"]),
             "ExpH": f"{stats['exporter_h4_pct']:.1f}", "ExpHse": f"{stats['exporter_h4_se']:.1f}",
             "ImpH": f"{stats['importer_h4_pct']:.1f}", "ImpHse": f"{stats['importer_h4_se']:.1f}",
             "GapH": f"{stats['gap_h4_pp']:.1f}", "GapHse": f"{stats['gap_h4_se']:.1f}",
             "GapZero": f"{stats['gap_h0_pp']:.1f}", "GapZerose": f"{stats['gap_h0_se']:.1f}",
             "Placebo": f"{stats['placebo_gap_pp_per_sd']:.2f}", "Placebose": f"{stats['placebo_se']:.2f}",
             "RobMin": f"{rob.gap_pp_per_sd.max():.1f}", "RobMax": f"{rob.gap_pp_per_sd.min():.1f}",
             "RobTmin": f"{rob.t.abs().min():.1f}"}
    (TAB / "numbers.tex").write_text(
        "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macro.items()) + "\n")
    write_latex_tables(pooled, yfe, rob, sd)
    return stats


def write_latex_tables(pooled, yfe, rob, sd):
    lines = [r"\begin{tabular}{lccccc}", r"\toprule",
             r"Horizon $h$ (years) & 0 & 1 & 2 & 3 & 4 \\ \midrule"]

    def row(label, m, s):
        est = " & ".join(f"{v:.2f}" for v in m)
        ses = " & ".join(f"({v:.2f})" for v in s)
        return [label + " & " + est + r" \\", " & " + ses + r" \\"]

    lines += row("Net exporter ($M=-1$)", pooled.exporter * sd, pooled.exporter_se * sd)
    lines += row("Full importer ($M=+1$)", pooled.importer * sd, pooled.importer_se * sd)
    lines += [r"\midrule"]
    lines += row("Gap, year FE (importer $-$ exporter)", 2 * yfe.c * sd, 2 * yfe.c_se * sd)
    lines += [r"\midrule",
              "Observations & " + " & ".join(str(int(n)) for n in yfe.n) + r" \\",
              r"\bottomrule", r"\end{tabular}"]
    (TAB / "table1_main.tex").write_text("\n".join(lines))

    r = [r"\begin{tabular}{lcccc}", r"\toprule",
         r"Specification & Gap at $h=4$ (pp) & s.e. & Obs. & Countries \\ \midrule"]
    for _, x in rob.iterrows():
        r.append(f"{x.specification} & {x.gap_pp_per_sd:.2f} & ({x.se:.2f}) & {x.obs} & {x.countries} \\\\")
    r += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "table2_robustness.tex").write_text("\n".join(r))


if __name__ == "__main__":
    out = main(refresh="--refresh" in sys.argv)
    print(json.dumps(out, indent=2))
    print(pd.read_csv(TAB / "robustness.csv").round(2).to_string(index=False))
