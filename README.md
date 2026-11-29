# Who Pays for Oil Shocks?

### Import dependence and the asymmetric growth effects of oil price increases, 1990–2022

![tests](https://github.com/szfzainab/oil-shocks-growth/actions/workflows/reproduce.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![data](https://img.shields.io/badge/data-100%25%20open-brightgreen)

**📄 [Read the paper (PDF)](paper/paper.pdf)** · Working paper draft, November 2026 · Syeda Zainab Fatima (LUMS)

---

## Key finding

Across **72 countries since 1990**, oil price spikes have not been a uniform drag on world growth. They **redistribute growth from oil importers to oil exporters**.

![Importers vs exporters](results/figures/fig2_importers_vs_exporters.png)

| After a 1-s.d. oil price shock (11.2 log points) | 4-year GDP effect | s.e. |
|---|---:|---:|
| Net oil **exporters** | **+3.2%** | 2.0 |
| Full oil **importers** | −0.4% | 1.2 |
| **Gap** (importer − exporter), year fixed effects | **−3.7 pp** | 1.2 |

- ✅ Robust in **7 alternative specifications** (gap from −3.0 to −5.1 pp, all |t| ≥ 2.2)
- ✅ **Placebo test passes:** the shock does not "predict" growth *before* it happened (gap 0.55 pp, s.e. 1.26)

## Research design in one paragraph

Oil shocks are common to every country in a year, but countries differ in how much oil they import. I measure each country's **net oil import dependence before the sample (1980–86)**, so it cannot respond to later prices, and estimate **panel local projections** (Jordà 2005) of cumulative GDP growth on the **Hamilton net oil price increase** interacted with that dependence. Adding **year fixed effects** absorbs every global shock (world recessions, 2008, COVID), so the importer–exporter gap is identified purely from cross-country differences within the same year. Standard errors are **two-way clustered** by country and year.

## Reproduce everything with one command

```bash
git clone https://github.com/szfzainab/oil-shocks-growth.git
cd oil-shocks-growth
pip install -r requirements.txt
python run_all.py          # downloads data, builds panel, estimates, writes figures + tables
pytest                     # 5 checks on data construction and the estimator
cd paper && pdflatex paper.tex   # optional: rebuild the PDF (numbers are auto-inserted)
```

Every number in the paper is written by `run_all.py` into `results/tables/numbers.tex` and pulled into the LaTeX source, so **the paper cannot drift from the code**.

## Repository structure

```
├── run_all.py              # single entry point: data → estimates → figures → tables
├── src/
│   ├── data.py             # downloads raw data, builds shocks and the country panel
│   └── model.py            # panel local projections, two-way clustered errors
├── tests/test_pipeline.py  # shock definition, data sanity, estimator recovers known effects
├── data/processed/panel.csv
├── results/
│   ├── figures/            # fig1_oil_shocks.png, fig2_importers_vs_exporters.png
│   └── tables/             # CSV + LaTeX tables, headline.json, numbers.tex
└── paper/                  # paper.tex, paper.pdf
```

## Data (all open)

| Variable | Source |
|---|---|
| WTI and Brent spot prices, monthly | US EIA via [datasets/oil-prices](https://github.com/datasets/oil-prices) |
| US CPI inflation (deflator) | World Bank WDI via [datasets/inflation](https://github.com/datasets/inflation) |
| Real GDP | Maddison Project, via [Our World in Data](https://github.com/owid/energy-data) |
| Oil consumption and production | Energy Institute *Statistical Review of World Energy*, via Our World in Data |

## Limitations and next steps

- Shocks are not split into supply- vs demand-driven components (Kilian 2009). This is the main next step.
- Import dependence is a summary measure; fuel subsidies, exchange-rate regimes and sovereign wealth funds likely matter.
- 33 years of a common shock leaves the *level* responses imprecise; the year-FE *gap* is much tighter.

## Citation

```bibtex
@techreport{fatima2026oil,
  author = {Fatima, Syeda Zainab},
  title  = {Who Pays for Oil Shocks? Import Dependence and the Asymmetric Growth Effects of Oil Price Increases, 1990--2022},
  year   = {2026},
  type   = {Working paper},
  url    = {https://github.com/szfzainab/oil-shocks-growth}
}
```

*Code development was assisted by AI tools; all specifications and results were checked by the author. MIT licence.*
