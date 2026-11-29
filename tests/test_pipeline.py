"""Checks that the data construction is correct and the estimator recovers known truths."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import data  # noqa: E402
from model import local_projections  # noqa: E402


@pytest.fixture(scope="module")
def panel():
    data.download()
    return data.build_panel()


def test_nopi_matches_definition(panel):  # panel fixture ensures raw data is downloaded
    s = data.oil_shocks("wti")
    lr = 100 * np.log(s.real_oil)
    for t in s.index[4:]:
        expected = max(0.0, lr[t] - max(lr[t - 1], lr[t - 2], lr[t - 3]))
        assert s.nopi[t] == pytest.approx(expected, abs=1e-9)


def test_known_shock_years(panel):
    yr = panel.drop_duplicates("year").set_index("year")
    assert yr.nopi[2008] > 20 and yr.nopi[2022] > 20      # 2008 spike, 2022 Ukraine war
    assert yr.nopi[2009] == 0 and yr.nopi[2015] == 0      # collapses are not "increases"


def test_import_dependence_sensible(panel):
    m = panel.drop_duplicates("iso_code").set_index("iso_code").import_dep
    assert m.between(-1, 1).all()
    assert m["SAU"] == -1 and m["NOR"] == -1
    assert m["JPN"] > 0.95 and m["DEU"] > 0.9 and m["PAK"] > 0.5


def test_panel_has_no_duplicate_country_years(panel):
    assert not panel.duplicated(["iso_code", "year"]).any()


def _simulated_panel(c_true=-0.2, b_true=0.1, n=60, T=40, seed=0):
    """Panel where we KNOW the true contemporaneous response to the shock."""
    rng = np.random.default_rng(seed)
    years = np.arange(1980, 1980 + T)
    S = np.clip(rng.normal(5, 10, T), 0, None)
    common = rng.normal(0, 1, T)                       # global business cycle
    M = rng.uniform(-1, 1, n)
    rows = []
    for i in range(n):
        lgdp = 100.0
        a = rng.normal(2, 1)
        for t, y in enumerate(years):
            g = a + (b_true + c_true * M[i]) * S[t] + common[t] + rng.normal(0, 1)
            lgdp += g
            rows.append((f"C{i}", y, lgdp, g, M[i], S[t]))
    return pd.DataFrame(rows, columns=["iso_code", "year", "lgdp", "growth", "import_dep", "nopi"])


def test_lp_recovers_known_effects():
    p = _simulated_panel()
    pooled = local_projections(p, "nopi", 0, "pooled", exclude=[], years=(1983, 2019)).iloc[0]
    assert pooled.c == pytest.approx(-0.2, abs=0.02)
    yfe = local_projections(p, "nopi", 0, "year_fe", exclude=[], years=(1983, 2019)).iloc[0]
    assert yfe.c == pytest.approx(-0.2, abs=0.02)
    assert abs(yfe.c / yfe.c_se) > 5
