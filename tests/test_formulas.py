"""Formula anchors: values that would silently change every result if the code changed.

    uv run python -m pytest tests/ -q

Each test uses a toy case whose answer is known by hand.
"""
import numpy as np
import pandas as pd
import pytest

from synthclust import bootstrap_null as bn
from synthclust import recompute_metrics as rm
from synthclust.paths import REPO


def test_gini_of_sizes():
    # sum |n_i - n_j| over ordered pairs / (2 * groups * total) = 4 / 16
    assert rm.gini([1, 3]) == pytest.approx(0.25)
    assert rm.gini([5, 5, 5]) == 0.0


def test_argmax_upto_respects_the_cap():
    scan = {k: s for k, s in zip(range(rm.KMIN, rm.KMAX + 1),
                                 (0.1, 0.5, 0.9, 0.2, 0.2, 0.2, 0.2))}
    assert (rm.KMIN, rm.KMAX) == (2, 8)
    assert rm.argmax_upto(scan, rm.KMAX) == 4
    assert rm.argmax_upto(scan, 3) == 3


@pytest.mark.parametrize("algo", rm.ALGOS)
def test_compare_ext_on_a_shifted_copy(algo):
    # Three tight, far-apart groups. Shifting the data by c moves every centroid
    # by c and changes no spread or size: MCD = |c|, MVD = dG = RVD = 0.
    rng = np.random.default_rng(0)
    Xr = np.vstack([rng.normal(m, 0.1, (40, 2)) for m in ((0, 0), (10, 0), (0, 10))])
    c = np.array([0.3, 0.4])
    mcd, mvd, dg, rvd, _, _ = bn.compare_ext(bn.reference(Xr, 3, algo), Xr + c, 3, algo)
    assert mcd == pytest.approx(0.5)
    assert mvd == pytest.approx(0.0, abs=1e-12)
    assert dg == 0.0
    assert rvd == pytest.approx(0.0, abs=1e-12)


def test_bootstrap_seed():
    # Resample b of replicate r of scenario s is
    # default_rng([BASE_SEED, s, r, b]).integers(0, N, N).
    assert bn.BASE_SEED == 20260929
    idx = np.random.default_rng([bn.BASE_SEED, 0, 1, 0]).integers(0, 1000, 1000)
    assert idx[:6].tolist() == [886, 515, 918, 346, 170, 682]


def test_scenario_index_table_matches_the_code():
    t = pd.read_csv(REPO / "results" / "scenario_index.csv")
    u = pd.DataFrame(bn.unit_list(), columns=["s", "p", "k", "rho", "sep", "distribution", "rep"])
    u = u.drop(columns="rep").drop_duplicates()
    key = ["p", "k", "rho", "sep", "distribution"]
    for d in (t, u):
        d["rho"] = d["rho"].astype(float)
        d["sep"] = d["sep"].astype(float)
    m = t.merge(u, on=key, suffixes=("", "_code"), validate="one_to_one")
    assert len(m) == 144
    assert (m["s"] == m["s_code"]).all()
    assert sorted(t["g"]) == list(range(1, 145))
    assert t["scenario_seed"].is_unique
