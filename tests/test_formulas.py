"""Formula anchors: values that would silently change every result if the code changed.

    uv run python -m pytest tests/ -q

Each test uses a toy case whose answer is known by hand.
"""
import numpy as np
import pandas as pd
import pytest

from analyze import design, metrics


def test_gini_of_sizes():
    # sum |n_i - n_j| over ordered pairs / (2 * groups * total) = 4 / 16
    assert metrics.gini([1, 3]) == pytest.approx(0.25)
    assert metrics.gini([5, 5, 5]) == 0.0


def test_argmax_upto_respects_the_cap():
    scan = {k: s for k, s in zip(range(metrics.KMIN, metrics.KMAX + 1),
                                 (0.1, 0.5, 0.9, 0.2, 0.2, 0.2, 0.2))}
    assert (metrics.KMIN, metrics.KMAX) == (2, 8)
    assert metrics.argmax_upto(scan, metrics.KMAX) == 4
    assert metrics.argmax_upto(scan, 3) == 3


@pytest.mark.parametrize("algo", metrics.ALGOS)
def test_compare_ext_on_a_shifted_copy(algo):
    # Three tight, far-apart groups. Shifting the data by c moves every centroid
    # by c and changes no spread or size: MCD = |c|, MVD = dG = RVD = 0.
    rng = np.random.default_rng(0)
    Xr = np.vstack([rng.normal(m, 0.1, (40, 2)) for m in ((0, 0), (10, 0), (0, 10))])
    c = np.array([0.3, 0.4])
    mcd, mvd, dg, rvd, _, _ = metrics.compare_ext(metrics.reference(Xr, 3, algo), Xr + c, 3, algo)
    assert mcd == pytest.approx(0.5)
    assert mvd == pytest.approx(0.0, abs=1e-12)
    assert dg == 0.0
    assert rvd == pytest.approx(0.0, abs=1e-12)


def test_bootstrap_seed():
    # Resample b of replicate r of scenario s is
    # default_rng([BASE_SEED, s, r, b]).integers(0, N, N).
    assert design.BASE_SEED == 20260929
    idx = design.bootstrap_indices(0, 1, 0, 1000)
    assert idx[:6].tolist() == [886, 515, 918, 346, 170, 682]


def test_scenario_index_table_matches_the_code():
    t = pd.read_csv(design.REPO / "results" / "scenario_index.csv")
    u = pd.DataFrame(design.unit_list(), columns=["s", *design.KEYS])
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
    for row in t.itertuples():
        assert design.scenario_tag(row.p, row.k, row.rho, row.sep, row.distribution) == row.scenario
