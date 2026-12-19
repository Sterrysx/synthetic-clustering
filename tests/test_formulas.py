"""Formula anchors: values that would silently change every result if the code changed.

    uv run python -m pytest tests/ -q

Each test uses a toy case whose answer is known by hand.
"""
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import pairwise_distances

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


@pytest.mark.parametrize("algo", metrics.ALGOS)
def test_copyfree_scan_equals_sklearn_without_copies(algo):
    # With no repeated rows, copy-free a(i) divides by n_c - 1 as sklearn does.
    rng = np.random.default_rng(1)
    X = np.vstack([rng.normal(m, 1.0, (20, 2)) for m in ((0, 0), (4, 0), (0, 4))])
    scan, free = metrics.sil_scan_boot(X, algo, np.arange(len(X)))
    assert scan == free == metrics.sil_scan(X, algo)


def test_copyfree_silhouette_leaves_copies_out_of_a():
    # Rows 0 and 1 copy original row 0. Rows 0-1: a = 1/(3-2), b = 10, s = 0.9.
    # Row 2: a = (1+1)/(3-1), b = 9, s = 8/9. Row 3 is a singleton: s = 0.
    D = pairwise_distances(np.array([[0.0], [0.0], [1.0], [10.0]]))
    s = metrics.sil_copyfree(D, np.array([0, 0, 0, 1]), np.array([0, 0, 1, 2]))
    assert s == pytest.approx((0.9 + 0.9 + 8 / 9) / 4)
    # A cluster of copies only scores 0. Rows 2-3: a = 1, b = 10 and 11.
    D = pairwise_distances(np.array([[0.0], [0.0], [10.0], [11.0]]))
    s = metrics.sil_copyfree(D, np.array([0, 0, 1, 1]), np.array([5, 5, 1, 2]))
    assert s == pytest.approx((0.9 + 10 / 11) / 4)


def test_partition_stats_rejects_an_empty_cluster():
    with pytest.raises(ValueError, match="cluster 1 of 3 is empty"):
        metrics.partition_stats(np.zeros((3, 2)), np.array([0, 0, 2]), 3)


def test_reference_rejects_a_zero_variance_cluster():
    # Five identical points form one cluster with variance 0; RVD would divide by it.
    Xr = np.vstack([np.zeros((5, 2)), np.random.default_rng(2).normal(10, 1, (5, 2))])
    with pytest.raises(ValueError, match="zero variance"):
        metrics.reference(Xr, 2, "km")


def test_case_study_summary_keys(tmp_path):
    # Seed resamples 28 and 67 of the case study: copy-free khat is 2 (= khat_real) for
    # both algorithms; with copies k-means picks 3 in both, Ward in 67 only.
    cs = import_module("analyze.07_case_study")
    od = pd.read_csv(design.REPO / "results" / "case_study" / "diabetes_original.csv")
    sc, Xr, refs, ref_lab, clin, ceil, orig = cs.fit_original(od)
    assert ceil["hc"]["ari_clin_original"] == pytest.approx(0.536, abs=1e-3)
    assert ceil["hc"]["ari_clin_original_transferred"] == pytest.approx(0.504, abs=1e-3)
    rng = np.random.default_rng(cs.SEED)
    idx = [rng.integers(0, len(Xr), len(Xr)) for _ in range(68)]
    cs._init(Xr, refs, ref_lab, clin)
    boot = [r for b in (28, 67) for r in cs._one(("boot", b, Xr[idx[b]], idx[b]))]
    pd.concat([od.assign(syn=m) for m in (1, 2)]).to_csv(tmp_path / "syn.csv", index=False)
    with ThreadPoolExecutor(1) as ex:
        cs.run_order(ex, tmp_path, "syn.csv", "_t", od, sc, boot, orig, ceil, 2)
    S = json.loads((tmp_path / "diabetes_summary_t.json").read_text())
    A = S["algos"]
    assert [A[a]["ag"]["boot"] for a in metrics.ALGOS] == [1.0, 1.0]
    assert [A[a]["ag_with_copies"]["boot"] for a in metrics.ALGOS] == [0.0, 0.5]
    for key, met, kind in (("mcnemar_ag_km_vs_hc", "ag", "syn"),
                           ("mcnemar_ag0_km_vs_hc", "ag", "boot"),
                           ("mcnemar_ag0_km_vs_hc_with_copies", "ag_with_copies", "boot")):
        assert [S[key][a] for a in metrics.ALGOS] == [A[a][met][kind] for a in metrics.ALGOS]
