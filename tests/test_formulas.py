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
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import pairwise_distances, silhouette_score

from analyze import design, metrics

numbers = import_module("analyze.08_numbers")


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
    # by c and changes no spread or size: MCD = |c|, MCD_sd = |c / w|, MVD = dG = RVD = 0.
    rng = np.random.default_rng(0)
    Xr = np.vstack([rng.normal(m, 0.1, (40, 2)) for m in ((0, 0), (10, 0), (0, 10))])
    w = metrics.within_sd(Xr, np.repeat([0, 1, 2], 40))
    c = np.array([0.3, 0.4])
    ref = metrics.reference(Xr, 3, algo, w)
    mcd, mvd, dg, rvd, mcd_sd, _, _ = metrics.compare_ext(ref, Xr + c, 3, algo)
    assert mcd == pytest.approx(0.5)
    assert mcd_sd == pytest.approx(np.linalg.norm(c / w))
    assert mvd == pytest.approx(0.0, abs=1e-12)
    assert dg == 0.0
    assert rvd == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("algo", metrics.ALGOS)
def test_rvd_and_mcd_sd_ignore_a_stretched_coordinate(algo):
    # Groups of 4 corners (+-1, +-1) around x = 0 and x = 10: w = (1, 1), variance 2.
    # The draw has corners (+-1, +-2), variance 5, shifted 0.5 in x: MCD = 0.5,
    # MVD = 3, dG = 0, RVD = 5/2 - 1 = 1.5, MCD_sd = 0.5. Stretching x by 3 in both
    # gives w = (3, 1) and keeps RVD and MCD_sd; the old RVD would be 13/10 - 1 = 0.3
    # and the old MCD_sd 1.5 / sqrt(5).
    sq = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]], float)
    Xr = np.vstack([sq, sq + [10, 0]])
    Xs = np.vstack([sq * [1, 2], sq * [1, 2] + [10, 0]]) + [0.5, 0]
    g = np.repeat([0, 1], 4)
    for a, want in ((1, (0.5, 3.0, 0.0, 1.5, 0.5)), (3, (1.5, 3.0, 0.0, 1.5, 0.5))):
        f = np.array([a, 1.0])
        w = metrics.within_sd(Xr * f, g)
        assert w == pytest.approx(f)
        got = metrics.compare_ext(metrics.reference(Xr * f, 2, algo, w), Xs * f, 2, algo)
        assert got[:5] == pytest.approx(want)


@pytest.mark.parametrize("algo", metrics.ALGOS)
def test_reference_rejects_zero_variance_in_sd_coordinates(algo):
    # Three equal rows standardise to a variance of about 1e-32, which becomes
    # exactly 0 in the X / w coordinates; RVD would then divide by zero.
    X = np.array([[0, 0], [0, 0], [0, 0], [10, 10], [13, 13]], float)
    Xr = (X - X.mean(axis=0)) / X.std(axis=0)
    w = metrics.within_sd(Xr, np.array([0, 0, 0, 1, 1]))
    with pytest.raises(ValueError, match="zero variance"):
        metrics.reference(Xr, 2, algo, w)


def test_bootstrap_seed():
    # Resample b of replicate r of scenario s is
    # default_rng([BASE_SEED, s, r, b]).integers(0, N, N).
    assert design.BASE_SEED == 20260929
    idx = design.bootstrap_indices(0, 1, 0, 1000)
    assert idx[:6].tolist() == [886, 515, 918, 346, 170, 682]


def test_main_study_seeds_and_draw_counts():
    config = json.loads(design.CONFIG.read_text())
    sim = config["simulation"]
    case = config["case_study"]
    assert sim["random_seed_base"] == 16
    assert sim["scenario_seed_stride"] == 10_000_000
    assert sim["replicate_seed_stride"] == 100_000
    assert sim["nonproper_seed_offset"] == 50_000
    assert design.BOOTSTRAP_B == import_module("analyze.06_ari").B == numbers.ARI_B == 30
    assert case["seed_proper"] == import_module("analyze.07_case_study").SEED == 20260930
    assert case["seed_nonproper"] == 20360930
    assert case["m"] == 1000
    assert config["cart_minbucket"] == 10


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


def test_ward_scan_matches_separate_fits_with_ties_and_copies():
    # A square grid has tied distances even after identical rows have merged.
    rows = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 4, 8])
    X = np.indices((3, 3)).reshape(2, -1).T[rows].astype(float)
    D = pairwise_distances(X)
    cuts = dict(metrics._scan_labels(X, "hc"))
    scan, free = {}, {}
    for k in range(2, 9):
        labels = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
        np.testing.assert_array_equal(cuts[k], labels)
        scan[k] = silhouette_score(X, labels)
        free[k] = metrics.sil_copyfree(D, labels, rows)
    assert metrics.sil_scan(X, "hc") == scan
    assert metrics.sil_scan_boot(X, "hc", rows) == (scan, free)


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
        metrics.reference(Xr, 2, "km", np.ones(2))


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


def test_paired_tests_keep_zeros_for_pratt_and_t():
    w = numbers._wil([1, 2, -3, 4, 0, 0, 0])
    assert (w["n_pos"], w["n_neg"], w["n_zero"]) == (3, 1, 3)
    assert (w["p"], w["p_pratt"]) == (0.625, 0.5)
    assert w["mean_diff"] == pytest.approx(4 / 7)
    assert w["se_diff"] == pytest.approx(np.sqrt((30 - 16 / 7) / 42))
    assert w["p_t"] == pytest.approx(0.50813817)
    assert numbers._wil([0, 0])["p_t"] is None


@pytest.fixture
def counts():
    cells = pd.DataFrame(design.GRID_SCEN, columns=design.SCEN).iloc[:8]
    ds = pd.concat([cells.assign(rep=r) for r in (1, 2)], ignore_index=True)
    for r in numbers.RANGES:
        for a in metrics.ALGOS:
            ds[f"khat_real_{a}_{r}"] = ds.k
            ds[f"khat_syn_{a}_{r}"] = ds.k
    return ds


def test_copyfree_floor_and_matched_interactions(counts):
    ds = counts.assign(ag_km=0.25 * (counts.rep - 1), ag_hc=0.)
    ds.loc[ds.distribution == "gamma", "ag_km"] += 0.25
    ds.loc[(ds.distribution == "gamma") & (ds.sep == 2), "ag_km"] += 0.5
    bo = pd.concat([counts[design.KEYS].assign(algo=a, b=0) for a in metrics.ALGOS])
    for r in numbers.RANGES:
        bo[f"khat_real_{r}"] = bo.k
        bo[f"khat_boot_{r}"] = bo.k + 1
        bo[f"khat_boot_{r}_copyfree"] = bo.k + (bo.algo == "hc")
    _, _, blocks = numbers.summarize_item1(counts, bo, dict(full=ds, capped=ds))
    for r in numbers.RANGES:
        assert blocks[r]["overall"]["ag0_km"] == 1
        assert blocks[r + "_with_copies"]["overall"]["ag0_km"] == 0
        tests = blocks[r]["wilcoxon_144_scenario_means"]
        assert tests["all"]["excess_km_vs_excess_hc"]["n_neg"] == 8
        assert tests["normal"]["AG_km_vs_AG_hc"]["se_fixed_cells"] == 0.0625
        pairs = tests["all"]["interactions"]
        assert pairs["AG_gamma_minus_normal"]["mean_diff"] == 0.375
        assert pairs["excess_gamma_minus_normal"]["mean_diff"] == 0.375
        assert pairs["AG_gamma_sep2_minus_others"]["mean_diff"] == 0.5


def test_distribution_figure_prefers_copyfree_ag0(counts, monkeypatch):
    figures = import_module("analyze.10_figures")
    boot = pd.concat([counts.assign(algo=a) for a in metrics.ALGOS])
    boot["khat_real_full"] = boot.k
    boot["khat_boot_full"] = boot.k + 1
    refs = []

    def capture(fig, stem):
        refs.extend(line.get_ydata() for ax in fig.axes[2:] for line in ax.lines
                    if line.get_linestyle() == ":")
        figures.plt.close(fig)

    monkeypatch.setattr(figures, "save", capture)
    figures.fig_distribution(counts, boot)
    figures.fig_distribution(counts, boot.assign(khat_boot_full_copyfree=boot.k))
    # Two methods in each distribution, at all four separations.
    np.testing.assert_array_equal(refs, np.repeat([0, 1], 16).reshape(8, 4))


def test_gamma_sep2_uses_stored_test(tmp_path, monkeypatch):
    def write_summary(folder, n):
        folder.mkdir(exist_ok=True)
        test = {"sep=2,gamma": {"AG_km_vs_AG_hc": {"n_pos": n}}}
        counts = {"full": {"wilcoxon_144_scenario_means": test}}
        (folder / "bootstrap_summary.json").write_text(json.dumps({"item1_count_null": counts}))

    monkeypatch.setattr(numbers, "RESULTS_DIR", tmp_path)
    write_summary(tmp_path, 2)
    with pytest.raises(FileNotFoundError, match="n50_m100"):
        numbers._gamma_sep2()
    write_summary(tmp_path / "n50_m100", 4)
    assert numbers._gamma_sep2() == {"n5": {"n_pos": 2}, "n50": {"n_pos": 4}}


def test_shared_miss_can_have_different_counts(counts, monkeypatch):
    monkeypatch.setattr(numbers, "_eta2", lambda *args: {})
    counts.loc[0, ["khat_syn_km_full", "khat_syn_hc_full"]] = [3, 4]
    block, _, _ = numbers.count_block(counts, "full")
    assert block["same_outcome_share"]["RR"] == 1
    assert block["same_outcome_share"]["khat"] == 15 / 16


def test_collapse_complement_includes_k2(counts):
    ds = counts.iloc[:3].assign(k=[2, 3, 3], cell=[True, True, False],
                                ag=[1., 1., 0.], r2=False, strict=False)
    sub = numbers._collapse_slice(ds.iloc[1:], ds.iloc[1:], ds)
    assert sub["AG_outside_collapse_cells"] == 0
    assert sub["AG_whole_complement"] == 0.5


def test_exact_zero_gini_is_counted_per_draw(counts):
    cols = [f"{m}_{a}" for m in ("mcd", "mvd", "dgini") for a in metrics.ALGOS]
    counts[cols] = 0.
    counts.loc[0, "dgini_km"] = 1e-14
    floor = (counts.set_index(design.KEYS)[cols] + 1).add_prefix("floor_")
    assert numbers.summarize_item2(counts, floor)["dgini_zero_share"] == {"km": 15 / 16, "hc": 1}


def test_self_transfer_counts_datasets_and_relative_excess(counts, tmp_path, monkeypatch):
    monkeypatch.setattr(numbers, "RESULTS_DIR", tmp_path)
    ds = counts.iloc[:3].copy()
    ds.assign(ari_km=[0.25, 0.25, 0.75], ari_hc=0.75).to_parquet(tmp_path / "ari_pairs.parquet")
    boot = ds.assign(ari0_km=[0.5, 0.5, 1.], ari0_hc=1., ceiling_km=[0.99, 1., 1.], ceiling_hc=1.)
    pd.concat([boot, boot]).to_parquet(tmp_path / "ari_boot.parquet")
    numbers.summarize_ari()
    summary = json.loads((tmp_path / "ari_summary.json").read_text())
    assert summary["self_transfer_km"] == {"n": 3, "n_below_one": 1, "minimum": 0.99}
    ratios = summary["excess_km_over_hc"]
    assert ratios["raw"] == 1
    assert ratios["mean_of_scenario_ratios"] == 5 / 3
    assert ratios["ratio_of_means"] == 1.5
    assert ratios["relative_km_vs_hc"]["n_neg"] == 2
    assert ratios["relative_km_vs_hc"]["p_sign"] == 0.5  # Two losses, one tie excluded.


def test_first_100_by_draw_number_and_stored_run(counts, tmp_path, monkeypatch):
    monkeypatch.setattr(numbers, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(numbers, "N_DATASETS", 1)
    d = pd.concat([counts.iloc[:1]] * 101, ignore_index=True)
    d["syn_idx"] = np.arange(101, 0, -1)
    d[[f"{m}_{a}" for m in ("mcd", "mvd", "dgini") for a in metrics.ALGOS]] = 0.
    d.iloc[1:].to_parquet(tmp_path / "khat_fidelity_full_m100.parquet")
    d.loc[0, "mcd_km"] = 1.
    d.loc[1, "mcd_km"] = 1.
    diff = numbers._extra_m100_diff(d)
    key = "m100_vs_m1000_max_abs_diff_marginal_means"
    assert diff["m100_rows"] == 100
    assert diff[key + "_first100_draws"] == pytest.approx(2 / 101 - 1 / 100)
    assert diff[key + "_separate_run"] == pytest.approx(2 / 101)
    d.iloc[1:].assign(khat_real_km_full=99).to_parquet(tmp_path / "khat_fidelity_full_m100.parquet")
    with pytest.raises(AssertionError, match="other originals"):
        numbers._extra_m100_diff(d)


def test_split_shares_and_negative_tree_mcse(counts):
    # Two independent replicates per cell, each with variance 2, give SE 1.
    ds = counts.assign(B=6., NP=5., P=10., mcvar=2.)
    ds.loc[ds.sep == 2, "NP"] = 3.
    split, _ = numbers._split_method(ds)
    assert split["tree"]["n_neg"] == 8
    assert split["tree"]["n_below_minus_2_mcse"] == 2
    assert split["by_sep"]["2"]["shares"] == {
        "floor": 0.6, "tree": -0.3, "resampling": 0.7,
        "tree_of_excess": -0.75, "resampling_of_excess": 1.75}


def test_paired_tree_resampling_and_excess_by_sep(counts):
    km = counts.iloc[:8].set_index(design.SCEN).assign(B=2., NP=4., P=5.)
    hc = km.assign(B=1., NP=2., P=4.)
    km.loc[km.index.get_level_values("sep") == 6, "NP"] = 0.
    km.loc[km.index.get_level_values("sep") == 2, "P"] = 7.
    paired = numbers._between_methods(km, hc)
    assert paired["tree"]["mean_diff"] == 0
    assert paired["tree"]["median_diff"] == 1
    assert paired["tree"]["n_neg"] == 2
    assert paired["resampling"]["mean_diff"] == 0.5
    assert paired["total_by_sep"]["2"]["mean_diff"] == 2
