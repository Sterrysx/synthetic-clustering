"""Purpose: Compute JSON summary files for count fidelity, bootstrap floors,
         partition ARI, extra sensitivity checks and the cross-arm split.
Usage:   .venv/bin/python -m analyze.08_numbers [all|bootstrap|ari|extra|split]
         .venv/bin/python -m analyze.08_numbers --split
Reads:   results/khat_fidelity_full.parquet, results/bootstrap_null.parquet,
         results/relative_metrics.parquet, results/ari_pairs.parquet,
         results/ari_boot.parquet, results/khat_fidelity_full_m100.parquet
         and both bootstrap_summary.json files (main and n50_m100, proper extra only),
         and both arm folders for the cross-arm split.
Writes:  results/fullrange_summary.json, results/bootstrap_summary.json,
         results/ari_summary.json, results/v5_extra_numbers.json (proper arm),
         and results/arm_split.json (split stage, proper arm).
"""
import argparse
import itertools
import json

from .metrics import ALGOS
from .design import (ARM, ARMS, BASE_SEED, FIDELITY_RESULTS, KEYS, N_DATASETS, N_SYN,
                     RESULTS_DIR, SCEN, main_arm_only, require, results_dir)
from .design import BOOTSTRAP_B as ARI_B

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm

RANGES = ("full", "capped")
FACTOR_ORDER = ["sep", "k", "p", "rho", "distribution"]
SPLIT_METRICS = ("ag", "rr", "ari", "mcd", "mvd", "dgini", "rvd")

FULLRANGE_DESC = (
    "Item 5: count numbers regenerated from results/khat_fidelity_full.parquet. "
    "'full' = candidate range 2..8 (primary); 'capped' = 2..min(k+3,8) (supplementary "
    "sensitivity range). rr_* = share k-hat_S == planted k; ag_* = share "
    "k-hat_S == k-hat_R; orig_* = share of original datasets with k-hat_R == k. "
    "Marginal means are over the 720 dataset-level proportions (equivalently over "
    "evaluations: every dataset has 1000 draws). Wilcoxon: scipy.stats.wilcoxon "
    "on the 144 scenario-level means, zero_method='wilcox' (ties dropped); W is "
    "the smaller signed-rank sum; n_pos = scenarios with k-means > Ward. "
    "partial eta^2 = SS_term/(SS_term+SS_resid), type-II SS (balanced design) "
    "from OLS on the 720 dataset-level proportions, factors categorical."
)

# Frozen text of results/ari_summary.json "_description"; it names the old script paths.
ARI_DESC = (
    "Purpose: Partition agreement (ARI) between original and synthetic data, for every\n"
    "         original dataset of the simulation, with its bootstrap null. No matching of\n"
    "         original and synthetic records is needed.\n"
    "Usage:   PYTHONPATH=src python -m synthclust.ari_null run [--workers N] [--limit N]\n"
    "         PYTHONPATH=src python -m synthclust.ari_null summarize\n"
    "         PYTHONPATH=src python -m synthclust.ari_null table\n"
    "\n"
    "Definition (the transfer step of Dudoit & Fridlyand 2002 and Tibshirani & Walther 2005):\n"
    "  L_R  = partition of the original dataset X_R by algorithm a at the planted k\n"
    "  L_S  = each point of X_R assigned to the nearest cluster mean of the partition of\n"
    "         the synthetic dataset X_S by a at the same k\n"
    "  ARI  = adjusted Rand index between L_R and L_S, on the same N original points\n"
    "         (agreement of two partitions, corrected for chance; 1 = the same partition).\n"
    "ARI does not depend on how the clusters are labelled. ARI0 is the same quantity\n"
    "with X_S replaced by a bootstrap resample of X_R. It uses the same resamples as\n"
    f"bootstrap_null.py (seed [{BASE_SEED}, s, r, b], b = 0..B-1). \"ceiling\" is the ARI\n"
    "between L_R and the assignment of X_R to its own cluster means. It is 1 for\n"
    "k-means; for Ward it can be below 1, because a Ward cluster need not hold exactly\n"
    "the points nearest to its mean."
)

COLLAPSE_DEFS = {
    "khatR2_dataset": "original dataset with k-hat_R = 2",
    "collapse_scenario": ("scenario in which >= 90% of its 5 original datasets have "
                          "k-hat_R = 2 (with n = 5 this means all 5)"),
    "collapse_dataset_strict": ("original dataset with k-hat_R = 2 AND k-hat_S = 2 in "
                                ">= 90% of its 1000 synthetic draws"),
    "_k>=3": "same, restricted to planted k >= 3, where k-hat = 2 is an under-estimate",
}


# ---- shared statistical helpers --------------------------------------------
def _lvl(v):
    if isinstance(v, (float, np.floating)) and float(v).is_integer():
        return str(int(v))
    return str(v)


def _wil(x, y=None):
    """Paired / one-sample Wilcoxon signed-rank (scipy default zero_method='wilcox').

    p_pratt includes zeros in ranking but omits their ranks from the signed sums.
    Also report the paired t test and the SE of the mean difference.
    """
    x = np.asarray(x, float)
    dl = x if y is None else x - np.asarray(y, float)
    # Round scenario-mean differences to 12 decimals so exact ties stay ties.
    dl = np.round(dl, 12)
    out = dict(n=int(dl.size), n_pos=int((dl > 0).sum()), n_neg=int((dl < 0).sum()),
               n_zero=int((dl == 0).sum()), mean_diff=float(dl.mean()),
               median_diff=float(np.median(dl)),
               se_diff=float(stats.sem(dl)) if dl.size > 1 else None)
    if out["n_pos"] + out["n_neg"] == 0:
        out.update(W=None, p=None, p_pratt=None, p_t=None)
    else:
        r = stats.wilcoxon(dl)
        out.update(W=float(r.statistic), p=float(r.pvalue),
                   p_pratt=float(stats.wilcoxon(dl, zero_method="pratt").pvalue),
                   p_t=float(stats.ttest_1samp(dl, 0).pvalue) if out["se_diff"] else None)
    return out


def _by(ds, cols, by):
    """Means of `cols` by one factor, a tuple of factors, or overall (by=None)."""
    if by is None:
        return {c: float(ds[c].mean()) for c in cols}
    g = ds.groupby(list(by) if isinstance(by, tuple) else by)[cols].mean()
    out = {}
    for idx, row in g.iterrows():
        if isinstance(by, tuple):
            key = ",".join(f"{f}={_lvl(v)}" for f, v in zip(by, idx))
        else:
            key = f"{by}={_lvl(idx)}"
        out[key] = {c: float(row[c]) for c in cols}
    return out


def _eta2(ds, y, interactions):
    X = ds[SCEN + [y]].copy()
    for f in SCEN:
        X[f] = X[f].astype(str)
    rhs = "C(p) + C(k) + C(rho) + C(sep) + C(distribution)"
    if interactions:
        rhs = f"({rhs})**2"
    m = smf.ols(f"{y} ~ {rhs}", data=X).fit()
    a = anova_lm(m, typ=2)
    ssr = float(a.loc["Residual", "sum_sq"])
    eta = {}
    for term, row in a.iterrows():
        if term == "Residual":
            continue
        name = term.replace("C(", "").replace(")", "")
        eta[name] = float(row["sum_sq"] / (row["sum_sq"] + ssr))
    return dict(partial_eta2=eta, R2=float(m.rsquared), R2_adj=float(m.rsquared_adj),
                df_resid=float(m.df_resid))


# ---- fullrange and bootstrap summaries -------------------------------------
def _orig_pair_baseline(d, r):
    """Share of independent original pairs in one scenario with equal k-hat_R."""
    first = d.groupby(KEYS).first().reset_index()
    pr = []
    for key, g in first.groupby(SCEN):
        rec = dict(zip(SCEN, key))
        for a in ALGOS:
            v = g[f"khat_real_{a}_{r}"].values
            eq = [v[i] == v[j] for i in range(len(v)) for j in range(i + 1, len(v))]
            rec[f"pair_{a}"] = float(np.mean(eq))
        pr.append(rec)
    pr = pd.DataFrame(pr)
    return {"overall": _by(pr, ["pair_km", "pair_hc"], None),
            "by_sep": _by(pr, ["pair_km", "pair_hc"], "sep")}


def count_block(d, r):
    """All count numbers of the manuscript for candidate range r.

    Include shared recovery outcomes and identical synthetic k-hat.
    """
    df = d[KEYS].copy()
    for a in ALGOS:
        ks, kr = d[f"khat_syn_{a}_{r}"], d[f"khat_real_{a}_{r}"]
        df[f"rr_{a}"] = (ks == d["k"]).astype(float)
        df[f"ag_{a}"] = (ks == kr).astype(float)
        df[f"orig_{a}"] = (kr == d["k"]).astype(float)
    cols = [f"{m}_{a}" for m in ("rr", "ag") for a in ALGOS]
    ocols = [f"orig_{a}" for a in ALGOS]
    ds = df.groupby(KEYS).mean().reset_index()
    sc = df.groupby(SCEN).mean().reset_index()
    out = {
        "overall": _by(ds, cols, None),
        "by_factor": {f: _by(ds, cols, f) for f in FACTOR_ORDER},
        "by_k_x_sep": _by(ds, cols, ("k", "sep")),
        "by_distribution_x_sep": _by(ds, cols, ("distribution", "sep")),
        "original_recovery": {
            "overall": _by(ds, ocols, None), "by_sep": _by(ds, ocols, "sep"),
            "by_distribution": _by(ds, ocols, "distribution"),
            "by_distribution_x_sep": _by(ds, ocols, ("distribution", "sep")),
            "by_k_x_sep": _by(ds, ocols, ("k", "sep")),
        },
        "wilcoxon_km_vs_hc_144_scenarios": {
            "RR": _wil(sc["rr_km"], sc["rr_hc"]), "AG": _wil(sc["ag_km"], sc["ag_hc"]),
        },
        "same_outcome_share": {
            "RR": float((df["rr_km"] == df["rr_hc"]).mean()),
            "AG": float((df["ag_km"] == df["ag_hc"]).mean()),
            "khat": float((d[f"khat_syn_km_{r}"] == d[f"khat_syn_hc_{r}"]).mean()),
        },
        "eta2_main_effects": {c: _eta2(ds, c, False) for c in cols},
        "eta2_main_plus_2way": {c: _eta2(ds, c, True) for c in cols},
        "by_rho_and_p_at_sep6": {f: _by(ds[ds.sep == 6], cols, f) for f in ("rho", "p")},
        "by_rho_and_p_at_sep_le2": {f: _by(ds[ds.sep <= 2], cols, f) for f in ("rho", "p")},
        "independent_original_pairs_same_khat": _orig_pair_baseline(d, r),
    }
    return out, ds, sc


def _count_null_tests(sc):
    """Test matched counts and interactions, also reporting AG SE with cells held fixed."""
    subsets = {"all": sc, "normal": sc[sc.distribution == "normal"],
               "gamma": sc[sc.distribution == "gamma"]}
    for s_ in (0.1, 2, 6, 10):
        for dist in ("normal", "gamma"):
            subsets[f"sep={_lvl(s_)},{dist}"] = sc[(sc.sep == s_) & (sc.distribution == dist)]
        subsets[f"sep={_lvl(s_)}"] = sc[sc.sep == s_]
    tests = {}
    for name, sub in subsets.items():
        tests[name] = {
            "excess_km_vs_excess_hc": _wil(sub.ex_km, sub.ex_hc),
            "AG_km_vs_AG_hc": _wil(sub.ag_km, sub.ag_hc),
            "AG0_km_vs_AG0_hc": _wil(sub.ag0_km, sub.ag0_hc),
            "excess_km_vs_0": _wil(sub.ex_km),
            "excess_hc_vs_0": _wil(sub.ex_hc),
        }
        # With design cells fixed, only replicate variation contributes to uncertainty.
        tests[name]["AG_km_vs_AG_hc"]["se_fixed_cells"] = float(np.linalg.norm(sub.ag_se) / len(sub))
    paired = sc.set_index(SCEN)
    ag = (paired.ag_km - paired.ag_hc).unstack("distribution")
    ex = (paired.ex_km - paired.ex_hc).unstack("distribution")
    gamma = ag.gamma.unstack("sep")
    tests["all"]["interactions"] = {
        "AG_gamma_minus_normal": _wil(ag.gamma, ag.normal),
        "excess_gamma_minus_normal": _wil(ex.gamma, ex.normal),
        "AG_gamma_sep2_minus_others": _wil(gamma[2], gamma.drop(columns=2).mean(axis=1)),
    }
    return tests


def _boot_counts(bo, r):
    """Use copy-free counts when available and keep the original run for comparison."""
    old = f"khat_boot_{r}"
    if old + "_copyfree" in bo:
        return [("", old + "_copyfree"), ("_with_copies", old)]
    return [("", old)]


def summarize_item1(d, bo, ds_r):
    """Count nulls, excesses and tests by range, including the with-copies sensitivity."""
    first = d.groupby(KEYS).first().reset_index()
    chk = bo.merge(first[KEYS + [f"khat_real_{a}_{r}" for a in ALGOS for r in RANGES]],
                   on=KEYS)
    B = int(bo.b.nunique())
    mism = {f"{a}_{r}": int((chk[chk.algo == a][f"khat_real_{r}"]
                             != chk[chk.algo == a][f"khat_real_{a}_{r}"]).sum() // B)
            for a in ALGOS for r in RANGES}
    item1 = {}
    for r in RANGES:
        for suffix, khat in _boot_counts(chk, r):
            item1[r + suffix] = _count_null_block(chk, ds_r[r], r, khat)
    return B, mism, item1


def _count_null_block(chk, ds, r, khat):
    """Summarize count floors, excesses and paired tests for one range and bootstrap column."""
    cols = ["ag_km", "ag0_km", "ex_km", "ag_hc", "ag0_hc", "ex_hc", "ex_diff",
            "rr0_km", "rr0_hc"]
    b1 = ds.set_index(KEYS)
    for a in ALGOS:
        ba = chk[chk.algo == a]
        t = ba.assign(ag0=(ba[khat] == ba[f"khat_real_{a}_{r}"]).astype(float),
                      rr0=(ba[khat] == ba["k"]).astype(float))
        b1 = b1.join(t.groupby(KEYS)[["ag0", "rr0"]].mean().add_suffix(f"_{a}"))
        b1[f"ex_{a}"] = b1[f"ag_{a}"] - b1[f"ag0_{a}"]
    b1 = b1.reset_index()
    b1["ex_diff"] = b1["ex_km"] - b1["ex_hc"]
    blk = {"overall": _by(b1, cols, None)}
    for f in ("sep", "distribution", ("sep", "distribution"), "k", "p", "rho"):
        blk["by_" + ("_x_".join(f) if isinstance(f, tuple) else f)] = _by(b1, cols, f)
    b1["ag_diff"] = b1.ag_km - b1.ag_hc
    cells = b1.groupby(SCEN)
    sc = cells[cols].mean()
    sc["ag_se"] = cells.ag_diff.sem()
    blk["wilcoxon_144_scenario_means"] = _count_null_tests(sc.reset_index())
    return blk


def summarize_item2(d, fl):
    """Geometric floors and excesses, plus the share of draws with exactly zero Delta G."""
    mets = ["mcd", "mvd", "dgini"]
    obs = d.groupby(KEYS)[[f"{m}_{a}" for m in mets for a in ALGOS]].mean()
    g2 = obs.join(fl).reset_index()
    for m in mets:
        for a in ALGOS:
            g2[f"ex_{m}_{a}"] = g2[f"{m}_{a}"] - g2[f"floor_{m}_{a}"]
    cols2 = [f"{pre}{m}_{a}" for m in mets for a in ALGOS for pre in ("floor_", "", "ex_")]
    item2 = {"overall": _by(g2, cols2, None), "by_sep": _by(g2, cols2, "sep"),
             "by_distribution": _by(g2, cols2, "distribution"),
             "by_p": _by(g2, cols2, "p")}
    item2["dgini_zero_share"] = {a: float((d[f"dgini_{a}"] == 0).mean()) for a in ALGOS}
    sc2 = g2.groupby(SCEN)[cols2].mean().reset_index()
    t2 = {}
    for m in mets:
        t2[m] = {f"excess_{a}_vs_0": _wil(sc2[f"ex_{m}_{a}"]) for a in ALGOS}
        t2[m]["excess_km_vs_excess_hc"] = _wil(sc2[f"ex_{m}_km"], sc2[f"ex_{m}_hc"])
        t2[m]["observed_km_vs_observed_hc"] = _wil(sc2[f"{m}_km"], sc2[f"{m}_hc"])
        t2[m]["floor_km_vs_floor_hc"] = _wil(sc2[f"floor_{m}_km"], sc2[f"floor_{m}_hc"])
    item2["wilcoxon_144_scenario_means"] = t2
    item2["ratio_observed_to_floor_overall"] = {
        f"{m}_{a}": float(g2[f"{m}_{a}"].mean() / g2[f"floor_{m}_{a}"].mean())
        for m in mets for a in ALGOS}
    return item2


def summarize_item3(d, rel, fl):
    """Scale-free fidelity metrics (RVD, MVD/p, MCD_sd) and stored cross-check."""
    mets = ["mcd", "mvd", "dgini"]
    rs = rel.merge(d[KEYS + ["syn_idx"] + [f"{m}_{a}" for m in mets for a in ALGOS]],
                   on=KEYS + ["syn_idx"], suffixes=("", "_stored"))
    ver = {f"{m}_{a}_max_abs_diff": float(np.abs(rs[f"{m}_{a}"] - rs[f"{m}_{a}_stored"]).max())
           for m in mets for a in ALGOS}
    rmets = ["rvd", "mvd_pc", "mcd_sd"]
    obs3 = rel.groupby(KEYS)[[f"{m}_{a}" for m in rmets for a in ALGOS]].mean()
    g3 = obs3.join(fl[[f"floor_{m}_{a}" for m in rmets for a in ALGOS]]).reset_index()
    for m in rmets:
        for a in ALGOS:
            g3[f"ex_{m}_{a}"] = g3[f"{m}_{a}"] - g3[f"floor_{m}_{a}"]
    cols3 = [f"{pre}{m}_{a}" for m in rmets for a in ALGOS for pre in ("floor_", "", "ex_")]
    item3 = {"n_pairs": int(len(rel)), "draws_per_dataset": int(rel.syn_idx.nunique()),
             "verification_vs_stored": ver,
             "overall": _by(g3, cols3, None), "by_sep": _by(g3, cols3, "sep"),
             "by_distribution": _by(g3, cols3, "distribution"), "by_p": _by(g3, cols3, "p"),
             "by_k": _by(g3, cols3, "k")}
    sc3 = g3.groupby(SCEN)[cols3].mean().reset_index()
    t3 = {}
    for m in rmets:
        t3[m] = {f"excess_{a}_vs_0": _wil(sc3[f"ex_{m}_{a}"]) for a in ALGOS}
        t3[m]["excess_km_vs_excess_hc"] = _wil(sc3[f"ex_{m}_km"], sc3[f"ex_{m}_hc"])
        t3[m]["observed_km_vs_observed_hc"] = _wil(sc3[f"{m}_km"], sc3[f"{m}_hc"])
    item3["wilcoxon_144_scenario_means"] = t3
    return item3


def _collapse_slice(sub_d, sub_s, all_d):
    """Report agreement outside collapse cells both within the slice and over all k."""
    return {
        "share_datasets_khatR2": float(sub_d.r2.mean()),
        "share_scenarios_collapse_cell": float(sub_s.cell.mean()),
        "n_scenarios_collapse_cell": int(sub_s.cell.sum()),
        "share_datasets_strict": float(sub_d.strict.mean()),
        "share_of_720000_evals_in_collapse_cells": float(sub_d.cell.sum() / N_DATASETS),
        "share_of_720000_evals_in_strict_datasets": float(sub_d.strict.sum() / N_DATASETS),
        "AG_inside_collapse_cells": float(sub_d[sub_d.cell].ag.mean()) if sub_d.cell.any() else None,
        "AG_outside_collapse_cells": float(sub_d[~sub_d.cell].ag.mean()),
        "AG_whole_complement": float(all_d.loc[~all_d.index.isin(sub_d.index[sub_d.cell]), "ag"].mean()),
        "by_sep": {_lvl(s_): {"khatR2": float(sub_d[sub_d.sep == s_].r2.mean()),
                              "cell": float(sub_s[sub_s.sep == s_].cell.mean()),
                              "strict": float(sub_d[sub_d.sep == s_].strict.mean())}
                   for s_ in (0.1, 2, 6, 10)},
        "by_p": {_lvl(p_): {"khatR2": float(sub_d[sub_d.p == p_].r2.mean()),
                            "cell": float(sub_s[sub_s.p == p_].cell.mean()),
                            "strict": float(sub_d[sub_d.p == p_].strict.mean())}
                 for p_ in (2, 5, 10)},
        "by_sep_x_p": {f"sep={_lvl(s_)},p={p_}": {
            "khatR2": float(sub_d[(sub_d.sep == s_) & (sub_d.p == p_)].r2.mean()),
            "cell": float(sub_s[(sub_s.sep == s_) & (sub_s.p == p_)].cell.mean())}
            for s_ in (0.1, 2, 6, 10) for p_ in (2, 5, 10)},
        "p10_sep_le2_khatR2": float(sub_d[(sub_d.p == 10) & (sub_d.sep <= 2)].r2.mean()),
    }


def summarize_item4(d):
    """Collapse cells where original datasets concentrate at k-hat_R = 2."""
    item4 = {"definitions": dict(COLLAPSE_DEFS)}
    for r in RANGES:
        blk = {}
        for a in ALGOS:
            t = d[KEYS].copy()
            t["r2"] = d[f"khat_real_{a}_{r}"] == 2
            t["s2"] = d[f"khat_syn_{a}_{r}"] == 2
            t["ag"] = d[f"khat_syn_{a}_{r}"] == d[f"khat_real_{a}_{r}"]
            dd = t.groupby(KEYS).agg(r2=("r2", "first"), s2=("s2", "mean"),
                                     ag=("ag", "mean")).reset_index()
            dd["strict"] = dd.r2 & (dd.s2 >= 0.9)
            scn = dd.groupby(SCEN).agg(r2=("r2", "mean"), ag=("ag", "mean")).reset_index()
            scn["cell"] = scn.r2 >= 0.9
            dd = dd.merge(scn[SCEN + ["cell"]], on=SCEN)
            blk[a] = {
                "all_k": _collapse_slice(dd, scn, dd),
                "k>=3": _collapse_slice(dd[dd.k >= 3], scn[scn.k >= 3], dd),
            }
        item4[r] = blk
    return item4


def summarize_bootstrap():
    """Write fullrange_summary.json and bootstrap_summary.json for the active arm."""
    d = pd.read_parquet(require(FIDELITY_RESULTS))
    assert len(d) == N_DATASETS * N_SYN, d.shape
    full = {"_description": FULLRANGE_DESC}
    ds_r = {}
    for r in RANGES:
        full[r], ds_r[r], _ = count_block(d, r)
    (RESULTS_DIR / "fullrange_summary.json").write_text(json.dumps(full, indent=1))
    print("[numbers] wrote fullrange_summary.json", flush=True)

    bo = pd.read_parquet(require(RESULTS_DIR / "bootstrap_null.parquet"))
    rel = pd.read_parquet(require(RESULTS_DIR / "relative_metrics.parquet"))
    B, mism, item1 = summarize_item1(d, bo, ds_r)
    fl = bo.pivot_table(index=KEYS, columns="algo",
                        values=["mcd", "mvd", "dgini", "rvd", "mvd_pc", "mcd_sd"],
                        aggfunc="mean")
    fl.columns = [f"floor_{m}_{a}" for m, a in fl.columns]
    S = {
        "B": B, "base_seed": BASE_SEED,
        "khat_R_recomputed_vs_stored_mismatching_datasets": mism,
        "item1_count_null": item1,
        "item2_geometric_floor": summarize_item2(d, fl),
        "item3_scale_free": summarize_item3(d, rel, fl),
        "item4_collapse": summarize_item4(d),
    }
    (RESULTS_DIR / "bootstrap_summary.json").write_text(json.dumps(S, indent=1))
    print("[numbers] wrote bootstrap_summary.json", flush=True)


# ---- ARI summary -----------------------------------------------------------
def _ari_excess(sc):
    """Compare k-means to Ward for raw excess and excess relative to each ARI0."""
    relative = {a: sc[f"ex_{a}"] / sc[f"ari0_{a}"] for a in ALGOS}
    raw = sc.ex_km.mean() / sc.ex_hc.mean()
    paired = _wil(relative["km"], relative["hc"])
    nonzero = paired["n_neg"] + paired["n_pos"]
    paired["p_sign"] = stats.binomtest(paired["n_neg"], nonzero).pvalue if nonzero else None
    return {
        "mean_of_scenario_ratios": relative["km"].mean() / relative["hc"].mean(),
        "ratio_of_means": raw * sc.ari0_hc.mean() / sc.ari0_km.mean(),
        "raw": raw,
        "relative_km_vs_hc": paired,
    }


def summarize_ari():
    """Write ARI summaries including self-transfer failures and relative excess tests."""
    P = pd.read_parquet(require(RESULTS_DIR / "ari_pairs.parquet"))
    Q = pd.read_parquet(require(RESULTS_DIR / "ari_boot.parquet"))
    ds = (P.groupby(KEYS)[["ari_km", "ari_hc"]].mean()
          .join(Q.groupby(KEYS)[["ari0_km", "ari0_hc", "ceiling_km", "ceiling_hc"]].mean()))
    sc = ds.groupby(SCEN).mean().reset_index()
    for a in ALGOS:
        sc[f"ex_{a}"] = sc[f"ari_{a}"] - sc[f"ari0_{a}"]
    cols = [f"{x}_{a}" for x in ("ari", "ari0", "ex", "ceiling") for a in ALGOS]
    out = {"_description": ARI_DESC, "n_pairs": int(len(P)), "n_boot": int(len(Q)),
           "B": ARI_B, "overall": sc[cols].mean().to_dict()}
    out["self_transfer_km"] = dict(n=len(ds), n_below_one=int((ds.ceiling_km < 1).sum()),
                                   minimum=float(ds.ceiling_km.min()))
    out["excess_km_over_hc"] = _ari_excess(sc)
    for f in ("distribution", "sep", "k", "p", "rho"):
        out[f"by_{f}"] = {str(g): v[cols].mean().to_dict() for g, v in sc.groupby(f)}
    out["by_sep_x_distribution"] = {f"{g[0]},{g[1]}": v[cols].mean().to_dict()
                                    for g, v in sc.groupby(["sep", "distribution"])}
    W = {}
    for lab, sub in (("all", sc), ("normal", sc[sc.distribution == "normal"]),
                     ("gamma", sc[sc.distribution == "gamma"])):
        W[lab] = {
            "ari_km_vs_hc": _wil(sub.ari_km, sub.ari_hc),
            "ari0_km_vs_hc": _wil(sub.ari0_km, sub.ari0_hc),
            "excess_km_vs_hc": _wil(sub.ex_km, sub.ex_hc),
            "excess_km_vs_0": _wil(sub.ex_km), "excess_hc_vs_0": _wil(sub.ex_hc),
        }
    out["wilcoxon_144_scenario_means"] = W
    dest = RESULTS_DIR / "ari_summary.json"
    with dest.open("w") as fh:
        json.dump(out, fh, indent=2, default=float)
    print(f"[numbers] wrote {dest}", flush=True)


# ---- extra sensitivity numbers (proper arm) --------------------------------
def _extra_silhouette(d):
    sil = {}
    for a in ALGOS:
        diff = d[f"sil_syn_{a}"] - d[f"sil_real_{a}"]
        sil[a] = {"by_sep": {f"{s:g}": float(v) for s, v in diff.groupby(d.sep).mean().items()},
                  "real_mean": float(d[f"sil_real_{a}"].mean()),
                  "syn_mean": float(d[f"sil_syn_{a}"].mean())}
        sil[a]["max_abs_by_sep"] = float(max(abs(v) for v in sil[a]["by_sep"].values()))
    return sil


def _extra_pairs(ds):
    pairs = {}
    for rng, suf in (("full", ""), ("capped", "_c")):
        rows = []
        for key, g in ds.groupby(SCEN):
            rec = dict(zip(SCEN, key))
            for a in ALGOS:
                v = g[f"khR_{a}{suf}"].values
                pr = [v[i] == v[j] for i, j in itertools.combinations(range(len(v)), 2)]
                rec[a] = float(np.mean(pr))
            rows.append(rec)
        pr = pd.DataFrame(rows)
        pairs[rng] = {
            "overall": {a: float(pr[a].mean()) for a in ALGOS},
            "by_sep": {f"sep={s:g}": {a: float(g[a].mean()) for a in ALGOS}
                       for s, g in pr.groupby("sep")},
            "by_distribution": {f"distribution={s}": {a: float(g[a].mean()) for a in ALGOS}
                                for s, g in pr.groupby("distribution")},
        }
    return pairs


def _extra_m100_diff(d):
    """Compare the separate m = 100 run, and draws 1-100 of the main run, with all marginal means.

    PRE: d is the main run; khat_fidelity_full_m100.parquet holds 100 draws per original dataset,
    synthesised from the same originals. POST: max |difference| of the overall and single-factor
    means, under "_separate_run" (Supplement S8) and "_first100_draws".
    """
    b = pd.read_parquet(require(RESULTS_DIR / "khat_fidelity_full_m100.parquet"))
    counts = b.groupby(KEYS).syn_idx.nunique()
    assert len(counts) == N_DATASETS and counts.eq(100).all() and len(b) == 100 * N_DATASETS
    real = [c for c in d.columns if c.startswith(("khat_real_", "sil_real_"))]
    pair = d.groupby(KEYS)[real].first().join(b.groupby(KEYS)[real].first(), rsuffix="_b")
    assert all((pair[c] == pair[c + "_b"]).all() for c in real), "m = 100 run has other originals"
    for dd in (d, b):
        for rng in RANGES:
            for a in ALGOS:
                dd[f"rr_{a}_{rng}"] = (dd[f"khat_syn_{a}_{rng}"] == dd.k).astype(float)
                dd[f"ag_{a}_{rng}"] = (dd[f"khat_syn_{a}_{rng}"] == dd[f"khat_real_{a}_{rng}"]).astype(float)
    cols = [c for c in d.columns if c.startswith(("rr_", "ag_"))] + \
        [f"{m}_{a}" for m in ("mcd", "mvd", "dgini") for a in ALGOS]
    first = d[d.syn_idx.between(1, 100)]
    counts = first.groupby(KEYS).syn_idx.nunique()
    assert len(counts) == N_DATASETS and counts.eq(100).all() and len(first) == 100 * N_DATASETS
    key = "m100_vs_m1000_max_abs_diff_marginal_means"
    out = {"m100_rows": len(b)}
    for suffix, sample in (("_separate_run", b), ("_first100_draws", first)):
        diffs = [(d[cols].mean() - sample[cols].mean()).abs().max()]
        for fac in FACTOR_ORDER:
            diff = d.groupby(fac)[cols].mean() - sample.groupby(fac)[cols].mean()
            diffs.append(diff.abs().max().max())
        out[key + suffix] = float(max(diffs))
    return out


def _gamma_sep2():
    """Pair the Gamma AG tests at sep 2 from the n=5 and n=50 bootstrap summaries."""
    paired = {}
    for n, folder in (("n5", RESULTS_DIR), ("n50", RESULTS_DIR / "n50_m100")):
        summary = json.loads(require(folder / "bootstrap_summary.json").read_text())
        tests = summary["item1_count_null"]["full"]["wilcoxon_144_scenario_means"]
        paired[n] = tests["sep=2,gamma"]["AG_km_vs_AG_hc"]
    return paired


def summarize_extra():
    """Write sensitivity checks including first-100 and stored-run marginal bounds.

    Include Gamma AG at sep 2 for n=5 and n=50 in v5_extra_numbers.json.
    """
    main_arm_only("08_numbers extra")
    d = pd.read_parquet(require(FIDELITY_RESULTS))
    ds = d.groupby(SCEN + ["rep"]).agg(
        khR_km=("khat_real_km_full", "first"), khR_hc=("khat_real_hc_full", "first"),
        khR_km_c=("khat_real_km_capped", "first"), khR_hc_c=("khat_real_hc_capped", "first"),
    ).reset_index()
    lo, hi = ds[ds.sep <= 2], d[d.sep >= 6]
    out = {
        "gamma_sep2_AG_km_vs_hc": _gamma_sep2(),
        "sep_le2_share_khatR2_by_rho_full": {
            f"rho={r:g}": {a: float((g[f"khR_{a}"] == 2).mean()) for a in ALGOS}
            for r, g in lo.groupby("rho")},
        "sep_le2_share_khatR2_by_rho_capped": {
            f"rho={r:g}": {a: float((g[f"khR_{a}_c"] == 2).mean()) for a in ALGOS}
            for r, g in lo.groupby("rho")},
        "sep_ge6_AG_by_rho_full": {
            f"rho={r:g}": {a: float((g[f"khat_syn_{a}_full"] == g[f"khat_real_{a}_full"]).mean())
                           for a in ALGOS}
            for r, g in hi.groupby("rho")},
        "silhouette": _extra_silhouette(d),
        "independent_pairs": _extra_pairs(ds),
        "rr_k_x_sep_full": {
            f"k={k},sep={s:g}": {a: float((g[f"khat_syn_{a}_full"] == g.k).mean()) for a in ALGOS}
            for (k, s), g in d.groupby(["k", "sep"])},
    }
    out.update(_extra_m100_diff(d))
    out["n_pairs"] = int(len(d))

    fr = json.loads(require(RESULTS_DIR / "fullrange_summary.json").read_text())
    fp = fr["full"]["independent_original_pairs_same_khat"]["overall"]
    assert abs(out["independent_pairs"]["full"]["overall"]["km"] - fp["pair_km"]) < 1e-12
    assert abs(out["independent_pairs"]["full"]["overall"]["hc"] - fp["pair_hc"]) < 1e-12
    cp = fr["capped"]["independent_original_pairs_same_khat"]["overall"]
    assert abs(out["independent_pairs"]["capped"]["overall"]["km"] - cp["pair_km"]) < 1e-12
    for key, v in fr["full"]["by_k_x_sep"].items():
        assert abs(out["rr_k_x_sep_full"][key]["km"] - v["rr_km"]) < 1e-12, key

    dest = RESULTS_DIR / "v5_extra_numbers.json"
    with dest.open("w") as fh:
        json.dump(out, fh, indent=1)
    print(f"[numbers] wrote {dest}", flush=True)


# ---- three-way arm decomposition (proper arm) ------------------------------
def _draw_means(draws, cols, keys=KEYS):
    """Keep the Monte Carlo variance of each dataset mean for the tree contrast."""
    groups = draws.groupby(keys)[cols]
    return groups.mean().join(groups.sem().pow(2).add_prefix("mcvar_"))


def arm_means(arm):
    """Dataset means and Monte Carlo variances for one synthesis arm."""
    R = results_dir(arm)
    d = pd.read_parquet(require(R / "khat_fidelity_full.parquet"))
    for a in ALGOS:
        d[f"ag_{a}"] = (d[f"khat_syn_{a}_full"] == d[f"khat_real_{a}_full"]).astype(float)
        d[f"rr_{a}"] = (d[f"khat_syn_{a}_full"] == d["k"]).astype(float)
    cols = [f"{m}_{a}" for m in ("ag", "rr", "mcd", "mvd", "dgini") for a in ALGOS]
    cols += [f"khat_real_{a}_full" for a in ALGOS]
    out = _draw_means(d, cols).reset_index()
    for name, m in (("relative_metrics", "rvd"), ("ari_pairs", "ari")):
        t = pd.read_parquet(require(R / f"{name}.parquet"))
        assert len(t) == len(d), (arm, name, len(t), len(d))
        out = out.merge(_draw_means(t, [f"{m}_{a}" for a in ALGOS]).reset_index(),
                        on=KEYS, validate="one_to_one")
    draws = d.groupby(KEYS).size()
    assert len(out) == N_DATASETS and draws.nunique() == 1, (arm, len(out), draws.unique())
    return out.sort_values(KEYS).reset_index(drop=True), int(draws.iloc[0])


def floor_means():
    """Bootstrap means and Monte Carlo variances, retaining both count floors if present."""
    R = results_dir("proper")
    bo = pd.read_parquet(require(R / "bootstrap_null.parquet"))
    cols = ["mcd", "mvd", "dgini", "rvd", "khat_real_full"]
    for suffix, khat in _boot_counts(bo, "full"):
        bo["ag" + suffix] = (bo[khat] == bo.khat_real_full).astype(float)
        bo["rr" + suffix] = (bo[khat] == bo.k).astype(float)
        cols.extend(["ag" + suffix, "rr" + suffix])
    fl = _draw_means(bo, cols, KEYS + ["algo"]).unstack("algo")
    fl.columns = [f"khat_real_{a}_full" if m == "khat_real_full" else f"{m}_{a}"
                  for m, a in fl.columns]
    ab = _draw_means(pd.read_parquet(require(R / "ari_boot.parquet")), [f"ari0_{a}" for a in ALGOS])
    fl = fl.reset_index().merge(ab.rename(columns=lambda c: c.replace("ari0", "ari")).reset_index(),
                                on=KEYS, validate="one_to_one")
    assert len(fl) == N_DATASETS, len(fl)
    return fl.sort_values(KEYS).reset_index(drop=True)


def _shares(floor, nonproper, proper):
    """Split the proper mean and its excess using ratios of means."""
    tree, resampling, excess = nonproper - floor, proper - nonproper, proper - floor
    return dict(floor=floor / proper if proper else None,
                tree=tree / proper if proper else None,
                resampling=resampling / proper if proper else None,
                tree_of_excess=tree / excess if excess else None,
                resampling_of_excess=resampling / excess if excess else None)


def _split_method(t):
    """Return levels, shares and paired scenario contrasts for one method."""
    assert not t[["B", "NP", "P", "mcvar"]].isna().any().any()
    cells = t.groupby(SCEN)
    sc = cells[["B", "NP", "P"]].mean()
    # Independent draws within each dataset, then equal weights across replicates.
    se = np.sqrt(cells.mcvar.sum()) / cells.size()
    tree = _wil(sc.NP, sc.B)
    tree["n_below_minus_2_mcse"] = int(((sc.NP - sc.B) < -2 * se).sum())
    floor, nonproper, proper = float(t.B.mean()), float(t.NP.mean()), float(t.P.mean())
    e = dict(floor=floor, nonproper=nonproper, proper=proper,
             tree=tree, resampling=_wil(sc.P, sc.NP), total=_wil(sc.P, sc.B),
             shares=_shares(floor, nonproper, proper))
    # Levels and shares per stratum; the paper reports by separation and by distribution.
    for name, by in (("by_sep", ["sep"]), ("by_distribution", ["distribution"]),
                     ("by_sep_x_distribution", ["sep", "distribution"])):
        e[name] = {",".join(_lvl(x) for x in (key if isinstance(key, tuple) else (key,))): _levels(g)
                   for key, g in t.groupby(by if len(by) > 1 else by[0])}
    return e, sc


def _levels(g):
    """Mean floor, non-proper and proper level of one stratum, with their shares."""
    levels = {k: float(g[k].mean()) for k in ("B", "NP", "P")}
    levels["shares"] = _shares(levels["B"], levels["NP"], levels["P"])
    return levels


def _between_methods(km, hc):
    """Compare tree, extra resampling and total excess on the same scenario cells."""
    gap = km - hc
    return {"tree": _wil(gap.NP, gap.B), "resampling": _wil(gap.P, gap.NP),
            "total": _wil(gap.P, gap.B),
            "total_by_sep": {_lvl(s): _wil(g.P, g.B) for s, g in gap.groupby("sep")}}


def compute_split(B, NP, P):
    """Split both methods and compare paired effects overall and by separation."""
    same = [f"khat_real_{a}_full" for a in ALGOS]
    for t in (NP, P):
        assert (t[KEYS].astype(str).values == B[KEYS].astype(str).values).all()
        assert (t[same].values == B[same].values).all(), "k-hat of the original data differs"
    out = {"_km_vs_hc": {}}
    metrics = [(m, "") for m in SPLIT_METRICS]
    if "ag_with_copies_km" in B:
        metrics.extend([("ag", "_with_copies"), ("rr", "_with_copies")])
    for m, suffix in metrics:
        scenarios = {}
        for a in ALGOS:
            c = f"{m}_{a}"
            base = f"{m}{suffix}_{a}"
            t = B[KEYS].assign(B=B[base], NP=NP[c], P=P[c],
                               mcvar=B["mcvar_" + base] + NP["mcvar_" + c])
            out[c + suffix], scenarios[a] = _split_method(t)
        out["_km_vs_hc"][m + suffix] = _between_methods(scenarios["km"], scenarios["hc"])
    return out


def anchor_split(S):
    """Check that floor and proper means match the stored proper summaries."""
    R = results_dir("proper")
    b = json.loads(require(R / "bootstrap_summary.json").read_text())
    cnt = b["item1_count_null"]["full"]["overall"]
    geo = b["item2_geometric_floor"]["overall"]
    rel = b["item3_scale_free"]["overall"]
    rr = json.loads(require(R / "fullrange_summary.json").read_text())["full"]["overall"]
    ari = json.loads(require(R / "ari_summary.json").read_text())["overall"]
    for a in ALGOS:
        want = {"ag": (cnt[f"ag0_{a}"], cnt[f"ag_{a}"]), "rr": (cnt[f"rr0_{a}"], rr[f"rr_{a}"]),
                "ari": (ari[f"ari0_{a}"], ari[f"ari_{a}"]),
                "rvd": (rel[f"floor_rvd_{a}"], rel[f"rvd_{a}"])}
        want.update({m: (geo[f"floor_{m}_{a}"], geo[f"{m}_{a}"]) for m in ("mcd", "mvd", "dgini")})
        for m, (floor, proper) in want.items():
            e = S[f"{m}_{a}"]
            assert abs(e["floor"] - floor) < 1e-9 and abs(e["proper"] - proper) < 1e-9, \
                (m, a, e["floor"], floor, e["proper"], proper)


def summarize_split():
    """Write arm_split.json with component shares, negative counts and method tests."""
    main_arm_only("08_numbers split")
    (P, m_p), (NP, m_np) = (arm_means(a) for a in ARMS)
    S = compute_split(floor_means(), NP, P)
    anchor_split(S)
    S["_draws_per_dataset"] = dict(proper=m_p, nonproper=m_np)
    dest = results_dir("proper") / "arm_split.json"
    dest.write_text(json.dumps(S, indent=1))
    print(f"[numbers] wrote {dest}  (draws per dataset: proper {m_p}, nonproper {m_np})",
          flush=True)
    p = lambda w: "none" if w["p"] is None else f"{w['p']:.2g}"
    for c, e in S.items():
        if not c.startswith("_"):
            print(f"{c:9s} B {e['floor']:.4f}  NP {e['nonproper']:.4f}  P {e['proper']:.4f}  "
                  f"tree {e['tree']['mean_diff']:+.4f} (p={p(e['tree'])})  "
                  f"resampling {e['resampling']['mean_diff']:+.4f} (p={p(e['resampling'])})  "
                  f"total {e['total']['mean_diff']:+.4f}")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", nargs="?", default="all",
                    choices=["all", "bootstrap", "ari", "extra", "split"],
                    help="summary group to write (default: all for active arm)")
    ap.add_argument("--split", action="store_true",
                    help="alias for the split stage (writes results/arm_split.json)")
    args = ap.parse_args(argv)
    if args.split:
        args.stage = "split"
    return args


def main(argv=None):
    # 1. Select the summary stage.
    args = parse_args(argv)
    if args.stage == "split":
        summarize_split()
        return

    # 2. Write arm-level simulation summaries.
    if args.stage in ("all", "bootstrap"):
        summarize_bootstrap()
    if args.stage in ("all", "ari"):
        summarize_ari()

    # 3. Write proper-only sensitivity numbers.
    if args.stage == "extra" or (args.stage == "all" and ARM == "proper"):
        summarize_extra()


if __name__ == "__main__":
    main()
