"""Purpose: Compute JSON summary files for count fidelity, bootstrap floors,
         partition ARI, extra sensitivity checks and the cross-arm split.
Usage:   .venv/bin/python -m analyze.08_numbers [all|bootstrap|ari|extra|split]
         .venv/bin/python -m analyze.08_numbers --split
Reads:   results/khat_fidelity_full.parquet, results/bootstrap_null.parquet,
         results/relative_metrics.parquet, results/ari_pairs.parquet,
         results/ari_boot.parquet, results/khat_fidelity_full_m100.parquet
         (proper arm), and both arm folders for the cross-arm split.
Writes:  results/fullrange_summary.json, results/bootstrap_summary.json,
         results/ari_summary.json, results/v5_extra_numbers.json (proper arm),
         and results/arm_split.json (split stage, proper arm).
"""
import argparse
import itertools
import json

from .metrics import ALGOS
from .design import (ARM, ARMS, BASE_SEED, FIDELITY_RESULTS, KEYS, N_DATASETS,
                     RESULTS_DIR, SCEN, main_arm_only, require, results_dir)

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm

RANGES = ("full", "capped")
FACTOR_ORDER = ["sep", "k", "p", "rho", "distribution"]
ARI_B = 30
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
    "bootstrap_null.py (seed [20260929, s, r, b], b = 0..B-1). \"ceiling\" is the ARI\n"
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
    """Paired / one-sample Wilcoxon signed-rank (scipy default zero_method='wilcox')."""
    x = np.asarray(x, float)
    dl = x if y is None else x - np.asarray(y, float)
    # Round scenario-mean differences to 12 decimals so exact ties stay ties.
    dl = np.round(dl, 12)
    out = dict(n=int(dl.size), n_pos=int((dl > 0).sum()), n_neg=int((dl < 0).sum()),
               n_zero=int((dl == 0).sum()), mean_diff=float(dl.mean()),
               median_diff=float(np.median(dl)))
    if out["n_pos"] + out["n_neg"] == 0:
        out.update(W=None, p=None)
    else:
        r = stats.wilcoxon(dl)
        out.update(W=float(r.statistic), p=float(r.pvalue))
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
    """All count numbers of the manuscript for candidate range r."""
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
        },
        "eta2_main_effects": {c: _eta2(ds, c, False) for c in cols},
        "eta2_main_plus_2way": {c: _eta2(ds, c, True) for c in cols},
        "by_rho_and_p_at_sep6": {f: _by(ds[ds.sep == 6], cols, f) for f in ("rho", "p")},
        "by_rho_and_p_at_sep_le2": {f: _by(ds[ds.sep <= 2], cols, f) for f in ("rho", "p")},
        "independent_original_pairs_same_khat": _orig_pair_baseline(d, r),
    }
    return out, ds, sc


def _count_null_tests(sc):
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
    return tests


def summarize_item1(d, bo, ds_r):
    """Bootstrap null for count agreement and Wilcoxon tests on scenario means."""
    first = d.groupby(KEYS).first().reset_index()
    chk = bo.merge(first[KEYS + [f"khat_real_{a}_{r}" for a in ALGOS for r in RANGES]],
                   on=KEYS)
    B = int(bo.b.nunique())
    mism = {f"{a}_{r}": int((chk[chk.algo == a][f"khat_real_{r}"]
                             != chk[chk.algo == a][f"khat_real_{a}_{r}"]).sum() // B)
            for a in ALGOS for r in RANGES}
    item1 = {}
    cols = ["ag_km", "ag0_km", "ex_km", "ag_hc", "ag0_hc", "ex_hc", "ex_diff",
            "rr0_km", "rr0_hc"]
    for r in RANGES:
        rows = []
        for a in ALGOS:
            ba = chk[chk.algo == a]
            t = ba.assign(ag0=(ba[f"khat_boot_{r}"] == ba[f"khat_real_{a}_{r}"]).astype(float),
                          rr0=(ba[f"khat_boot_{r}"] == ba["k"]).astype(float))
            t = t.groupby(KEYS)[["ag0", "rr0"]].mean().rename(
                columns={"ag0": f"ag0_{a}", "rr0": f"rr0_{a}"})
            rows.append(t)
        b1 = ds_r[r].set_index(KEYS)[[f"ag_{a}" for a in ALGOS] + [f"rr_{a}" for a in ALGOS]]
        b1 = b1.join(rows[0]).join(rows[1]).reset_index()
        for a in ALGOS:
            b1[f"ex_{a}"] = b1[f"ag_{a}"] - b1[f"ag0_{a}"]
        b1["ex_diff"] = b1["ex_km"] - b1["ex_hc"]
        blk = {"overall": _by(b1, cols, None)}
        for f in ("sep", "distribution", ("sep", "distribution"), "k", "p", "rho"):
            blk["by_" + ("_x_".join(f) if isinstance(f, tuple) else f)] = _by(b1, cols, f)
        sc = b1.groupby(SCEN)[cols].mean().reset_index()
        blk["wilcoxon_144_scenario_means"] = _count_null_tests(sc)
        item1[r] = blk
    return B, mism, item1


def summarize_item2(d, fl):
    """Observed, bootstrap floor and excess for MCD, MVD and Delta G."""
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


def _collapse_slice(sub_d, sub_s):
    return {
        "share_datasets_khatR2": float(sub_d.r2.mean()),
        "share_scenarios_collapse_cell": float(sub_s.cell.mean()),
        "n_scenarios_collapse_cell": int(sub_s.cell.sum()),
        "share_datasets_strict": float(sub_d.strict.mean()),
        "share_of_720000_evals_in_collapse_cells": float(sub_d.cell.sum() / N_DATASETS),
        "share_of_720000_evals_in_strict_datasets": float(sub_d.strict.sum() / N_DATASETS),
        "AG_inside_collapse_cells": float(sub_d[sub_d.cell].ag.mean()) if sub_d.cell.any() else None,
        "AG_outside_collapse_cells": float(sub_d[~sub_d.cell].ag.mean()),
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
                "all_k": _collapse_slice(dd, scn),
                "k>=3": _collapse_slice(dd[dd.k >= 3], scn[scn.k >= 3]),
            }
        item4[r] = blk
    return item4


def summarize_bootstrap():
    """Write fullrange_summary.json and bootstrap_summary.json for the active arm."""
    d = pd.read_parquet(require(FIDELITY_RESULTS))
    assert len(d) == 720_000, d.shape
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
def summarize_ari():
    """Write ari_summary.json from ari_pairs.parquet and ari_boot.parquet."""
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
    b = pd.read_parquet(require(RESULTS_DIR / "khat_fidelity_full_m100.parquet"))
    for dd in (d, b):
        for rng in RANGES:
            for a in ALGOS:
                dd[f"rr_{a}_{rng}"] = (dd[f"khat_syn_{a}_{rng}"] == dd.k).astype(float)
                dd[f"ag_{a}_{rng}"] = (dd[f"khat_syn_{a}_{rng}"] == dd[f"khat_real_{a}_{rng}"]).astype(float)
    cols = [c for c in d.columns if c.startswith(("rr_", "ag_"))] + \
        [f"{m}_{a}" for m in ("mcd", "mvd", "dgini") for a in ALGOS]
    diffs = [float((d[cols].mean() - b[cols].mean()).abs().max())]
    for fac in FACTOR_ORDER:
        diffs.append(float((d.groupby(fac)[cols].mean() - b.groupby(fac)[cols].mean()).abs().max().max()))
    return max(diffs), int(len(b))


def summarize_extra():
    """Write v5_extra_numbers.json after cross-checking against fullrange_summary.json."""
    main_arm_only("08_numbers extra")
    d = pd.read_parquet(require(FIDELITY_RESULTS))
    ds = d.groupby(SCEN + ["rep"]).agg(
        khR_km=("khat_real_km_full", "first"), khR_hc=("khat_real_hc_full", "first"),
        khR_km_c=("khat_real_km_capped", "first"), khR_hc_c=("khat_real_hc_capped", "first"),
    ).reset_index()
    lo, hi = ds[ds.sep <= 2], d[d.sep >= 6]
    out = {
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
    max_diff, m100_rows = _extra_m100_diff(d)
    out["m100_vs_m1000_max_abs_diff_marginal_means"] = max_diff
    out["m100_rows"] = m100_rows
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
def arm_means(arm):
    """Dataset means (720 rows) of every metric for one synthesis arm."""
    R = results_dir(arm)
    d = pd.read_parquet(require(R / "khat_fidelity_full.parquet"))
    for a in ALGOS:
        d[f"ag_{a}"] = (d[f"khat_syn_{a}_full"] == d[f"khat_real_{a}_full"]).astype(float)
        d[f"rr_{a}"] = (d[f"khat_syn_{a}_full"] == d["k"]).astype(float)
    cols = [f"{m}_{a}" for m in ("ag", "rr", "mcd", "mvd", "dgini") for a in ALGOS]
    cols += [f"khat_real_{a}_full" for a in ALGOS]
    out = d.groupby(KEYS)[cols].mean().reset_index()
    for name, m in (("relative_metrics", "rvd"), ("ari_pairs", "ari")):
        t = pd.read_parquet(require(R / f"{name}.parquet"))
        assert len(t) == len(d), (arm, name, len(t), len(d))
        out = out.merge(t.groupby(KEYS)[[f"{m}_{a}" for a in ALGOS]].mean().reset_index(),
                        on=KEYS, validate="one_to_one")
    draws = d.groupby(KEYS).size()
    assert len(out) == 720 and draws.nunique() == 1, (arm, len(out), draws.unique())
    return out.sort_values(KEYS).reset_index(drop=True), int(draws.iloc[0])


def floor_means():
    """Dataset means of the bootstrap floor in the proper arm."""
    R = results_dir("proper")
    bo = pd.read_parquet(require(R / "bootstrap_null.parquet"))
    bo["ag"] = (bo.khat_boot_full == bo.khat_real_full).astype(float)
    bo["rr"] = (bo.khat_boot_full == bo.k).astype(float)
    fl = bo.pivot_table(index=KEYS, columns="algo", aggfunc="mean",
                        values=["ag", "rr", "mcd", "mvd", "dgini", "rvd", "khat_real_full"])
    fl.columns = [f"khat_real_{a}_full" if m == "khat_real_full" else f"{m}_{a}"
                  for m, a in fl.columns]
    ab = pd.read_parquet(require(R / "ari_boot.parquet")).groupby(KEYS)[[f"ari0_{a}" for a in ALGOS]].mean()
    fl = fl.reset_index().merge(ab.rename(columns=lambda c: c.replace("ari0", "ari")).reset_index(),
                                on=KEYS, validate="one_to_one")
    assert len(fl) == 720, len(fl)
    return fl.sort_values(KEYS).reset_index(drop=True)


def compute_split(B, NP, P):
    """Level means and three contrasts (tree, resampling, total), overall and by sep."""
    same = [f"khat_real_{a}_full" for a in ALGOS]
    for t in (NP, P):
        assert (t[KEYS].astype(str).values == B[KEYS].astype(str).values).all()
        assert (t[same].values == B[same].values).all(), "k-hat of the original data differs"
    out = {}
    for m in SPLIT_METRICS:
        for a in ALGOS:
            c = f"{m}_{a}"
            t = B[KEYS].assign(B=B[c], NP=NP[c], P=P[c])
            assert not t[["B", "NP", "P"]].isna().any().any(), c
            sc = t.groupby(SCEN)[["B", "NP", "P"]].mean().reset_index()
            e = dict(floor=float(t.B.mean()), nonproper=float(t.NP.mean()),
                     proper=float(t.P.mean()),
                     tree=_wil(sc.NP, sc.B), resampling=_wil(sc.P, sc.NP),
                     total=_wil(sc.P, sc.B))
            e["by_sep"] = {_lvl(s): {k: float(g[k].mean()) for k in ("B", "NP", "P")}
                           for s, g in t.groupby("sep")}
            out[c] = e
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
    """Write results/arm_split.json comparing bootstrap, non-proper and proper arms."""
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
