"""Purpose: Score CART synthetic draws of the Reaven & Miller (1979) diabetes data
         against a nonparametric bootstrap null for k-means and Ward.
Usage:   .venv/bin/python -m analyze.07_case_study [--B 1000] [--workers N]
         SYNTHCLUST_ARM=nonproper .venv/bin/python -m analyze.07_case_study
         .venv/bin/python -m analyze.07_case_study --synth FILE --tag SUFFIX
Reads:   results/case_study/diabetes_original.csv and the synthetic CSV files
         for the selected arm (or the single file passed via --synth).
Writes:  results/case_study/diabetes_draws<tag>.csv and
         results/case_study/diabetes_summary<tag>.json for each analysed file.

RVD compares the clusters in within-class SD coordinates: each scaled coordinate is
divided by its pooled SD within the original's three clinical classes.
"""
from .metrics import (ALGOS, KMAX, argmax_upto, compare_ext, fit, nearest,
                      reference, sil_scan, sil_scan_boot, within_sd)

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import time

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

from .design import ARM, WORKERS, require, results_dir

FEATS = ["glucose", "insulin", "sspg"]
K_CLIN = 3
from .design import CASE_B, CASE_BOOTSTRAP_SEED as SEED
ORDERS = (
    "glucose-sspg-insulin",
    "insulin-glucose-sspg",
    "insulin-sspg-glucose",
    "sspg-glucose-insulin",
    "sspg-insulin-glucose",
)
_G = {}


def _init(Xr, refs, ref_lab, clin):
    _G["Xr"], _G["refs"], _G["lab"], _G["clin"] = Xr, refs, ref_lab, clin


def _one(job):
    """Score one draw or resample. A resample passes its row indices, and its khat
    then uses the copy-free silhouette; khat_with_copies keeps sklearn's."""
    kind, i, X, idx = job
    rows = []
    for al in ALGOS:
        if idx is None:
            scan = free = sil_scan(X, al)
        else:
            scan, free = sil_scan_boot(X, al, idx)
        mcd, mvd, dg, rvd, _, _, sils = compare_ext(_G["refs"][al], X, K_CLIN, al)
        tl = nearest(_G["Xr"], X, fit(X, K_CLIN, al), K_CLIN)
        rows.append(dict(
            kind=kind, draw=i, algo=al, khat=argmax_upto(free, KMAX),
            khat_with_copies=argmax_upto(scan, KMAX),
            mcd=mcd, mvd=mvd, dgini=dg, rvd=rvd, sil=sils,
            ari=adjusted_rand_score(_G["lab"][al], tl),
            ari_clin=adjusted_rand_score(_G["clin"], tl),
            n_unique=int(np.unique(X, axis=0).shape[0]),
        ))
    return rows


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--B", type=int, default=CASE_B)
    ap.add_argument("--workers", type=int, default=WORKERS)
    ap.add_argument("--synth", default=None,
                    help="single synthetic CSV to analyse (default: all six orders for ARM)")
    ap.add_argument("--tag", default=None, help="output filename suffix for --synth")
    args = ap.parse_args()
    assert args.B > 0, f"--B must be positive, got {args.B}"
    assert args.workers > 0, f"--workers must be positive, got {args.workers}"
    return args


def resolve_targets(synth, tag):
    suf = "" if ARM == "proper" else "_nonproper"
    if synth is not None or tag is not None:
        return [(synth or f"diabetes_synthetic{suf}.csv", suf if tag is None else tag)]
    return [(f"diabetes_synthetic{suf}.csv", suf)] + [
        (f"diabetes_synthetic{suf}_{o}.csv", f"{suf}_{o}") for o in ORDERS
    ]


def fit_original(od):
    """Scale original features and compute reference partitions, ceilings and scans.
    The references carry w, the within-class SD of each scaled coordinate."""
    sc = StandardScaler().fit(od[FEATS].values)
    Xr = sc.transform(od[FEATS].values)
    clin = od.group.astype("category").cat.codes.values
    w = within_sd(Xr, clin)
    refs = {al: reference(Xr, K_CLIN, al, w) for al in ALGOS}
    ref_lab = {al: fit(Xr, K_CLIN, al) for al in ALGOS}
    ceil = {}
    orig = {}
    for al in ALGOS:
        nl = nearest(Xr, Xr, ref_lab[al], K_CLIN)
        ceil[al] = dict(
            ari_ceiling=float(adjusted_rand_score(ref_lab[al], nl)),
            ari_clin_original=float(adjusted_rand_score(clin, ref_lab[al])),
            ari_clin_original_transferred=float(adjusted_rand_score(clin, nl)),
        )
        scan = sil_scan(Xr, al)
        orig[al] = dict(khat=argmax_upto(scan, KMAX), scan=scan)
    return sc, Xr, refs, ref_lab, clin, ceil, orig


def mcnemar_ag(draws, kind, col="ag"):
    """Paired k-means vs Ward test of the per-draw indicator `col` of one kind."""
    K = draws[(draws.kind == kind) & (draws.algo == "km")].sort_values("draw")[col].values
    H = draws[(draws.kind == kind) & (draws.algo == "hc")].sort_values("draw")[col].values
    n10 = int(((K == 1) & (H == 0)).sum())
    n01 = int(((K == 0) & (H == 1)).sum())
    p = float(binomtest(n10, n10 + n01).pvalue) if n10 + n01 else 1.0
    return dict(test="exact McNemar: two-sided binomial test on discordant draws",
                km=float(K.mean()), hc=float(H.mean()), km_only=n10, hc_only=n01, p=p)


def summarize_order(od, sd, draws, synth_name, orig, ceil, B, elapsed):
    """Summary of one synthesis order. Bootstrap khat, ag, rr and mcnemar_ag0 use the
    copy-free silhouette; *_with_copies keep sklearn's silhouette on the resample.
    mcnemar_ag_km_vs_hc is the paired k-means vs Ward AG test of this order.
    ari_clin_original_transferred scores the original partition after the
    nearest-centroid transfer, like the synthetic and bootstrap ari_clin."""
    orig_rows = set(map(tuple, od[FEATS].values))
    share_copied = float(np.mean([tuple(r) in orig_rows for r in sd[FEATS].values]))
    summ = dict(
        synth_file=synth_name, n=len(od), m=int(sd.syn.nunique()), B=B,
        seconds=round(elapsed, 1),
        share_synthetic_rows_identical_to_an_original_row=share_copied,
        class_sizes=od.group.value_counts().to_dict(),
        algos={},
    )
    for al in ALGOS:
        S = draws[(draws.algo == al) & (draws.kind == "syn")].sort_values("draw")
        Bt = draws[(draws.algo == al) & (draws.kind == "boot")]
        entry = dict(
            khat_original=int(orig[al]["khat"]),
            sil_scan_original={int(k): float(v) for k, v in orig[al]["scan"].items()},
            khat_dist_syn=S.khat.value_counts(normalize=True).sort_index().round(4).to_dict(),
            khat_dist_boot=Bt.khat.value_counts(normalize=True).sort_index().round(4).to_dict(),
            khat_dist_boot_with_copies=Bt.khat_with_copies.value_counts(
                normalize=True).sort_index().round(4).to_dict(),
        )
        entry.update(ceil[al])
        for met in ("ag", "ag_with_copies", "rr", "rr_with_copies", "mcd", "mvd", "dgini",
                    "rvd", "ari", "ari_clin"):
            s, b = S[met].values, Bt[met].values
            entry[met] = dict(
                syn=float(s.mean()), boot=float(b.mean()),
                excess=float(s.mean() - b.mean()),
                se_syn=float(s.std(ddof=1) / np.sqrt(len(s))),
                se_boot=float(b.std(ddof=1) / np.sqrt(len(b))),
            )
        summ["algos"][al] = entry
    summ["mcnemar_ag_km_vs_hc"] = mcnemar_ag(draws, "syn")
    summ["mcnemar_ag0_km_vs_hc"] = mcnemar_ag(draws, "boot")
    summ["mcnemar_ag0_km_vs_hc_with_copies"] = mcnemar_ag(draws, "boot", "ag_with_copies")
    return summ


def run_order(ex, case_dir, synth_name, tag, od, sc, boot_rows, orig, ceil, B):
    sd = pd.read_csv(require(case_dir / synth_name))
    jobs = [("syn", m, sc.transform(g[FEATS].values), None) for m, g in sd.groupby("syn")]
    t0 = time.time()
    syn_rows = [r for rs in ex.map(_one, jobs, chunksize=8) for r in rs]
    draws = pd.DataFrame(syn_rows + boot_rows)
    for al in ALGOS:
        draws.loc[draws.algo == al, "khat_real"] = orig[al]["khat"]
    draws["ag"] = (draws.khat == draws.khat_real).astype(int)
    draws["ag_with_copies"] = (draws.khat_with_copies == draws.khat_real).astype(int)
    draws["rr"] = (draws.khat == K_CLIN).astype(int)
    draws["rr_with_copies"] = (draws.khat_with_copies == K_CLIN).astype(int)
    draws.to_csv(case_dir / f"diabetes_draws{tag}.csv", index=False)

    summ = summarize_order(od, sd, draws, synth_name, orig, ceil, B, time.time() - t0)
    with (case_dir / f"diabetes_summary{tag}.json").open("w") as f:
        json.dump(summ, f, indent=2, default=float)
    brief = {al: {m: round(summ["algos"][al][m]["syn"], 3) for m in ("ag", "rr", "mcd")}
             for al in ALGOS}
    print(json.dumps(brief), summ["seconds"], flush=True)


def main():
    # 1. Parse arguments and locate the case-study directory.
    args = parse_args()
    case_dir = results_dir("proper") / "case_study"
    targets = resolve_targets(args.synth, args.tag)
    od = pd.read_csv(require(case_dir / "diabetes_original.csv"))

    # 2. Fit the original partitions and compute the shared bootstrap null.
    sc, Xr, refs, ref_lab, clin, ceil, orig = fit_original(od)
    rng = np.random.default_rng(SEED)
    N = len(Xr)
    idx = [rng.integers(0, N, N) for _ in range(args.B)]
    boot_jobs = [("boot", b, Xr[i], i) for b, i in enumerate(idx)]

    # 3. Score each requested synthetic file and write draws and summaries.
    with ProcessPoolExecutor(args.workers, initializer=_init,
                             initargs=(Xr, refs, ref_lab, clin)) as ex:
        boot_rows = [r for rs in ex.map(_one, boot_jobs, chunksize=8) for r in rs]
        for synth_name, tag in targets:
            run_order(ex, case_dir, synth_name, tag, od, sc, boot_rows, orig, ceil, args.B)


if __name__ == "__main__":
    main()
