"""Purpose: Check k-means sensitivity to independent per-fit seeds vs random_state=42,
         over every replicate and the first 20 draws of each scenario.
Usage:   .venv/bin/python -m checks.seeds [--workers N]
Reads:   data/original/OD_*.parquet, data/synthetic/SD_cart_*_syn1..20.parquet,
         results/khat_fidelity_full.parquet.
Writes:  results/logs/v5check_seed_test.json (also printed) and
         results/logs/v5check_seed_test_rows.parquet.
"""
import argparse
import glob
import itertools
import json
import multiprocessing as mp
import os

import analyze  # pins one thread per worker before NumPy loads
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from analyze.design import (
    FIDELITY_RESULTS,
    GRID_SCEN,
    ORIGINAL_DIR,
    REPS,
    RESULTS_DIR,
    SYNTHETIC_DIR,
    WORKERS,
    scenario_tag,
)
from analyze.metrics import fit, gini, partition_stats

DRAWS = 20


def fit_seed(g, rep, draw, kk):
    """Distinct seed for each scenario g, replicate, draw and fit (kk = 2..8 scan, 0 planted k).

    PRE: 1 <= g <= 999, 1 <= rep <= 99, 1 <= draw <= 999, 0 <= kk <= 9.
    POST: injective in (g, rep, draw, kk), at least 1,010,010 (never the shared seed 42), below 2**32.
    """
    assert 1 <= g <= 999 and 1 <= rep <= 99 and 1 <= draw <= 999 and 0 <= kk <= 9, (g, rep, draw, kk)
    return 10 * (100_000 * g + 1_000 * rep + draw) + kk


def eval_scenario(job):
    """Refit k-means on every replicate, draws 1..DRAWS, with independent seeds."""
    g, tag = job
    od = pd.read_parquet(ORIGINAL_DIR / f"OD_{tag}.parquet")
    feats = [c for c in od if c.startswith("X")]
    k = int(tag.split("_k")[1].split("_")[0])
    ref = {}
    for rep in REPS:
        orig = od[od.rep == rep]
        scaler = StandardScaler().fit(orig[feats].values)
        x_orig = scaler.transform(orig[feats].values)
        ref[rep] = scaler, partition_stats(x_orig, fit(x_orig, k, "km"), k)

    rows = []
    for draw, rep in itertools.product(range(1, DRAWS + 1), REPS):
        if rep == REPS[0]:
            sd = pd.read_parquet(
                SYNTHETIC_DIR / f"SD_cart_{tag}_syn{draw}.parquet",
                columns=feats + ["rep"],
            )
        scaler, (cr, vr, sr) = ref[rep]
        x_syn = scaler.transform(sd[sd.rep == rep][feats].values)
        scan = {
            kk: silhouette_score(
                x_syn, KMeans(kk, n_init=10, random_state=fit_seed(g, rep, draw, kk)).fit_predict(x_syn)
            )
            for kk in range(2, 9)
        }
        khat = max(scan, key=scan.get)
        lab_syn = KMeans(k, n_init=10, random_state=fit_seed(g, rep, draw, 0)).fit_predict(x_syn)
        cs, vs, ss = partition_stats(x_syn, lab_syn, k)
        cost = np.linalg.norm(cr[:, None, :] - cs[None, :, :], axis=2)
        ri, ci = linear_sum_assignment(cost)
        rows.append(dict(
            tag=tag,
            rep=rep,
            syn_idx=draw,
            khat_syn_km_full_indep=khat,
            mcd_km_indep=float(cost[ri, ci].mean()),
            mvd_km_indep=float(np.mean(np.abs(vr[ri] - vs[ci]))),
            dgini_km_indep=abs(gini(sr) - gini(ss)),
        ))
    return rows


def summarize(new_df):
    """Merge independent-seed rows against stored seed-42 fidelity metrics."""
    assert FIDELITY_RESULTS.exists(), f"missing stored fidelity table: {FIDELITY_RESULTS}"
    stored = pd.read_parquet(FIDELITY_RESULTS)
    stored = stored[stored.syn_idx <= DRAWS].copy()
    stored["tag"] = stored.apply(
        lambda r: scenario_tag(r.p, r.k, r.rho, r.sep, r.distribution), axis=1
    )
    merged = stored.merge(new_df, on=["tag", "rep", "syn_idx"], validate="one_to_one")
    assert len(merged) == len(new_df) == len(stored), (
        f"merge row count mismatch: {len(merged)}, {len(new_df)} new, {len(stored)} stored"
    )

    ag_old = (merged.khat_syn_km_full == merged.khat_real_km_full).mean()
    ag_new = (merged.khat_syn_km_full_indep == merged.khat_real_km_full).mean()
    # paired t-test of AG over the 144 scenario means (the test the paper reports)
    per = merged.assign(a=merged.khat_syn_km_full == merged.khat_real_km_full,
                        b=merged.khat_syn_km_full_indep == merged.khat_real_km_full
                        ).groupby(["p", "k", "rho", "sep", "distribution"])[["a", "b"]].mean()
    summary = dict(
        pairs=len(merged),
        khat_same=float((merged.khat_syn_km_full == merged.khat_syn_km_full_indep).mean()),
        AG_seed42=float(ag_old),
        AG_indep=float(ag_new),
        AG_p_t=float(stats.ttest_rel(per.a, per.b).pvalue),
        MCD_seed42=float(merged.mcd_km.mean()),
        MCD_indep=float(merged.mcd_km_indep.mean()),
        MVD_seed42=float(merged.mvd_km.mean()),
        MVD_indep=float(merged.mvd_km_indep.mean()),
        dG_seed42=float(merged.dgini_km.mean()),
        dG_indep=float(merged.dgini_km_indep.mean()),
    )
    return summary, merged


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=WORKERS,
                    help="number of worker processes")
    return ap.parse_args(argv)


def main(argv=None):
    # 1. Parse options and discover original datasets.
    args = parse_args(argv)
    assert args.workers >= 1, f"--workers must be >= 1, got {args.workers}"
    tags = sorted(
        os.path.basename(f)[3:-8]
        for f in glob.glob(str(ORIGINAL_DIR / "OD_*.parquet"))
    )
    assert len(tags) == len(GRID_SCEN), f"{len(tags)} of {len(GRID_SCEN)} scenarios in {ORIGINAL_DIR}"

    # 2. Refit k-means with independent seeds across all scenarios.
    with mp.Pool(args.workers) as pool:
        rows = [row for batch in pool.imap_unordered(eval_scenario, enumerate(tags, 1)) for row in batch]
    new_df = pd.DataFrame(rows)

    # 3. Merge with stored fidelity results and compute summary.
    summary, merged = summarize(new_df)
    summary["data_dir"] = str(SYNTHETIC_DIR)

    # 4. Print and save summary JSON and row-level table.
    print(json.dumps(summary))
    logs = RESULTS_DIR / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    with open(logs / "v5check_seed_test.json", "w") as fh:
        json.dump(summary, fh, indent=1)
    merged.to_parquet(logs / "v5check_seed_test_rows.parquet")


if __name__ == "__main__":
    main()
