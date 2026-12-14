"""
Purpose: Partition agreement (ARI) between original and synthetic data, for every
         original dataset of the simulation, with its bootstrap null. No matching of
         original and synthetic records is needed.
Usage:   PYTHONPATH=src python -m synthclust.ari_null run [--workers N] [--limit N]
         PYTHONPATH=src python -m synthclust.ari_null summarize
         PYTHONPATH=src python -m synthclust.ari_null table

Definition (the transfer step of Dudoit & Fridlyand 2002 and Tibshirani & Walther 2005):
  L_R  = partition of the original dataset X_R by algorithm a at the planted k
  L_S  = each point of X_R assigned to the nearest cluster mean of the partition of
         the synthetic dataset X_S by a at the same k
  ARI  = adjusted Rand index between L_R and L_S, on the same N original points
         (agreement of two partitions, corrected for chance; 1 = the same partition).
ARI does not depend on how the clusters are labelled. ARI0 is the same quantity
with X_S replaced by a bootstrap resample of X_R. It uses the same resamples as
bootstrap_null.py (seed [20260929, s, r, b], b = 0..B-1). "ceiling" is the ARI
between L_R and the assignment of X_R to its own cluster means. It is 1 for
k-means; for Ward it can be below 1, because a Ward cluster need not hold exactly
the points nearest to its mean.
Outputs: adjusted Rand indices for synthetic draws and bootstrap resamples.

Usage: .venv/bin/python -m analyze.06_ari [run] [--workers N] [--limit N]
Reads: Original OD and synthetic SD_cart Parquet files.
Writes: results/ari_pairs.parquet and results/ari_boot.parquet.
"""
from .metrics import ALGOS, fit, load_original, load_synthetic, nearest
from .checkpoint import ScenarioStore, merge, run_stage, stage_parser
from .design import KEYS, N_SYN, RESULTS_DIR, bootstrap_indices, unit_tag

from sklearn.metrics import adjusted_rand_score

B = 30


def unit(u, draws=None, bs=None):
    """Pairs and bootstrap rows of one unit; defaults: all m draws, resamples 0..B-1."""
    s, p, k, rho, sep, dist, rep = u
    tag, feats, sc, Xr, _ = load_original(*u[1:])
    base = dict(p=p, k=k, rho=rho, sep=sep, distribution=dist, rep=rep)
    ref, ceil = {}, {}
    for a in ALGOS:
        ref[a] = fit(Xr, k, a)
        ceil[a] = adjusted_rand_score(ref[a], nearest(Xr, Xr, ref[a], k))
    pairs = []
    for m in (range(1, N_SYN + 1) if draws is None else draws):
        Xs = load_synthetic(tag, feats, sc, rep, m)
        rec = dict(base, syn_idx=m)
        for a in ALGOS:
            rec[f"ari_{a}"] = adjusted_rand_score(ref[a], nearest(Xr, Xs, fit(Xs, k, a), k))
        pairs.append(rec)
    boot = []
    N = Xr.shape[0]
    for b in (range(B) if bs is None else bs):
        idx = bootstrap_indices(s, rep, b, N)
        Xb = Xr[idx]
        rec = dict(base, b=b)
        for a in ALGOS:
            rec[f"ari0_{a}"] = adjusted_rand_score(ref[a], nearest(Xr, Xb, fit(Xb, k, a), k))
            rec[f"ceiling_{a}"] = ceil[a]
        boot.append(rec)
    return pairs, boot


def _save(pair_store, boot_store, u):
    pairs, boot = unit(u)
    tag = unit_tag(*u[1:])
    pair_store.save(tag, pairs)
    boot_store.save(tag, boot)


def main():
    # 1. Recompute a unit if either checkpoint is missing.
    parser = stage_parser(__doc__.split("Outputs:")[1].strip())
    parser.add_argument("stage", nargs="?", choices=["run"], default="run")
    args = parser.parse_args()
    pairs = ScenarioStore(RESULTS_DIR, "ari_pairs")
    boot = ScenarioStore(RESULTS_DIR, "ari_boot")
    units = run_stage(args, _save, pairs, boot)

    # 2. Validate both sets of rows before publishing either table.
    if units:
        merge(units, (pairs, RESULTS_DIR / "ari_pairs.parquet", N_SYN, KEYS + ["syn_idx"]),
              (boot, RESULTS_DIR / "ari_boot.parquet", B, KEYS + ["b"]))


if __name__ == "__main__":
    main()
