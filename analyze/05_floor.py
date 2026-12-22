"""Purpose: Measure the bootstrap floor and scale-free synthetic fidelity.
Usage: .venv/bin/python -m analyze.05_floor {boot,relative,selftest} [--workers N]
Reads: Original OD and synthetic SD_cart files, khat_fidelity_full.parquet for selftest.
Writes: results/bootstrap_null.parquet or results/relative_metrics.parquet.
        The selftest only reads files.

Both algorithms use the same resample of the scaled original. w is the
per-coordinate pooled within-group SD of the scaled original over the planted
groups. RVD and MCD_sd compare the clusters in the coordinates X / w (the same w
for the original and its resample or draw), so for fixed partitions and a fixed
cluster pairing they do not depend on sigma.
s_w = sqrt(mean(w**2)) is kept as a column. MVD_pc divides variance distance by
dimension p.
The khat_boot_*_copyfree columns choose k with a silhouette whose a(i) leaves out
the resample's copies of row i; khat_boot_full and khat_boot_capped keep them.
"""
from functools import partial

from .metrics import (ALGOS, KMAX, argmax_upto, compare_ext, load_original,
                      load_synthetic, reference, sil_scan, sil_scan_boot)
from .checkpoint import ScenarioStore, merge, run_stage, stage_parser
from .design import (FIDELITY_RESULTS, KEYS, N_SYN, RESULTS_DIR, bootstrap_indices,
                     unit_list, unit_tag)

import numpy as np
import pandas as pd


def boot_unit(u, B, bs=None):
    """Rows of one unit for resamples bs (default 0..B-1)."""
    s, p, k, rho, sep, dist, rep = u
    _, _, _, Xr, w = load_original(*u[1:])
    s_w = float(np.sqrt(np.mean(w ** 2)))
    N = Xr.shape[0]
    cap = min(k + 3, KMAX)
    refs, kr = {}, {}
    for a in ALGOS:
        scan = sil_scan(Xr, a)
        kr[a] = (argmax_upto(scan, KMAX), argmax_upto(scan, cap))
        refs[a] = reference(Xr, k, a, w)
    rows = []
    for b in (range(B) if bs is None else bs):
        idx = bootstrap_indices(s, rep, b, N)
        Xb = Xr[idx]
        n_unique = int(np.unique(idx).size)
        for a in ALGOS:
            scan, free = sil_scan_boot(Xb, a, idx)
            mcd, mvd, dg, rvd, mcd_sd, silr, sils = compare_ext(refs[a], Xb, k, a)
            rows.append(dict(p=p, k=k, rho=rho, sep=sep, distribution=dist, rep=rep,
                             scen_idx=s, b=b, algo=a, n_unique=n_unique,
                             khat_real_full=kr[a][0], khat_real_capped=kr[a][1],
                             khat_boot_full=argmax_upto(scan, KMAX),
                             khat_boot_capped=argmax_upto(scan, cap),
                             khat_boot_full_copyfree=argmax_upto(free, KMAX),
                             khat_boot_capped_copyfree=argmax_upto(free, cap),
                             mcd=mcd, mvd=mvd, dgini=dg, rvd=rvd,
                             mvd_pc=mvd / p, mcd_sd=mcd_sd, s_w=s_w,
                             sil_real=silr, sil_boot=sils))
    return rows


def rel_unit(u, draws):
    """Rows of one unit for the synthetic draws in `draws` (an iterable of indices)."""
    _, p, k, rho, sep, dist, rep = u
    tag, feats, sc, Xr, w = load_original(p, k, rho, sep, dist, rep)
    s_w = float(np.sqrt(np.mean(w ** 2)))
    refs = {a: reference(Xr, k, a, w) for a in ALGOS}
    rows = []
    for m in draws:
        Xs = load_synthetic(tag, feats, sc, rep, m)
        rec = dict(p=p, k=k, rho=rho, sep=sep, distribution=dist, rep=rep, syn_idx=m, s_w=s_w)
        for a in ALGOS:
            mcd, mvd, dg, rvd, mcd_sd, _, _ = compare_ext(refs[a], Xs, k, a, with_sil=False)
            rec.update({f"mcd_{a}": mcd, f"mvd_{a}": mvd, f"dgini_{a}": dg,
                        f"rvd_{a}": rvd, f"mvd_pc_{a}": mvd / p, f"mcd_sd_{a}": mcd_sd})
        rows.append(rec)
    return rows


def _save(store, u, compute):
    store.save(unit_tag(*u[1:]), compute(u))


def selftest():
    """Compare aligned metrics and both silhouettes with the stored first draw."""
    d = pd.read_parquet(FIDELITY_RESULTS)
    units = unit_list()
    for i in (0, 357, 719):
        u = units[i]
        _, p, k, rho, sep, dist, rep = u
        tag, feats, sc, Xr, w = load_original(*u[1:])
        Xs = load_synthetic(tag, feats, sc, rep, 1)
        row = d[(d.p == p) & (d.k == k) & (d.rho == rho) & (d.sep == sep)
                & (d.distribution == dist) & (d.rep == rep) & (d.syn_idx == 1)].iloc[0]
        for a in ALGOS:
            mcd, mvd, dg, _, _, silr, sils = compare_ext(reference(Xr, k, a, w), Xs, k, a)
            fields = ("mcd", "mvd", "dgini", "sil_real", "sil_syn")
            assert [mcd, mvd, dg, silr, sils] == [row[f"{f}_{a}"] for f in fields], (u, a)
        print("selftest ok", unit_tag(*u[1:]), flush=True)


def main():
    # 1. Select the calculation and expected rows per unit.
    parser = stage_parser(__doc__)
    parser.add_argument("stage", choices=["boot", "relative", "selftest"])
    from .design import BOOTSTRAP_B
    parser.add_argument("--B", type=int, default=BOOTSTRAP_B, help="resamples per dataset")
    parser.add_argument("--draws", type=int, default=N_SYN, help="synthetic draws per dataset")
    args = parser.parse_args()
    if args.stage == "selftest":
        return selftest()
    if args.stage == "boot":
        name = "bootstrap_null"
        compute = partial(boot_unit, B=args.B)
        count = args.B * len(ALGOS)
        order = ["scen_idx", "rep", "b", "algo"]
    else:
        name = "relative_metrics"
        compute = partial(rel_unit, draws=range(1, args.draws + 1))
        count = args.draws
        order = KEYS + ["syn_idx"]

    # 2. Resume the selected stage and merge complete units.
    store = ScenarioStore(RESULTS_DIR, name)
    units = run_stage(args, partial(_save, compute=compute), store)
    if units:
        merge(units, (store, RESULTS_DIR / f"{name}.parquet", count, order))


if __name__ == "__main__":
    main()
