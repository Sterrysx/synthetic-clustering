"""Purpose: Measure k-hat agreement and aligned cluster fidelity for each draw.
Usage: .venv/bin/python -m analyze.04_fidelity [--workers N] [--restart]
Reads: config.json, original OD and synthetic SD_cart Parquet files.
Writes: results/khat_fidelity_full.parquet and checkpoints in .partial_metrics/.
        An incomplete run keeps the shards and writes a .partial.parquet file.
"""
from .metrics import (ALGOS, KMAX, MissingReplicate, argmax_upto, compare_ext,
                      load_original, load_synthetic, reference, sil_scan)
from .checkpoint import ScenarioStore, merge, run_stage, stage_parser, write_table
from .design import FIDELITY_RESULTS, N_SYN, RESULTS_DIR, unit_tag


def run_unit(args, draws=None):
    """Compute one replicate, leaving out unavailable draws for a later retry."""
    p, k, rho, sep, dist, rep = args
    tag, feats, sc, Xr, w = load_original(*args)
    cap = min(k + 3, KMAX)

    # 1. Reuse each original partition across draws.
    r_scan, r_ref = {}, {}
    for a in ALGOS:
        r_scan[a] = sil_scan(Xr, a)
        r_ref[a] = reference(Xr, k, a, w)

    base = dict(p=p, k=k, rho=rho, sep=sep, distribution=dist, rep=rep)
    for a in ALGOS:
        base[f"khat_real_{a}_full"] = argmax_upto(r_scan[a], KMAX)
        base[f"khat_real_{a}_capped"] = argmax_upto(r_scan[a], cap)

    # 2. Scan both ranges and align the fixed-k partitions.
    rows = []
    for m in (range(1, N_SYN + 1) if draws is None else draws):
        try:
            Xs = load_synthetic(tag, feats, sc, rep, m)
        except (FileNotFoundError, MissingReplicate) as error:
            print(f"{tag} rep={rep} draw={m}: {error}", flush=True)
            continue
        rec = dict(base, syn_idx=m)
        for a in ALGOS:
            s_scan = sil_scan(Xs, a)
            rec[f"khat_syn_{a}_full"] = argmax_upto(s_scan, KMAX)
            rec[f"khat_syn_{a}_capped"] = argmax_upto(s_scan, cap)
            mcd, mvd, dg, _, _, silr, sils = compare_ext(r_ref[a], Xs, k, a)
            rec.update({f"mcd_{a}": mcd, f"mvd_{a}": mvd, f"dgini_{a}": dg,
                        f"sil_real_{a}": silr, f"sil_syn_{a}": sils})
        rows.append(rec)
    return rows


def _save(store, u):
    rows = run_unit(u[1:])
    if len(rows) == N_SYN:
        store.save(unit_tag(*u[1:]), rows)


def drop_legacy_shards(store):
    """Scenario-only shards would duplicate rows from per-replicate shards."""
    for path in store.dir.glob("*.parquet"):
        if "_rep" not in path.stem:
            path.unlink()


def main():
    # 1. Resume complete replicates.
    args = stage_parser(__doc__).parse_args()
    store = ScenarioStore(RESULTS_DIR, "metrics")
    drop_legacy_shards(store)
    units = run_stage(args, _save, store)
    if not units:
        return

    # 2. Keep incomplete runs separate from the final table.
    drop_legacy_shards(store)
    completed = store.count()
    if completed < len(units):
        if completed:
            write_table(store.load_all(N_SYN), FIDELITY_RESULTS.with_suffix(".partial.parquet"))
        raise SystemExit(f"INCOMPLETE: {completed}/{len(units)} units. Rerun to finish.")
    merge(units, (store, FIDELITY_RESULTS, N_SYN, None))


if __name__ == "__main__":
    main()
