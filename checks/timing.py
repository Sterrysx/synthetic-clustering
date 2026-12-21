"""Purpose: Time BLAS thread pinning and the strong scaling of the model-selection workload.
Usage:   .venv/bin/python -m checks.timing threads [--workers N]
         .venv/bin/python -m checks.timing scaling [--counts 1 2 4 ...]
Reads:   data/original/OD_*.parquet (folder follows SYNTHCLUST_DATA; see analyze/design.py).
Writes:  threads -> results/logs/v5check_thread_bench.json
         scaling -> results/scaling_timings.json (worker count -> seconds; Figure S2)
                    and results/logs/v5check_scaling.json (the same with run details).
"""
import argparse
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time

# Pin BLAS/OpenMP to 1 thread before NumPy and scikit-learn load.
_THREAD_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
for _var in _THREAD_VARS:
    os.environ[_var] = "1"

from analyze.design import ORIGINAL_DIR, REPO, RESULTS_DIR, main_arm_only, scenario_tag, unit_list
from analyze.metrics import load_original, sil_scan

_BENCH_OD = "OD_N1000_p10_k4_rho0.4_sep6_normal.parquet"
_COUNTS = (1, 2, 4, 8, 12, 18, 24)


def _spawn_bench(child, workers, pinned):
    env = dict(os.environ)
    for var in _THREAD_VARS:
        if pinned:
            env[var] = "1"
        else:
            env.pop(var, None)
    t0 = time.perf_counter()
    procs = [subprocess.Popen([sys.executable, "-c", child], env=env)
             for _ in range(workers)]
    codes = [p.wait() for p in procs]
    assert all(c == 0 for c in codes), f"thread benchmark child failed: {codes}"
    return time.perf_counter() - t0


def run_threads(workers):
    """Compare concurrent silhouette scans with BLAS threads pinned vs unpinned."""
    od_path = ORIGINAL_DIR / _BENCH_OD
    assert od_path.exists(), f"missing benchmark input: {od_path}"
    # Import numpy/pandas before analyze.metrics so unpinned BLAS keeps library defaults.
    child = (
        f"import sys; sys.path.insert(0, {str(REPO)!r})\n"
        f"import pandas as pd, numpy as np\n"
        f"from sklearn.preprocessing import StandardScaler\n"
        f"from analyze.metrics import sil_scan\n"
        f"od = pd.read_parquet({str(od_path)!r})\n"
        f"X = StandardScaler().fit_transform(od[od.rep == 1][[f'X{{i}}' for i in range(1, 11)]].values)\n"
        f"sil_scan(X, 'km'); sil_scan(X, 'hc')\n"
    )
    load = os.getloadavg()
    pinned_s = _spawn_bench(child, workers, pinned=True)
    unpinned_s = _spawn_bench(child, workers, pinned=False)
    res = {"pinned_s": pinned_s, "unpinned_s": unpinned_s, "ratio": unpinned_s / pinned_s,
           "workers": workers, "loadavg_before": load}
    print(json.dumps(res))
    _write(RESULTS_DIR / "logs" / "v5check_thread_bench.json", res)


def scan_unit(unit):
    """One unit: the silhouette scans of both algorithms on one original dataset."""
    Xr = load_original(*unit[1:])[3]
    sil_scan(Xr, "km")
    sil_scan(Xr, "hc")


def run_scaling(counts):
    """Time the same 720 original datasets at each worker count; one fresh pool per count.

    POST: scaling_timings.json maps str(worker count) -> wall seconds, as Figure S2 reads it.
    """
    # 1. Check the inputs before timing anything.
    assert counts and all(c >= 1 for c in counts), f"bad worker counts: {counts}"
    assert 1 in counts, "the speed-up needs the serial time (count 1)"
    main_arm_only("timing scaling")
    units = unit_list()
    paths = {ORIGINAL_DIR / f"OD_{scenario_tag(*u[1:6])}.parquet" for u in units}
    missing = sorted(str(f) for f in paths if not f.exists())
    assert not missing, f"missing original files: {missing[:3]}"

    # 2. Time each worker count on the full unit list.
    times = {}
    load = os.getloadavg()
    for c in counts:
        with mp.Pool(c) as pool:  # pool start-up is outside the timed span
            t0 = time.perf_counter()
            for _ in pool.imap_unordered(scan_unit, units, chunksize=1):
                pass
            times[str(c)] = time.perf_counter() - t0
        print(f"[scaling] {c:>2} workers  {times[str(c)]:.2f}s", flush=True)

    # 3. Write the figure input and a log with the run details.
    _write(RESULTS_DIR / "scaling_timings.json", times)
    _write(RESULTS_DIR / "logs" / "v5check_scaling.json",
           {"seconds": times, "units": len(units),
            "cpu_count": os.cpu_count(), "loadavg_before": load})


def _write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1) + "\n")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_threads = sub.add_parser("threads", help="benchmark pinned vs unpinned BLAS threads")
    p_threads.add_argument("--workers", type=int, default=18)
    p_scaling = sub.add_parser("scaling", help="strong scaling of the scans (Figure S2)")
    p_scaling.add_argument("--counts", type=int, nargs="+", default=list(_COUNTS))
    return ap.parse_args(argv)


def main(argv=None):
    # 1. Parse command-line arguments.
    args = parse_args(argv)

    # 2. Run the selected benchmark.
    if args.cmd == "threads":
        assert args.workers >= 1, f"--workers must be >= 1, got {args.workers}"
        run_threads(args.workers)
    else:
        run_scaling(args.counts)


if __name__ == "__main__":
    main()
