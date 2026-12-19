"""Purpose: Time the Table S9 clustering workload and BLAS thread-pinning overhead.
Usage:   .venv/bin/python -m checks.timing sample [--workers N]
         .venv/bin/python -m checks.timing full [--workers N]
         .venv/bin/python -m checks.timing threads [--workers N]
Reads:   data/original/OD_*.parquet and data/synthetic/SD_cart_*.parquet
         (folders follow SYNTHCLUST_DATA and SYNTHCLUST_ARM; see analyze/design.py).
Writes:  sample  -> results/logs/v5check_clustering_timing_sample.json
         threads -> results/logs/v5check_thread_bench.json
         full    -> nothing (prints progress and total wall time).
"""
import argparse
import glob
import json
import multiprocessing as mp
import os
import random
import re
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

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from analyze.design import ORIGINAL_DIR, REPO, RESULTS_DIR, SYNTHETIC_DIR, WORKERS

_SD_RE = re.compile(
    r"SD_cart_(N\d+_p(\d+)_k(\d+)_rho[\d.]+_sep[\d.]+_\w+?)_syn\d+\.parquet"
)
_OD_MAP = {os.path.basename(f): f for f in glob.glob(str(ORIGINAL_DIR / "*.parquet"))}
_SAMPLE_SEED = 20260929  # Selects files for timing only. Study results are unchanged.
_SAMPLE_SIZE = 3000
_BENCH_OD = "OD_N1000_p10_k4_rho0.4_sep6_normal.parquet"


def fit_kmeans(values, k, n_init=10):
    """Return k-means labels and centres (seed 42)."""
    model = KMeans(n_clusters=k, n_init=n_init, random_state=42)
    labels = model.fit_predict(values)
    return labels, model.cluster_centers_


def fit_hierarchical(values, k):
    """Return Ward labels and cluster means as centres."""
    model = AgglomerativeClustering(n_clusters=k)
    labels = model.fit_predict(values)
    centers = np.array([values[labels == i].mean(axis=0) for i in range(k)])
    return labels, centers


def detect_optimal_k(values, method="kmeans", k_min=2, k_max=8):
    """Pick k with highest silhouette over k_min..k_max on standardised input."""
    scaled = StandardScaler().fit_transform(values)
    best_k, best_score = k_min, -1.0
    for k in range(k_min, k_max + 1):
        labels, _ = (fit_kmeans(scaled, k) if method == "kmeans"
                     else fit_hierarchical(scaled, k))
        try:
            score = silhouette_score(scaled, labels)
        except ValueError:
            if np.unique(labels).size >= 2:
                raise
            continue
        if score > best_score:
            best_score = score
            best_k = k
    return best_k


def calculate_quality_metrics(values, k, method="kmeans"):
    """Return (silhouette, mean distance to cluster centre) on standardised input."""
    scaled = StandardScaler().fit_transform(values)
    labels, centers = (fit_kmeans(scaled, k) if method == "kmeans"
                       else fit_hierarchical(scaled, k))
    try:
        sil = silhouette_score(scaled, labels)
    except ValueError:
        if np.unique(labels).size >= 2:
            raise
        return 0.0, 0.0
    dists = np.mean([
        np.mean(cdist(scaled[labels == i], centers[i].reshape(1, -1)))
        for i in range(k)
        if np.any(labels == i)
    ])
    return float(sil), float(dists)


def time_one(fp):
    """Run the Table S9 clustering calls on one synthetic file, returning replicate count."""
    match = _SD_RE.match(os.path.basename(fp))
    if not match:
        return 0
    tag, p_val, k_truth = match.group(1), int(match.group(2)), int(match.group(3))
    od_fp = _OD_MAP.get(f"OD_{tag}.parquet")
    if od_fp is None:
        return 0

    x_cols = [f"X{i}" for i in range(1, p_val + 1)]
    k_max = min(k_truth + 3, 8)
    od_groups = {r: g for r, g in pd.read_parquet(od_fp).groupby("rep")}
    sd_df = pd.read_parquet(fp)

    count = 0
    for rep, sd_grp in sd_df.groupby("rep"):
        if rep not in od_groups:
            continue
        # Keep this extra standardisation before the helpers' own scaling (Table S9 workload).
        x_sd = StandardScaler().fit_transform(sd_grp[x_cols].values)
        x_od = StandardScaler().fit_transform(od_groups[rep][x_cols].values)
        detect_optimal_k(x_sd, method="kmeans", k_max=k_max)
        detect_optimal_k(x_sd, method="hierarchical", k_max=k_max)
        for arr in (x_od, x_sd):
            calculate_quality_metrics(arr, k_truth, "kmeans")
            calculate_quality_metrics(arr, k_truth, "hierarchical")
        count += 1
    return count


def run_sample(workers):
    """Time a fixed random sample of 3,000 synthetic files and extrapolate."""
    files = sorted(glob.glob(str(SYNTHETIC_DIR / "*.parquet")))
    assert files, f"no synthetic files under {SYNTHETIC_DIR}"
    random.Random(_SAMPLE_SEED).shuffle(files)
    sample = files[:_SAMPLE_SIZE]

    t0 = time.time()
    with mp.Pool(workers) as pool:
        evals = sum(pool.imap_unordered(time_one, sample, chunksize=16))
    elapsed = time.time() - t0

    out = dict(
        sample_files=len(sample),
        total_files=len(files),
        evaluations=evals,
        wall_s=elapsed,
        extrapolated_h=elapsed * len(files) / len(sample) / 3600,
        workers=workers,
    )
    print(json.dumps(out))
    logs = RESULTS_DIR / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    with open(logs / "v5check_clustering_timing_sample.json", "w") as fh:
        json.dump(out, fh, indent=1)


def run_full(workers):
    """Time the clustering workload across every synthetic file."""
    sd_files = sorted(glob.glob(str(SYNTHETIC_DIR / "*.parquet")))
    if not sd_files:
        raise SystemExit(f"no synthetic files under {SYNTHETIC_DIR}")
    print(f"[info] {len(sd_files):,} SD files, {len(_OD_MAP)} OD files, "
          f"{workers} workers", flush=True)

    t0 = time.time()
    done = evals = 0
    with mp.Pool(processes=workers) as pool:
        for got in pool.imap_unordered(time_one, sd_files, chunksize=16):
            done += 1
            evals += got
            if done % 5000 == 0:
                el = time.time() - t0
                print(f"[prog] {done:,}/{len(sd_files):,} files  {el:.0f}s  "
                      f"eta={(len(sd_files) - done) * el / done:.0f}s", flush=True)

    el = time.time() - t0
    print(f"[DONE] {evals:,} evaluations in {el:.1f}s "
          f"({evals / el:,.0f} evals/sec, {workers} workers)", flush=True)


def _spawn_bench(child, workers, pinned):
    env = dict(os.environ)
    for var in _THREAD_VARS:
        if pinned:
            env[var] = "1"
        else:
            env.pop(var, None)
    t0 = time.time()
    procs = [subprocess.Popen([sys.executable, "-c", child], env=env)
             for _ in range(workers)]
    codes = [p.wait() for p in procs]
    assert all(c == 0 for c in codes), f"thread benchmark child failed: {codes}"
    return time.time() - t0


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
    pinned_s = _spawn_bench(child, workers, pinned=True)
    unpinned_s = _spawn_bench(child, workers, pinned=False)
    res = {"pinned_s": pinned_s, "unpinned_s": unpinned_s, "ratio": unpinned_s / pinned_s}
    print(json.dumps(res))
    logs = RESULTS_DIR / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    with open(logs / "v5check_thread_bench.json", "w") as fh:
        json.dump(res, fh, indent=1)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_sample = sub.add_parser("sample", help="time 3,000 random synthetic files")
    p_sample.add_argument("--workers", type=int, default=18)
    p_full = sub.add_parser("full", help="time all synthetic files")
    p_full.add_argument("--workers", type=int, default=WORKERS)
    p_threads = sub.add_parser("threads", help="benchmark pinned vs unpinned BLAS threads")
    p_threads.add_argument("--workers", type=int, default=18)
    return ap.parse_args(argv)


def main(argv=None):
    # 1. Parse command-line arguments.
    args = parse_args(argv)
    assert args.workers >= 1, f"--workers must be >= 1, got {args.workers}"

    # 2. Run the selected timing workload.
    if args.cmd == "sample":
        run_sample(args.workers)
    elif args.cmd == "full":
        run_full(args.workers)
    else:
        run_threads(args.workers)


if __name__ == "__main__":
    main()
