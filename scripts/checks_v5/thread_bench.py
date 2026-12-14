"""Time 18 concurrent worker processes with BLAS threads pinned to 1 vs left at the
library default.

Each process loads replicate 1 of OD_N1000_p10_k4_rho0.4_sep6_normal.parquet and
runs the silhouette scan of both algorithms (k-means and Ward). The times include
interpreter start-up and data loading.

Usage:  .venv/bin/python scripts/checks_v5/thread_bench.py
Reads:  that one file in data/original/.
Writes: results/logs/v5check_thread_bench.json (pinned_s, unpinned_s, ratio), also printed.
"""
import os, sys, subprocess, time, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from synthclust.paths import ORIGINAL_DIR, REPO, SYNTHETIC_DIR
LOGS = REPO / "results" / "logs"
child = r'''
import sys; sys.path.insert(0, "%s")
import pandas as pd, numpy as np
from sklearn.preprocessing import StandardScaler
from synthclust.recompute_metrics import sil_scan
od=pd.read_parquet("%s/OD_N1000_p10_k4_rho0.4_sep6_normal.parquet")
X=StandardScaler().fit_transform(od[od.rep==1][[f"X{i}" for i in range(1,11)]].values)
sil_scan(X,"km"); sil_scan(X,"hc")
''' % (REPO / "src", ORIGINAL_DIR)
def run(pinned):
    env=dict(os.environ)
    for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
        if pinned: env[v]="1"
        else: env.pop(v, None)
    t0=time.time()
    ps=[subprocess.Popen([sys.executable,"-c",child],env=env) for _ in range(18)]
    for p in ps: p.wait()
    return time.time()-t0
if __name__=="__main__":
    res={"pinned_s":run(True),"unpinned_s":run(False)}; res["ratio"]=res["unpinned_s"]/res["pinned_s"]
    print(json.dumps(res)); LOGS.mkdir(parents=True, exist_ok=True); json.dump(res, open(LOGS / "v5check_thread_bench.json", "w"), indent=1)
