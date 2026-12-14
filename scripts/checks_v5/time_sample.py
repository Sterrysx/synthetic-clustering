import os, sys, glob, random, time, json
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[v]="1"
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from synthclust.paths import ORIGINAL_DIR, REPO, SYNTHETIC_DIR
LOGS = REPO / "results" / "logs"
sys.path.insert(0, str(REPO / "scripts"))
import multiprocessing as mp
import time_clustering as tc
if __name__=="__main__":
    files=sorted(glob.glob(str(SYNTHETIC_DIR / "*.parquet"))); random.Random(20260929).shuffle(files)
    sample=files[:3000]
    t0=time.time()
    with mp.Pool(18) as pool: ev=sum(pool.imap_unordered(tc.time_one, sample, chunksize=16))
    el=time.time()-t0
    out=dict(sample_files=len(sample), total_files=len(files), evaluations=ev, wall_s=el,
             extrapolated_h=el*len(files)/len(sample)/3600, workers=18)
    print(json.dumps(out)); LOGS.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(LOGS / "v5check_clustering_timing_sample.json", "w"), indent=1)
