"""Check that the shared k-means seed does not drive the results.

Every k-means fit in the study uses random_state=42, on original and synthetic
data alike. This script refits k-means on the synthetic data with independent
seeds (one per scenario and draw, from a CRC32 hash) and compares with the
stored values. Scope: every scenario, replicate 1, synthetic draws 1..20. It
recomputes k-hat (silhouette over k = 2..8) and MCD, MVD and dG at the true k.
The original-data fit keeps random_state=42.

Usage:  .venv/bin/python scripts/checks_v5/seed_test.py      (18 processes)
Reads:  data/original/OD_*.parquet, data/synthetic/SD_cart_*_syn1..20.parquet,
        results/khat_fidelity_full.parquet (the stored values).
Writes: results/logs/v5check_seed_test.json (summary, also printed) and
        results/logs/v5check_seed_test_rows.parquet (one row per scenario and draw).
"""
import os, sys, json
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[v]="1"
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from synthclust.paths import ORIGINAL_DIR, REPO, SYNTHETIC_DIR
LOGS = REPO / "results" / "logs"
import numpy as np, pandas as pd, multiprocessing as mp
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from scipy.optimize import linear_sum_assignment
import synthclust.recompute_metrics as rm
D=20
def unit(tag):
    od=pd.read_parquet(ORIGINAL_DIR / f"OD_{tag}.parquet"); feats=[c for c in od if c.startswith("X")]
    k=int(tag.split("_k")[1].split("_")[0])
    Rr=od[od.rep==1]; sc=StandardScaler().fit(Rr[feats].values); Xr=sc.transform(Rr[feats].values)
    lr=rm.fit(Xr,k,"km"); ref=rm.partition_stats(Xr,lr,k)
    rows=[]
    for m in range(1,D+1):
        sd=pd.read_parquet(SYNTHETIC_DIR / f"SD_cart_{tag}_syn{m}.parquet",columns=feats+["rep"])
        Xs=sc.transform(sd[sd.rep==1][feats].values)
        import zlib; seed=int(1e6+zlib.crc32(f"{tag}|{m}".encode())%1000003)
        scan={kk: silhouette_score(Xs, KMeans(kk,n_init=10,random_state=seed+kk).fit_predict(Xs)) for kk in range(2,9)}
        khat=max(scan,key=scan.get)
        ls=KMeans(k,n_init=10,random_state=seed).fit_predict(Xs)
        cs,vs,ss=rm.partition_stats(Xs,ls,k); cr,vr,sr=ref
        cost=np.linalg.norm(cr[:,None,:]-cs[None,:,:],axis=2); ri,ci=linear_sum_assignment(cost)
        rows.append(dict(tag=tag,syn_idx=m,khat_syn_km_full_indep=khat,mcd_km_indep=float(cost[ri,ci].mean()),
                         mvd_km_indep=float(np.mean(np.abs(vr[ri]-vs[ci]))),dgini_km_indep=abs(rm.gini(sr)-rm.gini(ss))))
    return rows
if __name__=="__main__":
    tags=sorted(os.path.basename(f)[3:-8] for f in __import__("glob").glob(str(ORIGINAL_DIR / "OD_*.parquet")))
    with mp.Pool(18) as pool: rows=[r for rs in pool.imap_unordered(unit,tags) for r in rs]
    new=pd.DataFrame(rows)
    st=pd.read_parquet(REPO / "results" / "khat_fidelity_full.parquet")
    st=st[(st.rep==1)&(st.syn_idx<=D)].copy()
    st["tag"]=st.apply(lambda r: rm.scenario_tag(r.p,r.k,r.rho,r.sep,r.distribution),axis=1)
    mg=st.merge(new,on=["tag","syn_idx"])
    ag_old=(mg.khat_syn_km_full==mg.khat_real_km_full).mean(); ag_new=(mg.khat_syn_km_full_indep==mg.khat_real_km_full).mean()
    out=dict(pairs=len(mg), khat_same=float((mg.khat_syn_km_full==mg.khat_syn_km_full_indep).mean()),
             AG_seed42=float(ag_old), AG_indep=float(ag_new),
             MCD_seed42=float(mg.mcd_km.mean()), MCD_indep=float(mg.mcd_km_indep.mean()),
             MVD_seed42=float(mg.mvd_km.mean()), MVD_indep=float(mg.mvd_km_indep.mean()),
             dG_seed42=float(mg.dgini_km.mean()), dG_indep=float(mg.dgini_km_indep.mean()))
    print(json.dumps(out)); LOGS.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(LOGS / "v5check_seed_test.json", "w"), indent=1)
    mg.to_parquet(LOGS / "v5check_seed_test_rows.parquet")
