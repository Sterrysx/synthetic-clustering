"""Purpose: Fit partitions and compare them in the original coordinate system.
Usage: from analyze.metrics import load_original, reference, compare_ext
Reads: Original OD and synthetic SD_cart Parquet files for the selected arm.
Writes: Nothing.
"""
import os

# Give each worker one thread before NumPy and scikit-learn load.
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
          "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from scipy.optimize import linear_sum_assignment

from .design import ORIGINAL_DIR, SYNTHETIC_DIR, scenario_tag

KMIN, KMAX = 2, 8
ALGOS = ("km", "hc")


def load_original(p, k, rho, sep, dist, rep):
    """Scaled original replicate. POST: (tag, feature names, fitted scaler, X_R, s_w)."""
    tag = scenario_tag(p, k, rho, sep, dist)
    path = ORIGINAL_DIR / f"OD_{tag}.parquet"
    od = pd.read_parquet(path)
    feats = [c for c in od.columns if c.startswith("X")]
    Rr = od[od["rep"] == rep]
    assert not Rr.empty, f"replicate {rep} missing from {path}"
    sc = StandardScaler().fit(Rr[feats].values)
    Xr = sc.transform(Rr[feats].values)
    g = Rr["group"].values
    ss = 0.0
    for lev in np.unique(g):
        pts = Xr[g == lev]
        ss += float(((pts - pts.mean(axis=0)) ** 2).sum())
    s_w = float(np.sqrt(ss / (Xr.shape[0] * Xr.shape[1])))
    return tag, feats, sc, Xr, s_w


class MissingReplicate(ValueError):
    """The draw exists but lacks a requested replicate."""


def load_synthetic(tag, feats, sc, rep, draw):
    """Use the original features and fitted scaler to transform one draw."""
    path = SYNTHETIC_DIR / f"SD_cart_{tag}_syn{draw}.parquet"
    Sr = pd.read_parquet(path, columns=feats + ["rep"])
    Sr = Sr[Sr["rep"] == rep]
    if Sr.empty:
        raise MissingReplicate(f"replicate {rep} missing from {path}")
    return sc.transform(Sr[feats].values)


def fit(X, k, algo):
    if algo == "km":
        m = KMeans(n_clusters=k, n_init=10, random_state=42)
        return m.fit_predict(X)
    return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)


def sil_scan(X, algo):
    """Average silhouette width for every candidate k in KMIN..KMAX."""
    out = {}
    for k in range(KMIN, KMAX + 1):
        labels = fit(X, k, algo)
        try:
            out[k] = float(silhouette_score(X, labels))
        except ValueError:
            if np.unique(labels).size >= 2:
                raise
            # A single cluster has no silhouette.
            out[k] = -np.inf
    return out


def argmax_upto(scan, kmax):
    best_k, best_s = KMIN, -np.inf
    for k in range(KMIN, kmax + 1):
        if scan[k] > best_s:
            best_s, best_k = scan[k], k
    return best_k


def gini(sizes):
    n = np.asarray(sizes, float)
    if n.sum() == 0:
        return 0.0
    return float(np.abs(n[:, None] - n[None, :]).sum() / (2 * len(n) * n.sum()))


def partition_stats(X, lab, k):
    cen, var, size = [], [], []
    for j in range(k):
        m = lab == j
        if not m.any():
            cen.append(np.full(X.shape[1], np.nan))
            var.append(np.nan)
            size.append(0)
            continue
        pts = X[m]
        c = pts.mean(axis=0)
        cen.append(c)
        var.append(float(np.mean(((pts - c) ** 2).sum(axis=1))))
        size.append(int(m.sum()))
    return np.array(cen), np.array(var), np.array(size)


def reference(Xr, k, a):
    """Original partition at the planted k."""
    lr = fit(Xr, k, a)
    cr, vr, sr = partition_stats(Xr, lr, k)
    return (cr, vr, sr, float(silhouette_score(Xr, lr)))


def compare_ext(ref, Xs, k, algo, with_sil=True):
    """Align the fitted clusters and return MCD, MVD, Gini gap, RVD and silhouettes."""
    cr, vr, sr, silr = ref
    ls = fit(Xs, k, algo)
    cs, vs, ss = partition_stats(Xs, ls, k)
    cost = np.nan_to_num(np.linalg.norm(cr[:, None, :] - cs[None, :, :], axis=2), nan=1e9)
    ri, ci = linear_sum_assignment(cost)
    mcd = float(np.nanmean(cost[ri, ci]))
    mvd = float(np.nanmean(np.abs(vr[ri] - vs[ci])))
    dg = abs(gini(sr) - gini(ss))
    rvd = float(np.nanmean(np.abs(vs[ci] / vr[ri] - 1.0)))
    sils = float(silhouette_score(Xs, ls)) if with_sil else np.nan
    return mcd, mvd, dg, rvd, silr, sils


def nearest(Xr, X, lab, k):
    """Index of the nearest cluster mean of partition `lab` of X, for each row of Xr."""
    cen = np.array([X[lab == j].mean(axis=0) for j in range(k) if np.any(lab == j)])
    return ((Xr[:, None, :] - cen[None, :, :]) ** 2).sum(axis=2).argmin(axis=1)
