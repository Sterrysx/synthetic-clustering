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
from sklearn.metrics import pairwise_distances, silhouette_score
from scipy.optimize import linear_sum_assignment

from .design import ORIGINAL_DIR, SYNTHETIC_DIR, scenario_tag

KMIN, KMAX = 2, 8
ALGOS = ("km", "hc")


def load_original(p, k, rho, sep, dist, rep):
    """Scaled original replicate.

    POST: (tag, feature names, fitted scaler, X_R, w), with w = within_sd(X_R, planted
          groups). The pooled scalar s_w = sqrt(mean(w**2)).
    """
    tag = scenario_tag(p, k, rho, sep, dist)
    path = ORIGINAL_DIR / f"OD_{tag}.parquet"
    od = pd.read_parquet(path)
    feats = [c for c in od.columns if c.startswith("X")]
    Rr = od[od["rep"] == rep]
    assert not Rr.empty, f"replicate {rep} missing from {path}"
    sc = StandardScaler().fit(Rr[feats].values)
    Xr = sc.transform(Rr[feats].values)
    return tag, feats, sc, Xr, within_sd(Xr, Rr["group"].values)


def within_sd(X, g):
    """Per-coordinate pooled within-group SD.

    PRE:  X is (N, p); g holds the N group labels.
    POST: w of length p, w_j = sqrt(sum over groups and their rows of
          (x_ij - group mean_j)^2 / N), every w_j > 0.
    """
    ss = np.zeros(X.shape[1])
    for lev in np.unique(g):
        pts = X[g == lev]
        ss += ((pts - pts.mean(axis=0)) ** 2).sum(axis=0)
    w = np.sqrt(ss / X.shape[0])
    assert (w > 0).all(), f"a coordinate has no within-group spread: {w}"
    return w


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


def _sil(X, labels):
    """sklearn's mean silhouette, or -inf for a single cluster, which has none."""
    try:
        return float(silhouette_score(X, labels))
    except ValueError:
        if np.unique(labels).size >= 2:
            raise
        return -np.inf


def _scan_labels(X, algo):
    """Yield (k, labels) for each candidate, reusing one full tree for Ward."""
    if algo == "km":
        for k in range(KMIN, KMAX + 1):
            yield k, fit(X, k, algo)
        return

    # Use the estimator's own cut to preserve its tie handling and label order.
    # _hc_cut is private sklearn API; requirements pin sklearn, so recheck on upgrade.
    from sklearn.cluster._agglomerative import _hc_cut

    tree = AgglomerativeClustering(n_clusters=KMIN, linkage="ward").fit(X)
    yield KMIN, tree.labels_
    for k in range(KMIN + 1, KMAX + 1):
        yield k, _hc_cut(k, tree.children_, tree.n_leaves_)


def sil_scan(X, algo):
    """Average silhouette width for KMIN..KMAX, using one tree for Ward."""
    return {k: _sil(X, labels) for k, labels in _scan_labels(X, algo)}


def sil_copyfree(D, labels, rows):
    """Mean silhouette whose a(i) leaves out every copy of row i (equal entries of `rows`).

    PRE:  D is the Euclidean distance matrix of a resample with a zero diagonal, `rows`
          its resample indices, `labels` has 2 or more clusters and copies share a label.
    POST: a(i) = (distances to i's cluster) / (n_c - c_i), with c_i copies of i including
          i; s(i) = 0 when n_c == c_i; b(i) as in sklearn. Without repeated `rows` this
          equals silhouette_score(X, labels) exactly: it repeats sklearn's operations.
    """
    # 1. Encode labels and count the copies of each row.
    _, lab = np.unique(labels, return_inverse=True)
    freq = np.bincount(lab)
    _, first, orig = np.unique(rows, return_index=True, return_inverse=True)
    assert (lab == lab[first][orig]).all(), "copies of one row fell in different clusters"
    copies = np.bincount(orig)[orig]

    # 2. Sum distances to each cluster; copies add exactly 0.
    Dm = np.where(orig[:, None] == orig[None, :], 0.0, D)
    dist = np.array([np.bincount(lab, weights=d, minlength=freq.size) for d in Dm])

    # 3. a(i) over the non-copies of i's cluster, b(i) the nearest other cluster.
    own = (np.arange(lab.size), lab)
    intra = dist[own]
    dist[own] = np.inf
    inter = (dist / freq).min(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        intra = intra / (freq[lab] - copies)
        s = (inter - intra) / np.maximum(intra, inter)
    # 0/0 for a cluster of copies only (or a singleton) gives NaN, which scores 0.
    return float(np.mean(np.nan_to_num(s)))


def sil_scan_boot(X, algo, rows):
    """Scan a resample X = Xr[rows] with and without copies, using one tree for Ward.

    POST: (scan, scan_copyfree), each a dict k -> mean silhouette, -inf for one cluster.
    """
    D = pairwise_distances(X)
    scan, free = {}, {}
    for k, labels in _scan_labels(X, algo):
        scan[k] = _sil(X, labels)
        free[k] = sil_copyfree(D, labels, rows) if scan[k] > -np.inf else -np.inf
    return scan, free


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
    """Centroid, mean squared distance to it and size of clusters 0..k-1. PRE: none empty."""
    cen, var, size = [], [], []
    for j in range(k):
        m = lab == j
        if not m.any():
            raise ValueError(f"cluster {j} of {k} is empty")
        pts = X[m]
        c = pts.mean(axis=0)
        cen.append(c)
        var.append(float(np.mean(((pts - c) ** 2).sum(axis=1))))
        size.append(int(m.sum()))
    return np.array(cen), np.array(var), np.array(size)


def reference(Xr, k, a, w):
    """Original partition at the planted k.

    PRE:  w > 0 is the original's within_sd; no cluster has zero variance (RVD divides
          by it).
    POST: (centroids, variances, sizes, silhouette) on Xr, then (centroids, variances)
          of the same partition on Xr / w, then w.
    """
    lr = fit(Xr, k, a)
    cr, vr, sr = partition_stats(Xr, lr, k)
    cw, vw, _ = partition_stats(Xr / w, lr, k)
    if not ((vr > 0).all() and (vw > 0).all()):
        raise ValueError(f"a reference cluster has zero variance: {vr}, {vw}")
    return (cr, vr, sr, float(silhouette_score(Xr, lr)), cw, vw, w)


def compare_ext(ref, Xs, k, algo, with_sil=True):
    """Fit Xs once, align its clusters with `ref` and compare them.

    POST: (MCD, MVD, Gini gap, RVD, MCD_sd, silhouette of ref, silhouette of Xs).
          MCD, MVD and the Gini gap use the scaled coordinates. RVD and MCD_sd use the
          within-group SD coordinates Xs / w, with ref's w, so for fixed partitions
          and a fixed pairing they do not depend on how each coordinate was scaled.
          All use one Hungarian pairing on the scaled centroids.
    """
    cr, vr, sr, silr, cwr, vwr, w = ref
    ls = fit(Xs, k, algo)
    cs, vs, ss = partition_stats(Xs, ls, k)
    cws, vws, _ = partition_stats(Xs / w, ls, k)
    cost = np.linalg.norm(cr[:, None, :] - cs[None, :, :], axis=2)
    ri, ci = linear_sum_assignment(cost)
    mcd = float(np.mean(cost[ri, ci]))
    mvd = float(np.mean(np.abs(vr[ri] - vs[ci])))
    dg = abs(gini(sr) - gini(ss))
    rvd = float(np.mean(np.abs(vws[ci] / vwr[ri] - 1.0)))
    mcd_sd = float(np.mean(np.linalg.norm(cwr[ri] - cws[ci], axis=1)))
    sils = float(silhouette_score(Xs, ls)) if with_sil else np.nan
    return mcd, mvd, dg, rvd, mcd_sd, silr, sils


def nearest(Xr, X, lab, k):
    """Index of the nearest cluster mean of partition `lab` of X, for each row of Xr."""
    cen = np.array([X[lab == j].mean(axis=0) for j in range(k) if np.any(lab == j)])
    return ((Xr[:, None, :] - cen[None, :, :]) ** 2).sum(axis=2).argmin(axis=1)
