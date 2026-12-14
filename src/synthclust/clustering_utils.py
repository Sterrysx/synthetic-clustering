"""Clustering helpers for the clustering stage: k-means, Ward, k by silhouette.

Usage:
    from synthclust.clustering_utils import detect_optimal_k, calculate_quality_metrics

Reads and writes no files. Used by run_clustering.py and scripts/time_clustering.py.

Each function standardises its input on its own (StandardScaler().fit_transform).
recompute_metrics.py instead fits the scaler on the original data and applies it
to the synthetic data; see its header for why.
"""
import os
# Pin BLAS/OpenMP to 1 thread before numpy/sklearn are imported.
os.environ["OMP_NUM_THREADS"]        = "1"
os.environ["OPENBLAS_NUM_THREADS"]   = "1"
os.environ["MKL_NUM_THREADS"]        = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import numpy as np
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from scipy.spatial.distance import cdist

def fit_kmeans(data, k, n_init=10):
    """k-means labels and centres (seed 42)."""
    model  = KMeans(n_clusters=k, n_init=n_init, random_state=42)
    labels = model.fit_predict(data)
    return labels, model.cluster_centers_

def fit_hierarchical(data, k):
    """Ward labels (sklearn's default linkage) and cluster means as centres."""
    model  = AgglomerativeClustering(n_clusters=k)
    labels = model.fit_predict(data)
    centers = np.array([data[labels == i].mean(axis=0) for i in range(k)])
    return labels, centers

def detect_optimal_k(data, method='kmeans', k_min=2, k_max=8):
    """k with the highest silhouette over k_min..k_max, on standardised data.

    A k whose fit or silhouette fails is skipped. Returns k_min if every k fails.
    """
    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(data)

    best_k, best_score = k_min, -1.0
    for k in range(k_min, k_max + 1):
        try:
            if method == 'kmeans':
                labels, _ = fit_kmeans(data_scaled, k)
            else:
                labels, _ = fit_hierarchical(data_scaled, k)
            score = silhouette_score(data_scaled, labels)
            if score > best_score:
                best_score = score
                best_k     = k
        except Exception:
            continue
    return best_k

def calculate_quality_metrics(data, k, method='kmeans'):
    """Return (silhouette, mean distance to cluster centre) at k, on standardised data.

    The distance is averaged within each cluster, then across clusters.
    Returns (0.0, 0.0) if the fit or the silhouette fails.
    """
    scaler      = StandardScaler()
    data_scaled = scaler.fit_transform(data)

    try:
        if method == 'kmeans':
            labels, centers = fit_kmeans(data_scaled, k)
        else:
            labels, centers = fit_hierarchical(data_scaled, k)

        sil  = silhouette_score(data_scaled, labels)
        dists = np.mean([
            np.mean(cdist(data_scaled[labels == i],
                          centers[i].reshape(1, -1)))
            for i in range(k)
            if np.any(labels == i)
        ])
        return float(sil), float(dists)
    except Exception:
        return 0.0, 0.0