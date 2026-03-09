"""Clustering methods: spectral (with eigengap), HDBSCAN, hierarchical."""

import numpy as np
from dataclasses import dataclass
from typing import Optional
from sklearn.cluster import SpectralClustering, AgglomerativeClustering
from scipy.sparse.linalg import eigsh
from scipy.linalg import eigh
from config import Config


@dataclass
class ClusterResult:
    labels: np.ndarray           # (N,) cluster assignments
    n_clusters: int
    method: str
    metadata: dict               # method-specific info (silhouette, eigenvalues, etc.)


def compute_laplacian_eigenvalues(affinity, n_eigenvalues=100):
    """Compute smallest eigenvalues of the normalized graph Laplacian."""
    # Degree matrix
    d = affinity.sum(axis=1)
    d_inv_sqrt = np.where(d > 0, 1.0 / np.sqrt(d), 0.0)
    # Normalized Laplacian: L_norm = I - D^{-1/2} A D^{-1/2}
    # We compute D^{-1/2} A D^{-1/2} and find its largest eigenvalues
    # (equivalent to smallest eigenvalues of L_norm)
    norm_affinity = affinity * d_inv_sqrt[:, None] * d_inv_sqrt[None, :]

    k = min(n_eigenvalues, norm_affinity.shape[0] - 1)
    eigenvalues = eigsh(norm_affinity, k=k, which="LM", return_eigenvectors=False)
    eigenvalues = np.sort(eigenvalues)[::-1]  # descending

    # Convert to Laplacian eigenvalues (ascending)
    laplacian_eigenvalues = 1.0 - eigenvalues
    return laplacian_eigenvalues


def eigengap_k(affinity, max_k=200):
    """Select number of clusters via eigengap heuristic.

    Returns k where the gap between consecutive Laplacian eigenvalues is largest.
    """
    eigenvalues = compute_laplacian_eigenvalues(affinity, n_eigenvalues=max_k + 1)
    gaps = np.diff(eigenvalues)
    # Skip k=1 (trivial), start from k=2
    k = np.argmax(gaps[1:]) + 2
    return k, eigenvalues, gaps


def cluster_spectral(affinity, n_clusters, n_init=10):
    """Standard spectral clustering with precomputed affinity."""
    sc = SpectralClustering(
        n_clusters=n_clusters,
        affinity="precomputed",
        n_init=n_init,
        random_state=42,
    )
    labels = sc.fit_predict(affinity)
    return labels


def cluster_hdbscan(affinity, min_cluster_size=20):
    """HDBSCAN on spectral embedding of the affinity matrix."""
    import hdbscan

    # Get spectral embedding (leading eigenvectors of normalized affinity)
    d = affinity.sum(axis=1)
    d_inv_sqrt = np.where(d > 0, 1.0 / np.sqrt(d), 0.0)
    norm_affinity = affinity * d_inv_sqrt[:, None] * d_inv_sqrt[None, :]

    n_components = min(50, affinity.shape[0] - 1)
    eigenvalues, eigenvectors = eigsh(norm_affinity, k=n_components, which="LM")
    # Use top eigenvectors as embedding
    idx = np.argsort(eigenvalues)[::-1]
    embedding = eigenvectors[:, idx[:n_components]]

    clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, metric="euclidean")
    labels = clusterer.fit_predict(embedding)

    return labels, {"n_noise": (labels == -1).sum(), "embedding_dim": n_components}


def cluster_hierarchical(affinity, n_clusters):
    """Agglomerative clustering on the affinity matrix."""
    # Convert affinity to distance
    distance = 1.0 - affinity
    np.fill_diagonal(distance, 0.0)

    ac = AgglomerativeClustering(
        n_clusters=n_clusters,
        metric="precomputed",
        linkage="average",
    )
    labels = ac.fit_predict(distance)
    return labels


def run_clustering(cfg: Config, sim_matrix):
    """Run clustering according to config.

    Returns:
        ClusterResult with labels and metadata
    """
    print(f"Clustering method: {cfg.clustering_method}")

    if cfg.clustering_method == "spectral":
        if cfg.eigengap:
            print("  Computing eigengap for automatic k selection...")
            k, eigenvalues, gaps = eigengap_k(sim_matrix, max_k=cfg.n_clusters_range[1])
            print(f"  Eigengap selected k={k}")
            labels = cluster_spectral(sim_matrix, n_clusters=k)
            return ClusterResult(
                labels=labels, n_clusters=k, method="spectral_eigengap",
                metadata={"eigenvalues": eigenvalues, "gaps": gaps, "k_selected": k}
            )
        else:
            # Sweep over cluster counts
            if cfg.n_clusters_list:
                k_values = np.array(cfg.n_clusters_list)
            else:
                k_min, k_max = cfg.n_clusters_range
                k_values = np.linspace(k_min, k_max, 30, dtype=int)
            results = {}
            for k in k_values:
                print(f"  k={k}...")
                labels = cluster_spectral(sim_matrix, n_clusters=k)
                results[int(k)] = labels
            # Return the middle one as default; all are in metadata
            k_mid = int(k_values[len(k_values) // 2])
            return ClusterResult(
                labels=results[k_mid], n_clusters=k_mid, method="spectral_sweep",
                metadata={"all_labels": results, "k_values": k_values}
            )

    elif cfg.clustering_method == "hdbscan":
        labels, meta = cluster_hdbscan(sim_matrix)
        n_clusters = len(set(labels) - {-1})
        print(f"  HDBSCAN found {n_clusters} clusters ({meta['n_noise']} noise points)")
        return ClusterResult(
            labels=labels, n_clusters=n_clusters, method="hdbscan", metadata=meta
        )

    elif cfg.clustering_method == "hierarchical":
        if cfg.eigengap:
            k, eigenvalues, gaps = eigengap_k(sim_matrix, max_k=cfg.n_clusters_range[1])
            print(f"  Eigengap selected k={k}")
        else:
            k = (cfg.n_clusters_range[0] + cfg.n_clusters_range[1]) // 2
        labels = cluster_hierarchical(sim_matrix, n_clusters=k)
        return ClusterResult(
            labels=labels, n_clusters=k, method="hierarchical",
            metadata={"k": k}
        )

    else:
        raise ValueError(f"Unknown clustering method: {cfg.clustering_method}")
