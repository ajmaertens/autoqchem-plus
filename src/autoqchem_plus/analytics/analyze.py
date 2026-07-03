"""Feature analytics -- the "+" (roadmap §3.1.3 / Phase 4).

Turns a descriptor matrix into an analysis-ready product: correlation, near-
constant filtering, correlation-threshold pruning, (optional) importance ranking,
and molecule-level clustering with a 2D embedding for a diversity scatter.

Uses scikit-learn (always available); prefers UMAP + HDBSCAN for the embedding/
clustering when installed, falling back to PCA + KMeans otherwise.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np


def correlation_matrix(X: np.ndarray) -> np.ndarray:
    """Pearson correlation (p x p); constant columns -> 0 correlation (not NaN)."""
    if X.shape[0] < 2 or X.shape[1] == 0:
        return np.zeros((X.shape[1], X.shape[1]))
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.corrcoef(X, rowvar=False)
    return np.nan_to_num(np.atleast_2d(c), nan=0.0)


def near_constant_features(X: np.ndarray, names: Sequence[str],
                           rel_threshold: float = 1e-4) -> List[str]:
    """Features whose spread is negligible relative to their scale."""
    out = []
    for j, name in enumerate(names):
        col = X[:, j]
        spread = float(np.nanstd(col))
        scale = float(np.abs(np.nanmean(col))) + 1e-12
        if spread / scale < rel_threshold or np.ptp(col) == 0:
            out.append(name)
    return out


def prune_correlated(X: np.ndarray, names: Sequence[str],
                     threshold: float = 0.95) -> "tuple[List[str], List[str]]":
    """Greedily drop features correlated above ``threshold`` with a kept feature."""
    corr = np.abs(correlation_matrix(X))
    kept, dropped = [], []
    kept_idx: List[int] = []
    for j in range(len(names)):
        if any(corr[j, k] > threshold for k in kept_idx):
            dropped.append(names[j])
        else:
            kept.append(names[j])
            kept_idx.append(j)
    return kept, dropped


def feature_importance(X: np.ndarray, y: Sequence[float],
                       names: Sequence[str]) -> List["tuple[str, float]"]:
    """Mutual-information importance of each feature w.r.t. a target y."""
    from sklearn.feature_selection import mutual_info_regression

    scores = mutual_info_regression(X, np.asarray(y, dtype=float), random_state=0)
    return sorted(zip(names, (float(s) for s in scores)), key=lambda t: t[1], reverse=True)


def cluster_molecules(X: np.ndarray, n_clusters: int = 3) -> dict:
    """2D embedding + cluster labels for a diversity scatter.

    UMAP + HDBSCAN when available, else PCA(2) + KMeans. Returns coords (n x 2)
    and integer labels.
    """
    n = X.shape[0]
    if n < 2:
        return {"coords": X[:, :2].tolist() if X.shape[1] >= 2 else [[0.0, 0.0]] * n,
                "labels": [0] * n, "method": "trivial"}

    from sklearn.preprocessing import StandardScaler

    Xs = StandardScaler().fit_transform(X)
    try:
        import umap  # type: ignore

        coords = umap.UMAP(n_components=2, n_neighbors=min(15, n - 1),
                           random_state=0).fit_transform(Xs)
        embed = "umap"
    except Exception:
        from sklearn.decomposition import PCA

        coords = PCA(n_components=min(2, Xs.shape[1]), random_state=0).fit_transform(Xs)
        if coords.shape[1] == 1:
            coords = np.hstack([coords, np.zeros((n, 1))])
        embed = "pca"
    try:
        import hdbscan  # type: ignore

        labels = hdbscan.HDBSCAN(min_cluster_size=max(2, n // 5)).fit_predict(coords)
        method = f"{embed}+hdbscan"
    except Exception:
        from sklearn.cluster import KMeans

        k = max(1, min(n_clusters, n))
        labels = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(coords)
        method = f"{embed}+kmeans"
    return {"coords": np.asarray(coords, dtype=float).tolist(),
            "labels": [int(v) for v in labels], "method": method}


def analyze_matrix(X: np.ndarray, names: Sequence[str], *,
                   corr_threshold: float = 0.95, var_threshold: float = 1e-4,
                   n_clusters: int = 3, y: Optional[Sequence[float]] = None) -> dict:
    """Full analysis of a molecules x features matrix."""
    X = np.asarray(X, dtype=float)
    names = list(names)
    corr = correlation_matrix(X)
    near_const = near_constant_features(X, names, var_threshold)
    kept, dropped = prune_correlated(X, names, corr_threshold)
    result = {
        "n_molecules": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "feature_names": names,
        "correlation": corr.tolist(),
        "near_constant": near_const,
        "pruned": {"kept": kept, "dropped": dropped},
        "clusters": cluster_molecules(X, n_clusters),
    }
    if y is not None and len(y) == X.shape[0]:
        result["importance"] = feature_importance(X, y, names)
    return result
