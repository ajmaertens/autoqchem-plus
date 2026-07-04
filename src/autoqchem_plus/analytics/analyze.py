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


def choose_k_silhouette(Xs: np.ndarray, k_max: int = 10) -> "tuple[int, Optional[float], np.ndarray]":
    """Pick the number of KMeans clusters that maximizes the silhouette score.

    Sweeps k in [2, min(k_max, n-1)] on the standardized feature matrix and keeps
    the best silhouette. Returns (k, silhouette, labels). With < 3 points there is
    nothing to sweep, so it returns a single cluster.
    """
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    n = Xs.shape[0]
    if n < 3:
        return 1, None, np.zeros(n, dtype=int), []
    best = (1, None, np.zeros(n, dtype=int))
    best_s = -1.0
    curve = []
    for k in range(2, min(k_max, n - 1) + 1):
        labels = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(Xs)
        if len(set(labels)) < 2:
            continue
        s = float(silhouette_score(Xs, labels))
        curve.append({"k": int(k), "score": round(s, 4)})
        if s > best_s:
            best_s, best = s, (k, s, labels)
    return (*best, curve)


def cluster_molecules(X: np.ndarray, n_clusters: Optional[int] = None) -> dict:
    """2D embedding + cluster labels for the diversity scatter.

    Standardizes features, embeds to 2D with **UMAP** (n_neighbors ~ sqrt(n_features),
    per the doyle-lab clustering workflow) falling back to PCA(2) when UMAP is not
    installed, then clusters with **KMeans whose k is chosen by silhouette score**
    (``n_clusters`` overrides the auto choice when given). Returns coords (n x 2),
    integer labels, the chosen k and its silhouette.
    """
    n = X.shape[0]
    if n < 2:
        return {"coords": X[:, :2].tolist() if X.shape[1] >= 2 else [[0.0, 0.0]] * n,
                "labels": [0] * n, "method": "trivial", "n_clusters": min(n, 1),
                "silhouette": None, "embedding": "none"}

    from sklearn.preprocessing import StandardScaler

    Xs = StandardScaler().fit_transform(X)
    n_neighbors = None
    explained_variance = None
    try:
        import umap  # type: ignore

        n_neighbors = int(max(2, min(np.sqrt(max(Xs.shape[1], 1)), n - 1)))
        coords = umap.UMAP(n_components=2, n_neighbors=n_neighbors,
                           random_state=0).fit_transform(Xs)
        embed = "umap"
    except Exception:
        from sklearn.decomposition import PCA

        pca = PCA(n_components=min(2, Xs.shape[1]), random_state=0)
        coords = pca.fit_transform(Xs)
        explained_variance = [round(float(v), 4) for v in pca.explained_variance_ratio_]
        if coords.shape[1] == 1:
            coords = np.hstack([coords, np.zeros((n, 1))])
        embed = "pca"

    curve = []
    if n_clusters is not None:
        from sklearn.cluster import KMeans

        k = max(1, min(n_clusters, n - 1))
        labels = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(Xs)
        sil = None
    else:
        k, sil, labels, curve = choose_k_silhouette(Xs)
    return {"coords": np.asarray(coords, dtype=float).tolist(),
            "labels": [int(v) for v in labels],
            "method": f"{embed}+kmeans", "embedding": embed,
            "n_clusters": int(k), "silhouette": (round(sil, 3) if sil is not None else None),
            "silhouette_curve": curve, "n_neighbors": n_neighbors,
            "explained_variance": explained_variance}


def analyze_matrix(X: np.ndarray, names: Sequence[str], *,
                   corr_threshold: float = 0.95, var_threshold: float = 1e-4,
                   n_clusters: Optional[int] = None, y: Optional[Sequence[float]] = None) -> dict:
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
