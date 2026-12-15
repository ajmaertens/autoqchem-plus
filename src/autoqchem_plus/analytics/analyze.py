"""Feature analytics -- the "+" (roadmap §3.1.3 / Phase 4).

Turns a descriptor matrix into an analysis-ready product: correlation, near-
constant filtering, correlation-threshold pruning, (optional) importance ranking,
and molecule-level clustering with a 2D embedding for a diversity scatter.

Uses scikit-learn (always available); prefers UMAP + HDBSCAN for the embedding/
clustering when installed, falling back to PCA + KMeans otherwise.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def correlation_matrix(X: np.ndarray) -> np.ndarray:
    """Pearson correlation (p x p); constant columns -> 0 correlation (not NaN)."""
    if X.shape[0] < 2 or X.shape[1] == 0:
        return np.zeros((X.shape[1], X.shape[1]))
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.corrcoef(X, rowvar=False)
    return np.nan_to_num(np.atleast_2d(c), nan=0.0)


def near_constant_features(X: np.ndarray, names: Sequence[str],
                           rel_threshold: float = 1e-4) -> list[str]:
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
                     threshold: float = 0.95) -> tuple[list[str], list[str]]:
    """Greedily drop features correlated above ``threshold`` with a kept feature."""
    corr = np.abs(correlation_matrix(X))
    kept, dropped = [], []
    kept_idx: list[int] = []
    for j in range(len(names)):
        if any(corr[j, k] > threshold for k in kept_idx):
            dropped.append(names[j])
        else:
            kept.append(names[j])
            kept_idx.append(j)
    return kept, dropped


def feature_importance(X: np.ndarray, y: Sequence[float],
                       names: Sequence[str]) -> list[tuple[str, float]]:
    """Mutual-information importance of each feature w.r.t. a target y."""
    from sklearn.feature_selection import mutual_info_regression

    scores = mutual_info_regression(X, np.asarray(y, dtype=float), random_state=0)
    return sorted(zip(names, (float(s) for s in scores)), key=lambda t: t[1], reverse=True)


def choose_k_silhouette(
    Xs: np.ndarray, k_max: int = 10
) -> tuple[int, float | None, np.ndarray, list[dict]]:
    """Pick the number of KMeans clusters that maximizes the silhouette score.

    Sweeps k in [2, min(k_max, n-1)] on the standardized feature matrix and keeps
    the best silhouette. Returns (k, silhouette, labels, curve), where curve is the
    score per k tried. With < 3 points there is
    nothing to sweep, so it returns a single cluster.
    """
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    n = Xs.shape[0]
    if n < 3:
        return 1, None, np.zeros(n, dtype=int), []
    best: tuple[int, float | None, np.ndarray] = (1, None, np.zeros(n, dtype=int))
    best_s = -1.0
    curve: list[dict] = []
    for k in range(2, min(k_max, n - 1) + 1):
        labels = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(Xs)
        if len(set(labels)) < 2:
            continue
        s = float(silhouette_score(Xs, labels))
        curve.append({"k": int(k), "score": round(s, 4)})
        if s > best_s:
            best_s, best = s, (k, s, labels)
    return (*best, curve)


def cluster_medoids(Xs: np.ndarray, labels: Sequence[int]) -> dict:
    """The most-central member (medoid) of each cluster -- the point closest to
    its cluster centroid in standardized feature space (doyle-lab representative)."""
    med = {}
    for lab in sorted({int(v) for v in labels}):
        idx = [i for i, v in enumerate(labels) if int(v) == lab]
        if not idx:
            continue
        sub = Xs[idx]
        d = np.linalg.norm(sub - sub.mean(axis=0), axis=1)
        med[str(lab)] = int(idx[int(np.argmin(d))])
    return med


def hierarchical_dendrogram(Xs: np.ndarray, max_leaves: int = 60) -> dict | None:
    """Ward-linkage dendrogram coordinates (SciPy) for the diversity panel. Large
    sets are truncated (``lastp``) so the plot stays legible."""
    n = Xs.shape[0]
    if n < 3:
        return None
    try:
        from scipy.cluster.hierarchy import dendrogram, linkage
    except Exception:
        return None
    Z = linkage(Xs, method="ward")
    truncated = n > max_leaves
    kw = {"truncate_mode": "lastp", "p": min(30, n - 1)} if truncated else {}
    d = dendrogram(Z, no_plot=True, **kw)
    return {"icoord": d["icoord"], "dcoord": d["dcoord"],
            "leaves": d["leaves"], "ivl": d["ivl"], "truncated": truncated}


def cluster_molecules(X: np.ndarray, n_clusters: int | None = None,
                      n_neighbors: int | None = None, dim_range=(2, 10)) -> dict:
    """Cluster molecules **on a UMAP embedding** and return a 2D diversity scatter.

    Standardizes features, then embeds with UMAP at each dimensionality in
    ``dim_range`` (2..10 by default). For every embedding it clusters with KMeans
    (k chosen by silhouette, unless ``n_clusters`` is given) and keeps the
    **(dimension, k) pair with the best silhouette** -- clustering in a low-D UMAP
    space avoids the curse of dimensionality that makes raw-feature clustering
    weak. Labels come from that winning embedding; the scatter is always the 2D
    UMAP so colours match the layout. ``n_neighbors`` defaults to ~min(15, n-1)
    (sample-based, the standard UMAP heuristic). Falls back to PCA(2) w/o UMAP.
    Also returns per-cluster medoids and a Ward dendrogram.
    """
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler

    n = X.shape[0]
    if n < 2:
        return {"coords": X[:, :2].tolist() if X.shape[1] >= 2 else [[0.0, 0.0]] * n,
                "labels": [0] * n, "method": "trivial", "n_clusters": min(n, 1),
                "silhouette": None, "embedding": "none", "embedding_dims": 2,
                "dim_sweep": [], "silhouette_curve": [], "n_neighbors": None,
                "explained_variance": None, "medoids": {}, "dendrogram": None}

    Xs = StandardScaler().fit_transform(X)
    explained_variance = None
    embeds: dict = {}
    try:
        import umap

        nn = int(max(2, min(n_neighbors or min(15, n - 1), n - 1)))
        dims = list(range(dim_range[0], min(dim_range[1], n - 1) + 1))
        for d in dims:
            embeds[d] = umap.UMAP(n_components=d, n_neighbors=nn, min_dist=0.1,
                                  random_state=0).fit_transform(Xs)
        embed = "umap"
    except Exception:
        from sklearn.decomposition import PCA

        nn = None
        pca = PCA(n_components=min(2, Xs.shape[1]), random_state=0)
        c = pca.fit_transform(Xs)
        if c.shape[1] == 1:
            c = np.hstack([c, np.zeros((n, 1))])
        explained_variance = [round(float(v), 4) for v in pca.explained_variance_ratio_]
        embeds = {2: c}
        dims = [2]
        embed = "pca"

    coords2 = embeds.get(2, next(iter(embeds.values()))[:, :2])

    # choose the (dimension, k) with the best silhouette across the UMAP sweep
    dim_sweep = []
    best = None                                    # (score, dim, k, labels, curve)
    for d in dims:
        emb = embeds[d]
        if n_clusters is not None:
            k = max(2, min(n_clusters, n - 1))
            labels = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(emb)
            sc = float(silhouette_score(emb, labels)) if len(set(labels)) > 1 else -1.0
            curve: list[dict] = []
        else:
            k, sil, labels, curve = choose_k_silhouette(emb)
            sc = sil if sil is not None else -1.0
        dim_sweep.append({"dim": int(d), "k": int(k), "score": round(sc, 4)})
        if best is None or sc > best[0]:
            best = (sc, d, k, labels, curve)

    assert best is not None                        # dims is never empty
    sc, best_dim, k, labels, curve = best
    emb_best = embeds[best_dim]
    return {"coords": np.asarray(coords2, dtype=float).tolist(),
            "labels": [int(v) for v in labels],
            "method": f"{embed}+kmeans", "embedding": embed,
            "embedding_dims": int(best_dim),
            "n_clusters": int(k), "silhouette": (round(sc, 3) if sc > -1 else None),
            "silhouette_curve": curve, "dim_sweep": dim_sweep, "n_neighbors": nn,
            "explained_variance": explained_variance,
            "medoids": cluster_medoids(emb_best, labels),
            "dendrogram": hierarchical_dendrogram(emb_best)}


def _impute(X: np.ndarray) -> np.ndarray:
    """Column-mean impute NaN / non-finite entries (for correlation & clustering)."""
    X = np.array(X, dtype=float)
    for j in range(X.shape[1]):
        col = X[:, j]
        finite = np.isfinite(col)
        col[~finite] = float(np.mean(col[finite])) if finite.any() else 0.0
        X[:, j] = col
    return X


def feature_diagnostics(X: np.ndarray, names: Sequence[str], corr_threshold: float = 0.95,
                        var_threshold: float = 1e-4) -> dict:
    """Explain why every feature is kept or dropped, with a reason per drop:
    ``missing`` (all NaN), ``non_finite`` (inf), ``zero_variance``, or
    ``correlated`` (naming the retained partner). Returns kept names, the
    structured drop list, and the cleaned (imputed, kept-only) matrix."""
    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    dropped: list[dict] = []
    survivors: list[tuple[str, np.ndarray]] = []
    for j, name in enumerate(names):
        col = X[:, j]
        if np.isinf(col).any():
            dropped.append({"name": name, "reason": "non_finite", "detail": "contains inf"})
            continue
        finite = np.isfinite(col)
        if not finite.any():
            dropped.append({"name": name, "reason": "missing", "detail": "all values NaN"})
            continue
        if finite.sum() < n:
            col = np.where(finite, col, float(np.mean(col[finite])))
        spread = float(np.std(col))
        scale = abs(float(np.mean(col))) + 1e-12
        if np.ptp(col) == 0 or spread / scale < var_threshold:
            dropped.append({"name": name, "reason": "zero_variance", "detail": f"std {spread:.2e}"})
            continue
        survivors.append((name, col))
    kept: list[str] = []
    kept_cols: list[np.ndarray] = []
    for name, col in survivors:
        partner = None
        for kname, kcol in zip(kept, kept_cols):
            r = abs(float(np.corrcoef(col, kcol)[0, 1]))
            if r > corr_threshold:
                partner = (kname, r)
                break
        if partner:
            dropped.append({"name": name, "reason": "correlated",
                            "detail": f"|r| {partner[1]:.2f} with {partner[0]}"})
        else:
            kept.append(name)
            kept_cols.append(col)
    X_clean = np.vstack(kept_cols).T if kept_cols else np.zeros((n, 0))
    return {"kept": kept, "dropped": dropped, "X_clean": X_clean}


def heatmap_subset(corr: np.ndarray, names: Sequence[str], cap: int = 40) -> dict:
    """A display-sized slice of the correlation matrix for the heatmap.

    A full p x p matrix is unreadable (and heavy to render) once p is in the
    hundreds, so keep the ``cap`` most *structured* features -- those carrying
    the strongest relationships (largest total absolute off-diagonal
    correlation) -- and return that square sub-matrix. The full ``correlation``
    stays in the payload for anyone who wants it."""
    corr = np.asarray(corr, dtype=float)
    names = list(names)
    p = len(names)
    if not cap or p <= cap:
        return {"names": names, "matrix": corr.tolist(),
                "capped": False, "shown": p, "total": p}
    absc = np.abs(corr).copy()
    np.fill_diagonal(absc, 0.0)
    order = np.argsort(absc.sum(axis=1))[::-1][:cap]     # most-connected features
    sub = corr[np.ix_(order, order)]
    return {"names": [names[i] for i in order], "matrix": sub.tolist(),
            "capped": True, "shown": int(len(order)), "total": p}


def analyze_matrix(X: np.ndarray, names: Sequence[str], *,
                   corr_threshold: float = 0.95, var_threshold: float = 1e-4,
                   n_clusters: int | None = None, n_neighbors: int | None = None,
                   y: Sequence[float] | None = None, heatmap_cap: int = 40) -> dict:
    """Full analysis of a molecules x features matrix (accepts raw X with NaN/inf)."""
    X = np.asarray(X, dtype=float)
    names = list(names)
    Ximp = _impute(X)
    corr = correlation_matrix(Ximp)
    diag = feature_diagnostics(X, names, corr_threshold, var_threshold)
    cluster_input = diag["X_clean"] if diag["X_clean"].shape[1] else Ximp
    result = {
        "n_molecules": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "feature_names": names,
        "correlation": corr.tolist(),
        "heatmap": heatmap_subset(corr, names, heatmap_cap),
        "near_constant": [d["name"] for d in diag["dropped"] if d["reason"] == "zero_variance"],
        "pruned": {"kept": diag["kept"], "dropped": [d["name"] for d in diag["dropped"]]},
        "dropped_reasons": diag["dropped"],
        "clusters": cluster_molecules(cluster_input, n_clusters, n_neighbors),
    }
    if y is not None and len(y) == X.shape[0]:
        result["importance"] = feature_importance(Ximp, y, names)
    return result
