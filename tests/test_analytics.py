"""Tests for the feature-analytics module."""
import numpy as np
import pytest

from autoqchem_plus.analytics import (
    analyze_matrix,
    cluster_molecules,
    correlation_matrix,
    feature_importance,
    heatmap_subset,
    near_constant_features,
    prune_correlated,
)


def _matrix():
    rng = np.random.default_rng(0)
    a = rng.normal(size=40)
    X = np.column_stack([
        a,                       # f0
        2 * a + 0.001 * rng.normal(size=40),   # f1: ~perfectly correlated with f0
        rng.normal(size=40),     # f2: independent
        np.full(40, 3.0),        # f3: constant
    ])
    return X, ["f0", "f1", "f2", "f3"]


def test_correlation_matrix_handles_constant_columns():
    X, names = _matrix()
    c = correlation_matrix(X)
    assert c.shape == (4, 4)
    assert abs(c[0, 1]) > 0.99          # f0,f1 highly correlated
    assert not np.isnan(c).any()        # constant col -> 0, not NaN


def test_near_constant_detects_constant():
    X, names = _matrix()
    assert "f3" in near_constant_features(X, names)
    assert "f0" not in near_constant_features(X, names)


def test_prune_correlated_drops_redundant():
    X, names = _matrix()
    kept, dropped = prune_correlated(X, names, threshold=0.95)
    assert "f1" in dropped               # redundant with f0
    assert "f0" in kept and "f2" in kept


def test_feature_importance_ranks_relevant_first():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(80, 3))
    y = 5 * X[:, 0] + 0.01 * rng.normal(size=80)   # depends on feature 0
    ranked = feature_importance(X, y, ["a", "b", "c"])
    assert ranked[0][0] == "a"


def test_cluster_molecules_returns_labels_and_coords():
    rng = np.random.default_rng(2)
    X = np.vstack([rng.normal(0, 0.3, (15, 4)), rng.normal(5, 0.3, (15, 4))])
    res = cluster_molecules(X, n_clusters=2)
    assert len(res["labels"]) == 30
    assert len(res["coords"]) == 30 and len(res["coords"][0]) == 2
    assert len(set(res["labels"])) >= 2


def test_cluster_molecules_sweeps_umap_dimensions():
    rng = np.random.default_rng(4)
    X = np.vstack([rng.normal(0, 0.3, (15, 6)), rng.normal(6, 0.3, (15, 6)),
                   rng.normal(-6, 0.3, (15, 6))])
    res = cluster_molecules(X)
    assert res["dim_sweep"] and all(set(d) == {"dim", "k", "score"} for d in res["dim_sweep"])
    assert len(res["coords"][0]) == 2                 # scatter is always 2D
    # the winning (dim, k) is the best silhouette across the sweep
    best = max(res["dim_sweep"], key=lambda d: d["score"])
    assert res["embedding_dims"] == best["dim"] and res["n_clusters"] == best["k"]
    assert res["silhouette"] == round(best["score"], 3)


def test_cluster_molecules_medoids_and_dendrogram():
    rng = np.random.default_rng(3)
    X = np.vstack([rng.normal(0, 0.3, (12, 4)), rng.normal(6, 0.3, (12, 4))])
    res = cluster_molecules(X, n_clusters=2, n_neighbors=5)
    # one medoid per cluster, indexing valid points in the right cluster
    med = res["medoids"]
    assert set(med) == {"0", "1"}
    for lab, idx in med.items():
        assert 0 <= idx < 24 and res["labels"][idx] == int(lab)
    # dendrogram coordinates present for the diversity panel
    d = res["dendrogram"]
    assert d and len(d["icoord"]) == len(d["dcoord"]) and len(d["icoord"]) > 0


def test_analyze_matrix_full():
    X, names = _matrix()
    res = analyze_matrix(X, names, corr_threshold=0.95)
    assert res["n_molecules"] == 40 and res["n_features"] == 4
    assert "f3" in res["near_constant"]
    assert "f1" in res["pruned"]["dropped"]
    assert len(res["clusters"]["labels"]) == 40
    assert len(res["correlation"]) == 4
    # 4 features <= cap -> heatmap is the full matrix, uncapped
    assert res["heatmap"]["capped"] is False
    assert res["heatmap"]["shown"] == 4 and res["heatmap"]["total"] == 4


def test_heatmap_subset_caps_and_keeps_most_correlated():
    rng = np.random.default_rng(1)
    a = rng.normal(size=60)
    # 5 mutually-correlated features + 15 independent noise features
    cols = [a + 0.001 * rng.normal(size=60) for _ in range(5)]
    cols += [rng.normal(size=60) for _ in range(15)]
    X = np.column_stack(cols)
    names = [f"c{i}" for i in range(5)] + [f"n{i}" for i in range(15)]
    corr = correlation_matrix(X)
    hs = heatmap_subset(corr, names, cap=5)
    assert hs["capped"] is True and hs["shown"] == 5 and hs["total"] == 20
    assert len(hs["matrix"]) == 5 and len(hs["matrix"][0]) == 5
    # the 5 correlated features are the most-connected -> they fill the cap
    assert set(hs["names"]) == {f"c{i}" for i in range(5)}


def test_feature_diagnostics_categorizes_drops():
    from autoqchem_plus.analytics import feature_diagnostics
    n = 20
    rng = np.random.default_rng(0)
    a = rng.normal(size=n)
    X = np.column_stack([a, 2 * a, np.full(n, 3.0), a.copy(), a.copy()])
    X[:, 3] = np.nan            # all missing
    X[0, 4] = np.inf            # non-finite
    names = ["a", "a2", "const", "allnan", "hasinf"]
    diag = feature_diagnostics(X, names, corr_threshold=0.95)
    reasons = {d["name"]: d["reason"] for d in diag["dropped"]}
    assert reasons["a2"] == "correlated" and "with a" in next(d["detail"] for d in diag["dropped"] if d["name"] == "a2")
    assert reasons["const"] == "zero_variance"
    assert reasons["allnan"] == "missing"
    assert reasons["hasinf"] == "non_finite"
    assert "a" in diag["kept"]


def test_analyze_matrix_reports_dropped_reasons():
    X, names = _matrix()
    res = analyze_matrix(X, names, corr_threshold=0.95)
    reasons = {d["name"]: d["reason"] for d in res["dropped_reasons"]}
    assert reasons["f1"] == "correlated" and reasons["f3"] == "zero_variance"


def test_analyze_matrix_with_target_adds_importance():
    X, names = _matrix()
    y = X[:, 2] * 3.0
    res = analyze_matrix(X, names, y=y)
    assert "importance" in res and res["importance"][0][0] in names
