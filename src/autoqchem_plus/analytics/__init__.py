"""Feature analytics for Auto-QChem+ -- correlation, pruning, importance, clustering."""
from .analyze import (
    analyze_matrix,
    cluster_medoids,
    cluster_molecules,
    correlation_matrix,
    feature_diagnostics,
    feature_importance,
    heatmap_subset,
    hierarchical_dendrogram,
    near_constant_features,
    prune_correlated,
)

__all__ = [
    "analyze_matrix", "correlation_matrix", "near_constant_features",
    "prune_correlated", "feature_importance", "cluster_molecules",
    "feature_diagnostics", "cluster_medoids", "hierarchical_dendrogram",
    "heatmap_subset",
]
