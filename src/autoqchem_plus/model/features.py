"""Feature-matrix assembly: tidy descriptors -> a wide model input matrix.

Bridges ``featurize`` (which emits long/tidy ``Descriptor`` rows) to the model
(which wants a dense molecules x features matrix). Global descriptors become one
column each; atomic descriptors are aggregated across atoms into
``{name}_min|max|mean`` columns (the legacy ``min_max`` preset). Missing values
are mean-imputed. This is the "DB is the feature store" step of §5.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from ..featurize.descriptors import Descriptor


@dataclass
class FeatureMatrix:
    X: np.ndarray                 # (n_molecules, n_features), imputed
    feature_names: List[str]
    molecule_ids: List[object]

    def as_dict(self) -> Dict[object, Dict[str, float]]:
        return {
            mid: dict(zip(self.feature_names, row))
            for mid, row in zip(self.molecule_ids, self.X)
        }


def molecule_features(descriptors: Sequence[Descriptor]) -> Dict[str, float]:
    """Collapse one molecule's descriptors to a flat {feature: value} dict.

    Global -> the name itself; atomic -> name_min / name_max / name_mean.
    """
    feats: Dict[str, float] = {}
    atomic: Dict[str, List[float]] = {}
    for d in descriptors:
        if d.value is None:
            continue
        if d.scope == "global":
            feats[d.name] = float(d.value)
        else:  # atomic -> collect for aggregation
            atomic.setdefault(d.name, []).append(float(d.value))
    for name, values in atomic.items():
        arr = np.asarray(values, dtype=float)
        feats[f"{name}_min"] = float(arr.min())
        feats[f"{name}_max"] = float(arr.max())
        feats[f"{name}_mean"] = float(arr.mean())
    return feats


def build_feature_matrix(
    molecules: Sequence[Tuple[object, Sequence[Descriptor]]],
) -> FeatureMatrix:
    """Build a dense, mean-imputed feature matrix from per-molecule descriptors.

    ``molecules`` is ``[(molecule_id, [Descriptor, ...]), ...]``. Feature columns
    are the sorted union of all feature names produced by ``molecule_features``.
    """
    per_mol = [(mid, molecule_features(ds)) for mid, ds in molecules]
    feature_names = sorted({name for _, feats in per_mol for name in feats})
    index = {name: j for j, name in enumerate(feature_names)}

    n, p = len(per_mol), len(feature_names)
    X = np.full((n, p), np.nan, dtype=float)
    for i, (_, feats) in enumerate(per_mol):
        for name, val in feats.items():
            X[i, index[name]] = val

    # mean-impute each column (NaN-safe); all-NaN columns -> 0
    if p:
        col_mean = np.nanmean(X, axis=0)
        col_mean = np.where(np.isnan(col_mean), 0.0, col_mean)
        nan_mask = np.isnan(X)
        X[nan_mask] = np.take(col_mean, np.where(nan_mask)[1])

    return FeatureMatrix(X=X, feature_names=feature_names,
                         molecule_ids=[mid for mid, _ in per_mol])
