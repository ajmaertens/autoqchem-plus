"""Property-prediction model (§5): feature store -> training -> registry.

    >>> from autoqchem_plus.model import build_feature_matrix, train_model
    >>> fm = build_feature_matrix(molecules)        # tidy descriptors -> wide matrix
    >>> tm = train_model(fm.X, y, smiles, target="yield",
    ...                  feature_source="dft", feature_names=fm.feature_names)
    >>> tm.record.metrics          # test MAE/RMSE/R2 + UQ calibration
    >>> mean, std = tm.model.predict(fm.X)          # predictions with error bars
"""
from .ensemble import BootstrapEnsembleRegressor
from .evaluate import interval_coverage, regression_metrics
from .features import FeatureMatrix, build_feature_matrix, molecule_features
from .registry import InMemoryModelRegistry, ModelRecord
from .split import bemis_murcko_scaffold, scaffold_split
from .train import TrainedModel, compare_feature_sources, dataset_hash, train_model

__all__ = [
    "build_feature_matrix", "molecule_features", "FeatureMatrix",
    "scaffold_split", "bemis_murcko_scaffold",
    "BootstrapEnsembleRegressor",
    "regression_metrics", "interval_coverage",
    "ModelRecord", "InMemoryModelRegistry",
    "train_model", "compare_feature_sources", "dataset_hash", "TrainedModel",
]
