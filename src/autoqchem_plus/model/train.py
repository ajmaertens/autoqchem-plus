"""Training orchestration + the DFT-vs-MLIP downstream test.

``train_model`` runs the full pipeline: scaffold-split -> fit ensemble -> evaluate
on the held-out test set (with UQ calibration) -> versioned ModelRecord.

``compare_feature_sources`` is the deliverable that closes the loop with the
benchmark harness (§4): train the *same* pipeline on DFT features and on MLIP
features and compare held-out performance -- the honest test of whether MLIP
features are good enough to model the property.
"""
from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .ensemble import BootstrapEnsembleRegressor
from .evaluate import interval_coverage, regression_metrics
from .registry import ModelRecord
from .split import scaffold_split


def dataset_hash(X: np.ndarray, y: np.ndarray) -> str:
    """Stable snapshot id of the training data (for reproducibility)."""
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(np.asarray(X, dtype=float)).tobytes())
    h.update(np.ascontiguousarray(np.asarray(y, dtype=float)).tobytes())
    return h.hexdigest()[:16]


@dataclass
class TrainedModel:
    model: BootstrapEnsembleRegressor
    record: ModelRecord
    train_idx: list[int]
    val_idx: list[int]
    test_idx: list[int]


def train_model(
    X: np.ndarray,
    y: Sequence[float],
    smiles: Sequence[str],
    *,
    target: str,
    feature_source: str,
    feature_names: Sequence[str],
    model_id: str | None = None,
    version: int = 1,
    method_ids: list[int] | None = None,
    n_estimators: int = 25,
    alpha: float = 1.0,
    seed: int = 0,
) -> TrainedModel:
    """Scaffold-split, fit the ensemble on train, evaluate on test."""
    X = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float).ravel()
    train_idx, val_idx, test_idx = scaffold_split(smiles)

    model = BootstrapEnsembleRegressor(n_estimators=n_estimators, alpha=alpha, seed=seed)
    model.fit(X[train_idx], y_arr[train_idx])

    metrics: dict = {}
    if test_idx:
        mean, std = model.predict(X[test_idx])
        metrics = regression_metrics(y_arr[test_idx], mean)
        metrics["interval_coverage_95"] = interval_coverage(y_arr[test_idx], mean, std)

    record = ModelRecord(
        model_id=model_id or f"{target}:{feature_source}",
        version=version,
        target=target,
        feature_source=feature_source,
        feature_names=list(feature_names),
        dataset_hash=dataset_hash(X, y_arr),
        split="scaffold",
        method_ids=method_ids or [],
        metrics=metrics,
    )
    return TrainedModel(model=model, record=record,
                        train_idx=train_idx, val_idx=val_idx, test_idx=test_idx)


def compare_feature_sources(
    X_dft: np.ndarray,
    X_mlip: np.ndarray,
    y: Sequence[float],
    smiles: Sequence[str],
    *,
    target: str,
    dft_feature_names: Sequence[str],
    mlip_feature_names: Sequence[str],
    **kwargs,
) -> dict:
    """Train on DFT features vs MLIP features (identical split) and compare.

    Closes the loop with §4: if the MLIP-feature model matches the DFT-feature
    model on the held-out test set, MLIP features are good enough for this target.
    """
    dft = train_model(X_dft, y, smiles, target=target, feature_source="dft",
                      feature_names=dft_feature_names, **kwargs)
    mlip = train_model(X_mlip, y, smiles, target=target, feature_source="mlip",
                       feature_names=mlip_feature_names, **kwargs)
    rmse_dft, rmse_mlip = dft.record.metrics.get("rmse"), mlip.record.metrics.get("rmse")
    return {
        "target": target,
        "dft": dft.record.metrics,
        "mlip": mlip.record.metrics,
        "n_test": len(dft.test_idx),
        # positive => DFT better; near zero => MLIP features are competitive
        "rmse_gap_mlip_minus_dft": (
            None if not dft.test_idx or rmse_dft is None or rmse_mlip is None
            else rmse_mlip - rmse_dft
        ),
    }
