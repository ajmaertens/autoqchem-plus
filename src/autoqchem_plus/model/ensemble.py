"""Bootstrap ridge ensemble -- predictions WITH uncertainty.

A scientific property predictor must carry error bars (§5). This is a small,
dependency-light, deterministic ensemble: each member is a ridge regressor fit
on a bootstrap resample; the spread of member predictions is the (epistemic)
uncertainty, which widens away from the training distribution. Closed-form ridge
keeps it fast and reproducible; swap in a GNN/sklearn model behind the same
fit/predict API later.
"""
from __future__ import annotations

import numpy as np


class BootstrapEnsembleRegressor:
    def __init__(self, n_estimators: int = 25, alpha: float = 1.0, seed: int = 0):
        self.n_estimators = n_estimators
        self.alpha = alpha
        self.seed = seed
        self._weights: np.ndarray | None = None

    def fit(self, X, y) -> "BootstrapEnsembleRegressor":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        if X.ndim != 2 or X.shape[0] != y.shape[0]:
            raise ValueError("X must be (n_samples, n_features) aligned with y")

        # standardize features; center target (so no explicit intercept needed)
        self._x_mean = X.mean(axis=0)
        self._x_std = X.std(axis=0)
        self._x_std[self._x_std < 1e-8] = 1.0      # near-constant col -> don't divide by ~0
        self._y_mean = float(y.mean())
        Xs = self._standardize(X)
        yc = y - self._y_mean

        n, p = Xs.shape
        eye = np.eye(p)
        rng = np.random.default_rng(self.seed)
        weights = np.empty((self.n_estimators, p), dtype=float)
        for e in range(self.n_estimators):
            idx = rng.integers(0, n, n)          # bootstrap resample
            Xb, yb = Xs[idx], yc[idx]
            weights[e] = np.linalg.solve(Xb.T @ Xb + self.alpha * eye, Xb.T @ yb)
        self._weights = weights
        return self

    #: standardized features are clipped to +/- this many sigma so an out-of-fold
    #: point on a near-constant feature can't extrapolate to an absurd prediction
    _CLIP = 8.0

    def _standardize(self, X) -> np.ndarray:
        Xs = (np.asarray(X, dtype=float) - self._x_mean) / self._x_std
        return np.clip(Xs, -self._CLIP, self._CLIP)

    def _member_predictions(self, X) -> np.ndarray:
        if self._weights is None:
            raise RuntimeError("model is not fitted")
        return self._standardize(X) @ self._weights.T + self._y_mean  # (n_samples, n_estimators)

    def predict(self, X, return_std: bool = True):
        """Ensemble mean prediction, and (by default) the per-point std."""
        preds = self._member_predictions(X)
        mean = preds.mean(axis=1)
        if not return_std:
            return mean
        return mean, preds.std(axis=1)
