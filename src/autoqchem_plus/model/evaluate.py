"""Regression metrics + uncertainty calibration."""
from __future__ import annotations

from typing import Optional

import numpy as np


def regression_metrics(y_true, y_pred) -> dict:
    """MAE, RMSE, and R^2 (None if the target is constant)."""
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.asarray(y_pred, dtype=float).ravel()
    if yt.shape != yp.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    err = yp - yt
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    r2: Optional[float] = 1.0 - ss_res / ss_tot if ss_tot > 0 else None
    return {
        "n": int(yt.size),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "r2": r2,
    }


def interval_coverage(y_true, y_pred, y_std, k: float = 1.96) -> float:
    """Fraction of points whose true value falls within pred +/- k*std.

    A calibration check on the uncertainty: for k=1.96 a well-calibrated model
    should land near ~0.95.
    """
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.asarray(y_pred, dtype=float).ravel()
    ys = np.asarray(y_std, dtype=float).ravel()
    within = np.abs(yt - yp) <= k * ys
    return float(np.mean(within))
