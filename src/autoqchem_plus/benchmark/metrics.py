"""Parity metrics for comparing two methods (DFT reference vs MLIP candidate).

Pure numeric functions on numpy arrays -- no DB, no engines -- so the statistics
are unit-tested directly. Used by ``compare.py`` to assemble a benchmark report.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np


@dataclass
class ParityStats:
    """Agreement between a reference series and a candidate series."""

    n: int
    mae: Optional[float] = None          # mean absolute error
    rmse: Optional[float] = None         # root-mean-square error
    bias: Optional[float] = None         # mean signed error (candidate - reference)
    max_abs_error: Optional[float] = None
    pearson_r: Optional[float] = None     # linear correlation (None if n < 2 or degenerate)


def parity_stats(reference: Sequence[float], candidate: Sequence[float]) -> ParityStats:
    """Error + correlation stats of ``candidate`` against ``reference``."""
    ref = np.asarray(reference, dtype=float)
    cand = np.asarray(candidate, dtype=float)
    if ref.shape != cand.shape:
        raise ValueError(f"length mismatch: {ref.shape} vs {cand.shape}")
    n = ref.size
    if n == 0:
        return ParityStats(n=0)

    diff = cand - ref
    stats = ParityStats(
        n=int(n),
        mae=float(np.mean(np.abs(diff))),
        rmse=float(np.sqrt(np.mean(diff ** 2))),
        bias=float(np.mean(diff)),
        max_abs_error=float(np.max(np.abs(diff))),
    )
    # Pearson r needs n >= 2 and non-constant inputs
    if n >= 2 and np.std(ref) > 0 and np.std(cand) > 0:
        stats.pearson_r = float(np.corrcoef(ref, cand)[0, 1])
    return stats


def relative_to_min(values: Sequence[float]) -> List[float]:
    """Shift a series so its minimum is 0 -- for comparing *relative* conformer
    energies across methods (absolute energies aren't comparable between DFT and
    an MLIP, but the spacing between conformers is what matters)."""
    vals = np.asarray(values, dtype=float)
    if vals.size == 0:
        return []
    return (vals - vals.min()).tolist()


def kabsch_rmsd(reference: np.ndarray, candidate: np.ndarray) -> float:
    """Minimal RMSD between two Nx3 coordinate sets after optimal
    translation + rotation (Kabsch algorithm).

    Translation- and rotation-invariant, so it measures true geometric
    disagreement between a DFT-optimized and an MLIP-optimized geometry (atoms
    must be in the same order).
    """
    P = np.asarray(reference, dtype=float)
    Q = np.asarray(candidate, dtype=float)
    if P.shape != Q.shape or P.ndim != 2 or P.shape[1] != 3:
        raise ValueError(f"expected two matching Nx3 arrays, got {P.shape} and {Q.shape}")
    if P.shape[0] == 0:
        return 0.0

    # center both
    Pc = P - P.mean(axis=0)
    Qc = Q - Q.mean(axis=0)
    # optimal rotation via SVD of the covariance, with reflection correction
    H = Pc.T @ Qc
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    P_rot = Pc @ R.T
    return float(np.sqrt(np.mean(np.sum((P_rot - Qc) ** 2, axis=1))))
