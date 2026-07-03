"""Conformer aggregation -- Boltzmann weighting/averaging over an ensemble.

Harvested from ``xtb_test_implementation/autoqchem_plus/features/boltzmann.py``.
Lives in ``featurize`` because aggregating per-conformer descriptors up to a
molecule-level value is a featurization step (it backs the
``v_global_descriptor_boltzmann`` view in db/schema/002_benchmark_views.sql).
"""
from __future__ import annotations

import math
from typing import List, Sequence

#: Boltzmann constant in Hartree/Kelvin
KB_HARTREE_PER_K = 3.166811563e-6


def boltzmann_weights(energies_h: Sequence[float], temperature_k: float = 298.15) -> List[float]:
    """Normalized Boltzmann weights for conformer energies (Hartree).

    Energies are shifted by the minimum for numerical stability. Returns [] for
    an empty input.
    """
    if len(energies_h) == 0:
        return []
    if temperature_k <= 0:
        raise ValueError("temperature must be positive")
    e_min = min(energies_h)
    beta = 1.0 / (KB_HARTREE_PER_K * temperature_k)
    unnormalized = [math.exp(-(e - e_min) * beta) for e in energies_h]
    z = sum(unnormalized)
    return [w / z for w in unnormalized]


def boltzmann_average(values: Sequence[float], weights: Sequence[float]) -> float:
    """Weighted average of per-conformer ``values`` by ``weights``."""
    if len(values) != len(weights) or len(values) == 0:
        raise ValueError("values and weights must be the same non-zero length")
    return sum(v * w for v, w in zip(values, weights))
