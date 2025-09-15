import math
from typing import Iterable, List, Sequence, Tuple


KB_HARTREE_PER_K = 3.166811563e-6  # Hartree/K


def boltzmann_weights(
    energies_h: Sequence[float], temperature_k: float = 298.15
) -> List[float]:
    """Return normalized Boltzmann weights for energies in Hartree."""
    if len(energies_h) == 0:
        return []
    e0 = min(energies_h)
    beta = 1.0 / (KB_HARTREE_PER_K * temperature_k)
    weights = [math.exp(-(e - e0) * beta) for e in energies_h]
    z = sum(weights)
    return [w / z for w in weights]


def boltzmann_average(values: Sequence[float], weights: Sequence[float]) -> float:
    if len(values) != len(weights) or len(values) == 0:
        raise ValueError("values and weights must be same non-zero length")
    return sum(v * w for v, w in zip(values, weights))

