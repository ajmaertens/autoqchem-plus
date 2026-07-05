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


def boltzmann_aggregate_descriptors(conformer_rows: "List[list]", energies_h: Sequence[float],
                                    temperature_k: float = 298.15) -> list:
    """Boltzmann-average per-conformer descriptor rows into one molecule-level set.

    ``conformer_rows`` is a list (one per conformer) of descriptor-row dicts
    ``{name, scope, atom_index, atom_label, value, units}``; ``energies_h`` are the
    conformers' energies (Hartree) for the weights. Each distinct descriptor
    (name + scope + atom_index) is averaged over the conformers that report it,
    with the weights renormalized across those conformers."""
    from collections import defaultdict

    n = len(conformer_rows)
    if n == 0:
        return []
    if len(energies_h) == n and n > 0:
        weights = boltzmann_weights(energies_h, temperature_k)
    else:
        weights = [1.0 / n] * n                          # equal weight if energies missing

    acc: dict = defaultdict(list)                        # key -> [(value, weight)]
    meta: dict = {}
    for ci, rows in enumerate(conformer_rows):
        w = weights[ci]
        for r in rows:
            if r.get("value") is None:
                continue
            key = (r["name"], r["scope"], r.get("atom_index"))
            acc[key].append((float(r["value"]), w))
            meta[key] = r

    out = []
    for key, vw in acc.items():
        total = sum(w for _, w in vw) or 1.0
        value = sum(v * w for v, w in vw) / total        # renormalized over present conformers
        m = meta[key]
        out.append({"name": m["name"], "scope": m["scope"], "atom_index": m.get("atom_index"),
                    "atom_label": m.get("atom_label"), "value": value, "units": m.get("units", "")})
    return out


#: conformational aggregation variants, name suffix -> label (auto-qchem style)
AGG_SUFFIX = {"min": "_min", "max": "_max", "boltz": "_boltz", "lowe": "_lowe"}


def aggregate_descriptors_multi(conformer_rows: "List[list]", energies_h: Sequence[float],
                                temperature_k: float = 298.15) -> list:
    """Aggregate per-conformer descriptor rows into *conformationally dependent*
    variants -- **min, max, Boltzmann-average, and lowest-energy-conformer** -- for
    physical-organic ML (a descriptor's spread across conformers is itself signal).

    Each distinct descriptor (name + scope + atom_index) yields up to four rows,
    name-suffixed (``_min`` / ``_max`` / ``_boltz`` / ``_lowe``) with an
    ``aggregation`` field. A single conformer gives four equal values, so the feature
    space stays uniform across molecules regardless of conformer count."""
    from collections import defaultdict

    n = len(conformer_rows)
    if n == 0:
        return []
    have_e = len(energies_h) == n
    weights = boltzmann_weights(energies_h, temperature_k) if have_e else [1.0 / n] * n
    lowest_ci = min(range(n), key=lambda i: energies_h[i]) if have_e else 0

    acc: dict = defaultdict(list)                        # key -> [(ci, value, weight)]
    meta: dict = {}
    for ci, rows in enumerate(conformer_rows):
        for r in rows:
            if r.get("value") is None:
                continue
            key = (r["name"], r["scope"], r.get("atom_index"))
            acc[key].append((ci, float(r["value"]), weights[ci]))
            meta[key] = r

    out = []
    for key, triples in acc.items():
        vals = [v for _, v, _ in triples]
        tw = sum(w for _, _, w in triples) or 1.0
        boltz = sum(v * w for _, v, w in triples) / tw
        lowe = next((v for ci, v, _ in triples if ci == lowest_ci), vals[0])
        m = meta[key]
        for agg, val in (("min", min(vals)), ("max", max(vals)), ("boltz", boltz), ("lowe", lowe)):
            out.append({"name": m["name"] + AGG_SUFFIX[agg], "scope": m["scope"],
                        "atom_index": m.get("atom_index"), "atom_label": m.get("atom_label"),
                        "value": val, "units": m.get("units", ""), "aggregation": agg})
    return out
