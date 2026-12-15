"""DFT-vs-MLIP benchmark harness.

Assembles a standing parity report between a DFT *reference* method and an MLIP
*candidate* method over a shared benchmark set -- the deliverable that de-risks
the MLIP-primary bet (roadmap §4). Because ``method`` is a versioned first-class
entity in the schema, the same molecule/conformer carries both a DFT and an MLIP
calculation, and this compares them:

  * geometry parity   -- Kabsch RMSD between DFT-opt and MLIP-opt geometries
  * energy parity     -- correlation of *relative* conformer energies
  * descriptor parity -- per-descriptor-family agreement (charges, HOMO/LUMO, ...)

...then flags, per descriptor family, whether the MLIP clears a promotion
threshold. Only promote MLIP-primary where the benchmark earns it.

Inputs are plain Descriptor objects / numpy arrays (from ``featurize`` and
``engines``), so the harness is decoupled from the DB and unit-testable.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np

from ..featurize.descriptors import Descriptor
from .metrics import ParityStats, kabsch_rmsd, parity_stats, relative_to_min


@dataclass
class PromotionThresholds:
    """Bar an MLIP descriptor family must clear to be promoted to primary."""

    r_min: float = 0.95            # minimum Pearson correlation vs DFT
    mae_max: float = float("inf")  # maximum mean-absolute error (units of the descriptor)
    #: optional per-descriptor-name overrides of mae_max
    mae_max_by_name: dict[str, float] = field(default_factory=dict)

    def passes(self, name: str, stats: ParityStats) -> bool:
        if stats.n < 2 or stats.pearson_r is None or stats.mae is None:
            return False
        mae_cap = self.mae_max_by_name.get(name, self.mae_max)
        return stats.pearson_r >= self.r_min and stats.mae <= mae_cap


@dataclass
class DescriptorAgreement:
    name: str
    scope: str
    stats: ParityStats
    promoted: bool


@dataclass
class GeometryParity:
    n: int
    mean_rmsd: float | None = None
    median_rmsd: float | None = None
    max_rmsd: float | None = None


@dataclass
class BenchmarkReport:
    reference_method: str
    candidate_method: str
    geometry: GeometryParity | None = None
    energy: ParityStats | None = None
    descriptors: list[DescriptorAgreement] = field(default_factory=list)

    def promoted_descriptors(self) -> list[str]:
        return [d.name for d in self.descriptors if d.promoted]

    def summary(self) -> dict:
        return {
            "reference_method": self.reference_method,
            "candidate_method": self.candidate_method,
            "geometry": vars(self.geometry) if self.geometry else None,
            "energy": vars(self.energy) if self.energy else None,
            "descriptors": [
                {"name": d.name, "scope": d.scope, "promoted": d.promoted, **vars(d.stats)}
                for d in self.descriptors
            ],
            "promoted": self.promoted_descriptors(),
        }


def _key(d: Descriptor) -> tuple[str, str, int | None]:
    return (d.name, d.scope, d.atom_index)


def compare_descriptors(
    matched_pairs: Iterable[tuple[list[Descriptor], list[Descriptor]]],
    thresholds: PromotionThresholds | None = None,
) -> list[DescriptorAgreement]:
    """Per-descriptor-family agreement across matched (reference, candidate) sets.

    Each element of ``matched_pairs`` is one matched conformer: the reference
    (DFT) descriptors and the candidate (MLIP) descriptors for the *same* atoms.
    Values are paired within a conformer by (name, scope, atom_index), then
    pooled across all conformers per (name, scope).
    """
    thresholds = thresholds or PromotionThresholds()
    pooled: dict[tuple[str, str], tuple[list[float], list[float]]] = {}

    for ref_list, cand_list in matched_pairs:
        rmap = {_key(d): d.value for d in ref_list if d.value is not None}
        cmap = {_key(d): d.value for d in cand_list if d.value is not None}
        for k in rmap.keys() & cmap.keys():
            name, scope, _ = k
            refs, cands = pooled.setdefault((name, scope), ([], []))
            refs.append(rmap[k])
            cands.append(cmap[k])

    agreements: list[DescriptorAgreement] = []
    for (name, scope), (refs, cands) in sorted(pooled.items()):
        stats = parity_stats(refs, cands)
        agreements.append(DescriptorAgreement(
            name=name, scope=scope, stats=stats,
            promoted=thresholds.passes(name, stats),
        ))
    return agreements


def geometry_parity(
    matched_geometries: Iterable[tuple[np.ndarray, np.ndarray]],
) -> GeometryParity:
    """Kabsch-RMSD summary over matched (reference, candidate) geometries."""
    rmsds = [kabsch_rmsd(ref, cand) for ref, cand in matched_geometries]
    if not rmsds:
        return GeometryParity(n=0)
    arr = np.asarray(rmsds, dtype=float)
    return GeometryParity(
        n=int(arr.size),
        mean_rmsd=float(arr.mean()),
        median_rmsd=float(np.median(arr)),
        max_rmsd=float(arr.max()),
    )


def energy_parity(
    matched_energy_lists: Iterable[tuple[list[float], list[float]]],
) -> ParityStats:
    """Parity of *relative* conformer energies.

    Each element is (reference_energies, candidate_energies) for one molecule's
    conformer set (same ordering). Energies are made relative-to-min *within*
    each molecule (absolute DFT vs MLIP energies aren't comparable), then pooled.
    """
    ref_all: list[float] = []
    cand_all: list[float] = []
    for ref_energies, cand_energies in matched_energy_lists:
        if len(ref_energies) != len(cand_energies):
            raise ValueError("reference and candidate energy lists must align")
        ref_all.extend(relative_to_min(ref_energies))
        cand_all.extend(relative_to_min(cand_energies))
    return parity_stats(ref_all, cand_all)


def build_report(
    reference_method: str,
    candidate_method: str,
    *,
    matched_descriptors: Iterable[tuple[list[Descriptor], list[Descriptor]]] | None = None,
    matched_geometries: Iterable[tuple[np.ndarray, np.ndarray]] | None = None,
    matched_energies: Iterable[tuple[list[float], list[float]]] | None = None,
    thresholds: PromotionThresholds | None = None,
) -> BenchmarkReport:
    """One call to assemble the full DFT-vs-MLIP report from matched data."""
    report = BenchmarkReport(reference_method=reference_method,
                             candidate_method=candidate_method)
    if matched_geometries is not None:
        report.geometry = geometry_parity(matched_geometries)
    if matched_energies is not None:
        report.energy = energy_parity(matched_energies)
    if matched_descriptors is not None:
        report.descriptors = compare_descriptors(matched_descriptors, thresholds)
    return report
