"""DFT-vs-MLIP benchmark harness -- the deliverable that de-risks MLIP-primary.

    >>> from autoqchem_plus.benchmark import build_report, PromotionThresholds
    >>> report = build_report("dft:wB97XD/def2TZVP", "mlip:uma-1.0",
    ...                       matched_descriptors=pairs,
    ...                       matched_geometries=geoms,
    ...                       matched_energies=energies)
    >>> report.promoted_descriptors()      # families where the MLIP earned it
"""
from .compare import (
    BenchmarkReport,
    DescriptorAgreement,
    GeometryParity,
    PromotionThresholds,
    build_report,
    compare_descriptors,
    energy_parity,
    geometry_parity,
)
from .metrics import ParityStats, kabsch_rmsd, parity_stats, relative_to_min

__all__ = [
    "build_report", "BenchmarkReport", "PromotionThresholds",
    "DescriptorAgreement", "GeometryParity",
    "compare_descriptors", "geometry_parity", "energy_parity",
    "ParityStats", "parity_stats", "kabsch_rmsd", "relative_to_min",
]
