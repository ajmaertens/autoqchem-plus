"""Engine-agnostic featurization for Auto-QChem+.

Public API:
    >>> from autoqchem_plus.featurize import extract
    >>> result = extract("job.log")        # Gaussian/ORCA/NWChem/Psi4/...
    >>> rows = result.to_rows()            # ready for the `descriptor` table

See ``extractor.py`` for the cclib glue and ``descriptors.py`` for the
(unit-tested, engine-independent) descriptor math.
"""
from .descriptors import Descriptor, EV_PER_HARTREE
from .extractor import ExtractionResult, descriptors_from_ccdata, extract

__all__ = [
    "Descriptor",
    "ExtractionResult",
    "extract",
    "descriptors_from_ccdata",
    "EV_PER_HARTREE",
]
