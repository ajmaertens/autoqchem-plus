"""Auto-QChem+ — modernized DFT/MLIP descriptor & property-prediction platform.

Engine-agnostic featurization (xTB / ORCA / Gaussian / CREST / MLIP) over a versioned
SQL store, with a FastAPI + React app on top. See AUTOQCHEM_PLUS.md for the
module-by-module breakdown and docs/modernization/ for the design rationale.
"""
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version

#: Fallback for a source checkout with no installed distribution metadata. Keep in
#: sync with [project].version in pyproject.toml -- these drifted before (the API
#: served 0.0.1 from /health and /docs while the package was 0.1.0).
_FALLBACK_VERSION = "1.2.1"

try:
    __version__ = _pkg_version("autoqchem-plus")
except PackageNotFoundError:      # not installed (e.g. PYTHONPATH=src)
    __version__ = _FALLBACK_VERSION
