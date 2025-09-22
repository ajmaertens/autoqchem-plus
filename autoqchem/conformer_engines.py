from typing import Callable, Dict, Tuple

import numpy as np

from autoqchem.rdkit_utils import generate_conformations_from_rdkit
from autoqchem.openbabel_utils import generate_conformations_from_openbabel

try:
    from autoqchem.crest_utils import generate_conformations_from_crest  # optional external dependency
except Exception:
    generate_conformations_from_crest = None  # type: ignore


# Engine registry maps engine name to a callable that returns
# (elements, conformer_coordinates, connectivity_matrix, charges)
ENGINE_REGISTRY: Dict[str, Callable[..., Tuple[list, np.ndarray, np.ndarray, np.ndarray]]] = {
    "rdkit": generate_conformations_from_rdkit,
    "openbabel": generate_conformations_from_openbabel,
}

if generate_conformations_from_crest is not None:
    ENGINE_REGISTRY["crest"] = generate_conformations_from_crest


def get_conformer_engine(name: str) -> Callable[..., Tuple[list, np.ndarray, np.ndarray, np.ndarray]]:
    key = (name or "").lower()
    if key not in ENGINE_REGISTRY:
        raise ValueError(f"Unknown conformer engine '{name}'. Available: {sorted(ENGINE_REGISTRY.keys())}")
    return ENGINE_REGISTRY[key]

