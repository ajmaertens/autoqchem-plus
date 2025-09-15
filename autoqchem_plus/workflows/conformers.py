import json
import os
from typing import Dict, List, Optional

from ..utils.io import smiles_to_xyz, try_copy
from ..features.boltzmann import boltzmann_weights, boltzmann_average
from ..engines import crest


def run_crest(
    *, smiles: str, outdir: str, gfn: int = 2, temperature_k: float = 298.15
) -> Dict:
    """Run CREST conformer search via xTB, compute Boltzmann stats.

    Artifacts:
      - input.xyz
      - crest/ (CREST working directory)
      - result.json
      - conformers.xyz (copy of CREST ensemble if present)
    """
    os.makedirs(outdir, exist_ok=True)
    input_xyz = os.path.join(outdir, "input.xyz")
    smiles_to_xyz(smiles, input_xyz, name="AutoQChem+ conformers input")

    crest_dir = os.path.join(outdir, "crest")
    os.makedirs(crest_dir, exist_ok=True)

    cresult = crest.search(input_xyz, crest_dir, gfn=gfn)

    # Energies in Hartree from CREST parsing (if available)
    energies_h: List[float] = cresult.get("energies_h", [])

    weights: Optional[List[float]] = None
    avg_e: Optional[float] = None
    if energies_h:
        weights = boltzmann_weights(energies_h, temperature_k)
        avg_e = boltzmann_average(energies_h, weights)

    # Copy ensemble file for convenience
    conformers_xyz = None
    if cresult.get("ensemble_xyz"):
        dst = os.path.join(outdir, "conformers.xyz")
        if try_copy(cresult["ensemble_xyz"], dst):
            conformers_xyz = dst

    result = {
        "smiles": smiles,
        "engine": "crest",
        "gfn": gfn,
        "temperature_k": temperature_k,
        "energies_h": energies_h,
        "boltzmann_weights": weights,
        "boltzmann_avg_energy_h": avg_e,
        "input_xyz": input_xyz,
        "ensemble_xyz": conformers_xyz,
        "crest_workdir": crest_dir,
    }

    with open(os.path.join(outdir, "result.json"), "w") as f:
        json.dump(result, f, indent=2)

    return result

