import json
import os
from typing import Dict

from ..utils.io import smiles_to_xyz, try_copy
from ..engines import xtb


def run(*, smiles: str, outdir: str, optimize: bool = False, gfn: int = 2) -> Dict:
    """Run a minimal local xTB single-point or optimization starting from SMILES.

    Returns a dict with metadata and energy in Hartree.
    Artifacts written into `outdir`:
      - input.xyz
      - result.json (summary)
      - xtb_stdout.txt / xtb_stderr.txt
      - optimized.xyz (if optimize=True and available)
    """
    os.makedirs(outdir, exist_ok=True)
    input_xyz = os.path.join(outdir, "input.xyz")
    smiles_to_xyz(smiles, input_xyz, name="AutoQChem+ input")

    xtb_result = xtb.single_point(input_xyz, outdir, gfn=gfn, optimize=optimize)

    result = {
        "smiles": smiles,
        "engine": xtb_result["engine"],
        "gfn": gfn,
        "optimize": optimize,
        "energy_h": xtb_result["energy_h"],
        "input_xyz": input_xyz,
        "stdout_path": xtb_result["stdout_path"],
    }

    if optimize and xtb_result.get("output_xyz"):
        dest = os.path.join(outdir, "optimized.xyz")
        if try_copy(xtb_result["output_xyz"], dest):
            result["optimized_xyz"] = dest

    # Persist a copy for convenience
    with open(os.path.join(outdir, "result.json"), "w") as f:
        json.dump(result, f, indent=2)

    return result

