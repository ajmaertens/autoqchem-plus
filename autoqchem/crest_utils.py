import os
import shutil
import subprocess
import tempfile
from typing import Tuple, List

import numpy as np

from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors


def _rdkit_init_from_smiles(smiles: str):
    """Build an RDKit mol with Hs and a single embedded 3D conformer.

    Returns (mol, elements, charges, connectivity_matrix, coords) where coords is (N,3).
    """
    rdmol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    # Embed a single conformer for a sensible starting geometry
    params = AllChem.ETKDGv3()
    params.useSmallRingTorsions = True
    params.useMacrocycleTorsions = True
    AllChem.EmbedMolecule(rdmol, params)
    # Quick minimization to remove bad contacts (optional, but robust)
    try:
        AllChem.UFFOptimizeMolecule(rdmol)
    except Exception:
        pass

    elements = [atom.GetSymbol() for atom in rdmol.GetAtoms()]
    charges = np.array([atom.GetFormalCharge() for atom in rdmol.GetAtoms()])
    connectivity_matrix = Chem.GetAdjacencyMatrix(rdmol, useBO=True)

    conf = rdmol.GetConformer()
    coords = np.array(conf.GetPositions())
    return rdmol, elements, charges, connectivity_matrix, coords


def _write_xyz(path: str, elements: List[str], coords: np.ndarray, comment: str = "") -> None:
    """Write a single-structure XYZ file."""
    coords = np.asarray(coords)
    with open(path, "w") as f:
        f.write(f"{len(elements)}\n")
        f.write(f"{comment}\n")
        for sym, (x, y, z) in zip(elements, coords):
            f.write(f"{sym} {x:.8f} {y:.8f} {z:.8f}\n")


def _parse_multi_xyz(path: str) -> List[np.ndarray]:
    """Parse a multi-structure XYZ file into a list of (N,3) coordinate arrays."""
    conformers = []
    with open(path, "r") as f:
        lines = f.readlines()
    i = 0
    n_lines = len(lines)
    while i < n_lines:
        # Expect block header: atom count, then comment line
        try:
            nat = int(lines[i].strip())
        except Exception:
            break
        i += 1  # comment
        i += 1
        block = lines[i:i + nat]
        if len(block) < nat:
            break
        coords = []
        for line in block:
            parts = line.split()
            # parts[0] is element symbol; ignore here and trust external elements ordering
            if len(parts) < 4:
                continue
            coords.append([float(parts[1]), float(parts[2]), float(parts[3])])
        conformers.append(np.array(coords, dtype=float))
        i += nat
    return conformers


def _read_crest_energies(path: str) -> List[float]:
    """Read energies from CREST energy file if present (in Eh)."""
    energies = []
    try:
        with open(path, "r") as f:
            for line in f:
                parts = line.split()
                # Typical format: index Erel[kcal/mol]? or Eh; be flexible and take the last float
                vals = [p for p in parts if _is_float(p)]
                if vals:
                    energies.append(float(vals[-1]))
    except FileNotFoundError:
        pass
    return energies


def _is_float(x: str) -> bool:
    try:
        float(x)
        return True
    except Exception:
        return False


def generate_conformations_from_crest(
    smiles: str,
    num_conf: int,
    crest_path: str = "crest",
    xtb_path: str = "xtb",
    gfn: str = "2",
    n_threads: int = None,
) -> Tuple[List[str], np.ndarray, np.ndarray, np.ndarray]:
    """Generate conformers using CREST (xTB) and return arrays compatible with autoqchem.

    Returns: (elements, conformer_coordinates, connectivity_matrix, charges)

    Notes:
    - Requires external binaries: `crest` and `xtb` available on PATH or via provided paths.
    - Builds an RDKit mol from SMILES to define atom ordering, charges, connectivity.
    - Writes a temporary XYZ as CREST input; assumes CREST preserves atom order.
    - If CREST returns more conformers than requested, the lowest energy subset is selected when energy file is available.
    """

    if shutil.which(crest_path) is None:
        raise RuntimeError(
            "CREST binary not found. Install CREST and ensure it is on PATH or pass crest_path explicitly.")
    if shutil.which(xtb_path) is None:
        raise RuntimeError(
            "xTB binary not found. Install xtb and ensure it is on PATH or pass xtb_path explicitly.")

    # Prepare molecule definition and starting geometry
    rdmol, elements, charges, connectivity_matrix, coords0 = _rdkit_init_from_smiles(smiles)
    total_charge = int(np.sum(charges))
    multiplicity = int(Descriptors.NumRadicalElectrons(rdmol) + 1)
    uhf = max(0, multiplicity - 1)

    with tempfile.TemporaryDirectory(prefix="crest_") as tmpd:
        in_xyz = os.path.join(tmpd, "input.xyz")
        _write_xyz(in_xyz, elements, coords0, comment=f"charge={total_charge} mult={multiplicity}")

        env = os.environ.copy()
        env["XTBPATH"] = os.path.dirname(shutil.which(xtb_path) or "") or env.get("XTBPATH", "")
        if n_threads is not None:
            env["OMP_NUM_THREADS"] = str(n_threads)

        # Run CREST
        cmd = [crest_path, in_xyz, f"-gfn{gfn}", "-chrg", str(total_charge), "-uhf", str(uhf)]
        try:
            subprocess.run(cmd, cwd=tmpd, env=env, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"CREST failed: {e.stderr.decode(errors='ignore')}".strip())

        # Parse outputs
        # Prefer main ensemble file; fall back to best if needed
        ensemble_xyz = os.path.join(tmpd, "crest_conformers.xyz")
        if not os.path.exists(ensemble_xyz):
            # Newer CREST may use crest_ensemble.xyz
            alt = os.path.join(tmpd, "crest_ensemble.xyz")
            if os.path.exists(alt):
                ensemble_xyz = alt
        if not os.path.exists(ensemble_xyz):
            # Fallback to single best structure
            best_xyz = os.path.join(tmpd, "crest_best.xyz")
            if os.path.exists(best_xyz):
                conformers = _parse_multi_xyz(best_xyz)
            else:
                raise RuntimeError("CREST did not produce expected .xyz outputs.")
        else:
            conformers = _parse_multi_xyz(ensemble_xyz)

        # Sort/select by energy if available
        energies_path = os.path.join(tmpd, "crest.energies")
        energies = _read_crest_energies(energies_path)
        if energies and len(energies) == len(conformers):
            order = np.argsort(energies).tolist()
            conformers = [conformers[i] for i in order]

        # Truncate to requested number of conformers
        if num_conf is not None and num_conf > 0:
            conformers = conformers[:num_conf]

        conformer_coordinates = np.array(conformers, dtype=float)
        return elements, conformer_coordinates, connectivity_matrix, charges

