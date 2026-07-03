"""Input preparation: SMILES -> 3D .xyz, and .xyz reading.

Harvested from the earlier ``xtb_test_implementation`` branch's ``utils/io.py``.
RDKit is imported lazily so importing this module doesn't hard-require it.
"""
from __future__ import annotations

import os
from typing import List, Tuple


def smiles_to_xyz(smiles: str, path: str, name: str = "mol") -> Tuple[str, int]:
    """Embed a 3D conformer from SMILES (RDKit ETKDG + UFF) and write ``path``.

    Returns ``(xyz_path, atom_count)``. This is the fast ETKDG fallback; the
    CREST engine is the high-quality ensemble path.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    mol = Chem.AddHs(mol)
    if AllChem.EmbedMolecule(mol, randomSeed=0xF00D) != 0:
        raise RuntimeError(f"RDKit failed to embed molecule for SMILES: {smiles}")
    AllChem.UFFOptimizeMolecule(mol, maxIters=200)

    conf = mol.GetConformer()
    lines = [str(mol.GetNumAtoms()), name]
    for atom in mol.GetAtoms():
        pos = conf.GetAtomPosition(atom.GetIdx())
        lines.append(f"{atom.GetSymbol()} {pos.x:.8f} {pos.y:.8f} {pos.z:.8f}")

    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return path, mol.GetNumAtoms()


def parse_xyz_conformers(path: str) -> List[dict]:
    """Parse a single- or multi-conformer .xyz into ``[{energy_h, xyz}]``.

    Each block is ``natoms`` / comment / coords; the first float in the comment
    line (if any) is the energy (Hartree). ``xyz`` is the raw block, ready for a
    3D viewer.
    """
    if not os.path.isfile(path):
        return []
    with open(path) as f:
        lines = f.readlines()
    confs: List[dict] = []
    i = 0
    while i < len(lines):
        try:
            n = int(lines[i].strip())
        except (ValueError, IndexError):
            break
        if i + n + 2 > len(lines):
            break
        block = lines[i:i + n + 2]
        energy = None
        for tok in lines[i + 1].split():
            try:
                energy = float(tok)
                break
            except ValueError:
                continue
        confs.append({"energy_h": energy, "xyz": "".join(block)})
        i += n + 2
    return confs


def read_xyz(xyz_path: str) -> List[Tuple[str, float, float, float]]:
    """Parse an .xyz file into ``[(symbol, x, y, z), ...]``."""
    with open(xyz_path) as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    try:
        n = int(lines[0])
    except (ValueError, IndexError) as exc:
        raise ValueError(f"Invalid XYZ file (bad atom count): {xyz_path}") from exc
    atoms: List[Tuple[str, float, float, float]] = []
    for line in lines[2:2 + n]:
        parts = line.split()
        if len(parts) < 4:
            raise ValueError(f"Malformed XYZ coordinate line: {line!r}")
        atoms.append((parts[0], float(parts[1]), float(parts[2]), float(parts[3])))
    return atoms
