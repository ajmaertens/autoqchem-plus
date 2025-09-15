import os
from typing import Tuple


def smiles_to_xyz(smiles: str, path: str, name: str = "mol") -> Tuple[str, int]:
    """
    Build 3D coordinates from SMILES and write an .xyz file.

    Returns (xyz_path, atom_count).

    RDKit is imported lazily to avoid hard dependency at import time.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    mol = Chem.AddHs(mol)
    if AllChem.EmbedMolecule(mol, randomSeed=0xF00D) != 0:
        raise RuntimeError("RDKit failed to embed molecule")
    # Basic geometry optimization to get reasonable starting coords
    AllChem.UFFOptimizeMolecule(mol, maxIters=200)

    # Write XYZ
    atoms = [a.GetSymbol() for a in mol.GetAtoms()]
    conf = mol.GetConformer()
    lines = []
    lines.append(str(len(atoms)))
    lines.append(name)
    for i, sym in enumerate(atoms):
        pos = conf.GetAtomPosition(i)
        lines.append(f"{sym} {pos.x:.8f} {pos.y:.8f} {pos.z:.8f}")

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return path, len(atoms)


def try_copy(src: str, dst: str) -> bool:
    try:
        if os.path.isfile(src):
            with open(src, "rb") as s, open(dst, "wb") as d:
                d.write(s.read())
            return True
    except Exception:
        pass
    return False

