"""Maximum common substructure (MCS) -> common atomic-feature alignment.

Mirrors the original auto-qchem "common core" idea, extended (per the Sigman
``Get_Properties`` workflow) into a per-core-atom feature table: find the MCS of
a related set (e.g. all carboxylic acids -> -C(=O)O-), map its atoms onto every
molecule, and aggregate each molecule's atomic descriptors at the matched atoms.

Atom alignment relies on descriptor ``atom_index`` matching RDKit's
``MolFromSmiles`` heavy-atom order -- which holds here because geometries are
generated from that same RDKit molecule (heavy atoms first, H appended).
"""
from __future__ import annotations

from typing import List, Optional, Sequence


def find_mcs(smiles_list: Sequence[str], timeout: int = 10) -> Optional[str]:
    """SMARTS of the maximum common substructure across ``smiles_list`` (>=2 mols)."""
    from rdkit import Chem
    from rdkit.Chem import rdFMCS

    mols = [Chem.MolFromSmiles(s) for s in smiles_list]
    mols = [m for m in mols if m is not None]
    if len(mols) < 2:
        return None
    # ringMatchesRingOnly=False so a ring atom can match an acyclic one -- otherwise
    # a set mixing cyclic (piperidine) and acyclic (methylamine) amines shares no
    # core at all. CompareAny bonds so single/aromatic don't block the match.
    res = rdFMCS.FindMCS(
        mols, timeout=timeout, ringMatchesRingOnly=False,
        atomCompare=rdFMCS.AtomCompare.CompareElements,
        bondCompare=rdFMCS.BondCompare.CompareAny,
    )
    if res.canceled or res.numAtoms == 0:
        return None
    return res.smartsString
