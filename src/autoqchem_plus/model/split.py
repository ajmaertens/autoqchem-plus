"""Scaffold-based train/val/test splitting -- avoids the leakage a random split
causes when near-identical analogues land in both train and test.

Bemis-Murcko scaffold split (MoleculeNet-style): whole scaffold groups go to a
single split, largest groups to train first. This is the §5 requirement that
model evaluation use scaffold (or time) splits, not random.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple


def bemis_murcko_scaffold(smiles: str) -> str:
    """Bemis-Murcko scaffold SMILES (acyclic molecules -> '')."""
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)


def scaffold_split(
    smiles_list: Sequence[str],
    frac_train: float = 0.8,
    frac_val: float = 0.1,
    frac_test: float = 0.1,
) -> Tuple[List[int], List[int], List[int]]:
    """Split indices into (train, val, test) by scaffold.

    No scaffold appears in more than one split, so analogues can't leak across
    the train/test boundary. Deterministic: groups are ordered largest-first
    (ties by scaffold string).
    """
    if abs(frac_train + frac_val + frac_test - 1.0) > 1e-6:
        raise ValueError("fractions must sum to 1.0")

    groups: Dict[str, List[int]] = {}
    for i, smi in enumerate(smiles_list):
        groups.setdefault(bemis_murcko_scaffold(smi), []).append(i)

    ordered = sorted(groups.items(), key=lambda kv: (len(kv[1]), kv[0]), reverse=True)

    n = len(smiles_list)
    n_train, n_val = frac_train * n, frac_val * n
    train: List[int] = []
    val: List[int] = []
    test: List[int] = []
    for _, idxs in ordered:
        if not train or len(train) + len(idxs) <= n_train:
            train.extend(idxs)          # largest group always seeds train
        elif len(val) + len(idxs) <= n_val:
            val.extend(idxs)
        else:
            test.extend(idxs)
    return sorted(train), sorted(val), sorted(test)
