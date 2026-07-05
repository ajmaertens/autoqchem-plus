"""Standing-dataset bundles: seed a Services from precomputed descriptor JSON.

A batch run (e.g. 20 amines at every engine) extracts descriptors once, writes a
JSON bundle, and the demo loads it so the beta serves a rich, real descriptor set
with no live compute. One calculation record per (molecule, engine).

Bundle shape::

    {"molecules": [
       {"canonical_smiles": "CCN", "inchikey": "...", "tags": ["amines"],
        "engine": "gaussian", "energy_h": -135.2,
        "descriptors": [{"name","scope","atom_index","atom_label","value","units"}, ...],
        "conformers": [{"energy_h": .., "xyz": ".."}]},
       ...]}
"""
from __future__ import annotations

import json
from typing import Optional


def seed_services_from_bundle(services, path: str) -> int:
    """Load a bundle file into ``services`` as done calculations. Returns count."""
    with open(path) as f:
        data = json.load(f)
    return seed_services_from_data(services, data)


def seed_services_from_data(services, data: dict) -> int:
    """Load a bundle into ``services``. Each molecule is one calculation, unless it
    carries a ``calcs`` list (one entry per engine) -- then every engine becomes its
    own completed calculation on the same molecule (the multi-engine benchmark set)."""
    loaded = 0
    for mol in data.get("molecules", []):
        row = services.add_molecule({"canonical_smiles": mol["canonical_smiles"],
                                     "inchikey": mol.get("inchikey"),
                                     "tags": mol.get("tags", [])})
        calcs = mol.get("calcs")
        if calcs:
            for c in calcs:
                services.add_completed_calc(
                    row["inchikey"], c.get("engine", "gaussian"),
                    descriptors=c.get("descriptors", []), conformers=c.get("conformers", []),
                    energy_h=c.get("energy_h"), workflow=c.get("workflow", "linked"),
                    rmsd_vs_dft=c.get("rmsd_vs_dft"), level_of_theory=c.get("level_of_theory"),
                    conformer_source=c.get("conformer_source"), mlip_model=c.get("mlip_model"))
        else:
            services.add_completed_calc(
                row["inchikey"], mol.get("engine", "gaussian"),
                descriptors=mol.get("descriptors", []), conformers=mol.get("conformers", []),
                energy_h=mol.get("energy_h"), workflow=mol.get("workflow", "linked"))
        loaded += 1
    return loaded


def write_bundle(molecules: list, path: str, meta: Optional[dict] = None) -> None:
    with open(path, "w") as f:
        json.dump({"meta": meta or {}, "molecules": molecules}, f)
