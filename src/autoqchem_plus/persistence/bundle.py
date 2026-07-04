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
    from ..execute import JobRecord, JobSpec, JobStatus

    loaded = 0
    for mol in data.get("molecules", []):
        row = services.add_molecule({"canonical_smiles": mol["canonical_smiles"],
                                     "inchikey": mol.get("inchikey"),
                                     "tags": mol.get("tags", [])})
        ik = row["inchikey"]
        services._counter += 1
        cid = f"calc-{services._counter}"
        engine = mol.get("engine", "gaussian")
        spec = JobSpec(name=cid, command=[engine],
                       metadata={"inchikey": ik, "engine": engine,
                                 "workflow": mol.get("workflow", "linked")})
        services._jobs.put(cid, JobRecord(spec=spec, status=JobStatus.DONE, executor="bundle"))
        services._descriptors[cid] = mol.get("descriptors", [])
        services._energy[cid] = mol.get("energy_h")
        services._conformers[cid] = mol.get("conformers", [])
        loaded += 1
    return loaded


def write_bundle(molecules: list, path: str, meta: Optional[dict] = None) -> None:
    with open(path, "w") as f:
        json.dump({"meta": meta or {}, "molecules": molecules}, f)
