"""Read-only importer from the legacy autoqchem.org MongoDB into Auto-QChem+.

Reads the live legacy schema (profiled 2026-07):
  molecules(_id, can, inchi, inchikey, elements, metadata)
  tags(_id, molecule_id, tag)                         -- separate collection
  qchem_descriptors(molecule_id, weight, descriptors{global}, atom_descriptors{cols},
                    labels, transitions)              -- one doc per conformer

For each molecule it loads the representative (highest Boltzmann-weight) conformer's
global + atomic descriptors and geometry into a Services, so the corpus is
browsable in the new frontend. **Read-only** -- never writes to Mongo. Credentials
come from params or AUTOQCHEM_DB_USER/PASSWORD. Requires the ``db`` extra (pymongo).
"""
from __future__ import annotations

import os
from typing import List, Optional


class LegacyMongoImporter:
    def __init__(self, host: str = "autoqchem.org", port: int = 27017,
                 user: Optional[str] = None, password: Optional[str] = None,
                 db: str = "autoqchem", timeout_ms: int = 10000):
        import pymongo

        self._cli = pymongo.MongoClient(
            host, port=port,
            username=user or os.environ.get("AUTOQCHEM_DB_USER"),
            password=password or os.environ.get("AUTOQCHEM_DB_PASSWORD"),
            serverSelectionTimeoutMS=timeout_ms,
        )
        self.db = self._cli[db]

    def tags(self) -> List[str]:
        return sorted(self.db["tags"].distinct("tag"))

    def tag_size(self, tag: str) -> int:
        return self.db["tags"].count_documents({"tag": tag})

    # --- import ---
    @staticmethod
    def representative(confs: list) -> dict:
        return max(confs, key=lambda c: (c.get("weight") or 0.0))

    @classmethod
    def descriptor_rows(cls, conf: dict) -> list:
        """Global + atomic descriptor rows from one conformer document."""
        rows = []
        for name, val in (conf.get("descriptors") or {}).items():
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                rows.append({"name": name, "scope": "global", "atom_index": None,
                             "atom_label": None, "value": float(val), "units": ""})
        labels = conf.get("labels") or []
        ad = conf.get("atom_descriptors") or {}
        for col, series in ad.items():
            if col in ("X", "Y", "Z") or not isinstance(series, list):
                continue
            for i, v in enumerate(series):
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    rows.append({"name": col, "scope": "atomic", "atom_index": i,
                                 "atom_label": labels[i] if i < len(labels) else None,
                                 "value": float(v), "units": ""})
        return rows

    @staticmethod
    def geometry_xyz(conf: dict) -> Optional[str]:
        labels = conf.get("labels") or []
        ad = conf.get("atom_descriptors") or {}
        X, Y, Z = ad.get("X"), ad.get("Y"), ad.get("Z")
        if not (labels and X and Y and Z):
            return None
        lines = [str(len(labels)), "legacy conformer"]
        for i, lab in enumerate(labels):
            lines.append(f"{lab} {X[i]:.6f} {Y[i]:.6f} {Z[i]:.6f}")
        return "\n".join(lines) + "\n"

    # only the fields we need (skip heavy modes/mode_vectors/transitions/logs)
    _CONF_PROJECTION = {"molecule_id": 1, "weight": 1, "descriptors": 1,
                        "atom_descriptors": 1, "labels": 1}

    def import_tag(self, services, tag: str, limit: Optional[int] = None) -> int:
        """Load molecules of ``tag`` (+ descriptors + geometry). Batches the Mongo
        queries (2 per chunk, not 2/molecule) so it scales to large tags."""
        from collections import defaultdict

        q = self.db["tags"].find({"tag": tag}, {"molecule_id": 1})
        if limit:
            q = q.limit(limit)
        mol_ids = [t["molecule_id"] for t in q]
        if not mol_ids:
            return 0

        mols: dict = {}
        confs_by: dict = defaultdict(list)
        for i in range(0, len(mol_ids), 500):          # chunk $in for large tags
            chunk = mol_ids[i:i + 500]
            for m in self.db["molecules"].find({"_id": {"$in": chunk}}):
                mols[m["_id"]] = m
            for c in self.db["qchem_descriptors"].find({"molecule_id": {"$in": chunk}},
                                                       self._CONF_PROJECTION):
                confs_by[c["molecule_id"]].append(c)

        loaded = 0
        for mid in mol_ids:
            mol, confs = mols.get(mid), confs_by.get(mid)
            if mol and confs and self._load_one(services, mol, tag, self.representative(confs)):
                loaded += 1
        return loaded

    @staticmethod
    def _load_one(services, mol: dict, tag: str, rep: dict) -> bool:
        from ..engines.inputs import parse_xyz_conformers
        from ..execute import JobRecord, JobSpec, JobStatus

        rows = LegacyMongoImporter.descriptor_rows(rep)
        services.add_molecule({"canonical_smiles": mol["can"], "inchikey": mol.get("inchikey"),
                               "inchi": mol.get("inchi"), "tags": [tag]})
        services._counter += 1
        cid = f"calc-{services._counter}"
        spec = JobSpec(name=cid, command=["legacy"],
                       metadata={"inchikey": mol.get("inchikey"), "engine": "gaussian",
                                 "workflow": "legacy"})
        services._register_job(cid, JobRecord(spec=spec, status=JobStatus.DONE, executor="legacy"))
        services._descriptors[cid] = rows
        services._energy[cid] = next((r["value"] for r in rows
                                      if r["name"] in ("G", "E_scf", "E")), None)
        geom = LegacyMongoImporter.geometry_xyz(rep)
        if geom:
            import tempfile
            p = os.path.join(tempfile.mkdtemp(), "g.xyz")
            open(p, "w").write(geom)
            services._conformers[cid] = parse_xyz_conformers(p)
        else:
            services._conformers[cid] = []
        return True
