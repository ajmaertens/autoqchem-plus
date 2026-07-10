#!/usr/bin/env python
"""Stream the legacy autoqchem.org Mongo corpus into an Auto-QChem+ SqlStore.

Read-only on Mongo. Writes every molecule's representative-conformer descriptors +
geometry straight into the store in batches (one commit / batch) -- it never holds
the corpus in RAM, so it scales to the full 58k (and the app then serves it lazily
via AQP_LAZY_CORPUS). Resumable: a checkpoint records which inchikeys are done.

  AUTOQCHEM_DB_USER=... AUTOQCHEM_DB_PASSWORD=... \
  python scripts/import_legacy.py --url sqlite:///aqp_legacy.db [--limit N] [--tag T]
"""
import argparse
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, "src")

from autoqchem_plus.persistence.legacy_mongo import (   # noqa: E402
    LegacyMongoImporter, level_of_theory_from_config)
from autoqchem_plus.persistence.store import SqlStore                     # noqa: E402

CKPT = "scripts/_legacy_import.json"
CONF_PROJECTION = {"molecule_id": 1, "weight": 1, "descriptors": 1,
                   "atom_descriptors": 1, "labels": 1}


def _formula(smiles):
    try:
        from rdkit import Chem
        from rdkit.Chem import rdMolDescriptors
        m = Chem.MolFromSmiles(smiles)
        return rdMolDescriptors.CalcMolFormula(m) if m else None
    except Exception:
        return None


def _record(mol, tags, rep):
    rows = LegacyMongoImporter.descriptor_rows(rep)
    geom = LegacyMongoImporter.geometry_xyz(rep)
    energy = next((r["value"] for r in rows if r["name"] in ("G", "E_scf", "E")), None)
    md = mol.get("metadata") or {}
    return {
        "inchikey": mol.get("inchikey"), "canonical_smiles": mol["can"],
        "inchi": mol.get("inchi"), "formula": _formula(mol["can"]),
        "tags": tags, "engine": "gaussian", "workflow": "legacy",
        "external_id": f"legacy-{mol['_id']}", "energy_h": energy,
        "level_of_theory": level_of_theory_from_config(md.get("gaussian_config")),
        "conformer_source": md.get("conformer_engine"),
        "descriptors": rows,
        "conformers": [{"energy_h": energy, "xyz": geom}] if geom else [],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="sqlite:///aqp_legacy.db")
    ap.add_argument("--batch", type=int, default=250)
    ap.add_argument("--limit", type=int, default=None, help="cap molecules (smoke test)")
    ap.add_argument("--tag", default=None, help="import a single tag only (smoke test)")
    args = ap.parse_args()

    imp = LegacyMongoImporter(timeout_ms=20000)
    store = SqlStore(args.url)
    db = imp.db

    done = set(json.load(open(CKPT)).get("done", [])) if os.path.isfile(CKPT) else set()
    print(f"target={args.url}  already-done={len(done)}", flush=True)

    # molecule_id -> [tags] (one pass over the small tags collection)
    tag_map = defaultdict(list)
    tq = {"tag": args.tag} if args.tag else {}
    for t in db["tags"].find(tq, {"molecule_id": 1, "tag": 1}):
        tag_map[t["molecule_id"]].append(t["tag"])
    mol_ids = list(tag_map.keys())
    if args.limit:
        mol_ids = mol_ids[:args.limit]
    total = len(mol_ids)
    print(f"molecules to consider: {total}", flush=True)

    batch, imported, skipped = [], 0, 0
    for i in range(0, total, 500):                     # chunked $in -- 2 queries / 500
        chunk = mol_ids[i:i + 500]
        mols = {m["_id"]: m for m in db["molecules"].find({"_id": {"$in": chunk}})}
        confs_by = defaultdict(list)
        for c in db["qchem_descriptors"].find({"molecule_id": {"$in": chunk}}, CONF_PROJECTION):
            confs_by[c["molecule_id"]].append(c)

        for mid in chunk:
            mol, confs = mols.get(mid), confs_by.get(mid)
            if not (mol and confs) or not mol.get("inchikey"):
                skipped += 1
                continue
            if mol["inchikey"] in done:
                continue
            batch.append(_record(mol, sorted(set(tag_map[mid])), imp.representative(confs)))
            done.add(mol["inchikey"])
            if len(batch) >= args.batch:
                imported += store.import_batch(batch)
                batch = []
                json.dump({"done": list(done)}, open(CKPT, "w"))
                print(f"  imported {imported}/{total}  (skipped {skipped})", flush=True)

    if batch:
        imported += store.import_batch(batch)
        json.dump({"done": list(done)}, open(CKPT, "w"))
    print(f"DONE. imported={imported}  skipped={skipped}  store={args.url}", flush=True)


if __name__ == "__main__":
    main()
