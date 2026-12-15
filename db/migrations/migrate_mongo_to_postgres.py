#!/usr/bin/env python3
"""Migrate legacy Auto-QChem MongoDB -> Auto-QChem+ (Postgres + S3).

SKELETON. The field mappings marked `# VERIFY` are inferred from db_functions.py
and MUST be checked against a real mongo_profile.json before a full run.

Strategy (safe, stageable -- NOT a flag day):
  Phase A : offload blobs (logs, geometries) to S3, keep Mongo running.
            This alone fixes the 16MB truncation and enables .xyz downloads.
  Phase B : dual-write to Postgres, backfill, then cut the read path over.

This script does Phase B backfill for one collection pass. It is idempotent:
re-running upserts by natural key (inchikey / config_hash / conf_index).
"""
import argparse
import hashlib
import json


def config_hash(method: dict) -> str:
    """Deterministic hash of a level-of-theory config -> method dedup key."""
    payload = json.dumps(method, sort_keys=True, default=str).encode()
    return hashlib.sha256(payload).hexdigest()


def map_metadata_to_method(metadata: dict) -> dict:
    """Legacy metadata.gaussian_config -> method row.  # VERIFY against profile."""
    cfg = (metadata or {}).get("gaussian_config", {})
    method = {
        "kind": "dft",                                  # legacy DB is all Gaussian DFT
        "engine": "gaussian",
        "engine_version": metadata.get("gaussian_version"),   # VERIFY key exists
        "functional": cfg.get("theory"),                # VERIFY: 'theory' in query_result screenshots
        "basis_light": cfg.get("light_basis_set"),
        "basis_heavy": cfg.get("heavy_basis_set"),
        "solvent": cfg.get("solvent"),
        "params": {k: v for k, v in cfg.items()
                   if k not in ("theory","light_basis_set","heavy_basis_set","solvent")},
    }
    method["config_hash"] = config_hash(method)
    return method


def migrate(mongo_uri, pg_dsn, s3_bucket, limit=None, dry_run=True):
    import psycopg  # psycopg3
    from pymongo import MongoClient

    src = MongoClient(mongo_uri, serverSelectionTimeoutMS=8000)["autoqchem"]
    # boto3 client only if not dry-run
    s3 = None
    if not dry_run:
        import boto3
        s3 = boto3.client("s3")
        pg = psycopg.connect(pg_dsn)

    cur_mol = src["molecules"].find()
    if limit: cur_mol = cur_mol.limit(limit)

    n = 0
    for mol in cur_mol:
        n += 1
        method = map_metadata_to_method(mol.get("metadata", {}))
        # molecule row
        mol_row = {
            "inchikey": mol["inchikey"], "inchi": mol["inchi"],
            "canonical_smiles": mol["can"],                  # legacy field 'can'  # VERIFY
            "charge": sum(mol.get("charges", [0])),
        }
        # conformers + their descriptors live in qchem_descriptors keyed by molecule_id
        confs = list(src["qchem_descriptors"].find({"molecule_id": mol["_id"]}))
        logs  = list(src["log_files"].find({"molecule_id": mol["_id"]}))

        if dry_run:
            if n <= 3:
                print(f"[dry] {mol_row['inchikey']}  method={method['functional']}/{method['basis_light']}  "
                      f"conformers={len(confs)} logs={len(logs)}")
            continue

        # --- Phase A: blob offload ---
        # for each conformer: write .xyz + log to S3, keep the key
        #   s3.put_object(Bucket=s3_bucket, Key=f"logs/{inchikey}/{conf_index}.log", Body=log)
        #   s3.put_object(Bucket=s3_bucket, Key=f"xyz/{inchikey}/{conf_index}.xyz",  Body=xyz)
        # --- Phase B: upsert into Postgres (molecule -> method -> calculation -> conformer -> descriptor)
        # ... transactional upserts by natural key (omitted in skeleton) ...
        pass

    print(f"scanned {n} molecules ({'DRY RUN — no writes' if dry_run else 'written'})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mongo-uri", required=True)
    ap.add_argument("--pg-dsn", default="")
    ap.add_argument("--s3-bucket", default="")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--execute", action="store_true", help="turn OFF dry-run and actually write")
    args = ap.parse_args()
    migrate(args.mongo_uri, args.pg_dsn, args.s3_bucket,
            limit=args.limit, dry_run=not args.execute)
