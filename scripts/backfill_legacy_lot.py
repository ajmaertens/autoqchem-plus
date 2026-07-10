"""Backfill level_of_theory + conformer_source for the legacy 58k corpus.

The Mongo→RDS import (import_legacy.py) never parsed each molecule's
``metadata.gaussian_config``, so every legacy calc has a NULL level_of_theory
(and conformer_source). This reads the config from Mongo (READ-ONLY), builds a
conventional level-of-theory string per molecule, and UPDATEs the matching RDS
calculation rows by inchikey.

  set -a; . ./.env.legacy; set +a                 # AUTOQCHEM_DB_USER/PASSWORD
  python scripts/backfill_legacy_lot.py --url <postgres-dsn> [--dry-run]

Mongo access needs the owner IP on the autoqchem.org SG (27017). Idempotent.
"""
import argparse
import os

import pymongo
from sqlalchemy import create_engine, text

# shared with import_legacy.py so a future re-import produces identical strings
from autoqchem_plus.persistence.legacy_mongo import (
    level_of_theory_from_config as level_of_theory)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True, help="Postgres DSN of the corpus to backfill")
    ap.add_argument("--dry-run", action="store_true", help="report only, no writes")
    ap.add_argument("--batch", type=int, default=1000)
    args = ap.parse_args()

    cli = pymongo.MongoClient("autoqchem.org", port=27017,
                              username=os.environ["AUTOQCHEM_DB_USER"],
                              password=os.environ["AUTOQCHEM_DB_PASSWORD"],
                              serverSelectionTimeoutMS=20000)
    mdb = cli["autoqchem"]

    eng = create_engine(args.url)
    with eng.connect() as c:
        ik2id = {ik: mid for ik, mid in c.execute(
            text("select inchikey, id from molecule")).fetchall()}
    print(f"RDS molecules: {len(ik2id):,}")

    by_mid = {}           # molecule_id -> {mid, lot, conf}  (dedupe Mongo inchikey dups)
    seen = matched = 0
    for m in mdb["molecules"].find(
            {}, {"inchikey": 1, "metadata.gaussian_config": 1, "metadata.conformer_engine": 1}):
        seen += 1
        ik = m.get("inchikey")
        mid = ik2id.get(ik)
        if mid is None:
            continue
        md = m.get("metadata") or {}
        gc = md.get("gaussian_config")
        if not gc:
            continue
        by_mid[mid] = {"mid": mid, "lot": level_of_theory(gc),
                       "conf": md.get("conformer_engine")}
        matched += 1
    updates = list(by_mid.values())
    print(f"Mongo molecules scanned: {seen:,} | matched: {matched:,} | "
          f"distinct RDS molecules: {len(updates):,}")
    if args.dry_run:
        from collections import Counter
        by_lot = Counter(u["lot"] for u in updates)
        print("distinct levels of theory:", len(by_lot))
        for lot, n in by_lot.most_common(12):
            print(f"  {n:6d}  {lot}")
        return

    upd = text("UPDATE calculation SET level_of_theory=:lot, conformer_source=:conf "
               "WHERE molecule_id=:mid")
    written = 0
    with eng.begin() as c:
        for i in range(0, len(updates), args.batch):
            chunk = updates[i:i + args.batch]
            c.execute(upd, chunk)
            written += len(chunk)
            print(f"  updated {written:,}/{len(updates):,}", flush=True)
    print(f"DONE: backfilled {written:,} calcs")


if __name__ == "__main__":
    main()
