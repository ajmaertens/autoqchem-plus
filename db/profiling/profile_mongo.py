#!/usr/bin/env python3
"""Profile the legacy Auto-QChem MongoDB so the new schema is designed against
reality, not inference.

Works two ways:
  (a) live, read-only:   python profile_mongo.py --uri mongodb://<ro_user>:<pw>@autoqchem.org:27017
  (b) offline dump:      mongodump --db autoqchem --limit 100 ... ; then
                         python profile_mongo.py --bson-dir ./aq_sample/autoqchem

Emits a JSON report: collection sizes, field presence/types, document-size
distribution (to see how many logs blow past Mongo's 16MB limit), descriptor
key naming, and the actual shape of metadata.gaussian_config.

Read-only by design: it never writes to the source DB.
"""
import argparse
import json
import statistics
from collections import Counter, defaultdict


def _typename(v):
    import bson
    if isinstance(v, bool): return "bool"
    if isinstance(v, int): return "int"
    if isinstance(v, float): return "float"
    if isinstance(v, str): return "str"
    if isinstance(v, list): return "list"
    if isinstance(v, dict): return "dict"
    if isinstance(v, bson.ObjectId): return "ObjectId"
    return type(v).__name__


def profile_docs(docs, sample_paths_from="metadata"):
    field_types = defaultdict(Counter)
    sizes = []
    nested_config = Counter()
    import bson
    for d in docs:
        sizes.append(len(bson.BSON.encode(d)))
        for k, v in d.items():
            field_types[k][_typename(v)] += 1
        cfg = d.get("metadata", {}).get("gaussian_config") if isinstance(d.get("metadata"), dict) else None
        if isinstance(cfg, dict):
            for ck in cfg: nested_config[ck] += 1
    return {
        "n_docs": len(docs),
        "size_bytes": {
            "min": min(sizes) if sizes else 0,
            "median": int(statistics.median(sizes)) if sizes else 0,
            "max": max(sizes) if sizes else 0,
            "over_16MB": sum(s > 16*1024*1024 for s in sizes),
        },
        "field_types": {k: dict(v) for k, v in field_types.items()},
        "gaussian_config_keys": dict(nested_config),
    }


def from_live(uri, db_name="autoqchem", per_coll=200):
    from pymongo import MongoClient
    cli = MongoClient(uri, serverSelectionTimeoutMS=8000, read_preference=__import__("pymongo").ReadPreference.SECONDARY_PREFERRED)
    db = cli[db_name]
    report = {"source": "live", "collections": {}}
    for coll in db.list_collection_names():
        n = db[coll].estimated_document_count()
        docs = list(db[coll].find().limit(per_coll))
        report["collections"][coll] = {"estimated_total": n, **profile_docs(docs)}
    return report


def from_bson_dir(path):
    import glob
    import os

    import bson
    report = {"source": "bson_dump", "collections": {}}
    for f in glob.glob(os.path.join(path, "*.bson")):
        coll = os.path.splitext(os.path.basename(f))[0]
        with open(f, "rb") as fh:
            docs = list(bson.decode_file_iter(fh))
        report["collections"][coll] = {"estimated_total": len(docs), **profile_docs(docs)}
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--uri")
    ap.add_argument("--bson-dir")
    ap.add_argument("--out", default="mongo_profile.json")
    args = ap.parse_args()
    if args.bson_dir:
        rep = from_bson_dir(args.bson_dir)
    elif args.uri:
        rep = from_live(args.uri)
    else:
        ap.error("provide --uri or --bson-dir")
    with open(args.out, "w") as fh:
        json.dump(rep, fh, indent=2, default=str)
    print(f"wrote {args.out}")
    for c, info in rep["collections"].items():
        print(f"  {c}: total~{info['estimated_total']:,}  "
              f"median={info['size_bytes']['median']}B  "
              f"max={info['size_bytes']['max']}B  over16MB={info['size_bytes']['over_16MB']}")
