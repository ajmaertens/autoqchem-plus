# Auto-QChem+

A ground-up modernization of [Auto-QChem](https://github.com/doyle-lab-ucla/auto-qchem)
(Auto-QChem source paper: *React. Chem. Eng.*, vol. 7, issue 6, p. 1276 —
[pubs.rsc.org/re/article/7/6/1276](https://pubs.rsc.org/re/article/7/6/1276);
lead author A. Żurański per the repository metadata. Full citation details to be
confirmed against the publisher record).

Goals: scale to ~1M molecules, DFT-ground-truth with a benchmarkable MLIP-primary
track, learned representations + a full property-prediction model, hybrid compute
(HPC / local / GPU / cloud), and a public open-access API + web app.

The design rationale lives in [`docs/`](docs/).

## We are starting from the database layer

Per project decision, the **most fundamental change is where the data lives** — that
comes before any compute, UI, or analytics work. This repo currently contains that
foundation only.

### Decision record: the storage fork

**Chosen (default): tiered Postgres + S3.**

| | Postgres + S3 *(chosen)* | Managed document DB *(fallback)* |
|---|---|---|
| Hot/queryable | Postgres (RDS) w/ RDKit cartridge | MongoDB Atlas / DocumentDB |
| Blobs (logs, .xyz) | S3, content-addressed | S3, content-addressed |
| Joins for feature matrices / property-model training | native, fast | app-side, slower |
| Provenance & method versioning | first-class relational | JSON convention |
| Migration risk | schema change, but stageable | lower (API-compatible-ish) |

Rationale: the workload is analytical (assemble feature matrices across tags, join
descriptors to a *versioned* method, build training sets for the property model), which
relational + columnar export serves better than document scans. **This is a reversible
default** — the schema is documented so it can be re-pointed at a managed document DB if
you'd rather. Say the word and I'll produce the Atlas/DocumentDB variant instead.

### Why the current setup doesn't scale as-is
- Single MongoDB on an EC2 volume → single point of failure for a public service.
- Gaussian logs routinely exceed Mongo's **16 MB per-document limit**; the legacy
  `db_upload_conformation` catches `DocumentTooLarge` and only warns — so **some logs
  are silently not stored today**. Blob-offload to S3 fixes this on day one.
- DB **write credentials are committed in the public repo** (`config.yml`,
  `helper_classes.py`). Rotate before going public; see schema roles.

## Layout
```
db/schema/       001_core_schema.sql      target Postgres schema (versioned `method` at its core)
                 002_benchmark_views.sql  DFT-vs-MLIP benchmark joins
db/profiling/    profile_mongo.py         read-only profiler (live or mongodump) -> mongo_profile.json
db/migrations/   migrate_mongo_to_postgres.py   staged Mongo->PG+S3 migration (dry-run default)
docs/            design reports + architecture diagram
src/autoqchem_plus/   (empty for now — engines/executors/featurizer land after the DB)
```

## Next steps (blocked on inputs)
1. **Schema sample** — run `db/profiling/profile_mongo.py` against a read-only connection
   or a `mongodump` of ~100 molecules, commit the resulting `mongo_profile.json`. The
   fields marked `# VERIFY` in the migration script get confirmed against it.
2. Confirm the storage fork (Postgres+S3 vs managed Mongo).
3. Then: finalize DDL → run migration Phase A (blob offload) → Phase B (backfill).

> **Status:** schema DDL validates (syntax-checked with sqlglot); migration + profiler
> are runnable skeletons. Field mappings are inferred from `db_functions.py` and await a
> real schema sample. Nothing here has been run against a live database.
