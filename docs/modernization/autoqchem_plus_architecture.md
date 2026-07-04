# Auto-QChem+ — Target Architecture (informed by your six answers)

This locks the design decisions from the modernization report against your answers:

| # | Your answer | Consequence for the design |
|---|---|---|
| 1 | MongoDB on an EC2 volume | Storage is the first bottleneck; split hot data from blobs, decide managed vs. self-hosted |
| 2 | Scale to **~1M molecules** | ≈5–10M conformer records + logs/geometries → S3 for blobs, indexed store for descriptors |
| 3 | **DFT default, MLIP-primary as a benchmarked track** | `method` becomes a versioned first-class entity; store DFT **and** MLIP results per conformer for head-to-head benchmarking |
| 4 | **Public open access** | Auth + quotas + credential rotation are mandatory; HF dataset mirror for distribution |
| 5 | **Hybrid** (Hoffman2 / user HPC / local MLIP / GPU) | Pluggable executor layer; scheduler is not assumed to exist |
| 6 | **Full property-prediction model** | Training pipeline + model registry + hosted inference; DB is the feature store |

---

## 1. Immediate actions (do before anything else)

Because the service is going **public**, the security debt is now a live risk:

1. **Rotate the exposed MongoDB credentials.** User `acqWriter` + plaintext password are in the public repo (`config.yml` *and* `helper_classes.py`). Rotate now, move to AWS Secrets Manager / SSM Parameter Store, and inject via env at runtime. Split roles: a **read-only** user for the public query path, a **write** user only for the ingestion service.
2. **Lock down the EC2 security group.** Mongo's port (27017) should not be world-open. Public read traffic goes through the API, never straight to Mongo.
3. Remove the hard-coded `/home/ubuntu/...jmolcolors.csv` path (`layouts.py`) — package the asset.

---

## 2. Storage — from single Mongo to a tiered store that scales to 1M

### The problem at 1M
1M molecules × ~5–10 conformers ≈ **5–10M conformer records**, each carrying global + atomic descriptors, plus a **Gaussian log** (often multi-MB — you already hit Mongo's **16 MB per-document limit**, which the code silently swallows with a `DocumentTooLarge` warning, meaning some logs are *not being stored today*). A single-instance Mongo-on-EC2-volume will strain on storage, backup, and query throughput, and it's a single point of failure for a public service.

### Recommended target: **tiered storage**
```
Hot, queryable      → Postgres (RDS)          molecules, methods(versioned), conformers,
                                              descriptors, properties, provenance
Bulk blobs          → S3 (content-addressed)  raw logs, .xyz/.sdf geometries, cube files
                                              (hash-keyed → automatic dedup, cheap, unlimited)
Substructure search → RDKit Postgres cartridge SMARTS/similarity in-DB (replaces Mongo scans)
Open distribution   → HuggingFace Dataset      Parquet shards + dataset card, versioned, DOI-able
```

**Why Postgres over staying on Mongo for the hot layer:** your query patterns are analytical — build a feature matrix across a tag, join descriptors to method version, filter by level of theory, assemble training sets for the property model. Those are joins and aggregations, which relational engines and columnar export (Parquet) serve far better than document scans, and they give you real provenance and schema versioning. The RDKit cartridge keeps SMARTS/similarity search in the same engine.

**Migration is low-risk and stageable** — it does not require a flag day:
- **Phase A (do first, keep Mongo):** offload logs + geometries to S3 immediately. This alone fixes the 16 MB truncation, shrinks Mongo ~10–50×, and makes `.xyz` downloads (your wishlist item) trivial — they're just S3 objects.
- **Phase B:** stand up Postgres, dual-write, backfill, cut the read path over, retire Mongo writes.

**If you'd rather not migrate the query engine:** the fallback is to keep a document DB but move to a **managed** one (MongoDB Atlas, or AWS DocumentDB — *note DocumentDB is Mongo-API-compatible but not 100%; validate aggregation/`$`-operator coverage against `db_functions.py` before committing*), re-schema with references instead of loose tag docs, versioned method entities, and S3 blob offload. You still get scale + backups + the credential fix; you give up cheap joins for the property-model feature assembly.

> To design the schema and a safe migration against reality, a **read-only sample of the current Mongo schema** helps a lot — a `mongodump` of ~100 molecules with their conformers/tags, or read-only access. I will **not** touch the AWS console link you sent; if you want me working against the live DB, grant a scoped read-only path/credential and I'll profile it. Otherwise I'll design against the schema I inferred from `db_functions.py`.

### Data model sketch (relational target)
```
molecule(id, inchikey UNIQUE, inchi, canonical_smiles, formula, charge, mult, created_at)
method(id, kind[dft|mlip|xtb|semiempirical], engine, engine_version, functional,
       basis_light, basis_heavy, solvent, params_jsonb, hash)   -- versioned, first-class
calculation(id, molecule_id, method_id, workflow[equilibrium|ts|singlepoint],
            status, provenance_jsonb, submitted_by, created_at)
conformer(id, calculation_id, conf_index, energy, boltzmann_weight,
          geometry_s3_key, log_s3_key)
descriptor(conformer_id, name, value, scope[global|atomic], atom_index NULL)  -- long/tidy
property(molecule_id, name, value, source[dft|mlip|experimental|predicted],
         method_id, uncertainty NULL)
tag(id, name, description); molecule_tag(molecule_id, tag_id)   -- proper many-to-many
```
`method` as a versioned entity is what makes answer #3 work: the **same** molecule/conformer can carry a DFT calculation *and* an MLIP calculation, and benchmarking is a join on `molecule_id` across two `method_id`s.

---

## 3. Compute — one abstraction, many backends (answer #5)

Replace the laptop-SSH + local-pickle model with an **executor interface** the rest of the system codes against:

```
Executor (abstract): submit(job) → handle ; poll(handle) → status ; fetch(handle) → results
  ├─ SGEExecutor          Hoffman2 (UCLA, SGE/UGE) — live-validated over SSH
  ├─ SlurmRemoteExecutor  any user SLURM cluster (stage → sbatch → squeue/sacct → fetch)
  ├─ LocalExecutor        run here / on a workstation (great for MLIP, no scheduler needed)
  ├─ GPUExecutor          MLIP inference/opt on a GPU box or endpoint
  └─ AWSBatchExecutor     burst DFT/MLIP to cloud when no HPC is available
```

- **Job state moves server-side** (a `calculation.status` + a jobs table in Postgres), so restarts are durable, multi-user, and machine-independent — fixing the "job restart utils" pain. Restart logic becomes a **failure taxonomy** (SCF non-convergence → tighten/retry; geometry blow-up → re-seed conformer; walltime → checkpoint-resume; node death → resubmit as-is) instead of one blunt "resubmit from last geometry, cap at 3."
- **GPU accommodation:** MLIP tasks (UMA/AIMNet2/Orb, xTB) route to `GPUExecutor`/`LocalExecutor` and **need no HPC at all** — this is the path for users without a cluster. Large-scale DFT still goes to SLURM or AWS Batch.
- A light **workflow engine** (Prefect or Covalent; AiiDA if you want built-in provenance tracking) can sit above the executors for idempotent retries and DAGs — optional, addable in a later phase.

---

## 4. Featurization & the DFT-vs-MLIP benchmark track (answer #3)

**Default path stays DFT-truth.** Add the MLIP-primary path as a parallel, measured track — not a silent replacement:

1. **Engine-agnostic descriptors** via cclib → common object → descriptor functions (decouples engine from descriptor).
2. **MLIP-primary pipeline:** CREST/ETKDG ensemble → **MLIP** geometry opt + energy ranking → descriptors from MLIP geometry + MLIP latent embedding.
3. **Benchmark harness (this is the deliverable that de-risks the MLIP bet):** for a benchmark subset, run *both* DFT and MLIP and store both (possible because `method` is versioned). Produce standing reports:
   - geometry parity (RMSD DFT-opt vs MLIP-opt), relative conformer-energy correlation,
   - descriptor-by-descriptor agreement (charges, V<sub>Bur</sub>, Sterimol, HOMO/LUMO where an MLIP surrogate exists),
   - **downstream test**: does a property model trained on MLIP features match one trained on DFT features?
   Only promote MLIP-primary to default *per descriptor family* where the benchmark clears a threshold you set.
4. **Feature analytics module** (your "+"): correlation/clustering/pruning + molecule-level UMAP/HDBSCAN, run on any exported matrix.

---

## 5. Property-prediction model (answer #6 — full model, not just embeddings)

```
DB (feature store) → training pipeline → model registry (versioned) → hosted inference API
```
- **Targets:** whatever properties you're modeling (reactivity/selectivity/yield endpoints, or physical properties). Inputs = DFT and/or MLIP descriptors + learned embedding.
- **Must-haves for a scientific tool:** train/val/test with **scaffold or time splits** (not random — avoids leakage), **uncertainty quantification** (ensembles or conformal prediction) so predictions carry error bars, and a leaderboard tracking DFT-feature vs MLIP-feature model performance (closes the loop with §4).
- **Model versioning** tied to the `method` versions and dataset snapshot used, so every prediction is reproducible.
- **Hosting:** model + inference on **HuggingFace** (Model card + Inference Endpoint or a Gradio Space); "predict property for this SMILES" becomes a hosted open API.

---

## 6. Web front-end — public, API-first (answers #4 + #5)

- **Backend:** **FastAPI** REST/GraphQL over Postgres+S3 — one interface for the web UI, a Python client, and agentic pipelines. Public **read** open; **submit/write** behind auth + quotas.
- **Frontend:** React/Next.js SPA; 3D via **Mol\***; interactive feature-correlation/UMAP views; on-the-fly `.xyz`/SDF/CSV export.
- **New vs. today's Dash app:** launch calculations from the browser (pick engine: DFT / MLIP / xTB), live job monitoring across executors, projects/folders with sharing, and a property-prediction "predict" panel.
- **Deploy:** containerized on AWS (ECS/Fargate) for the full app + an HF Space for the open demo.

---

## 7. Revised phasing

| Phase | Focus | Deliverables | Status |
|---|---|---|---|
| **0. Secure** | public-readiness | creds → env; SG locked; (rotation deferred: retire-don't-rotate) | ✅ done (rotation deferred by decision) |
| **1. Storage tiering** | scale to 1M | Postgres/SQLite schema + content-addressed blobs (FS/S3); migration + read-only Mongo importer | ✅ built (app durable-optional; live import validated) |
| **2. Executors** | hybrid compute | Executor interface; **Local + SGE (Hoffman2, live)**; durable job state + failure-taxonomy restarts | ✅ done (GPU/AWS-Batch backends still open) |
| **3. Featurization** | engine-agnostic + MLIP track | cclib + `gaussian_log`/`orca_log` extractors; **xTB/ORCA/Gaussian/CREST** (live, chained opt→freq→SP→TD-DFT→NMR) + **MLIP UMA/eSEN/MACE**; morféus geometric | ✅ done — **full descriptor parity** with auto-qchem + Get_Properties (see `descriptor_coverage.md`); learned embeddings still open |
| **4. Benchmark** | de-risk MLIP | DFT-vs-MLIP parity harness; **feature-analytics module** | ✅ done |
| **5. Property model** | answer #6 | training pipeline, uncertainty, model registry, DFT-vs-MLIP downstream test | ✅ done (HF inference endpoint still open) |
| **6. Web** | public UX | **FastAPI + React/Mol\***; browser submission; **auth + projects/folders**; deploy path (Docker/HF Space) | ✅ done (HF dataset publish still open) |

> **Delivery (2026-07):** all seven phases are built as a tested vertical slice
> (158 tests). Beyond the initial slice: chained DFT featurization (opt→freq→SP→
> TD-DFT→NMR) on Gaussian **and** ORCA with dedicated log parsers, full descriptor
> parity (`descriptor_coverage.md`), clustering depth (UMAP 2–10D silhouette sweep,
> dendrogram, medoids), MCS common-substructure feature folding, robust property
> prediction + custom targets, a hardened SGE executor (SSH multiplexing / batched
> polling / retries), and a standing **50-amine** rich-descriptor dataset. Real
> cluster (Hoffman2), real MLIP (UMA/eSEN/MACE), and a read-only legacy-Mongo import
> were validated end-to-end.
>
> **Done since:**
> 1. ✅ **Conformer ensembles** — RDKit conformers, QM per conformer, Boltzmann-averaged descriptors.
> 2. ✅ **Persist the running app by default** (SQLite dev / Postgres prod) — hydrates its full
>    working set from the store on boot; the prerequisite for the "scale to 1M" goal + multi-user.
> 3. ✅ **Production SlurmExecutor** — `remote.SlurmRemoteExecutor` stages the workdir, `sbatch`-submits,
>    polls `squeue`/`sacct`, and fetches results over the hardened SSH transport (SGE + SLURM both live).
> 4. ✅ **Public deploy** — hardened `Dockerfile` (non-root, writable data dir, healthcheck) for an HF
>    Docker Space (offline demo) + `docker-compose.yml` for the full app on durable Postgres.
>
> **Next:** HF **dataset/model hosting** (publish the descriptor corpus + a hosted predictor) once a
> real dataset is assembled — the one remaining production item.
>
> **Explicitly out of scope:** transition-state and multi-molecule/reaction workflows.
> **Optional / at-scale:** GPU/AWS-Batch executors, learned embeddings, NMR J-couplings.

---

## 8. What I can prototype next (pick one)

- **Postgres schema DDL + migration script** from the inferred Mongo schema (better if you share a `mongodump` sample).
- **Executor interface** with working `LocalExecutor`, `SGEExecutor`, and `SlurmRemoteExecutor` backends.
- **DFT-vs-MLIP benchmark harness** skeleton (given a handful of molecules, run xTB/an MLIP locally and compare to stored DFT).
- **Feature-analytics module** run against a real exported descriptor `.xlsx` from your current app.
- **FastAPI + React** skeleton exposing query/submit/predict endpoints.

*All tool/library capability statements here are general engineering/comp-chem knowledge as of my training cutoff, not retrieved sources; where a specific version limit matters (e.g. DocumentDB compatibility, MLIP accuracy on your chemistry) I've flagged it for verification before you commit.*
