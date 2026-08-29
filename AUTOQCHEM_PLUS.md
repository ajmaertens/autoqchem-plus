# Auto-QChem+

A ground-up modernization of [Auto-QChem](https://github.com/doyle-lab-ucla/auto-qchem)
(Żurański et al., *React. Chem. Eng.* **2022**, 7, 1276) — from a Gaussian-only,
single-MongoDB, Dash-1.x descriptor factory into an **engine-agnostic DFT + MLIP
platform** with a modern web app.

**Goals (all now implemented as a tested vertical slice):** scale toward ~1M
molecules, DFT ground-truth with a benchmarkable **MLIP-primary** track, built-in
feature analytics + a property-prediction model with uncertainty, hybrid compute
(HPC / local / GPU), and a public, API-first web app.

The design rationale lives in [`docs/modernization/`](docs/modernization/).

---

## What's built

| Layer | Module | Highlights |
|---|---|---|
| **Storage** | `db/schema`, `persistence/` | Versioned-`method` schema; SQLAlchemy store (SQLite → Postgres) + content-addressed blobs (FS → S3); read-only legacy-Mongo importer + a standing-dataset **bundle loader** |
| **Compute** | `execute/` | One `Executor` interface (`submit`→`poll`→`result`); **Local** + **SGE** (Hoffman2, live), **hardened for flaky clusters** (SSH connection multiplexing, batched `poll_many`, retries); durable job state + failure-taxonomy restarts |
| **Engines** | `engines/` | **xTB, ORCA, Gaussian, CREST** (live) + **MLIP** (UMA / eSEN / MACE). Gaussian & ORCA run a **chained `opt→freq→SP→TD-DFT→NMR`** job for the maximum descriptor set; per-calc functional / basis / solvation / MLIP-model options |
| **Featurization** | `featurize/` | **Full descriptor coverage** ([`docs/descriptor_coverage.md`](docs/descriptor_coverage.md)) — electronic, thermochemistry, TD-DFT, NMR shielding + anisotropy, Mulliken/Löwdin/APT/NBO(+decomposition)/Hirshfeld/CM5/CHelpG charges, polarizability (via **cclib** + `gaussian_log`/`orca_log` parsers) + **morféus** geometric (Sterimol/buried Sterimol, %V_bur + scan, SASA, pyramidalization) + on-demand distance/angle/dihedral/plane-angle |
| **Benchmark** | `benchmark/` | DFT-vs-MLIP parity harness (geometry / energy / descriptor agreement + a promotion gate) |
| **Property model** | `model/` | Scaffold/random split + **k-fold CV**, parity, bootstrap-ensemble **uncertainty** (robust to p≫n via feature pruning + clipping), **custom target values** (e.g. yield), versioned registry |
| **Analytics** | `analytics/` | Correlation, **pruning with reasons**, **MCS common-substructure → aligned per-core-atom features**, **UMAP clustering** (2–10D silhouette sweep) + dendrogram + medoids |
| **API + Web** | `api/` | **FastAPI** + a **React + Mol\*** SPA (HoukMol render): submit/monitor calcs, 2D/3D structures, descriptor tables + CSV export, dataset browser, feature-analytics, property prediction, **auth + projects/folders** |
| **Ops** | `pyproject.toml`, `Dockerfile`, `.github/`, `deploy/` | pip-installable, CI, container + HuggingFace-Space deploy path |

**Analysis and Predict are parked** behind `AQP_FEATURES=analysis,predict` (off by
default) while their scientific details are reviewed — the public app is a calculation
manager + dataset viewer. The code stays on `main` and stays under test; when the flag is
off their pages are absent from the nav and their endpoints 404 and vanish from `/docs`.

**232 tests**, all passing, none requiring live infrastructure (real cluster/MLIP/DB
runs were validated separately and documented). A precomputed **100 carboxylic acid**
dataset (full DFT descriptors across several workflows) ships as
`samples/carboxylic_acids.json` and seeds the offline demo by default.

---

## Quick start

```bash
pip install -e ".[web,geom,db,export,test]"     # core + FastAPI + morféus + persistence
pytest -q                                        # 228 tests

# self-contained demo (no cluster) on the bundled 100-acid rich-descriptor dataset:
AQP_DEMO_OFFLINE=1 python -m uvicorn autoqchem_plus.api.demo:app --port 8000
```

The demo modes (see `.claude/launch.json`):
- **`aqp-demo-offline`** — self-contained; seeds the bundled carboxylic-acid dataset
  (real data for clustering/prediction/substructure), or 20 RDKit-descriptor molecules
  if the bundle is unavailable
- **`aqp-demo-acids`** — the same, with `AQP_DEMO_DATASET` pointed at the bundle explicitly
- **`aqp-demo`** — real compute on Hoffman2 (needs SSH + the MLIP venv; see below)
- **`aqp-demo-legacy`** — imports a tag from the legacy autoqchem.org Mongo (read-only)

Point `AQP_DEMO_DATASET` at a different bundle to seed your own. Note that an unreadable
path falls back to the lightweight RDKit seed rather than failing.

### Real QM/MLIP compute
- **DFT / semiempirical** (xTB, ORCA, Gaussian, CREST) run on a SLURM/**SGE** cluster
  via `SGEExecutor` over SSH. Validated on Hoffman2; per-engine setup notes live in
  `engines/README.md` (ORCA full-path, Gaussian `GAUSS_EXEDIR`, CREST personal build).
- **MLIP** (UMA / eSEN / MACE) run locally/GPU. fairchem needs numpy≥2 which conflicts
  with the base env, so they run in a **dedicated venv** the engine invokes as a
  subprocess — see `engines/README.md`:
  ```bash
  python -m venv ~/mlipenv && ~/mlipenv/bin/pip install fairchem-core mace-torch ase
  export AQP_MLIP_PYTHON=~/mlipenv/bin/python  AQP_NNP_DIR=/path/to/checkpoints
  ```

### Legacy dataset import (read-only)
`persistence/LegacyMongoImporter` reads the live autoqchem.org Mongo (58k molecules,
131 tags) and loads a tag into the app so the real corpus is browsable in the new UI.
Credentials go in a **gitignored** `.env.legacy`; the importer never writes to Mongo.

---

## Security note
The legacy MongoDB write credentials are still public in the upstream repo. They are
**not** committed here (moved to env vars), the DB's security group is locked to a
single IP, and the plan is **retire-don't-rotate**: stand up the new stack with fresh
secrets and decommission the old Mongo at cutover. See
[`docs/modernization/autoqchem_plus_architecture.md`](docs/modernization/autoqchem_plus_architecture.md) §1.

## Deploy
`Dockerfile` builds the app running the offline demo on :7860 (a public HuggingFace
Docker Space works out of the box — non-root, writable data dir, `/health` check).
`docker-compose.yml` brings up the full app on durable **Postgres**. See
[`deploy/DEPLOY.md`](deploy/DEPLOY.md).
