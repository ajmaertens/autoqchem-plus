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
| **Storage** | `db/schema`, `persistence/` | Versioned-`method` Postgres schema; SQLAlchemy store (SQLite dev → Postgres prod) + content-addressed blobs (FS → S3) |
| **Compute** | `execute/` | One `Executor` interface (`submit`→`poll`→`result`); **Local**, **SGE** (UCLA Hoffman2, validated live), durable job state, failure-taxonomy restarts |
| **Engines** | `engines/` | Strategy plug-ins: **xTB, ORCA, Gaussian, CREST** (all validated live on Hoffman2) + **MLIP** (UMA / eSEN / MACE via an isolated venv) |
| **Featurization** | `featurize/` | Engine-agnostic **cclib** descriptor extraction + **morféus** geometric descriptors (Sterimol, %V_bur) |
| **Benchmark** | `benchmark/` | DFT-vs-MLIP parity harness (geometry / energy / descriptor agreement + a promotion gate) |
| **Property model** | `model/` | Scaffold-split training, **uncertainty** (bootstrap ensemble), versioned registry, DFT-vs-MLIP downstream test |
| **Analytics** | `analytics/` | Correlation, pruning, mutual-info importance, molecule clustering + 2D diversity embedding |
| **API + Web** | `api/` | **FastAPI** + a **React + Mol\*** SPA: submit/monitor calcs, 2D/3D structures, descriptor tables + CSV export, dataset browser, feature-analytics views, property prediction, **auth + projects/folders** |
| **Ops** | `pyproject.toml`, `Dockerfile`, `.github/`, `deploy/` | pip-installable, CI, container + HuggingFace-Space deploy path |

**~130 tests**, all passing, none requiring live infrastructure (real cluster/MLIP/DB
runs were validated separately and documented).

---

## Quick start

```bash
pip install -e ".[web,geom,db,export,test]"     # core + FastAPI + morféus + persistence
pytest -q                                        # ~130 tests

# self-contained demo (no cluster) — web UI on http://127.0.0.1:8000
AQP_DEMO_OFFLINE=1 python -m uvicorn autoqchem_plus.api.demo:app --port 8000
```

The demo has three modes (see `.claude/launch.json`):
- **`aqp-demo`** — real compute on Hoffman2 (needs SSH + the MLIP venv; see below)
- **`aqp-demo-offline`** — self-contained, seeds 20 molecules with RDKit descriptors
- **`aqp-demo-legacy`** — imports a tag from the legacy autoqchem.org Mongo (read-only)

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
Docker Space works out of the box). See [`deploy/DEPLOY.md`](deploy/DEPLOY.md).
