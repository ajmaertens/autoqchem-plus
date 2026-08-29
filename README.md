# Auto-QChem+

[![CI](https://github.com/ajmaertens/autoqchem-plus/actions/workflows/ci.yml/badge.svg)](https://github.com/ajmaertens/autoqchem-plus/actions/workflows/ci.yml)
[![License: GPL v3](https://img.shields.io/badge/license-GPL--3.0--or--later-blue.svg)](LICENSE.md)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

**Automated quantum-chemical featurization of molecules — an engine-agnostic DFT + MLIP
platform with a browsable descriptor database.**

Give it a SMILES string. It generates conformers, runs a quantum-chemistry job on your
cluster (xTB, ORCA, Gaussian) or a machine-learned interatomic potential locally, extracts
a few hundred electronic, thermochemical, NMR, charge and steric descriptors, and
Boltzmann-averages them into a feature matrix you can analyze, export, or train on.

**→ [Try the live app](https://amaertens-autoqchem-plus.hf.space)** — browsing, searching
and export are open to everyone; running your own calculations needs an account and your
own HPC cluster.

---

## What it does

| | |
|---|---|
| **Featurize** | SMILES → conformers → QM/MLIP job → descriptors. Gaussian and ORCA run a chained `opt → freq → SP → TD-DFT → NMR` job for the maximum descriptor set. |
| **Browse** | A searchable corpus of molecules with 2D depictions, Mol\* 3D conformers, per-atom descriptor tables, and CSV/XLSX export. |
| **Analyze** *(parked)* | Feature correlation with pruning reasons, maximum-common-substructure alignment into per-core-atom features, and a UMAP chemical-space map with clustering. |
| **Predict** *(parked)* | Ridge/bootstrap-ensemble property models with uncertainty, scaffold or random splits, k-fold CV, parity plots, and feature importance — trained on your own measured values (e.g. yield) or on a computed descriptor. |
| **Compute** | Bring your own cluster. Jobs run over SSH under *your* account on SLURM or SGE/UGE; the private key is generated server-side, encrypted, and never leaves it. |

**Analysis and Predict are parked.** The app currently ships as a calculation manager
and dataset viewer while the scientific details of those two features are reviewed. The
code is on `main` and stays under test; it is simply not exposed — their pages are absent
from the nav and their endpoints return 404 and are hidden from `/docs`. Turn them on with:

```bash
AQP_FEATURES=analysis,predict
```

`GET /health` reports which optional features are enabled, and the UI renders from that.

**Documentation** lives in [`docs/`](docs/) and is served by the app itself at **`/guide`**
([on the live app](https://amaertens-autoqchem-plus.hf.space/guide)) — getting started,
browsing and exporting descriptors, running your own calculations, and the REST API.

The guide is generated from those Markdown files; after editing them run:

```bash
python scripts/build_guide.py
```

`tests/test_guide.py` fails if the built page is stale, so a forgotten rebuild cannot ship.
Architecture and design rationale live in [`docs/modernization/`](docs/modernization/), and
[`AUTOQCHEM_PLUS.md`](AUTOQCHEM_PLUS.md) has the module-by-module breakdown.

## Quick start

```bash
pip install -e ".[web,geom,db,export,test]"
```

```bash
pytest -q
```

Run the self-contained demo — no cluster, no database, no credentials. It seeds the
bundled 100-molecule carboxylic-acid dataset with full DFT descriptors:

```bash
AQP_DEMO_OFFLINE=1 python -m uvicorn autoqchem_plus.api.demo:app --port 8000
```

Then open <http://localhost:8000>. The REST API is the same app — see `/docs` for the
OpenAPI schema.

### Running real calculations

QM engines (xTB, ORCA, Gaussian, CREST) run on a SLURM or SGE/UGE cluster over SSH.
Per-engine setup notes — ORCA's full path, Gaussian's `GAUSS_EXEDIR`, a personal CREST
build — are in [`src/autoqchem_plus/engines/README.md`](src/autoqchem_plus/engines/README.md).

MLIP engines (UMA, eSEN, MACE) run locally or on a GPU. `fairchem` requires numpy≥2, which
conflicts with the base environment, so they run in a dedicated venv invoked as a
subprocess:

```bash
python -m venv ~/mlipenv && ~/mlipenv/bin/pip install fairchem-core mace-torch ase
export AQP_MLIP_PYTHON=~/mlipenv/bin/python AQP_NNP_DIR=/path/to/checkpoints
```

## Deploy

`Dockerfile` builds the app on port 7860 and runs out of the box on a HuggingFace Docker
Space (non-root, writable data dir, `/health` check). `docker-compose.yml` brings up the
full app against durable Postgres. See [`deploy/DEPLOY.md`](deploy/DEPLOY.md).

## Relationship to the original Auto-QChem

Auto-QChem+ is a ground-up modernization of
[Auto-QChem](https://github.com/doyle-lab-ucla/auto-qchem) by the Doyle lab at UCLA — from
a Gaussian-only, single-MongoDB, Dash-1.x descriptor factory into an engine-agnostic
platform with multiple QM backends, an MLIP track, a versioned SQL schema, and an API-first
web app. The original's 58k-molecule corpus is importable read-only.

The original's `autoqchem/` package and `dash_app/` Dash UI have been removed — nothing
in this project imported them. They remain in git history at the `legacy-trees-final`
tag if you need to consult them. All current code lives under `src/autoqchem_plus/`.

If you use this work, please cite the original Auto-QChem paper:

> A. M. Żurański *et al.*, *Auto-QChem: an automated workflow for the generation and
> storage of DFT calculations for organic molecules.*
> React. Chem. Eng. **2022**, 7, 1276. [10.1039/D2RE00030J](https://doi.org/10.1039/D2RE00030J)

## License

GPL-3.0-or-later, inherited from the upstream project. See [LICENSE.md](LICENSE.md).
