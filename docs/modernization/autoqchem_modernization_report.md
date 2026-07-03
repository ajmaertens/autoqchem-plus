# Auto-QChem → "Auto-QChem+": Assessment and Modernization Roadmap

*Prepared from direct inspection of the paper (Żurański et al., React. Chem. Eng. 2022, 7, 1276, DOI 10.1039/D2RE00030J) and the `doyle-lab-ucla/auto-qchem` repository (master, v1.3.16), plus your feature wishlist.*

---

## 1. What Auto-QChem is today

Auto-QChem is an **end-to-end DFT descriptor factory**: you give it SMILES, it produces conformers, builds and runs Gaussian jobs on an HPC cluster, parses the logs into a fixed menu of molecular/atomic descriptors, aggregates over conformers, and stores everything in a shared MongoDB that a public Dash web app (autoqchem.org) queries and exports to Excel. Its purpose is to feed **reaction-informatics / ML models** in synthetic organic chemistry with physically meaningful, standardized descriptors. The public DB currently holds ~17,500 molecules organized by dataset "tags."

### Pipeline as implemented

```
SMILES
  → conformers            (RDKit MMFF94/94s/UFF  OR  OpenBabel)      molecule.py, rdkit_utils.py
  → Gaussian input        (Link1 multi-step: opt→freq→TD-DFT)        gaussian_input_generator.py
  → submit + monitor      (Slurm or SGE, SSH via fabric/paramiko)    slurm_manager.py, sge_manager.py
  → parse + validate      (neg. freqs, convergence, label checks)    gaussian_log_extractor.py
  → dedupe conformers     (symmetry-aware RMSD prune)                rdkit_utils.py
  → Boltzmann/other agg.  (boltzmann/max/min/mean/std/any)           db_functions.py
  → upload to MongoDB      (molecules / qchem_descriptors / logs / tags)
  → query + export         (Dash app → .xlsx)                        dash_app/
```

### The descriptor menu (this *is* the featurization strategy)

Everything is extracted by **regex-parsing Gaussian log files** (`gaussian_log_extractor.py`) — there is no engine-agnostic featurizer.

- **Global (molecule-level):** SCF energy, E/H/G and thermal/ZPE corrections, HOMO/LUMO, electronegativity, hardness, dipole, molar mass/volume, electronic spatial extent, and TD-DFT excited-state transitions (osc. strengths, wavelengths).
- **Atomic:** Mulliken / APT / NPA charges (with core/valence/Rydberg partitioning), NMR isotropic shift + anisotropy, and **V<sub>Bur</sub>** (buried volume) computed geometrically via a VdW-sphere grid integration (`descriptor_functions.py`).
- **Retrieval presets** (`db_functions.py::descriptors`): `global`, `min_max` (min/max of each atomic descriptor across the molecule), `substructure` (SMARTS-matched atoms in consistent order), `core` (MCS common core via `rdFMCS`), `transitions`.
- **Conformer aggregation:** Boltzmann / max / min / mean / std / any.
- **Side pipeline:** `morfeus_ml/` — an *optional*, offline xTB + morféus path (Sterimol, buried volume) that never touches the DB.

### Technology stack

| Layer | Current choice |
|---|---|
| QM engine | **Gaussian only** (hard-wired `.gjf` Link1 syntax) |
| Conformers | RDKit (MMFF/UFF) or OpenBabel |
| Semi-empirical / ML | xTB via morféus, **offline only**, not integrated |
| Scheduler | Slurm + SGE, SSH from a local Python process |
| Database | MongoDB on `autoqchem.org:27017` |
| Web app | **Dash 1.x** (`dash_core_components`, `dash_html_components`, `dash_table` — pre-2.0 packages retired in 2021) |
| Packaging | `setup.py`, `pip install auto-qchem`, Python ≥3.8, conda + OpenBabel |
| Viz | py3Dmol, Dash-Bio Molecule3D |

---

## 2. Honest assessment — what is dated, fragile, or limiting

**Featurization is single-paradigm and engine-locked.**
- Descriptors exist *only* as strings parsed out of Gaussian logs. Swapping in ORCA, xTB, or an MLIP means rewriting the extractor, not adding a plugin. There is **no learned/global representation** at all — no molecular embedding, no fingerprint, no graph vector.
- No built-in **feature pruning, correlation analysis, or clustering** — the app dumps a wide Excel table and leaves dimensionality reduction to the user's downstream scripts.
- Geometric descriptors are minimal (V<sub>Bur</sub> only in the main path; Sterimol lives in the disconnected morféus side-script). Nothing is user-configurable — you cannot define "the dihedral between these two SMARTS matches" as a descriptor.

**Chemistry coverage is narrow.**
- **Transition metals** are only partially handled (mixed light/heavy basis via LANL2DZ ECP block in `gaussian_input_generator.py`); no spin-state scanning, no explicit multi-reference handling, conformer generation still relies on organic force fields that behave poorly around metals.
- No **Hirshfeld/CM5** charges (only Mulliken/APT/NPA). No engine-agnostic Sterimol, %V<sub>Bur</sub> scans, or dispersion/solvation descriptor families.

**Conformer treatment is basic.** RDKit/OpenBabel force-field ensembles + RMSD prune. No **CREST** metadynamics sampling, no MLIP-based pre-optimization/ranking, no automated ensemble convergence check. For flexible or metal-containing systems this under-samples badly.

**Job orchestration is brittle.**
- Restart logic (`slurm_manager.resubmit_incomplete_jobs`) hard-caps at `n_submissions >= 3`, resubmits "incomplete" jobs from the last geometry and "failed" jobs fresh — but state lives in a local pickle cache under the user's data dir keyed to one machine. There is no server-side job store, no idempotent restart across machines, no structured failure taxonomy beyond the `slurm_status` enum. This is exactly the "fix job restart utils" pain you named.
- SSH-from-laptop (fabric/paramiko) is fragile and non-reproducible; two people cannot safely co-manage the same job set.

**Data model & storage.**
- MongoDB schema is `molecules` / `qchem_descriptors` (one doc per conformer) / `log_files` / `tags` (tags as *separate* documents, not references) — workable but ad-hoc. **No versioning of methods**, no provenance schema beyond a `metadata.gaussian_config` blob, no content-addressed dedup, no standard export (no per-conformer `.xyz` download — a specific gap you flagged).
- **Security debt to fix immediately:** MongoDB **write credentials are hard-coded in the public repo** (`config.yml` *and* `helper_classes.py`: user `acqWriter`, password in plaintext). There is also a hard-coded absolute path `/home/ubuntu/github/auto-qchem/dash_app/assets/jmolcolors.csv` in `layouts.py`. Any modernization should rotate those creds and move to env/secret management on day one.

**Web app is a generation behind.** Dash 1.x with retired component packages, server-side rendering of every query, tightly coupled to the Mongo schema, no REST/GraphQL API, no auth, no async job submission from the browser (it's query-only — you can't *launch* calculations from the UI the way Rowan can).

**The bar has moved.** Commercial/OSS platforms now set expectations Auto-QChem doesn't meet. Rowan (rowansci.com) is a representative example — a cloud platform for submitting, viewing, and sharing small-molecule calculations across multiple QM and machine-learned-potential engines behind one GUI, where users upload common formats (SDF/mol2/xyz/SMILES), submit with one click, and watch results in real time. That "submit-and-watch from the browser, ML potentials as first-class engines, shareable projects" model is the target UX. *(General knowledge as of my training cutoff — confirm current Rowan capabilities before citing them formally.)*

---

## 3. Modernization roadmap (organized around your wishlist)

### 3.1 Featurization — from parsed DFT strings to a hybrid, pluggable representation

**Goal:** DFT descriptors **plus** a learned global representation, with pruning/clustering/correlation built in.

1. **Engine-agnostic descriptor layer.** Replace log-parsing with a normalized intermediate. Parse via **cclib** (multi-code: Gaussian, ORCA, NWChem, Psi4…) into a common object, then compute descriptors from that object. This decouples "which QM engine" from "which descriptor," which is the single highest-leverage refactor in the whole project.
2. **Learned global representation.** Add molecular embeddings alongside DFT descriptors:
   - Fast/cheap: RDKit/Morgan + physicochemical, or a pretrained GNN embedding.
   - State-of-the-art: use an **MLIP foundation-model latent** as the geometry-aware embedding. UMA (Universal Model for Atoms), released by Meta FAIR in 2025, is a single general-purpose model predicting energy/forces/stresses across chemistry, catalysis, and materials, positioned to approximate DFT at far lower cost. Its per-atom node features are a natural learned atomic descriptor to sit next to NPA charges and V<sub>Bur</sub>.
3. **Built-in feature analytics (the plugin you want).** Ship a `featurize` module that runs, on any exported descriptor matrix: correlation heatmap + clustering of features, variance/near-constant filtering, correlation-threshold pruning, and mutual-information / model-based importance ranking (scikit-learn), plus molecule-level clustering (UMAP/HDBSCAN) for dataset diversity analysis. This turns the "wide Excel dump" into an analysis-ready product.
4. **Customizable geometric descriptors.** Fold **morféus** into the main path as a first-class descriptor provider: Sterimol (L/B1/B5), %V<sub>Bur</sub> and buried-volume scans, cone angles, solvent-accessible surface, plus a user-defined-geometry DSL (distances/angles/dihedrals between SMARTS-matched atoms).

### 3.2 Compute engines & levels of theory

Make the engine a **strategy plug-in**, not a hard-wired Gaussian input builder:

- **ORCA** engine (free for academics, actively developed) — you named it; it's also, to my knowledge, the engine Meta used to generate the OMol25 dataset, so it aligns with the MLIP training ecosystem.
- **xTB (GFN2)** as a fast tier for pre-screening, conformer ranking, and cheap descriptors — already present via morféus, just needs promotion to a first-class engine.
- **MLIPs as engines** for geometry optimization, energy ranking, and descriptors at near-DFT accuracy: **UMA/eSEN**, **Orb-v3**, **AIMNet2**, **MACE-OFF**. These approximate DFT accuracy at a fraction of the cost (near-linear vs. the steep formal scaling of DFT), fast enough for high-throughput screening on a single GPU — which is what makes an MLIP-pre-optimization → DFT funnel worthwhile. A PMC-indexed study on UMA's performance across transition-metal-complex conformational/configurational space appeared in the search results; **verify its specific findings before citing them** rather than relying on this summary.
- **Additional charge/descriptor schemes:** add **Hirshfeld & CM5** charges (native in ORCA/Gaussian; you flagged Hirshfeld specifically), plus dispersion and implicit-solvation descriptors.
- **Transition metals:** spin-state enumeration, metal-aware basis/ECP presets, MLIP or xTB pre-optimization to get sane starting geometries before DFT.

### 3.3 Conformer treatment

- Add **CREST** (GFN2-xTB metadynamics) as the default high-quality ensemble generator, with RDKit/ETKDG as the fast fallback.
- **MLIP pre-optimization + energy ranking** of the ensemble before any DFT, so DFT is spent only on the surviving low-energy conformers (huge cost saving).
- Automated ensemble-convergence and energy-window pruning; expose all thresholds as config.
- **Downloadable `.xyz`** (and SDF) for every conformer — a small, high-value addition. Store geometries as arrays in the DB and add a per-conformer/per-ensemble export endpoint.

### 3.4 Job execution & restart (the reliability rework)

- Move from laptop-SSH + local pickle cache to a **server-side job store** (Postgres table or a workflow engine) so job state is durable, multi-user, and machine-independent.
- Adopt a workflow layer — **AiiDA** (purpose-built for provenance-tracked high-throughput QM) or a lighter Prefect/Covalent/Fireworks setup — to get idempotent restarts, structured retries, and a real failure taxonomy (SCF non-convergence vs. geometry blow-up vs. walltime vs. node death), each with a tailored restart strategy instead of one blunt "resubmit from last geometry, cap at 3."
- Keep Slurm/SGE submission but generate inputs per-engine, and make **restart idempotent and inspectable** from the web UI.

### 3.5 Data structure, storage & organization

Two viable directions — I'd want your input on which fits your AWS setup (see questions below):

- **Relational + object store (recommended default):** normalized **Postgres** (molecules, methods, calculations, conformers, descriptors, provenance — with *method/level-of-theory as first-class versioned entities*) + raw logs/geometries in **S3** (content-addressed by hash for automatic dedup). Add **RDKit cartridge** for substructure/similarity search in-DB. This gives you real joins, provenance, and reproducibility that the current Mongo blob schema lacks.
- **Or keep document DB but re-schema it:** enforce a versioned provenance schema, references instead of loose tag docs, geometry arrays, and content hashes.
- Either way: **HuggingFace `datasets`** as the open-access distribution format (Parquet shards + a dataset card), so the corpus is downloadable, versioned, and citable — not lockable behind one Mongo instance.
- Fix the credential/secret handling as step zero (rotate the exposed Mongo password, move to env vars / AWS Secrets Manager / SSM).

### 3.6 Hosting the model & dataset elsewhere

- **Dataset:** publish the descriptor corpus as a **HuggingFace Dataset** (open access, versioned, DOI-able), keeping AWS/Postgres as the live write-side backend.
- **Learned model / featurizer:** host the embedding model and an inference endpoint on **HuggingFace** (Model card + a Gradio/Spaces demo, or HF Inference Endpoints) so "get a representation for this SMILES" is a hosted API, matching your open-source/open-access goal.
- Keep heavy DFT on your HPC/AWS batch; keep cheap MLIP/xTB inference on a small GPU endpoint.

### 3.7 Web front-end — a modern, Rowan-inspired rebuild

Replace the Dash 1.x app entirely. Recommended shape:

- **Frontend:** React/Next.js (or SvelteKit) SPA with a component library; 3D via **Mol\*** or 3Dmol.js; interactive tables and plots (feature-correlation heatmaps, UMAP scatter) client-side.
- **Backend:** **FastAPI** exposing a clean REST/GraphQL API over the DB — so the UI, Python client, and agentic pipelines all hit the same interface. Platforms like Rowan expose their functionality through browser, Python client, and pipeline access over one API; that API-first design is the pattern to copy.
- **New capabilities the current app lacks:** submit/launch calculations from the browser (not query-only), live job monitoring, project/folder organization with sharing, auth, on-the-fly `.xyz`/SDF/CSV export, and the built-in feature-analytics views.
- **Deploy** on HF Spaces (for the open demo) and/or containerized on AWS (ECS/Fargate) for the full app.

### 3.8 Open source / open access

- Repo license is currently GPL — fine; add a **CITATION.cff**, contribution guide, CI, and pinned/modern packaging (`pyproject.toml`, drop Python 3.8).
- Public dataset on HF + hosted demo + documented API = the open-access posture you're after.

---

## 4. Suggested phasing

| Phase | Focus | Key deliverables |
|---|---|---|
| **0. Hygiene** | De-risk | Rotate/remove exposed Mongo creds; secrets to env; remove hard-coded paths; `pyproject.toml`; CI |
| **1. Engine abstraction** | Featurization core | cclib-based extractor; engine plug-ins (Gaussian, **ORCA**, **xTB**); Hirshfeld/CM5; morféus (Sterimol/V<sub>Bur</sub>) in main path; `.xyz` export |
| **2. Speed & sampling** | MLIP + conformers | **UMA/AIMNet2/Orb** engines; **CREST** ensembles; MLIP pre-opt→DFT funnel; **learned global embedding** |
| **3. Analytics** | The "+" | Feature pruning / correlation / clustering module; molecule-level UMAP/HDBSCAN diversity |
| **4. Data & jobs** | Reliability | Postgres+S3 (or re-schema Mongo); workflow engine + robust restart; HF dataset publication |
| **5. Web** | UX | FastAPI backend + React/Mol\* frontend; browser job submission; auth/projects; HF Spaces demo |

---

## 5. Open questions for you (these shape the design)

1. **AWS DB**: what is it today — self-managed Mongo on EC2, DocumentDB, RDS, something else? That decides whether we re-schema in place or migrate to Postgres+S3.
2. **Scale trajectory**: ~17.5k molecules now — target 10⁵–10⁶? That changes storage and indexing choices.
3. **DFT dependency**: do you want to keep DFT as the ground truth and use MLIPs to accelerate, or move toward MLIP-primary featurization with DFT for validation?
4. **Users**: internal Doyle-lab tool, or a public open-access service (auth, quotas, credits)?
5. **Compute**: staying on the existing Slurm/SGE HPC, moving to AWS Batch/ParallelCluster, or hybrid?
6. **Scope of "learned representation"**: a descriptor *augmentation* (embedding column next to DFT features) or a full property-prediction model?

Tell me which axis to prototype first and I can scaffold it — e.g., the cclib-based multi-engine descriptor extractor, the feature-analytics module on a sample of your exported data, a Postgres+S3 schema draft, or a FastAPI+React skeleton for the new app.
