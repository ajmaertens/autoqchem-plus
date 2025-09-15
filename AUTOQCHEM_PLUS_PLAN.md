**AutoQChem+ Action Plan**

This guide turns your roadmap into concrete, step‑by‑step actions, with commands and file skeletons you can drop in immediately.

---

**Baseline Setup**
- Conda env: `conda create -n autoqchem-dev python=3.8 && conda activate autoqchem-dev`
- Core deps: `conda install -c conda-forge rdkit openbabel xtb`
- Editable install: `pip install -e .` (run in `auto-qchem/`)
- Quick import check: `python -c "import autoqchem; print('autoqchem OK:', autoqchem.__file__)"`

---

**2. Understand The Baseline**
- Read: `autoqchem/` core modules to map responsibilities.
  - `autoqchem/slurm_manager.py`: Job submission on Slurm clusters.
  - `autoqchem/sge_manager.py`: Job submission on SGE/UGE clusters.
  - `autoqchem/gaussian_input_generator.py`: Gaussian input creation.
  - `autoqchem/gaussian_log_extractor.py`: Parse Gaussian outputs.
  - `autoqchem/descriptor_functions.py`: Compute molecular descriptors.
- Sanity run (no HPC): verify descriptor path works locally.
  - `python - << 'PY'
from autoqchem import descriptor_functions as D
print('Descriptor functions available:', [n for n in dir(D) if not n.startswith('_')][:10])
PY`
- If you have HPC access: run 1 tiny H2O single‑point using existing Slurm/SGE flow (confirm credentials and queue).
  - Skim `dash_app/` and `morfeus_ml/` to see where descriptors and DB are referenced.

---

**3. Decide MVP Scope**
- Local executor: Run jobs on laptop to avoid HPC dependency.
- xTB engine: Fast semiempirical backend for quick iteration.
- XYZ artifacts: Save `.xyz` for inputs/outputs to aid debugging/UX.
- Central Boltzmann utility: One place for Boltzmann averaging (fix bug, reusable).

Success = AutoQChem+ runs a local single‑point on a tiny molecule (e.g., ethanol `CCO`) on an M‑series Mac.

---

**4. Create The “+” Skeleton**
- Create package directory alongside `autoqchem/`:
  - `autoqchem_plus/`
    - `__init__.py`
    - `cli.py` (entrypoint logic for `aqp` CLI)
    - `engines/`
      - `__init__.py`
      - `xtb.py` (minimal single‑point wrapper; uses `xtb` binary)
    - `features/`
      - `__init__.py`
      - `boltzmann.py` (centralized Boltzmann utilities)
    - `workflows/`
      - `__init__.py`
      - `singlepoint.py` (calls engine, writes `.xyz`, returns energy)
    - `utils/`
      - `__init__.py`
      - `io.py` (read/write xyz), `runner.py` (local exec)
- Wire minimal CLI:
  - `aqp run "CCO"` → build geometry (RDKit) → call xTB → print energy → write `.xyz` artifacts under `./outputs/<job_id>/`.
- Defer packaging until working: later add `entry_points` to expose `aqp`.

---

**5. Expand In Small, Testable Steps**
- Add CREST conformer search next (depends on xTB; small molecules first).
- Add ORCA engine (heavier; start with single‑point, then gradients).
- Introduce feature extractors incrementally (charges, geometry, then learned reps).
- For every step:
  - New module (e.g., `engines/orca.py`, `features/charges.py`).
  - One integration test: tiny molecule, assert an energy/feature is returned.

Actions implemented now
- CREST workflow: `autoqchem_plus/workflows/conformers.py` with engine wrapper `engines/crest.py`.
- ORCA engine stub: `autoqchem_plus/engines/orca.py` supporting single‑point and energy parse.
- CLI updates:
  - `python -m autoqchem_plus.cli conf "CCO" --gfn 2` (CREST search)
  - `python -m autoqchem_plus.cli orca-sp "O" --method B97-3c`
- Optional tests (skip if binaries missing):
  - `tests/test_crest_integration.py`
  - `tests/test_orca_integration.py`

Binary install notes
- CREST: `conda install -c conda-forge crest xtb` (puts `crest` and `xtb` on PATH).
- ORCA: requires manual install and license; ensure `orca` is on PATH (or create a small wrapper script that exports the correct libs and calls the ORCA binary).

Next candidates
- Feature extractors: add `features/charges.py` (read Mulliken/CM5 from xTB/ORCA), `features/geometry.py` (bond lengths/angles via RDKit).
- Each new feature: add a tiny pytest that runs on `SMILES="O"` or `"CCO"` and asserts numeric output.

---

**6. Keep A Developer Journal**
- Create `chatgpt_log.md` at repo root.
- Record commands tried, Q&A snippets, what worked, what broke.
- Treat it as a running “methods” section for reproducibility.

---

**7. Lean On Your Tools**
- Git hygiene: commit small, meaningful changes from VS Code.
- Tests: add `pytest` and run locally on every change.
- Pre‑commit: `black`, `isort`, `flake8`, `mypy` to keep style/types in check.
  - Later add a minimal `pyproject.toml` for tool config and a `.pre-commit-config.yaml`.

---

**First Action Item**
- Create the skeleton now. From repo root (`auto-qchem/`):
  - `mkdir -p autoqchem_plus/{engines,features,workflows,utils}`
  - `touch autoqchem_plus/{__init__.py,cli.py}`
  - `touch autoqchem_plus/engines/{__init__.py,xtb.py}`
  - `touch autoqchem_plus/features/{__init__.py,boltzmann.py}`
  - `touch autoqchem_plus/workflows/{__init__.py,singlepoint.py}`
  - `touch autoqchem_plus/utils/{__init__.py,io.py,runner.py}`

---

**Implementation Notes**
- xTB install: `conda install -c conda-forge xtb` adds the `xtb` binary to the conda env.
- Local runner: use `subprocess.run([...], check=True, capture_output=True, text=True)`; pass working dir under `./outputs/<job_id>/`.
- XYZ IO: RDKit can write initial geometries; keep `.xyz` inputs/outputs for transparency.
- Boltzmann utility: single function handling weights, temperature, kT conversion; accepts arrays of energies and degeneracies.

---

**Example: Minimal Workflow Pseudocode**
- `workflows/singlepoint.py`:
  - Build molecule from SMILES via RDKit; write `input.xyz`.
  - Call `engines.xtb.single_point(xyz_path)`.
  - Parse energy; write `result.json` and `optimized.xyz` if available.
- `engines/xtb.py`:
  - Compose command: ``xtb input.xyz --sp --gfn 2`` (or `--opt` for geometry).
  - Run via local runner; parse output file or stdout for final energy (Hartree).
- `cli.py`:
  - Parse args: `aqp run "SMILES" [--opt] [--out outputs/]`.
  - Call `workflows.singlepoint.run(smiles, outdir, opt)`.

---

**Testing Suggestions**
- Add `tests/test_xtb_singlepoint.py` later with a tiny SMILES (`O`, `CCO`).
- Assert: run returns numeric energy; artifacts exist (`input.xyz`, `result.json`).
- Run: `pytest -q` inside the conda env.

---

**Helpful Commands**
- Update env: `conda activate autoqchem-dev && pip install -e .`
- List binaries: `which xtb`
- Clean outputs: `rm -rf outputs/*` (careful!)
- Keep branch current: `git pull --rebase origin master`

---

**When Ready To Expose CLI**
- Add to `setup.py` `entry_points`: `{ 'console_scripts': ['aqp=autoqchem_plus.cli:main'] }`.
- Reinstall: `pip install -e .`
- Try: `aqp --help`
