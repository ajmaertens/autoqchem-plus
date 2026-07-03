# `autoqchem_plus.engines` — QM/MLIP engines as plug-ins

Engines as strategy plug-ins (roadmap §3.2). An `Engine` knows two
engine-specific things — how to **build** a job (`build_jobspec`) and how to
**parse** its output (`parse`) — and nothing about *running*, which is the
executor's job (`autoqchem_plus.execute`). So one executor runs an xTB, ORCA, or
CREST job identically.

> **Provenance:** harvested from the earlier `xtb_test_implementation` branch
> (your first modernization pass), restructured into the `src/` layout and
> rewired from a bespoke synchronous runner to the executor interface, so
> engines get the executor's timeout/failure-classification/restart machinery
> for free.

## Usage

```python
from autoqchem_plus.engines import XTBEngine, run_engine, smiles_to_xyz
from autoqchem_plus.execute import LocalExecutor

smiles_to_xyz("CCO", "work/mol.xyz")
out = run_engine(XTBEngine(), "work/mol.xyz", "work/", LocalExecutor(), gfn=2, optimize=True)
out.energy_h        # Hartree
out.geometry_path   # optimized .xyz, if produced
out.status          # JobStatus.DONE / FAILED  (from the executor)
```

`run_engine` submits to **any** executor — swap `LocalExecutor()` for a
`SlurmExecutor(...)` to run the same engine on a cluster.

## Engines

| Engine | `kind` | Role | Output |
|---|---|---|---|
| `XTBEngine` | `xtb` | fast GFN-xTB single-point / opt | `energy_h`, optimized geometry |
| `ORCAEngine` | `dft` | DFT single-point (writes ORCA input) | `energy_h` |
| `CRESTEngine` | `xtb` | GFN-xTB metadynamics conformer search | ensemble `.xyz`, per-conformer energies |

`kind` matches `method.kind` in `db/schema/001_core_schema.sql`, so an engine run
records cleanly as a versioned `method` + `calculation`.

## Related pieces
- **Conformer aggregation:** `autoqchem_plus.featurize.aggregate` (`boltzmann_weights`,
  `boltzmann_average`) — also harvested; backs the `v_global_descriptor_boltzmann` view.
- **Input prep:** `smiles_to_xyz` (RDKit ETKDG+UFF fast path), `read_xyz`.
- **Descriptors:** parse full descriptor sets from engine output via
  `autoqchem_plus.featurize` (cclib) — the engines here return energies/geometry;
  the featurizer turns a QM log into the tidy descriptor set.

## Scope / next
Establishes the abstraction and three engines wired to the executor. Not yet:
MLIP engines (UMA/AIMNet2/Orb — same interface, `kind='mlip'`), richer parsing
(forces, per-engine descriptor extraction), and the high-level SMILES→ensemble→
DFT-funnel workflows (the harvested `workflows/` logic will layer on top of
`run_engine`).

## Tests
```bash
PYTHONPATH=src pytest tests/test_engines.py tests/test_aggregate.py -q   # 16 tests, no binaries
```

## MLIP engine (UMA / eSEN / MACE)

MLIPs run in-process via ASE and target the `LocalExecutor` (no scheduler). Their
dependencies (fairchem, torch, numpy≥2) conflict with the base env's cclib/rdkit,
so `MLIPEngine` runs its runner (`_mlip_run.py`) as a subprocess in a **separate
interpreter**:

```bash
# one-time: dedicated MLIP env
python -m venv ~/mlipenv
~/mlipenv/bin/pip install fairchem-core mace-torch ase
# point the engine at it + the checkpoint dir (UMA/eSEN .pt files)
export AQP_MLIP_PYTHON=~/mlipenv/bin/python
export AQP_NNP_DIR=/path/to/checkpoints
```

```python
from autoqchem_plus.engines import MLIPEngine, run_engine
from autoqchem_plus.execute import LocalExecutor
out = run_engine(MLIPEngine(model="esen-sm"), "mol.xyz", "work/", LocalExecutor())
out.energy_h   # Hartree
```

Models: `uma-s`, `uma-m` (fairchem, task `omol`), `esen-sm`, `esen-sm-direct`,
`esen-md` (fairchem), `mace` (mace-torch), `mock` (deterministic, dependency-free
— used by tests/CI). Validated on Hoffman2-comparable geometries: ethanol eSEN-sm
−155.023 Eh, UMA-s −155.023 Eh (≈ DFT).
