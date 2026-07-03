# `autoqchem_plus.featurize` — engine-agnostic descriptors

The first compute module of Auto-QChem+. It replaces legacy auto-qchem's
regex-parsing of Gaussian `.log` files (`autoqchem/gaussian_log_extractor.py`)
with a **cclib-based** path: parse any supported QM program into cclib's common
`ccData` object, then compute descriptors from that object. This decouples
*which engine* from *which descriptor* — the roadmap's highest-leverage refactor
(see `docs/modernization/autoqchem_modernization_report.md` §3.1).

Supported engines are whatever cclib supports (Gaussian, ORCA, NWChem, Psi4,
Q-Chem, …) — the same code path handles all of them.

## Usage

```python
from autoqchem_plus.featurize import extract

result = extract("job.log")          # engine auto-detected by cclib
result.engine                        # e.g. 'Gaussian'
result.global_descriptors()          # scf_energy, homo/lumo, gap, chi, eta, dipole
result.atomic_descriptors()          # per-atom charges (mulliken, hirshfeld, ...)
result.to_rows()                     # dicts matching the `descriptor` DB table
result.warnings                      # anything that couldn't be extracted
```

CLI:

```bash
python -m autoqchem_plus.featurize job.log              # JSON
python -m autoqchem_plus.featurize job.log --format csv # CSV
```

## Descriptors produced

| name | scope | units | notes |
|---|---|---|---|
| `scf_energy` | global | eV | last SCF energy |
| `homo_energy`, `lumo_energy` | global | eV | frontier orbitals |
| `homo_lumo_gap` | global | eV | LUMO − HOMO |
| `electronegativity` | global | eV | −(HOMO+LUMO)/2 (Mulliken) |
| `hardness` | global | eV | (LUMO−HOMO)/2 |
| `dipole` | global | Debye | ‖dipole vector‖ |
| `mulliken_charge`, `lowdin_charge`, `hirshfeld_charge`, `cm5_charge`, `npa_charge` | atomic | e | whichever schemes cclib recovered |

**Units note:** orbital energies are in **eV** (cclib's normalized unit), not the
Hartree that legacy auto-qchem reported. Use `EV_PER_HARTREE` to convert if you
need to reproduce legacy values exactly.

Open-shell HOMO/LUMO: HOMO is the highest occupied level across both spin
channels, LUMO the lowest virtual across both — a general definition (legacy
only special-cased multiplicities 1 and 3).

## Scope / next steps

This prototype covers the core global electronic descriptors + atomic charges —
enough to demonstrate the engine-agnostic pattern and feed the DB layer. Still
to fold in from the legacy menu and roadmap: geometric descriptors (V_bur,
Sterimol via **morféus**), NMR shifts, TD-DFT transitions, thermochemistry
corrections, and a user-defined-geometry DSL. Each becomes an additive descriptor
provider over the same `ccData` object — no engine-specific parsing.

## Dependencies

`cclib >= 1.8`, `numpy`. Tests: `pytest`. Run them from the repo root:

```bash
pip install cclib numpy pytest
PYTHONPATH=src pytest tests/test_featurize.py -q
```
