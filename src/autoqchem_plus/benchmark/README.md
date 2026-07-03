# `autoqchem_plus.benchmark` — DFT-vs-MLIP parity harness

Phase 4 of the roadmap — *the deliverable that de-risks the MLIP-primary bet*
(`docs/modernization/autoqchem_plus_architecture.md` §4). Because `method` is a
versioned first-class entity in the schema, the same molecule/conformer can
carry **both** a DFT and an MLIP calculation; this harness compares them and
tells you, per descriptor family, whether the MLIP has earned promotion.

## Three comparisons

| Comparison | Function | Metric |
|---|---|---|
| **Geometry** | `geometry_parity` | Kabsch RMSD between DFT-opt and MLIP-opt geometries (translation/rotation invariant) |
| **Energy** | `energy_parity` | correlation of *relative* conformer energies (absolute DFT vs MLIP energies aren't comparable; the spacing is) |
| **Descriptors** | `compare_descriptors` | per-family MAE / RMSE / bias / Pearson r (charges, HOMO/LUMO, …) |

## Usage

```python
from autoqchem_plus.benchmark import build_report, PromotionThresholds

report = build_report(
    "dft:wB97XD/def2-TZVP", "mlip:uma-1.0",
    matched_descriptors=desc_pairs,   # [(dft_descriptors, mlip_descriptors), ...] per conformer
    matched_geometries=geom_pairs,    # [(dft_xyz, mlip_xyz), ...] as Nx3 arrays
    matched_energies=energy_pairs,    # [(dft_energies, mlip_energies), ...] per molecule
    thresholds=PromotionThresholds(r_min=0.95, mae_max_by_name={"mulliken_charge": 0.05}),
)
report.promoted_descriptors()         # families where the MLIP cleared the bar
report.summary()                      # JSON-friendly full report
```

## Promotion gate
`PromotionThresholds` encodes the rule *"only promote MLIP-primary per descriptor
family where the benchmark clears a threshold you set"* — a minimum correlation
(`r_min`) and a maximum MAE (global `mae_max` or per-name overrides). A family
with too few samples or a constant series never promotes.

## Design
Inputs are plain `Descriptor` objects (from `featurize`) and numpy geometries
(from `engines`) — **no DB dependency**, so the harness is fully unit-tested (the
math on synthetic data). In the live system the "matched" inputs come from
joining two `method_id`s on `molecule_id` (`db/schema/002_benchmark_views.sql`:
`v_method_pairs`, `v_benchmark_coverage`).

## Scope / next
Establishes geometry/energy/descriptor parity + the promotion gate. Not yet:
the **downstream test** (does a property model trained on MLIP features match one
trained on DFT features?) — that lands with the property-model phase (§5) — plus
a CLI/report renderer and wiring to pull matched pairs straight from Postgres.

## Tests
```bash
PYTHONPATH=src pytest tests/test_benchmark.py -q     # 15 tests, synthetic data
```
