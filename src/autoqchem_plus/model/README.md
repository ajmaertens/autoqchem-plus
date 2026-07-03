# `autoqchem_plus.model` — property-prediction model

Phase 5 of the roadmap (`docs/modernization/autoqchem_plus_architecture.md` §5):
`DB (feature store) → training pipeline → model registry`, with the scientific
must-haves — **scaffold splits** (not random, to avoid leakage), **uncertainty
quantification** (error bars on every prediction), and the **downstream
DFT-vs-MLIP test** that closes the loop with the benchmark harness (§4).

## Pipeline

```python
from autoqchem_plus.model import build_feature_matrix, train_model

fm = build_feature_matrix(molecules)      # [(mol_id, [Descriptor,...]), ...] -> wide matrix
tm = train_model(fm.X, y, smiles, target="yield", feature_source="dft",
                 feature_names=fm.feature_names)
tm.record.metrics          # {'mae','rmse','r2','interval_coverage_95'} on the scaffold test set
mean, std = tm.model.predict(fm.X)        # predictions WITH uncertainty
```

| Piece | What |
|---|---|
| `features.py` | tidy `Descriptor` rows → dense matrix; global cols + atomic `{name}_min/max/mean`; mean-imputed |
| `split.py` | Bemis-Murcko `scaffold_split` — whole scaffolds go to one split, no analogue leakage |
| `ensemble.py` | `BootstrapEnsembleRegressor` — bootstrap ridge ensemble; prediction spread = uncertainty (widens out-of-distribution) |
| `evaluate.py` | `regression_metrics` (MAE/RMSE/R²) + `interval_coverage` (UQ calibration) |
| `registry.py` | `ModelRecord` — versioned, ties a model to its target, feature source, `method` versions, dataset hash, split, metrics |
| `train.py` | `train_model` orchestration + `compare_feature_sources` (the §4 downstream test) |

## The downstream DFT-vs-MLIP test
`compare_feature_sources(X_dft, X_mlip, y, smiles, ...)` trains the **same**
pipeline on DFT features and on MLIP features over the **same scaffold split** and
compares held-out RMSE. If the MLIP-feature model matches the DFT-feature model,
MLIP features are good enough to model that property — the honest, end-to-end
version of the parity checks in `autoqchem_plus.benchmark`.

## Design notes
- The core is a **dependency-light, deterministic** numpy ridge ensemble (fast,
  reproducible, real epistemic UQ). It's a drop-in behind a `fit`/`predict` API —
  swap in a GNN or an sklearn model (sklearn is available) without touching callers.
- `ModelRecord` carries a `dataset_hash` and `method_ids`, so a prediction is
  reproducible back to the exact data + level of theory. Maps to a future
  Postgres `model` table.

## Scope / next
Establishes the pipeline, UQ, scaffold splits, registry, and the downstream test.
Not yet: learned global embeddings as features (MLIP latent / GNN — feed straight
into `build_feature_matrix`), conformal prediction for calibrated intervals,
hyperparameter search, and hosted inference (HF endpoint).

## Tests
```bash
PYTHONPATH=src pytest tests/test_model.py -q     # 13 tests, synthetic data
```
