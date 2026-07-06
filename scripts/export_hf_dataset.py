#!/usr/bin/env python
"""Export the carboxylic-acid descriptor bundle to a HuggingFace Dataset repo.

Reads the app's sample bundle (100 acids x 3 workflows) and writes, under
``deploy/huggingface-dataset/``:

  * ``descriptors.parquet`` -- tidy long table, one row per
    (molecule, workflow, descriptor). This is the corpus.
  * ``molecules.parquet``   -- one row per molecule (browsing/index table).
  * ``README.md``           -- the dataset *card* (YAML front-matter + prose)
    that HuggingFace renders on the dataset page.

Nothing is uploaded here -- this only materializes the repo contents. Push with
the ``hf upload`` command printed at the end (after ``hf auth login``).
"""
import argparse
import json
import os

import pandas as pd

try:
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    def _formula(smi):
        m = Chem.MolFromSmiles(smi)
        return rdMolDescriptors.CalcMolFormula(m) if m else None
except Exception:                                    # rdkit optional
    def _formula(smi):
        return None

BUNDLE = "src/autoqchem_plus/api/samples/carboxylic_acids.json"
OUTDIR = "deploy/huggingface-dataset"

# columns carried from the per-workflow calc onto every descriptor row
_CALC_META = ("engine", "workflow", "level_of_theory", "conformer_source",
              "mlip_model", "n_conformers", "energy_h")


def build_tables(bundle_path):
    bundle = json.load(open(bundle_path))
    mols = bundle["molecules"]

    desc_rows, mol_rows = [], []
    for m in mols:
        smi = m["canonical_smiles"]
        formula = _formula(smi)
        tags = ";".join(m.get("tags", []))
        workflows = sorted({c["workflow"] for c in m["calcs"]})
        mol_rows.append({"canonical_smiles": smi, "formula": formula,
                         "tags": tags, "n_workflows": len(workflows),
                         "workflows": ";".join(workflows)})
        for c in m["calcs"]:
            meta = {k: c.get(k) for k in _CALC_META}
            for d in c.get("descriptors", []):
                desc_rows.append({
                    "canonical_smiles": smi, "formula": formula, "tags": tags,
                    **meta,
                    "descriptor": d.get("name"), "scope": d.get("scope"),
                    "atom_index": d.get("atom_index"), "atom_label": d.get("atom_label"),
                    "aggregation": d.get("aggregation"),
                    "value": d.get("value"), "units": d.get("units"),
                })
    return pd.DataFrame(desc_rows), pd.DataFrame(mol_rows)


CARD = """\
---
license: gpl-3.0
language:
- en
pretty_name: Auto-QChem+ Carboxylic Acid Descriptors
tags:
- chemistry
- cheminformatics
- molecular-descriptors
- dft
- computational-chemistry
size_categories:
- 10K<n<100K
configs:
- config_name: descriptors
  data_files: descriptors.parquet
  default: true
- config_name: molecules
  data_files: molecules.parquet
---

# Auto-QChem+ — Carboxylic Acid Descriptors

Quantum-chemical descriptors for **{n_mol} carboxylic acids**, each computed
through **three workflows** ({n_desc_rows:,} descriptor values total), produced by
[Auto-QChem+](https://github.com/ajmaertens/autoqchem-plus) — a modernized
DFT/MLIP descriptor & property-prediction platform.

## Workflows (levels of theory)

| `workflow` | Level of theory | Geometry source |
|---|---|---|
| `xtb_mlip` | `GFN2-xTB//eSEN-sm` | MLIP ensemble (RDKit conformers, n=5, Boltzmann) |
| `dft_mlip` | `wB97-XD/def2-TZVPP/SMD(DCM)//eSEN-sm` | MLIP ensemble (RDKit conformers, n=5) |
| `orca_crest` | `wB97-XD/def2-TZVPP/SMD(DCM)//wB97-XD/def2-SVP` | full DFT on a CREST conformer ensemble |

The `A//B` notation is *single-point method // geometry method*.

## Conformer-resolved descriptors

For `orca_crest`, **every CREST conformer** gets a full DFT single point and each
descriptor is aggregated four ways — see the `aggregation` column:

- `min` / `max` — extremes across the conformer ensemble
- `boltz` — Boltzmann-weighted average (298 K)
- `lowe` — value at the lowest-energy conformer

## Files

- **`descriptors.parquet`** — tidy long table, one row per
  *(molecule, workflow, descriptor)*. This is the corpus.
- **`molecules.parquet`** — one row per molecule (index/browsing table).

### `descriptors.parquet` columns

| column | meaning |
|---|---|
| `canonical_smiles`, `formula`, `tags` | molecule identity |
| `workflow`, `engine`, `level_of_theory` | how it was computed |
| `conformer_source`, `mlip_model`, `n_conformers` | ensemble provenance |
| `energy_h` | representative energy (Hartree) |
| `descriptor` | descriptor name (e.g. `homo`, `nmr_shift`, `mulliken_charge`) |
| `scope` | `global` (molecular) or `atomic` (per-atom) |
| `atom_index`, `atom_label` | atom the value belongs to (atomic scope) |
| `aggregation` | `min` / `max` / `boltz` / `lowe` for multi-conformer sets |
| `value`, `units` | the descriptor value and its units |

## Usage

```python
from datasets import load_dataset

ds = load_dataset("{repo}", "descriptors", split="train")
df = ds.to_pandas()

# molecular HOMO from the full-DFT workflow, Boltzmann-averaged
homo = df[(df.workflow == "orca_crest") &
          (df.descriptor == "homo_boltz") &
          (df.scope == "global")]
```

Or read the Parquet directly:

```python
import pandas as pd
df = pd.read_parquet("hf://datasets/{repo}/descriptors.parquet")
```

## Provenance & license

Generated by Auto-QChem+ (DFT via ORCA, semi-empirical via xTB, MLIP geometries
via eSEN-sm; conformers via RDKit/CREST). Licensed **GPL-3.0**, following the
upstream Auto-QChem project.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=BUNDLE)
    ap.add_argument("--out", default=OUTDIR)
    ap.add_argument("--repo", default="YOUR_HF_USERNAME/autoqchem-plus-acids",
                    help="target HF dataset repo id (for the card + upload hint)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    desc, mol = build_tables(args.bundle)

    desc_path = os.path.join(args.out, "descriptors.parquet")
    mol_path = os.path.join(args.out, "molecules.parquet")
    desc.to_parquet(desc_path, index=False)
    mol.to_parquet(mol_path, index=False)

    card = CARD.format(n_mol=len(mol), n_desc_rows=len(desc), repo=args.repo)
    with open(os.path.join(args.out, "README.md"), "w") as f:
        f.write(card)

    print(f"wrote {args.out}/")
    print(f"  descriptors.parquet  {len(desc):>7,} rows  x {desc.shape[1]} cols "
          f"({os.path.getsize(desc_path)/1e3:.0f} KB)")
    print(f"  molecules.parquet    {len(mol):>7,} rows  x {mol.shape[1]} cols")
    print(f"  README.md            dataset card")
    print(f"\n  workflows: {sorted(desc.workflow.unique())}")
    print(f"  descriptors/workflow: "
          + ", ".join(f"{w}={desc[desc.workflow==w].descriptor.nunique()}"
                      for w in sorted(desc.workflow.unique())))
    print(f"\nNext (after `hf auth login`):")
    print(f"  hf upload {args.repo} {args.out} . --repo-type=dataset")


if __name__ == "__main__":
    main()
