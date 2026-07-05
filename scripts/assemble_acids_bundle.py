"""Assemble the standing carboxylic-acid dataset bundle from the campaign results.

Reads the curated molecule list + the per-workflow results checkpoint and writes a
multi-workflow bundle (the `calcs` format the demo loader understands): each acid
carries its DFT//MLIP and xTB//MLIP calculations (Boltzmann-averaged descriptors,
geometry ensemble, composite level of theory). orca_crest can be folded in later.

    PYTHONPATH=src python scripts/assemble_acids_bundle.py
"""
from __future__ import annotations

import json

ACIDS = "scripts/carboxylic_acids_100.json"
RESULTS = "scripts/_acids_results.json"
OUT = "src/autoqchem_plus/api/samples/carboxylic_acids.json"

# workflow order in the bundle -> the first with descriptors is the detail-view
# representative, so put the richest (DFT) first.
WORKFLOW_ORDER = ["dft_mlip", "xtb_mlip", "orca_crest"]
KEEP = ("engine", "workflow", "level_of_theory", "conformer_source", "mlip_model",
        "energy_h", "n_conformers", "descriptors", "conformers")


def main() -> int:
    mols = json.load(open(ACIDS))["molecules"]
    results = json.load(open(RESULTS))

    out, n_calcs, skipped = [], 0, 0
    for m in mols:
        smi = m["canonical_smiles"]
        calcs = []
        for wf in WORKFLOW_ORDER:
            v = results.get(f"{smi}|{wf}")
            if not v or v.get("status") != "done":
                continue
            calcs.append({k: v[k] for k in KEEP if k in v})
            n_calcs += 1
        if not calcs:
            skipped += 1
            continue
        out.append({"canonical_smiles": smi, "tags": m.get("tags", []), "calcs": calcs})

    workflows = sorted({c["workflow"] for mo in out for c in mo["calcs"]})
    meta = {"name": "carboxylic_acids", "n": len(out), "workflows": workflows,
            "note": ("100 carboxylic acids; composite descriptor workflows -- an MLIP "
                     "(eSEN-sm) provides the RDKit-conformer geometry ensemble, a cheaper "
                     "or DFT single point provides the (Boltzmann-averaged) descriptors.")}
    json.dump({"meta": meta, "molecules": out}, open(OUT, "w"))
    print(f"Wrote {OUT}: {len(out)} molecules, {n_calcs} calcs, workflows={workflows}"
          + (f", skipped {skipped}" if skipped else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
