"""Fold the cross-engine benchmark results into the amine dataset bundle.

Rewrites ``samples/amines50.json`` from a single-engine bundle (one Gaussian calc
per molecule) into the multi-engine ``calcs`` format: each molecule keeps its DFT
calculation (full descriptors) and gains xtb + MLIP calculations (energy +
optimized geometry + geometry RMSD vs DFT) from ``benchmarks/amines_cross_engine.json``.
The demo then shows all three engines per molecule side by side.

    python scripts/merge_multiengine_bundle.py
"""
from __future__ import annotations

import json

BUNDLE = "src/autoqchem_plus/api/samples/amines50.json"
REPORT = "benchmarks/amines_cross_engine.json"
ENGINE_META = {"xtb": {"workflow": "opt", "label": "xTB GFN2"},
               "mlip": {"workflow": "opt", "label": "eSEN-sm"}}


def main() -> int:
    bundle = json.load(open(BUNDLE))
    report = json.load(open(REPORT))
    by_smiles = {r["smiles"]: r for r in report["results"]}

    out = []
    added = {"xtb": 0, "mlip": 0}
    for mol in bundle["molecules"]:
        smiles = mol["canonical_smiles"]
        # DFT calc: carries the full descriptor set (the representative calc)
        calcs = [{
            "engine": mol.get("engine", "gaussian"),
            "energy_h": mol.get("energy_h"),
            "descriptors": mol.get("descriptors", []),
            "conformers": mol.get("conformers", []),
            "workflow": mol.get("workflow", "linked"),
        }]
        rep = by_smiles.get(smiles, {})
        for eng in ("xtb", "mlip"):
            r = (rep.get("engines") or {}).get(eng) or {}
            if r.get("status") == "done" and r.get("opt_xyz"):
                calcs.append({
                    "engine": eng,
                    "energy_h": r.get("energy_h"),
                    "descriptors": [],
                    "conformers": [{"energy_h": r.get("energy_h"), "xyz": r["opt_xyz"]}],
                    "workflow": ENGINE_META[eng]["workflow"],
                    "rmsd_vs_dft": r.get("rmsd_vs_dft"),
                })
                added[eng] += 1
        out.append({"canonical_smiles": smiles, "tags": mol.get("tags", []), "calcs": calcs})

    meta = dict(bundle.get("meta", {}))
    meta["engines"] = ["gaussian", "xtb", "mlip"]
    meta["note"] = ("Multi-engine: DFT (Gaussian) descriptors + xtb/MLIP geometry "
                    "benchmark (see benchmarks/amines_cross_engine.json).")
    json.dump({"meta": meta, "molecules": out}, open(BUNDLE, "w"))
    print(f"Wrote {BUNDLE}: {len(out)} molecules; "
          f"added xtb={added['xtb']} mlip={added['mlip']} calcs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
