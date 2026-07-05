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
# the chained Gaussian workflow the amines were run at (GaussianEngine linked
# defaults: PBE1PBE, opt 6-31G(d), SP 6-311+G(d,p), gas phase) -> SP//opt notation
DFT_LEVEL = "PBE1PBE/6-311+G(d,p)//PBE1PBE/6-31G(d)"


def main() -> int:
    bundle = json.load(open(BUNDLE))
    report = json.load(open(REPORT))
    by_smiles = {r["smiles"]: r for r in report["results"]}
    mlip_model = report.get("mlip_model", "esen-sm")

    out = []
    added = {"xtb": 0, "mlip": 0}
    for mol in bundle["molecules"]:
        smiles = mol["canonical_smiles"]
        # DFT source: idempotent -- read from the single-engine shape OR a prior
        # multi-engine `calcs` list (so re-running doesn't wipe the descriptors).
        if mol.get("calcs"):
            g = next((c for c in mol["calcs"] if c.get("engine") in ("gaussian", "orca")),
                     mol["calcs"][0])
        else:
            g = mol
        # DFT calc: carries the full descriptor set (the representative calc)
        calcs = [{
            "engine": g.get("engine", "gaussian"),
            "energy_h": g.get("energy_h"),
            "descriptors": g.get("descriptors", []),
            "conformers": g.get("conformers", []),
            "workflow": g.get("workflow", "linked"),
            "level_of_theory": DFT_LEVEL,
            "conformer_source": "rdkit",     # geometries seeded from RDKit (ETKDG)
        }]
        rep = by_smiles.get(smiles, {})
        for eng in ("xtb", "mlip"):
            r = (rep.get("engines") or {}).get(eng) or {}
            if r.get("status") == "done" and r.get("opt_xyz"):
                calc = {
                    "engine": eng,
                    "energy_h": r.get("energy_h"),
                    "descriptors": [],
                    "conformers": [{"energy_h": r.get("energy_h"), "xyz": r["opt_xyz"]}],
                    "workflow": ENGINE_META[eng]["workflow"],
                    "rmsd_vs_dft": r.get("rmsd_vs_dft"),
                    "conformer_source": "rdkit",
                }
                if eng == "xtb":
                    calc["level_of_theory"] = "GFN2-xTB"   # electronic-structure method, no basis
                if eng == "mlip":
                    calc["mlip_model"] = mlip_model
                calcs.append(calc)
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
