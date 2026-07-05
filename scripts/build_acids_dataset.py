"""Build the 100-carboxylic-acid dataset through three descriptor workflows.

Composite level-of-theory: an MLIP (eSEN-sm) provides the geometry (RDKit-generated
conformer ensemble, each MLIP-optimized) and a cheaper-or-DFT single point provides
the descriptors -- the SP//opt idea with the MLIP in the opt slot.

  * xtb_mlip   GFN2-xTB // eSEN-sm            (fast, xtb-level electronic descriptors)
  * dft_mlip   wB97-XD/def2-TZVPP/SMD(DCM) // eSEN-sm   (ORCA SP on the MLIP geometry)
  * orca_crest wB97-XD/def2-TZVPP/SMD(DCM) // wB97-XD/def2-SVP  (full ORCA DFT,
               CREST conformers -- the reference workflow; heaviest)

Staged + resumable: every (molecule, stage) result is checkpointed to a JSON so a
long campaign survives interruptions. Stage `geom` runs locally (MLIP); the SP/DFT
stages submit to Hoffman2 (SGE) over SSH.

    PYTHONPATH=src AQP_MLIP_PYTHON=.../mlipenv/bin/python AQP_NNP_DIR=.../nnps \
      python scripts/build_acids_dataset.py --stage geom --limit 100
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ACIDS = "scripts/carboxylic_acids_100.json"
GEOM_CACHE = "scripts/_acids_geometries.json"          # MLIP-opt geometries (stage geom)
MLIP_MODEL = "esen-sm"
DCM = ("CH2Cl2", "SMD")                                 # (solvent, solvation) for ORCA


def _load_json(path, default):
    return json.load(open(path)) if os.path.isfile(path) else default


def _save_json(path, obj):
    tmp = path + ".tmp"
    json.dump(obj, open(tmp, "w"))
    os.replace(tmp, path)


# --- stage: MLIP geometry (RDKit ensemble -> MLIP-opt each, lowest = representative) ---
def mlip_geometry(smiles, work, n_conf, model=MLIP_MODEL):
    from autoqchem_plus.engines import run_engine
    from autoqchem_plus.engines.inputs import generate_conformers
    from autoqchem_plus.engines.mlip import MLIPEngine
    from autoqchem_plus.execute import LocalExecutor

    ens = generate_conformers(smiles, n_conformers=n_conf, name="c")
    eng, ex = MLIPEngine(model=model), LocalExecutor()
    opt = []
    for i, (xyz_text, _) in enumerate(ens):
        cdir = os.path.join(work, f"conf{i}")
        os.makedirs(cdir, exist_ok=True)
        p = os.path.join(cdir, "in.xyz")
        open(p, "w").write(xyz_text)
        out = run_engine(eng, p, cdir, ex, optimize=True, charge=0, spin=1)
        if out.status.value == "done" and out.geometry_path and os.path.isfile(out.geometry_path):
            opt.append({"energy_h": out.energy_h, "xyz": open(out.geometry_path).read()})
    opt.sort(key=lambda c: c["energy_h"] if c["energy_h"] is not None else 1e9)
    return opt      # ascending energy; opt[0] is the representative geometry


def stage_geom(mols, limit, n_conf, work):
    cache = _load_json(GEOM_CACHE, {})
    for i, m in enumerate(mols[:limit]):
        smi = m["canonical_smiles"]
        if smi in cache and cache[smi].get("conformers"):
            continue
        try:
            confs = mlip_geometry(smi, os.path.join(work, f"{i:03d}"), n_conf)
            cache[smi] = {"model": MLIP_MODEL, "n_conf": len(confs), "conformers": confs}
            e = confs[0]["energy_h"] if confs else None
            print(f"[{i+1}/{min(limit,len(mols))}] {smi:32s} {len(confs)} conf"
                  + (f"  E={e:.5f} Eh" if e is not None else "  (failed)"))
        except Exception as exc:
            cache[smi] = {"model": MLIP_MODEL, "n_conf": 0, "conformers": [], "error": str(exc)}
            print(f"[{i+1}] {smi}  ERROR {exc}")
        _save_json(GEOM_CACHE, cache)      # checkpoint after every molecule
    done = sum(1 for v in cache.values() if v.get("conformers"))
    print(f"geom stage: {done}/{min(limit,len(mols))} molecules have MLIP geometries")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["geom", "xtb_mlip", "dft_mlip", "orca_crest"])
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--n-conf", type=int, default=5, help="RDKit conformers per molecule")
    ap.add_argument("--work", default=None)
    args = ap.parse_args()

    work = args.work or os.path.join(os.environ.get("TMPDIR", "/tmp"), "aqp_acids")
    os.makedirs(work, exist_ok=True)
    mols = json.load(open(ACIDS))["molecules"]
    print(f"{len(mols)} acids; stage={args.stage}; n_conf={args.n_conf}; work={work}")

    if args.stage == "geom":
        stage_geom(mols, args.limit, args.n_conf, work)
    else:
        print(f"stage {args.stage}: SP/DFT cluster stage -- see next campaign step")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
