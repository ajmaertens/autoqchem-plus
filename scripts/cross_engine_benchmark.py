"""Cross-engine benchmark: xtb (Hoffman2/SGE) + MLIP (local) vs the DFT reference.

For each amine in ``samples/amines50.json`` we start from its *Gaussian/DFT*
optimized geometry (so atom ordering matches the reference exactly), re-optimize
with a cheaper engine, and measure:

  * **geometry fidelity** -- Kabsch RMSD of the re-optimized structure vs the DFT
    geometry (how well the cheap method reproduces DFT structure), and
  * **energy** -- the engine's total energy (absolute; per-method reference, so
    compare *within* an engine across the set, not across engines).

xtb runs on Hoffman2 over SSH/SGE; the MLIP runs locally through the dedicated
mlip venv (``$AQP_MLIP_PYTHON`` + ``$AQP_NNP_DIR``). Results (per-molecule energies,
RMSDs, and optimized geometries + aggregate stats) are written to a JSON report.

Usage:
    PYTHONPATH=src python scripts/cross_engine_benchmark.py \
        --engines mlip xtb --limit 49 --mlip-model esen-sm \
        --out benchmarks/amines_cross_engine.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

import numpy as np

from autoqchem_plus.benchmark.metrics import kabsch_rmsd, parity_stats
from autoqchem_plus.engines import run_engine
from autoqchem_plus.engines.inputs import read_xyz
from autoqchem_plus.engines.mlip import MLIPEngine
from autoqchem_plus.engines.xtb import XTBEngine
from autoqchem_plus.execute import LocalExecutor
from autoqchem_plus.execute.remote import SGEExecutor, SSHRemote

BUNDLE = "src/autoqchem_plus/api/samples/amines50.json"


def _coords(xyz_path: str) -> np.ndarray:
    return np.array([(x, y, z) for _, x, y, z in read_xyz(xyz_path)], dtype=float)


def _make_xtb(scratch: str) -> tuple:
    remote = SSHRemote(os.environ.get("AQP_HOFFMAN2_HOST", "hoffman2"))
    ex = SGEExecutor(remote, scratch, module_map={"xtb": "xtb/6.4.1"},
                     walltime="00:20:00", mem="4G")
    return XTBEngine(binary="xtb"), ex, {"optimize": True, "gfn": 2}


def _make_mlip(model: str) -> tuple:
    eng = MLIPEngine(model=model)     # reads AQP_MLIP_PYTHON / AQP_NNP_DIR
    return eng, LocalExecutor(), {"optimize": True, "charge": 0, "spin": 1}


def run_one(engine_name, engine, executor, opts, ref_xyz_text, workdir):
    """Optimize one molecule from the DFT geometry; return (energy_h, rmsd, opt_xyz)."""
    os.makedirs(workdir, exist_ok=True)
    ref_path = os.path.join(workdir, "input.xyz")
    with open(ref_path, "w") as f:
        f.write(ref_xyz_text if ref_xyz_text.endswith("\n") else ref_xyz_text + "\n")

    out = run_engine(engine, ref_path, workdir, executor,
                     poll_interval=2.0 if engine_name == "xtb" else 0.05, **opts)
    if out.status.value != "done":
        return {"status": out.status.value, "failure": getattr(out.failure_kind, "value", None)}

    rmsd, opt_xyz = None, None
    if out.geometry_path and os.path.isfile(out.geometry_path):
        with open(out.geometry_path) as f:
            opt_xyz = f.read()
        try:
            rmsd = kabsch_rmsd(_coords(ref_path), _coords(out.geometry_path))
        except Exception as exc:               # ordering/atom-count mismatch, etc.
            rmsd = None
            print(f"    ! rmsd failed: {exc}")
    return {"status": "done", "energy_h": out.energy_h, "rmsd_vs_dft": rmsd,
            "opt_xyz": opt_xyz}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engines", nargs="+", default=["mlip"], choices=["mlip", "xtb"])
    ap.add_argument("--limit", type=int, default=49)
    ap.add_argument("--mlip-model", default="esen-sm")
    ap.add_argument("--scratch", default="/u/scratch/m/maertens/aqp_xengine")
    ap.add_argument("--work", default=None, help="local working dir (default: scratchpad)")
    ap.add_argument("--out", default="cross_engine_report.json")
    args = ap.parse_args()

    work = args.work or os.path.join(os.environ.get("TMPDIR", "/tmp"), "aqp_xengine")
    os.makedirs(work, exist_ok=True)

    with open(BUNDLE) as f:
        mols = json.load(f)["molecules"][: args.limit]
    print(f"Loaded {len(mols)} amines; engines={args.engines}; work={work}")

    builders = {}
    if "xtb" in args.engines:
        builders["xtb"] = _make_xtb(args.scratch)
    if "mlip" in args.engines:
        builders["mlip"] = _make_mlip(args.mlip_model)

    results = []
    t0 = time.time()
    for i, mol in enumerate(mols):
        smiles = mol["canonical_smiles"]
        ref_xyz = (mol.get("conformers") or [{}])[0].get("xyz")
        row = {"smiles": smiles, "dft_energy_h": mol.get("energy_h"), "engines": {}}
        if not ref_xyz:
            row["skip"] = "no DFT geometry"
            results.append(row); continue
        print(f"[{i+1}/{len(mols)}] {smiles}")
        for name, (engine, executor, opts) in builders.items():
            wd = os.path.join(work, f"{i:03d}_{name}")
            try:
                r = run_one(name, engine, executor, opts, ref_xyz, wd)
            except Exception as exc:
                r = {"status": "error", "error": str(exc)}
                traceback.print_exc()
            row["engines"][name] = r
            e = r.get("energy_h"); rm = r.get("rmsd_vs_dft")
            print(f"    {name}: {r['status']}"
                  + (f"  E={e:.5f} Eh" if e is not None else "")
                  + (f"  RMSD={rm:.3f} A" if rm is not None else ""))
        results.append(row)

    # --- aggregate ---
    summary = {"n": len(results), "engines": {}}
    for name in builders:
        done = [r["engines"][name] for r in results
                if r["engines"].get(name, {}).get("status") == "done"]
        rmsds = [d["rmsd_vs_dft"] for d in done if d.get("rmsd_vs_dft") is not None]
        # energy correlation vs DFT across the set (within-engine consistency)
        pairs = [(r["dft_energy_h"], r["engines"][name]["energy_h"]) for r in results
                 if r["engines"].get(name, {}).get("status") == "done"
                 and r["dft_energy_h"] is not None
                 and r["engines"][name].get("energy_h") is not None]
        estat = None
        if len(pairs) >= 2:
            ref, cand = zip(*pairs)
            ps = parity_stats(list(ref), list(cand))
            estat = {"pearson_r_vs_dft": ps.pearson_r, "mae": ps.mae,
                     "rmse": ps.rmse, "bias": ps.bias, "n": len(pairs)}
        summary["engines"][name] = {
            "n_done": len(done),
            "rmsd_vs_dft": {"mean": float(np.mean(rmsds)) if rmsds else None,
                            "median": float(np.median(rmsds)) if rmsds else None,
                            "max": float(np.max(rmsds)) if rmsds else None,
                            "n": len(rmsds)},
            "energy_vs_dft": estat}

    report = {"summary": summary, "results": results,
              "elapsed_s": round(time.time() - t0, 1),
              "mlip_model": args.mlip_model}
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nWrote {args.out} ({report['elapsed_s']}s)")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
