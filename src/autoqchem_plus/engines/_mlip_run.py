"""Standalone MLIP runner (invoked as a subprocess by MLIPEngine).

Computes a machine-learned-potential energy (optionally optimizing) for an .xyz
via ASE and prints ``MLIP ENERGY <hartree> Eh``. Import-free of autoqchem_plus so
it can run in a *separate* environment (MLIP deps like fairchem/torch conflict
with the base env's numpy — hence the isolation).

Models:
  * ``uma-s`` / ``uma-m``        -- UMA (fairchem), task ``omol``
  * ``esen-sm`` / ``esen-sm-direct`` / ``esen-md`` -- eSEN (fairchem)
  * ``mace`` / ``mace-off``      -- MACE-OFF (mace-torch)
  * ``mock``                     -- deterministic, dependency-free (tests/CI)

fairchem checkpoints are loaded from ``--nnp-dir`` (or $AQP_NNP_DIR).
"""
import argparse
import os
import sys

HARTREE_PER_EV = 1.0 / 27.211386245988

# model name -> (checkpoint filename, fairchem task_name or None)
FAIRCHEM_MODELS = {
    "uma-s": ("uma-s-1p1.pt", "omol"),
    "uma-m": ("uma-m-1p1.pt", "omol"),
    "esen-sm": ("esen_sm_conserving_all.pt", None),
    "esen-sm-direct": ("esen_sm_direct_all.pt", None),
    "esen-md": ("esen_md_direct_all.pt", None),
}


def _mock_energy(atoms) -> float:
    import numpy as np

    z = atoms.get_atomic_numbers()
    pos = atoms.get_positions()
    return float(-0.5 * np.sum(z) - 1e-3 * np.sum((pos - pos.mean(axis=0)) ** 2))


def _fairchem_calc(model: str, nnp_dir: str, charge: int, spin: int):
    import functools

    import torch
    # trusted local checkpoints contain fairchem config objects (not just weights)
    torch.load = functools.partial(torch.load, weights_only=False)
    from fairchem.core import FAIRChemCalculator, pretrained_mlip

    fname, task = FAIRCHEM_MODELS[model]
    path = os.path.join(nnp_dir, fname)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"checkpoint not found: {path}")
    unit = pretrained_mlip.load_predict_unit(path, device="cpu")
    return (FAIRChemCalculator(unit, task_name=task) if task
            else FAIRChemCalculator(unit)), task


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("xyz")
    ap.add_argument("--model", default="esen-sm")
    ap.add_argument("--nnp-dir", default=os.environ.get("AQP_NNP_DIR", ""))
    ap.add_argument("--charge", type=int, default=0)
    ap.add_argument("--spin", type=int, default=1)
    ap.add_argument("--opt", action="store_true")
    args = ap.parse_args(argv)

    from ase.io import read

    atoms = read(args.xyz)

    if args.model == "mock":
        print(f"MLIP ENERGY {_mock_energy(atoms):.8f} Eh")
        return 0

    try:
        if args.model in FAIRCHEM_MODELS:
            calc, task = _fairchem_calc(args.model, args.nnp_dir, args.charge, args.spin)
            if task:  # UMA needs charge/spin in atoms.info
                atoms.info.update(charge=args.charge, spin=args.spin)
        elif args.model.startswith("mace"):
            from mace.calculators import mace_off
            calc = mace_off(model="small", default_dtype="float64")
        else:
            print(f"error: unknown MLIP model '{args.model}'", file=sys.stderr)
            return 2
        atoms.calc = calc
    except Exception as exc:
        print(f"error: could not load MLIP '{args.model}': {exc}", file=sys.stderr)
        return 2

    if args.opt:
        from ase.optimize import BFGS
        BFGS(atoms, logfile=None).run(fmax=0.05, steps=250)
        from ase.io import write
        write("mlipopt.xyz", atoms)

    print(f"MLIP ENERGY {atoms.get_potential_energy() * HARTREE_PER_EV:.8f} Eh")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
