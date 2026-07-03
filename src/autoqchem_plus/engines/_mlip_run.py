"""Standalone MLIP runner (invoked as a subprocess by MLIPEngine).

Computes a machine-learned-potential energy (optionally optimizing) for an .xyz
via ASE and prints ``MLIP ENERGY <hartree> Eh``. Kept import-free of
autoqchem_plus so it runs anywhere the model libs are present.

Models: ``ani2x`` (torchani), ``mace``/``mace-off`` (mace-torch), ``mock``
(deterministic, torch-free -- for the pipeline to run/test without an MLIP).
"""
import argparse
import sys

HARTREE_PER_EV = 1.0 / 27.211386245988


def _mock_energy(atoms) -> float:
    import numpy as np

    z = atoms.get_atomic_numbers()
    pos = atoms.get_positions()
    # deterministic pseudo-energy (Hartree-scale): atom count + a compactness term
    return float(-0.5 * np.sum(z) - 1e-3 * np.sum((pos - pos.mean(axis=0)) ** 2))


def _calculator(model: str):
    if model == "ani2x":
        import torchani
        return torchani.models.ANI2x().ase()
    if model.startswith("mace"):
        from mace.calculators import mace_off
        return mace_off(model="small", default_dtype="float64")
    raise ValueError(f"unknown MLIP model: {model}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("xyz")
    ap.add_argument("--model", default="ani2x")
    ap.add_argument("--opt", action="store_true")
    args = ap.parse_args(argv)

    from ase.io import read

    atoms = read(args.xyz)

    if args.model == "mock":
        print(f"MLIP ENERGY {_mock_energy(atoms):.8f} Eh")
        return 0

    try:
        atoms.calc = _calculator(args.model)
    except Exception as exc:  # missing torch / model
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
