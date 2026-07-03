"""CLI: extract engine-agnostic descriptors from a QM output file.

    python -m autoqchem_plus.featurize path/to/job.log
    python -m autoqchem_plus.featurize job.log --format csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys

from .extractor import extract


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="autoqchem_plus.featurize", description=__doc__)
    parser.add_argument("logfile", help="QM output file (Gaussian/ORCA/NWChem/Psi4/...)")
    parser.add_argument("--format", choices=("json", "csv"), default="json",
                        help="output format (default: json)")
    args = parser.parse_args(argv)

    try:
        result = extract(args.logfile)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    for w in result.warnings:
        print(f"warning: {w}", file=sys.stderr)

    if args.format == "json":
        print(json.dumps({
            "engine": result.engine,
            "engine_version": result.engine_version,
            "charge": result.charge,
            "multiplicity": result.multiplicity,
            "n_atoms": result.n_atoms,
            "descriptors": [
                {**d.to_row(), "units": d.units} for d in result.descriptors
            ],
        }, indent=2))
    else:
        writer = csv.DictWriter(
            sys.stdout,
            fieldnames=["name", "scope", "atom_index", "atom_label", "value", "units"],
        )
        writer.writeheader()
        for d in result.descriptors:
            writer.writerow({**d.to_row(), "units": d.units})

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
