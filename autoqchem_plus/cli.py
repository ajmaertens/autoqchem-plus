import argparse
import json
import os
import sys
from datetime import datetime


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="aqp", description="AutoQChem+ minimal CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="Run a tiny local xTB single-point or opt")
    run.add_argument("smiles", help="Input SMILES string, e.g. 'CCO' or 'O'")
    run.add_argument("--opt", action="store_true", help="Optimize geometry (xTB --opt)")
    run.add_argument("--gfn", type=int, default=2, help="xTB GFN level (1, 2, etc.)")
    run.add_argument("--out", default="outputs", help="Output base directory")
    run.add_argument(
        "--job-id",
        default=None,
        help="Optional job id. Default is timestamp-based",
    )
    
    conf = sub.add_parser("conf", help="Run CREST conformer search locally")
    conf.add_argument("smiles", help="Input SMILES string, e.g. 'CCO' or 'O'")
    conf.add_argument("--gfn", type=int, default=2, help="xTB/CREST GFN level")
    conf.add_argument("--out", default="outputs", help="Output base directory")
    conf.add_argument("--job-id", default=None, help="Optional job id")

    orcasp = sub.add_parser("orca-sp", help="Run an ORCA single-point locally")
    orcasp.add_argument("smiles", help="Input SMILES string")
    orcasp.add_argument("--method", default="B97-3c", help="ORCA method keyword")
    orcasp.add_argument("--basis", default=None, help="ORCA basis (optional)")
    orcasp.add_argument("--out", default="outputs", help="Output base directory")
    orcasp.add_argument("--job-id", default=None, help="Optional job id")
    return p


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def cmd_run(args: argparse.Namespace) -> int:
    from .workflows.singlepoint import run as run_singlepoint

    job_id = args.job_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    job_dir = os.path.join(args.out, job_id)
    _ensure_dir(job_dir)

    result = run_singlepoint(
        smiles=args.smiles,
        outdir=job_dir,
        optimize=args.opt,
        gfn=args.gfn,
    )

    # Also write a top-level result.json in job_dir for convenience
    with open(os.path.join(job_dir, "result.json"), "w") as f:
        json.dump(result, f, indent=2)

    print(json.dumps(result, indent=2))
    return 0


def cmd_conf(args: argparse.Namespace) -> int:
    from .workflows.conformers import run_crest

    job_id = args.job_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    job_dir = os.path.join(args.out, job_id)
    _ensure_dir(job_dir)

    result = run_crest(smiles=args.smiles, outdir=job_dir, gfn=args.gfn)
    with open(os.path.join(job_dir, "result.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    return 0


def cmd_orca_sp(args: argparse.Namespace) -> int:
    from .workflows.singlepoint import run as run_singlepoint
    # Reuse xTB-generated geometry for ORCA single-point
    job_id = args.job_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    job_dir = os.path.join(args.out, job_id)
    _ensure_dir(job_dir)

    # Generate input.xyz via RDKit
    from .utils.io import smiles_to_xyz
    input_xyz = os.path.join(job_dir, "input.xyz")
    smiles_to_xyz(args.smiles, input_xyz, name="AutoQChem+ ORCA input")

    # Run ORCA single point
    from .engines.orca import single_point as orca_sp
    oresult = orca_sp(input_xyz, job_dir, method=args.method, basis=args.basis)
    with open(os.path.join(job_dir, "result.json"), "w") as f:
        json.dump(oresult, f, indent=2)
    print(json.dumps(oresult, indent=2))
    return 0


def main(argv=None) -> int:
    parser = _build_parser()
    ns = parser.parse_args(argv)
    if ns.cmd == "run":
        return cmd_run(ns)
    if ns.cmd == "conf":
        return cmd_conf(ns)
    if ns.cmd == "orca-sp":
        return cmd_orca_sp(ns)
    parser.print_help()
    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
