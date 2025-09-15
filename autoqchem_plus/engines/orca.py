import os
import re
from typing import Dict, Optional

from ..utils.runner import ensure_binary, run_command


FINAL_SP_RE = re.compile(
    r"FINAL\s+SINGLE\s+POINT\s+ENERGY\s+(-?\d+\.\d+(?:[Ee][+-]?\d+)?)", re.IGNORECASE
)


def _read_xyz(xyz_path: str):
    with open(xyz_path) as f:
        lines = [l.strip() for l in f if l.strip()]
    try:
        n = int(lines[0])
    except Exception as e:
        raise ValueError(f"Invalid XYZ file: {xyz_path}") from e
    atoms = []
    for line in lines[2 : 2 + n]:
        parts = line.split()
        if len(parts) < 4:
            raise ValueError("Malformed XYZ coordinates")
        sym = parts[0]
        x, y, z = map(float, parts[1:4])
        atoms.append((sym, x, y, z))
    return atoms


def _write_orca_input(inp_path: str, atoms, method: str, basis: Optional[str]):
    # Basic ORCA input using simple keywords
    # If a composite method like B97-3c is provided, basis can be None
    if basis:
        header = f"! {method} {basis} SP"
    else:
        header = f"! {method} SP"

    lines = [header, "* xyz 0 1"]
    for sym, x, y, z in atoms:
        lines.append(f"{sym}  {x:.8f}  {y:.8f}  {z:.8f}")
    lines.append("*")
    with open(inp_path, "w") as f:
        f.write("\n".join(lines) + "\n")


def parse_energy(stdout: str) -> Optional[float]:
    m = None
    for m in FINAL_SP_RE.finditer(stdout):
        pass
    return float(m.group(1)) if m else None


def single_point(
    xyz_path: str,
    workdir: str,
    *,
    method: str = "B97-3c",
    basis: Optional[str] = None,
) -> Dict:
    """Run an ORCA single-point calculation.

    Note: Requires ORCA to be installed and `orca` on PATH.
    """
    orca_bin = ensure_binary("orca")
    atoms = _read_xyz(xyz_path)
    inp_path = os.path.join(workdir, "job.inp")
    _write_orca_input(inp_path, atoms, method, basis)

    proc = run_command([orca_bin, os.path.basename(inp_path)], cwd=workdir)

    stdout_path = os.path.join(workdir, "orca_stdout.txt")
    with open(stdout_path, "w") as f:
        f.write(proc.stdout)
    stderr_path = os.path.join(workdir, "orca_stderr.txt")
    with open(stderr_path, "w") as f:
        f.write(proc.stderr)

    energy = parse_energy(proc.stdout)

    return {
        "engine": "orca",
        "method": method,
        "basis": basis,
        "energy_h": energy,
        "stdout_path": stdout_path,
    }

