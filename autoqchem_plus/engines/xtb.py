import os
import re
from typing import Dict, Optional

from ..utils.runner import ensure_binary, run_command


ENERGY_RE = re.compile(r"TOTAL\s+ENERGY\s+(-?\d+\.\d+(?:[Ee][+-]?\d+)?)\s+Eh", re.IGNORECASE)


def parse_energy(stdout: str) -> Optional[float]:
    """Extract total energy (Hartree) from xTB stdout."""
    m = None
    # Search last occurrence to pick the final energy
    for m in ENERGY_RE.finditer(stdout):
        pass
    if m:
        return float(m.group(1))
    return None


def single_point(xyz_path: str, workdir: str, *, gfn: int = 2, optimize: bool = False) -> Dict:
    """
    Run xTB single point (or optimization if optimize=True).

    Returns dict with keys: engine, gfn, optimize, energy_h, stdout_path, output_xyz (if present).
    """
    xtb_bin = ensure_binary("xtb")

    cmd = [xtb_bin, os.path.abspath(xyz_path)]
    if optimize:
        cmd += ["--opt"]
    else:
        cmd += ["--sp"]
    cmd += ["--gfn", str(gfn)]

    proc = run_command(cmd, cwd=workdir)

    # Persist stdout for easier debugging
    stdout_path = os.path.join(workdir, "xtb_stdout.txt")
    with open(stdout_path, "w") as f:
        f.write(proc.stdout)
    stderr_path = os.path.join(workdir, "xtb_stderr.txt")
    with open(stderr_path, "w") as f:
        f.write(proc.stderr)

    energy = parse_energy(proc.stdout)

    # xTB writes optimized structure as xtbopt.xyz when --opt
    opt_xyz = os.path.join(workdir, "xtbopt.xyz")
    output_xyz = opt_xyz if (optimize and os.path.isfile(opt_xyz)) else None

    return {
        "engine": "xtb",
        "gfn": gfn,
        "optimize": optimize,
        "energy_h": energy,
        "stdout_path": stdout_path,
        "output_xyz": output_xyz,
    }

