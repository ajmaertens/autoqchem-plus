import os
import re
from typing import Dict, List, Optional

from ..utils.runner import ensure_binary, run_command


REL_E_RE = re.compile(r"Erel\s*=\s*([-+]?\d+\.\d+)\s*kcal/mol", re.IGNORECASE)
FINAL_EH_RE = re.compile(r"TOTAL\s+ENERGY\s+(-?\d+\.\d+(?:[Ee][+-]?\d+)?)\s+Eh", re.IGNORECASE)


def _parse_crest_energies(workdir: str) -> List[float]:
    """
    Try to parse conformer energies (Hartree) from CREST outputs.
    Strategy:
      1) crest.energies if present (expects Eh as first float per line)
      2) conformer block comments in crest_conformers.xyz (rarely standardized)
      3) fallback: search crest.out for TOTAL ENERGY lines (last one only)
    """
    energies: List[float] = []
    efile = os.path.join(workdir, "crest.energies")
    if os.path.isfile(efile):
        try:
            with open(efile) as f:
                for line in f:
                    parts = line.strip().split()
                    # Heuristic: first token that parses as float is Eh
                    for tok in parts:
                        try:
                            e = float(tok)
                            energies.append(e)
                            break
                        except ValueError:
                            continue
        except Exception:
            pass
    if energies:
        return energies

    # Fallback: scan crest.out for TOTAL ENERGY and return only the last one
    cout = os.path.join(workdir, "crest.out")
    if os.path.isfile(cout):
        last_e: Optional[float] = None
        try:
            with open(cout) as f:
                for line in f:
                    m = FINAL_EH_RE.search(line)
                    if m:
                        last_e = float(m.group(1))
        except Exception:
            last_e = None
        if last_e is not None:
            return [last_e]
    return []


def search(xyz_path: str, workdir: str, *, gfn: int = 2) -> Dict:
    """
    Run CREST conformer search using the xTB backend.

    Returns a dict with keys:
      - engine: 'crest'
      - gfn: level used
      - stdout_path, stderr_path
      - ensemble_xyz: path to crest_conformers.xyz if present
      - energies_h: list of energies (Hartree) if parsed
    """
    crest_bin = ensure_binary("crest")

    # Basic command: crest input.xyz --gfn <n>
    cmd = [crest_bin, os.path.abspath(xyz_path), "--gfn", str(gfn)]

    proc = run_command(cmd, cwd=workdir)

    # Persist logs
    stdout_path = os.path.join(workdir, "crest_stdout.txt")
    with open(stdout_path, "w") as f:
        f.write(proc.stdout)
    stderr_path = os.path.join(workdir, "crest_stderr.txt")
    with open(stderr_path, "w") as f:
        f.write(proc.stderr)

    # Common ensemble file
    ensemble_xyz = os.path.join(workdir, "crest_conformers.xyz")
    if not os.path.isfile(ensemble_xyz):
        ensemble_xyz = None

    energies_h = _parse_crest_energies(workdir)

    return {
        "engine": "crest",
        "gfn": gfn,
        "stdout_path": stdout_path,
        "stderr_path": stderr_path,
        "ensemble_xyz": ensemble_xyz,
        "energies_h": energies_h,
    }

