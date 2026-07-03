"""ORCA engine -- DFT (free for academics).

Harvested from ``xtb_test_implementation/autoqchem_plus/engines/orca.py`` and
rewired to emit a JobSpec. ``build_jobspec`` writes the ORCA input file into
``workdir`` and returns the command to run it.
"""
from __future__ import annotations

import os
import re
from typing import Optional

from ..execute import JobResult, JobSpec
from .base import Engine, EngineOutput
from .inputs import read_xyz

FINAL_SP_RE = re.compile(
    r"FINAL\s+SINGLE\s+POINT\s+ENERGY\s+(-?\d+\.\d+(?:[Ee][+-]?\d+)?)", re.IGNORECASE
)


def parse_energy(stdout: str) -> Optional[float]:
    """Last 'FINAL SINGLE POINT ENERGY' value (Hartree) from ORCA stdout."""
    matches = list(FINAL_SP_RE.finditer(stdout))
    return float(matches[-1].group(1)) if matches else None


def write_orca_input(inp_path: str, atoms, method: str, basis: Optional[str],
                     charge: int = 0, mult: int = 1) -> None:
    header = f"! {method} {basis} SP" if basis else f"! {method} SP"
    lines = [header, f"* xyz {charge} {mult}"]
    lines += [f"{sym}  {x:.8f}  {y:.8f}  {z:.8f}" for sym, x, y, z in atoms]
    lines.append("*")
    with open(inp_path, "w") as f:
        f.write("\n".join(lines) + "\n")


class ORCAEngine(Engine):
    name = "orca"
    kind = "dft"

    def __init__(self, binary: str = "orca"):
        self.binary = binary

    def build_jobspec(self, input_xyz: str, workdir: str, *, method: str = "B97-3c",
                      basis: Optional[str] = None, charge: int = 0, mult: int = 1,
                      **_) -> JobSpec:
        os.makedirs(workdir, exist_ok=True)
        inp_path = os.path.join(workdir, "job.inp")
        write_orca_input(inp_path, read_xyz(input_xyz), method, basis, charge, mult)
        # ORCA is invoked with the input file's basename from within workdir
        return JobSpec(name="orca_sp", command=[self.binary, "job.inp"], workdir=workdir,
                       metadata={"engine": self.name, "method": method, "basis": basis})

    def parse(self, result: JobResult, workdir: str) -> EngineOutput:
        stdout = ""
        if result.stdout_path and os.path.isfile(result.stdout_path):
            with open(result.stdout_path) as f:
                stdout = f.read()
        return EngineOutput(engine=self.name, energy_h=parse_energy(stdout))
