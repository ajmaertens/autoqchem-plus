"""xTB engine (GFN-xTB) -- fast semiempirical tier.

Harvested from ``xtb_test_implementation/autoqchem_plus/engines/xtb.py`` and
rewired to emit a JobSpec for the executor.
"""
from __future__ import annotations

import os
import re
from typing import Optional

from ..execute import JobResult, JobSpec
from .base import Engine, EngineOutput

ENERGY_RE = re.compile(
    r"TOTAL\s+ENERGY\s+(-?\d+\.\d+(?:[Ee][+-]?\d+)?)\s+Eh", re.IGNORECASE
)


def parse_energy(stdout: str) -> Optional[float]:
    """Last 'TOTAL ENERGY ... Eh' value (Hartree) from xTB stdout, or None."""
    matches = list(ENERGY_RE.finditer(stdout))
    return float(matches[-1].group(1)) if matches else None


class XTBEngine(Engine):
    name = "xtb"
    kind = "xtb"

    def __init__(self, binary: str = "xtb"):
        self.binary = binary

    def build_jobspec(self, input_xyz: str, workdir: str, *, gfn: int = 2,
                      optimize: bool = False, **_) -> JobSpec:
        cmd = [self.binary, os.path.abspath(input_xyz),
               "--opt" if optimize else "--sp", "--gfn", str(gfn)]
        return JobSpec(name=f"xtb_{'opt' if optimize else 'sp'}", command=cmd,
                       workdir=workdir,
                       metadata={"engine": self.name, "gfn": gfn, "optimize": optimize})

    def parse(self, result: JobResult, workdir: str) -> EngineOutput:
        stdout = ""
        if result.stdout_path and os.path.isfile(result.stdout_path):
            with open(result.stdout_path) as f:
                stdout = f.read()
        opt_xyz = os.path.join(workdir, "xtbopt.xyz")
        return EngineOutput(
            engine=self.name,
            energy_h=parse_energy(stdout),
            geometry_path=opt_xyz if os.path.isfile(opt_xyz) else None,
        )
