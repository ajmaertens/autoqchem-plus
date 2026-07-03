"""MLIP engine -- machine-learned interatomic potentials (roadmap §3.2).

MLIPs (ANI-2x, MACE-OFF, UMA, ...) approximate DFT at a fraction of the cost and
run on a laptop/GPU without a scheduler -- so this engine targets the
LocalExecutor (or a GPU executor), not the DFT cluster. It runs an ASE-based
runner (``_mlip_run.py``) as a subprocess and parses the energy. This gives the
DFT-vs-MLIP benchmark harness (and the property model's MLIP track) an actual
MLIP to compare against -- the piece that was missing.
"""
from __future__ import annotations

import os
import re
import sys
from typing import Optional

from ..execute import JobResult, JobSpec
from .base import Engine, EngineOutput

ENERGY_RE = re.compile(r"MLIP ENERGY\s+(-?\d+\.\d+(?:[Ee][+-]?\d+)?)\s+Eh")

_RUNNER = os.path.join(os.path.dirname(__file__), "_mlip_run.py")


def parse_energy(stdout: str) -> Optional[float]:
    matches = list(ENERGY_RE.finditer(stdout))
    return float(matches[-1].group(1)) if matches else None


class MLIPEngine(Engine):
    name = "mlip"
    kind = "mlip"
    descriptor_log = None      # MLIPs give energy/geometry, not QM descriptors

    def __init__(self, model: str = "ani2x", python: Optional[str] = None):
        self.model = model
        self.python = python or sys.executable

    def build_jobspec(self, input_xyz: str, workdir: str, *, optimize: bool = False, **_) -> JobSpec:
        cmd = [self.python, _RUNNER, os.path.abspath(input_xyz), "--model", self.model]
        if optimize:
            cmd.append("--opt")
        return JobSpec(name=f"mlip_{self.model}", command=cmd, workdir=workdir,
                       metadata={"engine": self.name, "model": self.model})

    def parse(self, result: JobResult, workdir: str) -> EngineOutput:
        stdout = ""
        if result.stdout_path and os.path.isfile(result.stdout_path):
            with open(result.stdout_path) as f:
                stdout = f.read()
        opt_xyz = os.path.join(workdir, "mlipopt.xyz")
        return EngineOutput(engine=self.name, energy_h=parse_energy(stdout),
                            geometry_path=opt_xyz if os.path.isfile(opt_xyz) else None)
