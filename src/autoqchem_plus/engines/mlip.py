"""MLIP engine -- machine-learned interatomic potentials (roadmap §3.2).

Runs **UMA** / **eSEN** (fairchem) and **MACE-OFF** (mace-torch). MLIPs
approximate DFT at a fraction of the cost and run on a laptop/GPU without a
scheduler -- so this engine targets the LocalExecutor, not the DFT cluster.
Because MLIP deps (fairchem/torch/numpy2) conflict with the base env, it runs the
ASE runner (``_mlip_run.py``) as a subprocess in a *separate* interpreter
(``python=`` / $AQP_MLIP_PYTHON); fairchem checkpoints load from ``nnp_dir`` /
$AQP_NNP_DIR. This gives the DFT-vs-MLIP benchmark and the property model's MLIP
track an actual MLIP to compare against.

Models: ``uma-s``, ``uma-m``, ``esen-sm``, ``esen-sm-direct``, ``esen-md``,
``mace``, ``mock`` (deterministic, dependency-free -- for tests/CI).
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

    def __init__(self, model: str = "esen-sm", python: Optional[str] = None,
                 nnp_dir: Optional[str] = None):
        self.model = model
        # a dedicated MLIP env (fairchem/mace); base interpreter is fine for 'mock'
        self.python = python or os.environ.get("AQP_MLIP_PYTHON") or sys.executable
        self.nnp_dir = nnp_dir or os.environ.get("AQP_NNP_DIR", "")

    def build_jobspec(self, input_xyz: str, workdir: str, *, optimize: bool = False,
                      charge: int = 0, spin: int = 1, model: Optional[str] = None, **_) -> JobSpec:
        mdl = model or self.model                 # allow a per-calculation model override
        cmd = [self.python, _RUNNER, os.path.abspath(input_xyz), "--model", mdl,
               "--charge", str(charge), "--spin", str(spin)]
        if self.nnp_dir:
            cmd += ["--nnp-dir", self.nnp_dir]
        if optimize:
            cmd.append("--opt")
        return JobSpec(name=f"mlip_{mdl}", command=cmd, workdir=workdir,
                       metadata={"engine": self.name, "model": mdl})

    def parse(self, result: JobResult, workdir: str) -> EngineOutput:
        stdout = ""
        if result.stdout_path and os.path.isfile(result.stdout_path):
            with open(result.stdout_path) as f:
                stdout = f.read()
        opt_xyz = os.path.join(workdir, "mlipopt.xyz")
        return EngineOutput(engine=self.name, energy_h=parse_energy(stdout),
                            geometry_path=opt_xyz if os.path.isfile(opt_xyz) else None)
