"""Gaussian (g16) engine -- DFT, the legacy auto-qchem workhorse.

Validated on Hoffman2 (module ``gaussian/g16c02_avx``): writes a ``.gjf``, runs
``g16`` which produces a ``.log``, and parses the final SCF energy. Note g16root
on Hoffman2 points directly at the exe dir, so the module's env is correct as-is
(do NOT source g16.profile -- it double-appends and breaks GAUSS_EXEDIR).
"""
from __future__ import annotations

import os
import re
from typing import Optional

from ..execute import JobResult, JobSpec
from .base import Engine, EngineOutput
from .inputs import read_xyz

# "SCF Done:  E(RPBE1PBE) =  -76.3255743200     A.U. after ..."
SCF_DONE_RE = re.compile(r"SCF Done:\s+E\(\S+\)\s*=\s*(-?\d+\.\d+)")


def parse_energy(log_text: str) -> Optional[float]:
    """Last 'SCF Done' energy (Hartree) from a Gaussian log, or None."""
    matches = list(SCF_DONE_RE.finditer(log_text))
    return float(matches[-1].group(1)) if matches else None


def write_gaussian_input(path: str, atoms, method: str, basis: str,
                         charge: int = 0, mult: int = 1,
                         mem: str = "2GB", nproc: int = 1) -> None:
    lines = [f"%mem={mem}", f"%nprocshared={nproc}", f"#p {method}/{basis} SP",
             "", "auto-qchem+ job", "", f"{charge} {mult}"]
    lines += [f"{sym}  {x:.8f}  {y:.8f}  {z:.8f}" for sym, x, y, z in atoms]
    lines.append("")            # Gaussian requires a trailing blank line
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


class GaussianEngine(Engine):
    name = "gaussian"
    kind = "dft"
    descriptor_log = "mol.log"      # g16 writes the parseable log here

    def __init__(self, binary: str = "g16", method: str = "PBE1PBE",
                 basis: str = "6-31G(d)", mem: str = "2GB", nproc: int = 1):
        self.binary = binary
        self.method = method
        self.basis = basis
        self.mem = mem
        self.nproc = nproc

    def build_jobspec(self, input_xyz: str, workdir: str, *, method: Optional[str] = None,
                      basis: Optional[str] = None, charge: int = 0, mult: int = 1,
                      **_) -> JobSpec:
        os.makedirs(workdir, exist_ok=True)
        gjf = os.path.join(workdir, "mol.gjf")
        write_gaussian_input(gjf, read_xyz(input_xyz), method or self.method,
                             basis or self.basis, charge, mult, self.mem, self.nproc)
        # g16 in file mode writes mol.log next to the input (parsed below)
        return JobSpec(name="g16_sp", command=[self.binary, "mol.gjf"], workdir=workdir,
                       metadata={"engine": self.name, "method": method or self.method})

    def parse(self, result: JobResult, workdir: str) -> EngineOutput:
        log_path = os.path.join(workdir, "mol.log")
        text = ""
        if os.path.isfile(log_path):
            with open(log_path, errors="ignore") as f:
                text = f.read()
        return EngineOutput(engine=self.name, energy_h=parse_energy(text))
