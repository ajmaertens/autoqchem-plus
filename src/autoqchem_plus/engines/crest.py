"""CREST engine -- GFN-xTB metadynamics conformer search.

Harvested from ``xtb_test_implementation/autoqchem_plus/engines/crest.py`` and
rewired to emit a JobSpec. ``parse`` reads the CREST ensemble + energies from
the working directory. Boltzmann aggregation lives in
``autoqchem_plus.featurize.aggregate`` (also harvested).
"""
from __future__ import annotations

import os
import re
from typing import List, Optional

from ..execute import JobResult, JobSpec
from .base import Engine, EngineOutput

FINAL_EH_RE = re.compile(
    r"TOTAL\s+ENERGY\s+(-?\d+\.\d+(?:[Ee][+-]?\d+)?)\s+Eh", re.IGNORECASE
)


def parse_crest_energies(workdir: str) -> List[float]:
    """Conformer energies (Hartree) from CREST output.

    Prefers ``crest.energies`` (first float per line = Eh); falls back to the
    last 'TOTAL ENERGY ... Eh' in ``crest.out``.
    """
    energies: List[float] = []
    efile = os.path.join(workdir, "crest.energies")
    if os.path.isfile(efile):
        with open(efile) as f:
            for line in f:
                for tok in line.split():
                    try:
                        energies.append(float(tok))
                        break
                    except ValueError:
                        continue
    if energies:
        return energies

    cout = os.path.join(workdir, "crest.out")
    if os.path.isfile(cout):
        last: Optional[float] = None
        with open(cout) as f:
            for line in f:
                m = FINAL_EH_RE.search(line)
                if m:
                    last = float(m.group(1))
        if last is not None:
            return [last]
    return []


class CRESTEngine(Engine):
    name = "crest"
    kind = "xtb"   # CREST samples with GFN-xTB; DB method.kind = 'xtb'

    def __init__(self, binary: str = "crest"):
        self.binary = binary

    def build_jobspec(self, input_xyz: str, workdir: str, *, gfn: int = 2, **_) -> JobSpec:
        cmd = [self.binary, os.path.abspath(input_xyz), "--gfn", str(gfn)]
        return JobSpec(name="crest_search", command=cmd, workdir=workdir,
                       metadata={"engine": self.name, "gfn": gfn})

    def parse(self, result: JobResult, workdir: str) -> EngineOutput:
        ensemble = os.path.join(workdir, "crest_conformers.xyz")
        return EngineOutput(
            engine=self.name,
            conformer_energies_h=parse_crest_energies(workdir),
            ensemble_path=ensemble if os.path.isfile(ensemble) else None,
        )
