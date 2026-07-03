"""CREST engine -- GFN-xTB metadynamics conformer search.

Validated on Hoffman2 with a personal CREST 3.0.2 build (xTB backend via module
``xtb/6.4.1``). Conformer energies are read from the ensemble file's comment
lines (absolute Hartree) -- the robust, version-stable source. NOTE: CREST 3.x's
``crest.energies`` is ``index  relative-energy(kcal/mol)``, NOT absolute Hartree,
so the ensemble file is preferred. Boltzmann aggregation lives in
``autoqchem_plus.featurize.aggregate``.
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


def parse_ensemble_energies(xyz_path: str) -> List[float]:
    """Absolute energies (Hartree) from an .xyz ensemble's per-conformer comment
    lines (line 2 of each ``natoms``/comment/coords block)."""
    energies: List[float] = []
    if not os.path.isfile(xyz_path):
        return energies
    with open(xyz_path) as f:
        lines = f.readlines()
    i = 0
    while i < len(lines):
        try:
            n = int(lines[i].strip())
        except (ValueError, IndexError):
            break
        comment = lines[i + 1] if i + 1 < len(lines) else ""
        for tok in comment.split():
            try:
                energies.append(float(tok))
                break
            except ValueError:
                continue
        i += n + 2
    return energies


def parse_crest_energies(workdir: str) -> List[float]:
    """Conformer energies (Hartree) from CREST output.

    Primary: the ensemble file's comment-line energies (absolute Hartree).
    Fallback: the last 'TOTAL ENERGY ... Eh' in ``crest.out``.
    """
    energies = parse_ensemble_energies(os.path.join(workdir, "crest_conformers.xyz"))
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
    descriptor_log = None          # conformer search -> no molecular descriptors

    def __init__(self, binary: str = "crest"):
        self.binary = binary

    def build_jobspec(self, input_xyz: str, workdir: str, *, gfn: int = 2,
                      threads: int = 4, **_) -> JobSpec:
        # CREST 3.x method flag is `--gfn2` / `--gfn1` / `--gfnff` (one token)
        cmd = [self.binary, os.path.abspath(input_xyz), f"--gfn{gfn}", "-T", str(threads)]
        return JobSpec(name="crest_search", command=cmd, workdir=workdir,
                       resources={"pe_shared": threads},
                       metadata={"engine": self.name, "gfn": gfn})

    def parse(self, result: JobResult, workdir: str) -> EngineOutput:
        ensemble = os.path.join(workdir, "crest_conformers.xyz")
        energies = parse_crest_energies(workdir)
        return EngineOutput(
            engine=self.name,
            energy_h=min(energies) if energies else None,   # lowest conformer
            conformer_energies_h=energies,
            ensemble_path=ensemble if os.path.isfile(ensemble) else None,
        )
