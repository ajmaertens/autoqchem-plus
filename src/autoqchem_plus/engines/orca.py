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


def _orca_solv(solvent: Optional[str], solvation: Optional[str]) -> str:
    """ORCA implicit-solvation keyword, e.g. ' CPCM(Water)'. SMD uses the CPCM
    cavity with the SMD non-electrostatic terms toggled on via a ``%cpcm`` block
    (see ``_orca_smd_block``)."""
    if not solvent:
        return ""
    model = (solvation or "CPCM").upper()
    return f" CPCM({solvent})" if model == "SMD" else f" {model}({solvent})"


def _orca_smd_block(solvent: Optional[str], solvation: Optional[str]) -> str:
    """`%cpcm smd true` block that turns a CPCM job into a proper SMD one."""
    if solvent and (solvation or "").upper() == "SMD":
        return f'%cpcm smd true SMDsolvent "{solvent}" end'
    return ""


def write_orca_input(inp_path: str, atoms, method: str, basis: Optional[str],
                     charge: int = 0, mult: int = 1) -> None:
    header = f"! {method} {basis} SP" if basis else f"! {method} SP"
    lines = [header, f"* xyz {charge} {mult}"]
    lines += [f"{sym}  {x:.8f}  {y:.8f}  {z:.8f}" for sym, x, y, z in atoms]
    lines.append("*")
    with open(inp_path, "w") as f:
        f.write("\n".join(lines) + "\n")


def write_orca_linked_input(inp_path: str, atoms, *, method: str = "PBE0",
                            opt_basis: str = "def2-SVP", sp_basis: str = "def2-TZVP",
                            charge: int = 0, mult: int = 1, nprocs: int = 4, tddft: bool = True,
                            nmr: bool = True, nroots: int = 10, nmr_method: str = "PBE0",
                            solvent: Optional[str] = None, solvation: Optional[str] = None) -> None:
    """A chained ORCA job (`$new_job` steps) mirroring the Gaussian workflow:

    1. Opt + Freq at ``opt_basis`` (+ CHELPG / Hirshfeld charges);
    2. SP at ``sp_basis`` reading the optimized geometry (job.xyz) + charges;
    3. TD-DFT (`%tddft nroots N`); 4. GIAO NMR.

    ORCA writes the optimized geometry to ``job.xyz``; later steps read it via
    ``* xyzfile ... job.xyz *``. The NMR step uses ``nmr_method`` (a GIAO-capable
    hybrid) because composite methods like B97-3c use XCFun, which cannot form the
    GIAO XC terms and aborts. (ORCA has no native NBO; charge schemes are
    Mulliken / Loewdin / Hirshfeld / CHELPG.)"""
    s = _orca_solv(solvent, solvation)
    smd = _orca_smd_block(solvent, solvation)
    hdr = [f"%pal nprocs {nprocs} end"] + ([smd] if smd else [])   # pal + optional SMD block
    geom = [f"* xyz {charge} {mult}"] + [f"{sym}  {x:.8f}  {y:.8f}  {z:.8f}"
                                         for sym, x, y, z in atoms] + ["*"]
    blocks = ["\n".join([f"! {method} {opt_basis} Opt Freq CHELPG Hirshfeld{s}"] + hdr + geom)]
    xyzref = f"* xyzfile {charge} {mult} job.xyz *"
    blocks.append("\n".join(["$new_job", f"! {method} {sp_basis} CHELPG Hirshfeld{s}"] + hdr + [xyzref]))
    if tddft:
        blocks.append("\n".join(["$new_job", f"! {method} {sp_basis}{s}"] + hdr +
                                [f"%tddft nroots {nroots} end", xyzref]))
    if nmr:
        blocks.append("\n".join(["$new_job", f"! {nmr_method} {sp_basis} NMR{s}"] + hdr + [xyzref]))
    with open(inp_path, "w") as f:
        f.write("\n\n".join(blocks) + "\n")


def write_orca_sp_properties_input(inp_path, atoms, *, method: str = "wB97X-D3",
                                   sp_basis: str = "def2-TZVPP", charge: int = 0, mult: int = 1,
                                   nprocs: int = 4, tddft: bool = True, nmr: bool = True,
                                   nroots: int = 10, nmr_method: str = "PBE0",
                                   solvent: Optional[str] = None, solvation: Optional[str] = None) -> None:
    """A descriptor single-point on a **fixed** geometry (for MLIP-opt //-composite
    workflows). Same property suite as the linked job's SP steps -- charges +
    orbital energies + dipole, then TD-DFT and GIAO NMR -- but no Opt/Freq, so it
    reads the given (e.g. MLIP-optimized) geometry inline and never moves it.
    Thermochemistry is absent (no freq); the geometry is not a DFT stationary point."""
    s = _orca_solv(solvent, solvation)
    smd = _orca_smd_block(solvent, solvation)
    hdr = [f"%pal nprocs {nprocs} end"] + ([smd] if smd else [])
    geom = [f"* xyz {charge} {mult}"] + [f"{sym}  {x:.8f}  {y:.8f}  {z:.8f}"
                                         for sym, x, y, z in atoms] + ["*"]
    blocks = ["\n".join([f"! {method} {sp_basis} CHELPG Hirshfeld{s}"] + hdr + geom)]
    if tddft:
        blocks.append("\n".join(["$new_job", f"! {method} {sp_basis}{s}"] + hdr +
                                [f"%tddft nroots {nroots} end"] + geom))
    if nmr:
        blocks.append("\n".join(["$new_job", f"! {nmr_method} {sp_basis} NMR{s}"] + hdr + geom))
    with open(inp_path, "w") as f:
        f.write("\n\n".join(blocks) + "\n")


class ORCAEngine(Engine):
    name = "orca"
    kind = "dft"
    descriptor_log = "engine_stdout.txt"    # ORCA prints to stdout; the executor captures it here

    def __init__(self, binary: str = "orca", method: str = "wB97X-D3",
                 opt_basis: str = "def2-SVP", sp_basis: str = "def2-TZVPP",
                 solvent: Optional[str] = "CH2Cl2", solvation: Optional[str] = "SMD",
                 nprocs: int = 4, tddft: bool = True, linked: bool = False,
                 properties: bool = False, sp_properties: bool = False,
                 slot_mem: str = "6G", walltime: str = "02:00:00"):
        self.binary = binary
        self.method = method
        self.opt_basis = opt_basis
        self.sp_basis = sp_basis
        self.solvent = solvent
        self.solvation = solvation
        self.nprocs = nprocs
        self.tddft = tddft
        self.linked = linked or properties          # full opt->freq->sp->tddft->nmr chain
        # descriptor single point on a fixed (e.g. MLIP-optimized) geometry -- the
        # DFT half of a DFT//MLIP composite; no opt, so it never moves the geometry.
        self.sp_properties = sp_properties
        self.slot_mem = slot_mem
        self.walltime = walltime

    def build_jobspec(self, input_xyz: str, workdir: str, *, method: Optional[str] = None,
                      basis: Optional[str] = None, charge: int = 0, mult: int = 1,
                      solvent: Optional[str] = None, solvation: Optional[str] = None,
                      **_) -> JobSpec:
        os.makedirs(workdir, exist_ok=True)
        inp_path = os.path.join(workdir, "job.inp")
        solvent = solvent if solvent is not None else self.solvent
        solvation = solvation if solvation is not None else self.solvation
        if self.sp_properties:
            write_orca_sp_properties_input(
                inp_path, read_xyz(input_xyz), method=method or self.method,
                sp_basis=self.sp_basis, charge=charge, mult=mult, nprocs=self.nprocs,
                tddft=self.tddft, nmr=True, solvent=solvent, solvation=solvation)
            return JobSpec(name="orca_sp_props", command=[self.binary, "job.inp"], workdir=workdir,
                           metadata={"engine": self.name, "method": method or self.method,
                                     "workflow": "sp_properties"},
                           resources={"pe_shared": self.nprocs, "mem": self.slot_mem,
                                      "walltime": self.walltime})
        if self.linked:
            write_orca_linked_input(
                inp_path, read_xyz(input_xyz), method=method or self.method,
                opt_basis=basis or self.opt_basis, sp_basis=self.sp_basis, charge=charge,
                mult=mult, nprocs=self.nprocs, tddft=self.tddft, nmr=True,
                solvent=solvent, solvation=solvation)
            return JobSpec(name="orca_linked", command=[self.binary, "job.inp"], workdir=workdir,
                           metadata={"engine": self.name, "method": method or self.method,
                                     "workflow": "linked"},
                           resources={"pe_shared": self.nprocs, "mem": self.slot_mem,
                                      "walltime": self.walltime})
        write_orca_input(inp_path, read_xyz(input_xyz), method or self.method, basis, charge, mult)
        # ORCA is invoked with the input file's basename from within workdir
        return JobSpec(name="orca_sp", command=[self.binary, "job.inp"], workdir=workdir,
                       metadata={"engine": self.name, "method": method or self.method, "basis": basis})

    def parse(self, result: JobResult, workdir: str) -> EngineOutput:
        stdout = ""
        if result.stdout_path and os.path.isfile(result.stdout_path):
            with open(result.stdout_path) as f:
                stdout = f.read()
        return EngineOutput(engine=self.name, energy_h=parse_energy(stdout))
