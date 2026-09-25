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
from .base import DFT_WALLTIME

SCF_DONE_RE = re.compile(r"SCF Done:\s+E\(\S+\)\s*=\s*(-?\d+\.\d+)")


def parse_energy(log_text: str) -> Optional[float]:
    """Last 'SCF Done' energy (Hartree) from a Gaussian log, or None."""
    matches = list(SCF_DONE_RE.finditer(log_text))
    return float(matches[-1].group(1)) if matches else None


def _scrf(solvent: Optional[str], solvation: Optional[str]) -> str:
    """SCRF keyword for implicit solvation, e.g. ' scrf=(SMD,solvent=Water)'."""
    if not solvent:
        return ""
    model = (solvation or "SMD").upper()
    return f" scrf=({model},solvent={solvent})"


# Canonical display spellings, so the SAME functional written differently by two
# programs renders as one level of theory (Gaussian 'def2SVP' vs ORCA 'def2-SVP').
#
# It does NOT flatten genuinely different functionals. omega-B97X-D (Chai &
# Head-Gordon 2008, Gaussian's 'wB97XD') and omega-B97X-D3 (Lin/Li/Truhlar 2013,
# ORCA's 'wB97X-D3') are different functionals with different dispersion
# treatments; mapping both to "wB97-XD" made a Gaussian run and an ORCA run
# produce BYTE-IDENTICAL level-of-theory strings, so the method filter pooled them
# and their descriptors were exported together as if comparable.
_DISPLAY_METHOD = {"WB97XD": "wB97-XD", "WB97X-D": "wB97-XD",
                   "WB97X-D3": "wB97X-D3", "WB97X-D3BJ": "wB97X-D3BJ",
                   "WB97X-D4": "wB97X-D4"}
_DISPLAY_BASIS = {"DEF2SVP": "def2-SVP", "DEF2-SVP": "def2-SVP",
                  "DEF2TZVPP": "def2-TZVPP", "DEF2-TZVPP": "def2-TZVPP",
                  "DEF2TZVP": "def2-TZVP", "DEF2-TZVP": "def2-TZVP"}
_DISPLAY_SOLVENT = {"DICHLOROMETHANE": "DCM", "CH2CL2": "DCM", "DCM": "DCM",
                    "H2O": "water", "WATER": "water",
                    # Gaussian's and ORCA's names for the same solvent -> one spelling
                    "DIMETHYLSULFOXIDE": "DMSO", "DMSO": "DMSO",
                    "N,N-DIMETHYLFORMAMIDE": "DMF", "DMF": "DMF",
                    "TETRAHYDROFURAN": "THF", "THF": "THF",
                    "N-HEXANE": "hexane", "HEXANE": "hexane",
                    "METHANOL": "methanol", "ETHANOL": "ethanol", "ACETONITRILE": "acetonitrile",
                    "CHLOROFORM": "chloroform", "TOLUENE": "toluene", "BENZENE": "benzene",
                    "ACETONE": "acetone"}


def _disp(tok: Optional[str], table: dict) -> Optional[str]:
    return table.get(tok.upper(), tok) if tok else tok


# The reverse of _DISPLAY_*: what GAUSSIAN itself accepts. The app shows and stores
# the canonical spelling ("def2-SVP"), which is ORCA/Psi4 style; Gaussian rejects the
# hyphen and exits non-zero on an unrecognised basis. Anything not listed is passed
# through untouched, so custom/GenECP keywords still work.
_G16_BASIS = {"DEF2-SVP": "def2SVP", "DEF2SVP": "def2SVP",
              "DEF2-TZVP": "def2TZVP", "DEF2TZVP": "def2TZVP",
              "DEF2-TZVPP": "def2TZVPP", "DEF2TZVPP": "def2TZVPP",
              "DEF2-QZVP": "def2QZVP", "DEF2QZVP": "def2QZVP"}
_G16_METHOD = {"WB97-XD": "wB97XD", "WB97X-D": "wB97XD", "WB97X-D3": "wB97XD",
               "WB97XD": "wB97XD"}


def to_gaussian_keywords(method: Optional[str], basis: Optional[str]) -> "tuple":
    """Translate canonical method/basis spellings into Gaussian's own keywords."""
    return (_G16_METHOD.get((method or "").upper(), method),
            _G16_BASIS.get((basis or "").upper(), basis))


def level_of_theory(method: str, opt_basis: str, *, sp_basis: Optional[str] = None,
                    solvent: Optional[str] = None, solvation: Optional[str] = None,
                    linked: bool = False) -> str:
    """Human-readable level of theory, e.g. ``wB97-XD/def2-TZVPP/SMD(DCM)//wB97-XD/def2-SVP``.

    For a linked (chained) job the geometry is optimized at ``opt_basis`` and
    properties are taken from a single point at ``sp_basis`` -> the ``SP//opt``
    notation. Implicit solvation is appended to the single-point (property) level.
    Method/basis/solvent tokens are canonicalized to a consistent display spelling
    regardless of the engine's native keyword.
    """
    m = _disp(method, _DISPLAY_METHOD)
    opt_d, sp_d = _disp(opt_basis, _DISPLAY_BASIS), _disp(sp_basis, _DISPLAY_BASIS)
    solv = f"/{(solvation or 'SMD').upper()}({_disp(solvent, _DISPLAY_SOLVENT)})" if solvent else ""
    if linked and sp_d and sp_d != opt_d:
        return f"{m}/{sp_d}{solv}//{m}/{opt_d}"
    return f"{m}/{sp_d or opt_d}{solv}"


def build_route(method: str, basis: str, *, opt: bool = False, freq: bool = False,
                nmr: bool = False, pop: Optional[str] = None,
                solvent: Optional[str] = None, solvation: Optional[str] = None) -> str:
    """Gaussian route line. ``pop`` is a comma-list, e.g. 'nbo,chelpg,hirshfeld'.

    A property job is typically ``Opt Freq pop=(nbo,chelpg,hirshfeld)`` (optimized
    geometry + thermochemistry + IR + all charge schemes); NMR=GIAO adds shielding;
    ``solvent``/``solvation`` add an implicit-solvent SCRF model.
    """
    method, basis = to_gaussian_keywords(method, basis)
    parts = [f"#p {method}/{basis}", "Opt" if opt else "SP"]
    if freq:
        parts.append("Freq")
    if nmr:
        parts.append("NMR=GIAO")
    if pop:
        schemes = ",".join(s.strip() for s in pop.split(",") if s.strip())
        parts.append(f"pop=({schemes})")
    scrf = _scrf(solvent, solvation)
    return " ".join(parts) + scrf


def write_gaussian_input(path: str, atoms, method: str, basis: str,
                         charge: int = 0, mult: int = 1, mem: str = "2GB", nproc: int = 1,
                         *, opt: bool = False, freq: bool = False, nmr: bool = False,
                         pop: Optional[str] = None, solvent: Optional[str] = None,
                         solvation: Optional[str] = None) -> None:
    route = build_route(method, basis, opt=opt, freq=freq, nmr=nmr, pop=pop,
                        solvent=solvent, solvation=solvation)
    lines = [f"%mem={mem}", f"%nprocshared={nproc}", route,
             "", "auto-qchem+ job", "", f"{charge} {mult}"]
    lines += [f"{sym}  {x:.8f}  {y:.8f}  {z:.8f}" for sym, x, y, z in atoms]
    lines.append("")            # Gaussian requires a trailing blank line
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def write_linked_gaussian_input(path: str, atoms, *, method: str = "PBE1PBE",
                                opt_basis: str = "6-31G(d)", sp_basis: str = "6-311+G(d,p)",
                                charge: int = 0, mult: int = 1, mem: str = "4GB", nproc: int = 4,
                                pop: str = "nbo,chelpg,hirshfeld", tddft: bool = True,
                                nmr: bool = True, nstates: int = 10,
                                solvent: Optional[str] = None, solvation: Optional[str] = None,
                                optimize: bool = True) -> None:
    """A chained (``--Link1--``) Gaussian job, like the original auto-qchem workflow:

    1. **Opt + Freq** at ``opt_basis`` -> optimized geometry, thermochemistry, IR;
    2. **SP** at ``sp_basis`` (reads the geometry via ``geom=allcheck``) with
       NBO / CHelpG / Hirshfeld population analysis -> electronic + charges;
    3. **TD-DFT** ``TD(NStates=N)`` at ``sp_basis`` -> excited states (reads WF);
    4. **NMR=GIAO** at ``sp_basis`` -> isotropic shieldings (reads WF).

    One submission yields the maximum descriptor set; cclib parses the combined
    log. Steps 2-4 pull geometry/charge/spin from the checkpoint, so no geometry
    is repeated; TD/NMR ``guess=read`` reuse the SP wavefunction (same basis).

    ``optimize=False`` keeps the input geometry (e.g. a CREST or MMFF conformer):
    step 1 becomes a plain population SP -- no Opt, and no Freq, which is only
    meaningful at a stationary point."""
    def hdr():
        return [f"%chk=mol.chk", f"%mem={mem}", f"%nprocshared={nproc}"]
    # Gaussian's own keyword spellings. This is the path production actually uses --
    # normalising only build_route left the chained job emitting "def2-SVP", which
    # Gaussian rejects with "A syntax error was detected in the input line".
    method, opt_basis = to_gaussian_keywords(method, opt_basis)
    _, sp_basis = to_gaussian_keywords(None, sp_basis)
    scrf = _scrf(solvent, solvation)

    blocks = []
    step1_kw = "Opt Freq" if optimize else "SP"
    step1 = hdr() + [f"#p {method}/{opt_basis} {step1_kw} pop=({pop}){scrf}",
                     "", "auto-qchem+ linked job", "", f"{charge} {mult}"]
    step1 += [f"{sym}  {x:.8f}  {y:.8f}  {z:.8f}" for sym, x, y, z in atoms]
    step1.append("")                              # blank line terminates the section
    blocks.append("\n".join(step1))

    # SP at the larger basis: fresh SCF (basis changed) using the optimized geometry
    blocks.append("\n".join(["--Link1--"] + hdr() +
                            [f"#p {method}/{sp_basis} SP geom=allcheck pop=({pop}){scrf}", ""]))
    if tddft:
        blocks.append("\n".join(["--Link1--"] + hdr() +
                                [f"#p {method}/{sp_basis} TD(NStates={nstates}) geom=allcheck guess=read{scrf}", ""]))
    if nmr:
        blocks.append("\n".join(["--Link1--"] + hdr() +
                                [f"#p {method}/{sp_basis} NMR=GIAO geom=allcheck guess=read{scrf}", ""]))
    with open(path, "w") as f:
        f.write("\n".join(blocks) + "\n")


class GaussianEngine(Engine):
    name = "gaussian"
    kind = "dft"
    descriptor_log = "mol.log"      # g16 writes the parseable log here

    def __init__(self, binary: str = "g16", method: str = "wB97XD",
                 basis: str = "def2SVP", mem: str = "2GB", nproc: int = 1,
                 opt: bool = False, freq: bool = False, nmr: bool = False,
                 pop: Optional[str] = None, properties: bool = False,
                 linked: bool = False, sp_basis: str = "def2TZVPP",
                 solvent: Optional[str] = "dichloromethane", solvation: Optional[str] = "SMD",
                 tddft: bool = True, slot_mem: str = "6G", walltime: str = DFT_WALLTIME):
        self.binary = binary
        self.method = method
        self.basis = basis
        self.solvent = solvent
        self.solvation = solvation
        self.mem = mem
        self.nproc = nproc
        # `properties`/`linked` => the chained opt+freq -> SP -> TD-DFT -> NMR job
        # (max descriptors in one submission, like the original auto-qchem workflow).
        self.linked = linked or properties
        if self.linked:                          # heavier defaults for the chain
            self.mem = "4GB" if mem == "2GB" else mem
            self.nproc = 4 if nproc == 1 else nproc
        self.sp_basis = sp_basis
        self.tddft = tddft
        self.slot_mem = slot_mem
        self.walltime = walltime
        # single-step (non-linked) knobs
        self.opt = opt
        self.freq = freq
        self.nmr = nmr
        self.pop = pop

    def build_jobspec(self, input_xyz: str, workdir: str, *, method: Optional[str] = None,
                      basis: Optional[str] = None, charge: int = 0, mult: int = 1,
                      opt: Optional[bool] = None, freq: Optional[bool] = None,
                      nmr: Optional[bool] = None, pop: Optional[str] = None,
                      solvent: Optional[str] = None, solvation: Optional[str] = None,
                      sp_basis: Optional[str] = None, optimize: Optional[bool] = None,
                      **_) -> JobSpec:
        """Per-run ``sp_basis`` / ``optimize`` override the engine's defaults for this
        job only (the engine instance is shared by every concurrent run). An empty
        ``solvent`` means gas phase; ``None`` means the engine default."""
        os.makedirs(workdir, exist_ok=True)
        gjf = os.path.join(workdir, "mol.gjf")
        solvent = solvent if solvent is not None else self.solvent
        solvation = solvation if solvation is not None else self.solvation
        if self.linked:
            write_linked_gaussian_input(
                gjf, read_xyz(input_xyz), method=method or self.method,
                opt_basis=basis or self.basis, sp_basis=sp_basis or self.sp_basis,
                charge=charge, mult=mult, mem=self.mem, nproc=self.nproc,
                pop="nbo,chelpg,hirshfeld", tddft=self.tddft, nmr=True,
                solvent=solvent, solvation=solvation,
                optimize=True if optimize is None else optimize)
            # multi-core shared-memory job: give SGE enough slots x per-slot memory
            return JobSpec(name="g16_linked", command=[self.binary, "mol.gjf"], workdir=workdir,
                           metadata={"engine": self.name, "method": method or self.method,
                                     "workflow": "linked"},
                           resources={"pe_shared": self.nproc, "mem": self.slot_mem,
                                      "walltime": self.walltime})
        opt = self.opt if opt is None else opt
        freq = self.freq if freq is None else freq
        nmr = self.nmr if nmr is None else nmr
        pop = self.pop if pop is None else pop
        write_gaussian_input(gjf, read_xyz(input_xyz), method or self.method,
                             basis or self.basis, charge, mult, self.mem, self.nproc,
                             opt=opt, freq=freq, nmr=nmr, pop=pop,
                             solvent=solvent, solvation=solvation)
        name = "g16_props" if (opt or freq or nmr or pop) else "g16_sp"
        return JobSpec(name=name, command=[self.binary, "mol.gjf"], workdir=workdir,
                       metadata={"engine": self.name, "method": method or self.method})

    def parse(self, result: JobResult, workdir: str) -> EngineOutput:
        log_path = os.path.join(workdir, "mol.log")
        text = ""
        if os.path.isfile(log_path):
            with open(log_path, errors="ignore") as f:
                text = f.read()
        return EngineOutput(engine=self.name, energy_h=parse_energy(text))
