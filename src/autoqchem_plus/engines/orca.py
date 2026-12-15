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

from .base import DFT_WALLTIME

FINAL_SP_RE = re.compile(
    r"FINAL\s+SINGLE\s+POINT\s+ENERGY\s+(-?\d+\.\d+(?:[Ee][+-]?\d+)?)", re.IGNORECASE
)


_TDDFT_DE_RE = re.compile(r"DE\(CIS\)\s*=\s*(-?\d+\.\d+)\s*Eh")


def parse_energy(stdout: str) -> Optional[float]:
    """Ground-state energy (Hartree) from ORCA stdout: the last 'FINAL SINGLE POINT ENERGY'.

    After a CIS/TD-DFT step ORCA reports the *excited* root's total energy there
    (E(SCF) + DE(CIS), plus any dispersion), so that step's excitation energy is
    subtracted. Otherwise every run whose last step was TD-DFT stored the first
    excited state's energy, several eV too high.
    """
    matches = list(FINAL_SP_RE.finditer(stdout))
    if not matches:
        return None
    last = matches[-1]
    start = matches[-2].end() if len(matches) > 1 else 0
    energy = float(last.group(1))
    excitations = list(_TDDFT_DE_RE.finditer(stdout, start, last.start()))
    if excitations:
        energy -= float(excitations[-1].group(1))
    return energy


#: ORCA's non-local (VV10) correlation functionals. ORCA 6 has no ANALYTIC
#: Hessian for these, so `! <nl-functional> ... Freq` aborts at the input check --
#: before any SCF -- with "DFT-NL dispersion correction analytic Hessian not yet
#: implemented: Please use !NUMFREQ instead!". That is what silently voided a whole
#: campaign: every job died at startup, so nothing ever produced an energy.
_ORCA_NL_FUNCTIONALS = {"WB97M-V", "WB97X-V", "B97M-V", "B97-V"}


def orca_is_nl_functional(method: Optional[str]) -> bool:
    """True for a VV10 / DFT-NL functional, whose Hessian ORCA can only do numerically."""
    m = (method or "").strip().upper()
    return m in _ORCA_NL_FUNCTIONALS or m.endswith("-V")


def orca_freq_keyword(method: Optional[str]) -> str:
    """`Freq`, or `NumFreq` when ORCA cannot do an analytic Hessian for `method`."""
    return "NumFreq" if orca_is_nl_functional(method) else "Freq"


def orca_supports_tddft(method: Optional[str]) -> bool:
    """ORCA 6 refuses TD-DFT on a DFT-NL functional outright:

        WARNING: DFT-NL dispersion correction is not yet possible with TDDFT.
          ===>   Skipping actual calculation
        Error (ORCA_MAIN): ... aborting the run

    ORCA validates the WHOLE compound input before running any of it, so one
    unsupported `%tddft` block aborts the entire chain -- the optimization never
    runs and no geometry is produced. Drop the excited-state step rather than
    lose the calculation.
    """
    return not orca_is_nl_functional(method)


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
                            nroots: int = 10, extra: str = "",
                            solvent: Optional[str] = None, solvation: Optional[str] = None) -> None:
    """A chained ORCA job (`$new_job` steps) mirroring the Gaussian workflow:

    1. Opt + Freq at ``opt_basis`` (+ CHELPG / Hirshfeld charges);
    2. SP at ``sp_basis`` reading the optimized geometry (job.xyz) + charges;
    3. TD-DFT (`%tddft nroots N`).

    NMR is deliberately **not** a block here -- in a compound input ORCA applies the
    ``! NMR`` flag globally, so GIAO would be attempted on the (range-separated,
    e.g. wB97X-D) SP/opt blocks, which ORCA rejects ("unsupported functional for
    range-separated exchange"). The engine runs NMR as a *separate* ORCA job on the
    optimized geometry (see ``write_orca_nmr_input``). ORCA writes ``job.xyz``;
    later steps read it via ``* xyzfile ... job.xyz *``."""
    s = _orca_solv(solvent, solvation)
    smd = _orca_smd_block(solvent, solvation)
    hdr = [f"%pal nprocs {nprocs} end"] + ([smd] if smd else [])   # pal + optional SMD block
    geom = [f"* xyz {charge} {mult}"] + [f"{sym}  {x:.8f}  {y:.8f}  {z:.8f}"
                                         for sym, x, y, z in atoms] + ["*"]
    ex = f" {extra}" if extra else ""                    # retry keywords (e.g. TightOpt, SlowConv)
    freq = orca_freq_keyword(method)
    blocks = ["\n".join([f"! {method} {opt_basis} Opt {freq} CHELPG Hirshfeld{ex}{s}"] + hdr + geom)]
    xyzref = f"* xyzfile {charge} {mult} job.xyz *"
    blocks.append("\n".join(["$new_job", f"! {method} {sp_basis} CHELPG Hirshfeld{s}"] + hdr + [xyzref]))
    if tddft and orca_supports_tddft(method):
        blocks.append("\n".join(["$new_job", f"! {method} {sp_basis}{s}"] + hdr +
                                [f"%tddft nroots {nroots} end", xyzref]))
    with open(inp_path, "w") as f:
        f.write("\n\n".join(blocks) + "\n")


def write_orca_nmr_input(inp_path: str, geom_lines, *, sp_basis: str = "def2-TZVPP",
                         nmr_method: str = "PBE0", charge: int = 0, mult: int = 1,
                         nprocs: int = 4, solvent: Optional[str] = None,
                         solvation: Optional[str] = None) -> None:
    """Standalone GIAO NMR job at ``nmr_method`` (a GIAO-capable hybrid; composite/
    range-separated functionals can't form the GIAO XC terms). ``geom_lines`` is the
    geometry block -- inline ``* xyz ... *`` for a fixed geometry, or a single
    ``* xyzfile ... job.xyz *`` line to read a prior step's optimized geometry."""
    s = _orca_solv(solvent, solvation)
    smd = _orca_smd_block(solvent, solvation)
    hdr = [f"%pal nprocs {nprocs} end"] + ([smd] if smd else [])
    lines = [f"! {nmr_method} {sp_basis} NMR{s}"] + hdr + list(geom_lines)
    with open(inp_path, "w") as f:
        f.write("\n".join(lines) + "\n")


def write_orca_run_script(path: str, binary: str) -> None:
    """Run the property job then the NMR job, keeping each ORCA stdout in its own
    file (job.out has the property/opt energy; nmr.out the shieldings) and echoing
    both to this script's stdout so the executor captures the full descriptor text.
    The property input is named ``job.inp`` so ORCA writes the optimized geometry to
    ``job.xyz`` -- the file the linked SP/TD-DFT steps and the NMR job read back."""
    # Parallel ORCA must be started by its FULL path (it re-launches itself via
    # mpirun), so a bare name is resolved on the node, where the job's modules and
    # engine location are already on PATH.
    if "/" not in binary:
        binary = f'"$(command -v {binary} || echo {binary})"'
    with open(path, "w") as f:
        # The script's exit status MUST be ORCA's, not `cat`'s. As written before,
        # `cat` ran last and always succeeded, so a run that never executed at all
        # -- a missing binary, the usual case on a module-based cluster where the
        # engine is not on the bare PATH -- exited 0 and was recorded as DONE, with
        # no energy and only geometry-derived descriptors. The NMR job is a bonus
        # descriptor set, so its failure is noted but does not fail the calculation.
        f.write("#!/bin/bash\n"
                "set -o pipefail\n"
                "rc=0\n"
                f"{binary} job.inp > job.out 2>&1 || rc=$?\n"
                # The NMR job reads back the OPTIMIZED geometry the main job writes.
                # If the main job did not get that far, running it anyway buries the
                # real error under a generic "CANNOT OPEN FILE job.xyz" cascade --
                # which is exactly what happened: the useful error was the main
                # job's, and the NMR failure was only a symptom of it.
                "if [ -s job.xyz ]; then\n"
                f"  {binary} nmr.inp > nmr.out 2>&1 || "
                "echo 'WARNING: ORCA NMR job failed' >> nmr.out\n"
                "else\n"
                "  echo 'SKIPPED: no job.xyz -- the main job never produced an"
                " optimized geometry, so the NMR job was not run.' > nmr.out\n"
                "fi\n"
                "cat job.out nmr.out 2>/dev/null\n"
                "exit $rc\n")


def orca_geom_block(atoms, charge: int = 0, mult: int = 1) -> list:
    """Inline ORCA coordinate block for a fixed geometry."""
    return ([f"* xyz {charge} {mult}"]
            + [f"{sym}  {x:.8f}  {y:.8f}  {z:.8f}" for sym, x, y, z in atoms] + ["*"])


def write_orca_sp_properties_input(inp_path, atoms, *, method: str = "wB97X-D3",
                                   sp_basis: str = "def2-TZVPP", charge: int = 0, mult: int = 1,
                                   nprocs: int = 4, tddft: bool = True, nroots: int = 10,
                                   extra: str = "",
                                   solvent: Optional[str] = None, solvation: Optional[str] = None) -> None:
    """Descriptor single-point on a **fixed** geometry (for MLIP-opt //-composite
    workflows): charges + orbital energies + dipole, then TD-DFT. No Opt/Freq, so it
    reads the given (e.g. MLIP-optimized) geometry inline and never moves it. NMR is
    a separate job (``write_orca_nmr_input``); see ``write_orca_linked_input`` for why.
    Thermochemistry is absent (no freq); the geometry is not a DFT stationary point."""
    s = _orca_solv(solvent, solvation)
    smd = _orca_smd_block(solvent, solvation)
    hdr = [f"%pal nprocs {nprocs} end"] + ([smd] if smd else [])
    geom = orca_geom_block(atoms, charge, mult)
    ex = f" {extra}" if extra else ""                    # retry keywords (e.g. SlowConv)
    blocks = ["\n".join([f"! {method} {sp_basis} CHELPG Hirshfeld{ex}{s}"] + hdr + geom)]
    if tddft and orca_supports_tddft(method):
        blocks.append("\n".join(["$new_job", f"! {method} {sp_basis}{s}"] + hdr +
                                [f"%tddft nroots {nroots} end"] + geom))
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
                 slot_mem: str = "6G", walltime: str = DFT_WALLTIME):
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
                      extra: str = "", sp_basis: Optional[str] = None,
                      optimize: Optional[bool] = None, **_) -> JobSpec:
        """Per-run ``sp_basis`` / ``optimize`` override the engine's defaults for this
        job only (the engine instance is shared by every concurrent run):
        ``optimize=False`` runs the property single point on the input geometry. An
        empty ``solvent`` means gas phase; ``None`` means the engine default."""
        os.makedirs(workdir, exist_ok=True)
        atoms = read_xyz(input_xyz)
        m = method or self.method
        solvent = solvent if solvent is not None else self.solvent
        solvation = solvation if solvation is not None else self.solvation
        sp_b = sp_basis or self.sp_basis
        sp_only = self.sp_properties if optimize is None else (not optimize)
        # DFT descriptor workflows: property job + a SEPARATE NMR job (compound-input
        # `! NMR` would go global and break on range-separated functionals), run in
        # sequence by orca_run.sh so the fetched stdout carries both descriptor sets.
        if sp_only or self.linked:
            # named job.inp so ORCA writes job.xyz (read by the linked SP/TD-DFT
            # steps and the NMR job); a plain SP has no geometry to hand off.
            main = os.path.join(workdir, "job.inp")
            if sp_only:
                write_orca_sp_properties_input(main, atoms, method=m, sp_basis=sp_b,
                    charge=charge, mult=mult, nprocs=self.nprocs, tddft=self.tddft, extra=extra,
                    solvent=solvent, solvation=solvation)
                nmr_geom = orca_geom_block(atoms, charge, mult)       # fixed geometry
                workflow = "sp_properties"
            else:
                write_orca_linked_input(main, atoms, method=m, opt_basis=basis or self.opt_basis,
                    sp_basis=sp_b, charge=charge, mult=mult, nprocs=self.nprocs,
                    tddft=self.tddft, extra=extra, solvent=solvent, solvation=solvation)
                nmr_geom = [f"* xyzfile {charge} {mult} job.xyz *"]   # read the optimized geom
                workflow = "linked"
            write_orca_nmr_input(os.path.join(workdir, "nmr.inp"), nmr_geom, sp_basis=sp_b,
                charge=charge, mult=mult, nprocs=self.nprocs, solvent=solvent, solvation=solvation)
            write_orca_run_script(os.path.join(workdir, "orca_run.sh"), self.binary)
            return JobSpec(name=f"orca_{workflow}", command=["bash", "orca_run.sh"], workdir=workdir,
                           metadata={"engine": self.name, "method": m, "workflow": workflow},
                           # ORCA parallelizes with MPI (one process per core), not
                           # threads: a scheduler must give it nprocs TASKS
                           resources={"pe_shared": self.nprocs, "mpi": True, "mem": self.slot_mem,
                                      "walltime": self.walltime})
        write_orca_input(os.path.join(workdir, "job.inp"), atoms, m, basis, charge, mult)
        return JobSpec(name="orca_sp", command=[self.binary, "job.inp"], workdir=workdir,
                       metadata={"engine": self.name, "method": m, "basis": basis})

    def parse(self, result: JobResult, workdir: str) -> EngineOutput:
        # energy from the property/opt run (job.out) so it isn't shadowed by the
        # PBE0 NMR job's final energy; descriptors come from the full concatenated log
        main_out = os.path.join(result.output_dir or workdir, "job.out")
        if os.path.isfile(main_out):
            energy = parse_energy(open(main_out, errors="ignore").read())
        else:
            stdout = ""
            if result.stdout_path and os.path.isfile(result.stdout_path):
                stdout = open(result.stdout_path, errors="ignore").read()
            energy = parse_energy(stdout)
        return EngineOutput(engine=self.name, energy_h=energy)
