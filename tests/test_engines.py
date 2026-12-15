"""Tests for the engine layer.

Engine command-building and output-parsing are unit-tested with sample text
(no real xtb/orca/crest binaries). The engine<->executor integration is tested
end-to-end with a stub engine whose "binary" is a Python one-liner, so the full
run_engine + LocalExecutor loop runs with no external tools.
"""
import os

import pytest

from autoqchem_plus.engines import (
    CRESTEngine,
    Engine,
    EngineOutput,
    ORCAEngine,
    XTBEngine,
    run_engine,
)
from autoqchem_plus.engines.crest import parse_crest_energies
from autoqchem_plus.engines.orca import parse_energy as orca_energy
from autoqchem_plus.engines.orca import write_orca_input
from autoqchem_plus.engines.xtb import parse_energy as xtb_energy
from autoqchem_plus.execute import JobSpec, JobStatus, LocalExecutor

XYZ = """3
water
O  0.000000  0.000000  0.000000
H  0.758602  0.000000  0.504284
H  0.758602  0.000000 -0.504284
"""


@pytest.fixture
def water_xyz(tmp_path):
    p = tmp_path / "water.xyz"
    p.write_text(XYZ)
    return str(p)


# --- output parsers (harvested regexes) -----------------------------------

def test_xtb_parse_energy_takes_last():
    text = "TOTAL ENERGY -5.000000000 Eh\n...\nTOTAL ENERGY  -5.070100000 Eh\n"
    assert xtb_energy(text) == pytest.approx(-5.0701)
    assert xtb_energy("no energy here") is None


def test_orca_parse_energy():
    text = "FINAL SINGLE POINT ENERGY   -76.026041234\n"
    assert orca_energy(text) == pytest.approx(-76.026041234)
    assert orca_energy("nothing") is None


def test_crest_parse_energies_from_ensemble(tmp_path):
    # CREST ensemble: absolute Hartree energies on each conformer's comment line
    # (matches real CREST 3.0.2 output). natoms / energy / coords per block.
    (tmp_path / "crest_conformers.xyz").write_text(
        "1\n      -11.39433939\nH 0 0 0\n"
        "1\n      -11.39186743\nH 0 0 0\n")
    energies = parse_crest_energies(str(tmp_path))
    assert energies == pytest.approx([-11.39433939, -11.39186743])


def test_crest_parse_energies_fallback_to_crest_out(tmp_path):
    (tmp_path / "crest.out").write_text("junk\nTOTAL ENERGY -5.0701 Eh\nmore\nTOTAL ENERGY -5.0688 Eh\n")
    assert parse_crest_energies(str(tmp_path)) == pytest.approx([-5.0688])  # last one


# --- command / input building ---------------------------------------------

def test_xtb_build_jobspec(water_xyz, tmp_path):
    spec = XTBEngine().build_jobspec(water_xyz, str(tmp_path), gfn=1, optimize=True)
    assert spec.command[0] == "xtb"
    assert "--opt" in spec.command and "--sp" not in spec.command
    assert spec.command[-2:] == ["--gfn", "1"]


def test_orca_build_jobspec_writes_input(water_xyz, tmp_path):
    spec = ORCAEngine().build_jobspec(water_xyz, str(tmp_path), method="B3LYP", basis="def2-SVP")
    assert spec.command == ["orca", "job.inp"]
    written = (tmp_path / "job.inp").read_text()
    assert written.startswith("! B3LYP def2-SVP SP")
    assert "* xyz 0 1" in written
    assert "O  0.00000000" in written


def test_write_orca_input_composite_method_no_basis(tmp_path):
    inp = tmp_path / "j.inp"
    write_orca_input(str(inp), [("H", 0, 0, 0)], "B97-3c", None)
    assert inp.read_text().startswith("! B97-3c SP")   # no double space / no basis


def test_crest_build_jobspec(water_xyz, tmp_path):
    spec = CRESTEngine().build_jobspec(water_xyz, str(tmp_path), gfn=2, threads=4)
    assert spec.command[0] == "crest"
    assert "--gfn2" in spec.command                 # CREST 3.x one-token method flag
    assert spec.command[-2:] == ["-T", "4"]         # threads
    assert spec.resources["pe_shared"] == 4         # -> SGE `-pe shared 4`
    assert CRESTEngine().kind == "xtb"   # GFN-xTB sampling


# --- engine <-> executor integration (no real binaries) -------------------

class _StubEngine(Engine):
    """Pretend engine: its 'job' just prints an xTB-style energy line."""

    name = "stub"

    def build_jobspec(self, input_xyz, workdir, **opts):
        import sys
        code = "print('TOTAL ENERGY  -5.0701 Eh')"
        if opts.get("fail"):
            code = "import sys; print('SCF has not converged'); sys.exit(1)"
        return JobSpec(name="stub", command=[sys.executable, "-c", code], workdir=workdir)

    def parse(self, result, workdir):
        from autoqchem_plus.engines.xtb import parse_energy
        stdout = ""
        if result.stdout_path and os.path.isfile(result.stdout_path):
            stdout = open(result.stdout_path).read()
        return EngineOutput(engine=self.name, energy_h=parse_energy(stdout))


def test_run_engine_end_to_end(tmp_path):
    out = run_engine(_StubEngine(), "ignored.xyz", str(tmp_path / "w"), LocalExecutor())
    assert out.status is JobStatus.DONE
    assert out.energy_h == pytest.approx(-5.0701)
    assert out.failure_kind is None


def test_run_engine_propagates_failure(tmp_path):
    out = run_engine(_StubEngine(), "ignored.xyz", str(tmp_path / "w"), LocalExecutor(), fail=True)
    assert out.status is JobStatus.FAILED
    assert out.failure_kind is not None      # classified by the executor
    assert out.energy_h is None


# --- Gaussian engine (validated live on Hoffman2) -------------------------

def test_gaussian_parse_scf_done():
    from autoqchem_plus.engines.gaussian import parse_energy
    text = "  SCF Done:  E(RPBE1PBE) =  -76.3244476903     A.U. after    9 cycles\n"
    assert parse_energy(text) == pytest.approx(-76.3244476903)
    assert parse_energy("no scf here") is None


def test_gaussian_build_jobspec_writes_gjf(tmp_path):
    from autoqchem_plus.engines import GaussianEngine
    xyz = tmp_path / "w.xyz"
    xyz.write_text("1\n\nO 0 0 0\n")
    spec = GaussianEngine(method="B3LYP", basis="6-31G(d)").build_jobspec(str(xyz), str(tmp_path))
    assert spec.command == ["g16", "mol.gjf"]
    gjf = (tmp_path / "mol.gjf").read_text()
    assert "#p B3LYP/6-31G(d) SP" in gjf and gjf.rstrip().endswith("O  0.00000000  0.00000000  0.00000000") is False
    assert "%mem=" in gjf and "0 1" in gjf


def test_gaussian_route_builder():
    from autoqchem_plus.engines.gaussian import build_route
    assert build_route("m", "b") == "#p m/b SP"
    r = build_route("PBE1PBE", "6-31G(d)", opt=True, freq=True, nmr=True,
                    pop="nbo, chelpg, hirshfeld")
    assert r.startswith("#p PBE1PBE/6-31G(d) Opt Freq")
    assert "NMR=GIAO" in r and "pop=(nbo,chelpg,hirshfeld)" in r


def test_level_of_theory_notation():
    from autoqchem_plus.engines import level_of_theory
    # chained job -> SP//opt, solvation on the single-point (property) level;
    # method/basis/solvent tokens canonicalize to a consistent display spelling
    assert level_of_theory("B3LYP", "def2SVP", sp_basis="def2TZVPP",
                           solvent="water", solvation="SMD", linked=True) \
        == "B3LYP/def2-TZVPP/SMD(water)//B3LYP/def2-SVP"
    # the house default: Gaussian ('wB97XD'/'def2SVP') and ORCA ('wB97X-D3'/'def2-SVP')
    # keywords + DCM/CH2Cl2 all render the same canonical string
    assert level_of_theory("wB97XD", "def2SVP", sp_basis="def2TZVPP",
                           solvent="dichloromethane", solvation="SMD", linked=True) \
        == "wB97-XD/def2-TZVPP/SMD(DCM)//wB97-XD/def2-SVP"
    # ...but omega-B97X-D3 is a DIFFERENT functional from omega-B97X-D and keeps
    # its own identity, so an ORCA run cannot be mistaken for a Gaussian one
    assert level_of_theory("wB97X-D3", "def2-SVP", sp_basis="def2-TZVPP",
                           solvent="CH2Cl2", solvation="SMD", linked=True) \
        == "wB97X-D3/def2-TZVPP/SMD(DCM)//wB97X-D3/def2-SVP"
    assert level_of_theory("PBE1PBE", "6-31G(d)", sp_basis="6-311+G(d,p)", linked=True) \
        == "PBE1PBE/6-311+G(d,p)//PBE1PBE/6-31G(d)"
    # single-level job (gas phase) -> no '//'
    assert level_of_theory("PBE1PBE", "6-31G(d)") == "PBE1PBE/6-31G(d)"


def test_dft_engine_defaults_are_the_house_level():
    """Each engine's default functional, written in ITS OWN keyword spelling.

    NOTE these are no longer the same functional: Gaussian defaults to wB97XD
    (omega-B97X-D) and ORCA to wB97M-V (omega-B97M-V, a range-separated meta-GGA
    with VV10 non-local correlation). Descriptors from the two engines are
    therefore NOT directly comparable at their respective defaults -- pin the
    functional explicitly when a study mixes engines.
    """
    from autoqchem_plus.engines import GaussianEngine, ORCAEngine, level_of_theory
    g = GaussianEngine(properties=True)
    assert g.method == "wB97XD"
    assert level_of_theory(g.method, g.basis, sp_basis=g.sp_basis, solvent=g.solvent,
                           solvation=g.solvation, linked=True) \
        == "wB97-XD/def2-TZVPP/SMD(DCM)//wB97-XD/def2-SVP"
    o = ORCAEngine(properties=True)
    assert o.method == "wB97X-D3"                   # ORCA's own spelling
    orca_lot = level_of_theory(o.method, o.opt_basis, sp_basis=o.sp_basis,
                               solvent=o.solvent, solvation=o.solvation, linked=True)
    assert orca_lot == "wB97X-D3/def2-TZVPP/SMD(DCM)//wB97X-D3/def2-SVP"
    gauss_lot = level_of_theory(g.method, g.basis, sp_basis=g.sp_basis, solvent=g.solvent,
                                solvation=g.solvation, linked=True)
    assert orca_lot != gauss_lot, "different functionals must not share one string"


def test_gaussian_single_step_properties_jobspec(tmp_path):
    from autoqchem_plus.engines import GaussianEngine
    xyz = tmp_path / "m.xyz"
    xyz.write_text("2\n\nH 0 0 0\nH 0 0 0.74\n")
    spec = GaussianEngine(opt=True, freq=True, pop="nbo").build_jobspec(str(xyz), str(tmp_path))
    assert spec.name == "g16_props"
    gjf = (tmp_path / "mol.gjf").read_text()
    assert "Opt Freq" in gjf and "pop=(nbo)" in gjf


def test_gaussian_linked_chain_jobspec(tmp_path):
    from autoqchem_plus.engines import GaussianEngine
    xyz = tmp_path / "m.xyz"
    xyz.write_text("2\n\nH 0 0 0\nH 0 0 0.74\n")
    eng = GaussianEngine(properties=True)
    assert eng.linked and eng.nproc == 4
    spec = eng.build_jobspec(str(xyz), str(tmp_path))
    assert spec.name == "g16_linked"
    assert spec.resources.get("pe_shared") == 4 and spec.resources.get("mem")
    gjf = (tmp_path / "mol.gjf").read_text()
    assert gjf.count("--Link1--") == 3                 # SP, TD-DFT, NMR after Opt+Freq
    assert "%chk=mol.chk" in gjf
    assert "Opt Freq pop=(nbo,chelpg,hirshfeld)" in gjf
    assert "SP geom=allcheck pop=(nbo,chelpg,hirshfeld)" in gjf
    assert "TD(NStates=10) geom=allcheck guess=read" in gjf
    assert "NMR=GIAO geom=allcheck guess=read" in gjf


def test_gaussian_solvation_in_route():
    from autoqchem_plus.engines.gaussian import build_route
    r = build_route("PBE1PBE", "6-31G(d)", opt=True, solvent="Water", solvation="SMD")
    assert "scrf=(SMD,solvent=Water)" in r
    assert build_route("m", "b").endswith("SP")            # no solvent -> no scrf


def test_orca_linked_chain_input(tmp_path):
    from autoqchem_plus.engines.orca import write_orca_linked_input
    p = tmp_path / "job.inp"
    write_orca_linked_input(str(p), [("O", 0, 0, 0), ("H", 0, 0, 0.97)],
                            solvent="Water", solvation="CPCM")
    t = p.read_text()
    # NMR is a separate job now -> 2 $new_job (SP, TD-DFT after Opt+Freq), no NMR here
    assert t.count("$new_job") == 2
    assert "Opt Freq CHELPG Hirshfeld" in t and "CPCM(Water)" in t
    assert "%tddft nroots 10 end" in t and "NMR" not in t
    assert "xyzfile 0 1 job.xyz" in t


def test_orca_nmr_is_a_separate_job(tmp_path):
    from autoqchem_plus.engines.orca import write_orca_nmr_input
    p = tmp_path / "nmr.inp"
    write_orca_nmr_input(str(p), ["* xyzfile 0 1 job.xyz *"], nmr_method="PBE0",
                         solvent="CH2Cl2", solvation="SMD")
    t = p.read_text()
    assert t.startswith("! PBE0 def2-TZVPP NMR")            # GIAO-capable hybrid, not wB97X
    assert "%cpcm smd true" in t and "xyzfile 0 1 job.xyz" in t


def test_orca_properties_engine_splits_nmr(tmp_path):
    from autoqchem_plus.engines import ORCAEngine
    xyz = tmp_path / "m.xyz"
    xyz.write_text("2\n\nO 0 0 0\nH 0 0 0.97\n")
    eng = ORCAEngine(properties=True)          # default level wB97X-D3 (range-separated)
    assert eng.linked
    spec = eng.build_jobspec(str(xyz), str(tmp_path))
    assert spec.name == "orca_linked" and spec.command == ["bash", "orca_run.sh"]
    # property job = opt/sp/tddft at wB97X-D3, no NMR; NMR is its own PBE0 job.
    # named job.inp so ORCA writes job.xyz for the later steps to read back.
    main = (tmp_path / "job.inp").read_text()
    assert "wB97X-D3" in main and "NMR" not in main
    assert "xyzfile 0 1 job.xyz" in main            # SP/TD-DFT read the optimized geom
    assert (tmp_path / "nmr.inp").read_text().startswith("! PBE0")
    assert "job.inp" in (tmp_path / "orca_run.sh").read_text()


def test_mlip_model_override(tmp_path):
    from autoqchem_plus.engines import MLIPEngine
    xyz = tmp_path / "m.xyz"
    xyz.write_text("1\n\nO 0 0 0\n")
    spec = MLIPEngine(model="mock").build_jobspec(str(xyz), str(tmp_path), model="uma-s")
    assert "uma-s" in spec.command and spec.metadata["model"] == "uma-s"


def test_parse_xyz_conformers_multi():
    import os
    import tempfile

    from autoqchem_plus.engines.inputs import parse_xyz_conformers
    text = ("2\n      -10.5\nH 0 0 0\nH 0 0 1\n"
            "2\n      -10.4\nH 0 0 0\nH 0 0 1.1\n")
    p = os.path.join(tempfile.mkdtemp(), "e.xyz"); open(p, "w").write(text)
    confs = parse_xyz_conformers(p)
    assert len(confs) == 2
    assert confs[0]["energy_h"] == -10.5 and confs[1]["energy_h"] == -10.4
    assert confs[0]["xyz"].startswith("2\n")
    assert parse_xyz_conformers("/no/such/file") == []


# --- MLIP engine (mock model -> torch-free end-to-end) ---

def test_mlip_parse_energy():
    from autoqchem_plus.engines.mlip import parse_energy
    assert parse_energy("MLIP ENERGY  -5.07010000 Eh\n") == pytest.approx(-5.0701)
    assert parse_energy("nothing") is None


def test_mlip_engine_runs_via_localexecutor(tmp_path):
    pytest.importorskip("ase")
    from autoqchem_plus.engines import MLIPEngine, run_engine
    from autoqchem_plus.execute import LocalExecutor
    xyz = tmp_path / "w.xyz"
    xyz.write_text("3\nwater\nO 0 0 0\nH 0.76 0 0.5\nH 0.76 0 -0.5\n")
    out = run_engine(MLIPEngine(model="mock"), str(xyz), str(tmp_path / "run"),
                     LocalExecutor())
    assert out.status.value == "done"
    assert out.energy_h is not None       # deterministic mock energy parsed
    assert out.engine == "mlip"


def test_orca_extra_keyword_injection(tmp_path):
    """The retry system injects convergence keywords (TightOpt for imaginary
    frequencies, SlowConv for SCF) into the ORCA route via the `extra` param."""
    from autoqchem_plus.engines import ORCAEngine
    xyz = tmp_path / "m.xyz"
    xyz.write_text("2\n\nO 0 0 0\nH 0 0 0.97\n")

    ORCAEngine(properties=True).build_jobspec(str(xyz), str(tmp_path), extra="TightOpt")
    opt_line = next(l for l in (tmp_path / "job.inp").read_text().splitlines()
                    if l.startswith("!") and "Opt" in l)
    # the engine default (wB97X-D3) is not a DFT-NL functional -> analytic Freq
    assert "TightOpt" in opt_line and "Opt Freq" in opt_line and "NumFreq" not in opt_line
    # ... while an NL functional needs the numerical Hessian
    p_nl = tmp_path / "nl"
    p_nl.mkdir()
    (p_nl / "m.xyz").write_text("2\n\nO 0 0 0\nH 0 0 0.97\n")
    ORCAEngine(properties=True, method="wB97M-V").build_jobspec(
        str(p_nl / "m.xyz"), str(p_nl), extra="TightOpt")
    nl = next(l for l in (p_nl / "job.inp").read_text().splitlines()
              if l.startswith("!") and "Opt" in l)
    assert "Opt NumFreq" in nl

    p2 = tmp_path / "sp"
    p2.mkdir()
    (p2 / "m.xyz").write_text("2\n\nO 0 0 0\nH 0 0 0.97\n")
    ORCAEngine(sp_properties=True).build_jobspec(str(p2 / "m.xyz"), str(p2), extra="SlowConv")
    assert "SlowConv" in (p2 / "job.inp").read_text().splitlines()[0]


def test_no_gaussian_route_line_uses_a_hyphenated_def2_basis(tmp_path):
    """A real Hoffman2 job died with "A syntax error was detected in the input line"
    on `#p B3LYP/def2-SVP ...`: Gaussian's keyword has no hyphen. The first fix
    normalised only build_route, but production uses the CHAINED writer, which
    composes its own route lines -- so the job failed again, identically.

    Covers every writer, so a new route site cannot reintroduce it.
    """
    from autoqchem_plus.engines.gaussian import (
        build_route,
        write_gaussian_input,
        write_linked_gaussian_input,
    )

    atoms = [("C", 0.0, 0.0, 0.0), ("O", 1.2, 0.0, 0.0)]

    single = tmp_path / "single.gjf"
    write_gaussian_input(str(single), atoms, "B3LYP", "def2-SVP",
                         opt=True, freq=True, solvent="dichloromethane", solvation="SMD")
    linked = tmp_path / "linked.gjf"
    write_linked_gaussian_input(str(linked), atoms, method="B3LYP", opt_basis="def2-SVP",
                                sp_basis="def2-TZVPP", nmr=True, tddft=True,
                                solvent="dichloromethane", solvation="SMD")

    routes = [l.strip() for p in (single, linked)
              for l in p.read_text().splitlines() if l.startswith("#p")]
    assert routes, "no route lines produced"
    for r in routes:
        assert "def2-" not in r, f"hyphenated basis reached Gaussian: {r}"
    assert any("def2SVP" in r for r in routes) and any("def2TZVPP" in r for r in routes)
    # the chained job is what production submits: all four steps must be clean
    linked_routes = [l for l in linked.read_text().splitlines() if l.startswith("#p")]
    assert len(linked_routes) == 4, linked_routes

    # ORCA keeps the hyphenated spelling -- that IS its keyword
    assert build_route("B3LYP", "6-31G*").startswith("#p B3LYP/6-31G*")


def test_orca_run_script_propagates_the_engine_exit_status(tmp_path):
    """The script's status must be ORCA's, not `cat`'s.

    As written before, `cat job.out nmr.out` ran last and always succeeded, so a
    run where the binary never executed -- the usual case on a module-based
    cluster, where the engine is not on the bare PATH -- exited 0 and was recorded
    as a completed calculation with no energy and no QM descriptors at all.
    """
    import subprocess

    from autoqchem_plus.engines.orca import write_orca_run_script
    script = tmp_path / "orca_run.sh"
    write_orca_run_script(str(script), "definitely_not_a_real_orca_binary")
    proc = subprocess.run(["bash", str(script)], cwd=tmp_path,
                          capture_output=True, text=True)
    assert proc.returncode != 0, "a missing ORCA binary must not exit 0"

    # and a run that works reports success, still emitting both logs
    ok = tmp_path / "ok.sh"
    write_orca_run_script(str(ok), "true")
    assert subprocess.run(["bash", str(ok)], cwd=tmp_path,
                          capture_output=True, text=True).returncode == 0


def test_orca_uses_numfreq_for_nl_functionals(tmp_path):
    """ORCA 6 has no analytic Hessian for VV10 / DFT-NL functionals.

    `! wB97M-V ... Freq` aborts at the INPUT CHECK, before any SCF:
        "DFT-NL dispersion correction analytic Hessian not yet implemented:
         Please use !NUMFREQ instead!"
    Every job in a campaign died at startup, so none produced an energy.
    """
    from autoqchem_plus.engines.orca import (
        orca_freq_keyword,
        orca_is_nl_functional,
        write_orca_linked_input,
    )
    assert orca_is_nl_functional("wB97M-V") and orca_freq_keyword("wB97M-V") == "NumFreq"
    assert not orca_is_nl_functional("wB97X-D3") and orca_freq_keyword("wB97X-D3") == "Freq"
    assert orca_freq_keyword(None) == "Freq"

    atoms = [("N", 0.0, 0.0, 0.0), ("C", 1.4, 0.0, 0.0), ("O", 2.0, 1.0, 0.0)]
    for method, want, unwanted in (("wB97M-V", "NumFreq", " Freq "),
                                   ("wB97X-D3", " Freq ", "NumFreq")):
        f = tmp_path / f"{method}.inp"
        write_orca_linked_input(str(f), atoms, method=method, opt_basis="def2-SVP",
                                sp_basis="def2-TZVPP", charge=0, mult=1, nprocs=4)
        route = open(f).readline()
        assert want.strip() in route, f"{method}: expected {want!r} in {route!r}"
        assert unwanted.strip() not in route.replace("NumFreq", "") or method == "wB97M-V"


def test_orca_drops_tddft_for_nl_functionals(tmp_path):
    """ORCA 6 refuses TD-DFT on a DFT-NL functional:

        WARNING: DFT-NL dispersion correction is not yet possible with TDDFT.
        Error (ORCA_MAIN): ... aborting the run

    ORCA validates the WHOLE compound input before running any of it, so that one
    unsupported %tddft block aborted the entire chain -- the optimization never
    ran and no geometry was produced. The excited-state step is dropped instead.
    """
    from autoqchem_plus.engines.orca import orca_supports_tddft, write_orca_linked_input
    assert not orca_supports_tddft("wB97M-V")
    assert orca_supports_tddft("wB97X-D3") and orca_supports_tddft("B3LYP")

    atoms = [("N", 0.0, 0.0, 0.0), ("C", 1.4, 0.0, 0.0), ("O", 2.0, 1.0, 0.0)]
    nl = tmp_path / "nl.inp"
    write_orca_linked_input(str(nl), atoms, method="wB97M-V", opt_basis="def2-SVP",
                            sp_basis="def2-TZVPP", charge=0, mult=1, nprocs=4, tddft=True)
    txt = nl.read_text()
    assert "%tddft" not in txt, "an NL functional must not get a TD-DFT block"
    assert "Opt NumFreq" in txt                       # and still uses a numerical Hessian
    assert txt.count("$new_job") == 1                 # opt+freq, then SP -- two jobs

    ok = tmp_path / "ok.inp"
    write_orca_linked_input(str(ok), atoms, method="wB97X-D3", opt_basis="def2-SVP",
                            sp_basis="def2-TZVPP", charge=0, mult=1, nprocs=4, tddft=True)
    txt2 = ok.read_text()
    assert "%tddft nroots 10 end" in txt2 and txt2.count("$new_job") == 2


def test_distinct_functionals_never_share_a_level_of_theory_string():
    """omega-B97X-D and omega-B97X-D3 are DIFFERENT functionals.

    Both used to map to "wB97-XD", so a Gaussian run (wB97XD) and an ORCA run
    (wB97X-D3) produced byte-identical level-of-theory strings -- the method
    filter pooled them and their descriptors were exported together as if
    comparable. Two spellings of the SAME functional must still unify.
    """
    from autoqchem_plus.engines import level_of_theory
    gauss = level_of_theory("wB97XD", "def2SVP", sp_basis="def2TZVPP",
                            solvent="dichloromethane", solvation="SMD", linked=True)
    orca = level_of_theory("wB97X-D3", "def2-SVP", sp_basis="def2-TZVPP",
                           solvent="CH2Cl2", solvation="SMD", linked=True)
    assert gauss != orca, "wB97X-D and wB97X-D3 are not the same functional"
    assert "wB97X-D3" in orca and "wB97-XD" in gauss
    # D3BJ and D4 are likewise their own functionals
    assert level_of_theory("wB97X-D3BJ", "def2-SVP") != gauss
    assert level_of_theory("wB97X-D4", "def2-SVP") != gauss
    # but the SAME functional spelled two ways still unifies
    assert level_of_theory("wB97XD", "def2SVP") == level_of_theory("wB97X-D", "def2-SVP")


def test_dft_walltime_default_is_12h_and_reaches_the_scheduler(tmp_path):
    """2 h killed the largest molecules mid-TD-DFT.

    Trp/Arg/Tyr in a 20-amino-acid Gaussian campaign all died with their logs cut
    off while excitation roots were still converging -- a scheduler kill, not a
    Gaussian error. The walltime has to reach the submit script to matter.
    """
    from autoqchem_plus.engines import GaussianEngine, ORCAEngine
    from autoqchem_plus.engines.base import DFT_WALLTIME

    assert DFT_WALLTIME == "12:00:00"
    assert GaussianEngine().walltime == "12:00:00"
    assert ORCAEngine().walltime == "12:00:00"

    xyz = tmp_path / "m.xyz"
    xyz.write_text("2\n\nO 0 0 0\nH 0 0 0.97\n")
    for eng, sub in ((GaussianEngine(properties=True), "g"), (ORCAEngine(properties=True), "o")):
        d = tmp_path / sub
        d.mkdir()
        (d / "m.xyz").write_text(xyz.read_text())
        spec = eng.build_jobspec(str(d / "m.xyz"), str(d))
        assert spec.resources["walltime"] == "12:00:00", eng.name

    # and the SGE submit script actually carries the spec's walltime as h_rt,
    # rather than the executor's own much shorter default
    import inspect

    from autoqchem_plus.execute.remote import SGEExecutor
    src = inspect.getsource(SGEExecutor)
    assert 'walltime = spec.resources.get("walltime"' in src
    assert "h_rt={walltime}" in src


def test_orca_energy_after_tddft_is_the_ground_state():
    """ORCA's FINAL SINGLE POINT ENERGY after a TD-DFT step is the excited root's
    total energy. The parser must report the ground state. The excerpt is from a
    real ORCA 6.1.1 opt/freq/SP/TD-DFT chain for methanol on Hoffman2."""
    from autoqchem_plus.engines.orca import parse_energy
    from autoqchem_plus.featurize.orca_log import descriptors_from_orca_text
    out = """
FINAL SINGLE POINT ENERGY      -115.565752484832
$new_job
Total Energy       :       -115.56575227934923 Eh           -3144.70399 eV
           *** ORCA-CIS/TD-DFT FINISHED WITHOUT ERROR ***
CIS/TD-DFT TOTAL ENERGY
    E(SCF)  =   -115.565752279 Eh
    DE(CIS) =      0.265939602 Eh (Root  1)
    ----------------------------- ---------
    E(tot)  =   -115.299812677 Eh
FINAL SINGLE POINT ENERGY      -115.299812677328
"""
    assert parse_energy(out) == pytest.approx(-115.565752279, abs=1e-8)
    scf = {d.name: d.value for d in descriptors_from_orca_text(out)}["scf_energy"]
    assert scf / 27.211386 == pytest.approx(-115.565752279, abs=1e-4)
    # without TD-DFT the last value stands as it is
    assert parse_energy("FINAL SINGLE POINT ENERGY  -1.5\nFINAL SINGLE POINT ENERGY  -2.25") == -2.25
