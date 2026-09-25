"""Choosing the method: functional, geometry (optimize vs. single point on the input
geometry), separate optimization / property basis sets, and solvation -- the same
choices for a single molecule, a batch and a project run, and recorded honestly.
"""
import os
import sys

import pytest
from fastapi.testclient import TestClient

from autoqchem_plus.api import create_app
from autoqchem_plus.api.services import Services
from autoqchem_plus.engines import GaussianEngine, ORCAEngine
from autoqchem_plus.execute import JobSpec, LocalExecutor

WATER = "3\n\nO 0 0 0\nH 0 0 0.96\nH 0.93 0 -0.24\n"


def _xyz(tmp_path):
    p = tmp_path / "mol.xyz"
    p.write_text(WATER)
    return str(p)


# --- engines ----------------------------------------------------------------------

def test_orca_single_point_on_the_input_geometry(tmp_path):
    eng = ORCAEngine(properties=True)
    eng.build_jobspec(_xyz(tmp_path), str(tmp_path / "w"), optimize=False, sp_basis="def2-QZVP")
    inp = open(tmp_path / "w" / "job.inp").read()
    assert " Opt " not in inp and "Freq" not in inp
    assert "def2-QZVP" in inp
    assert "def2-QZVP" in open(tmp_path / "w" / "nmr.inp").read()


def test_orca_optimize_keeps_both_basis_sets(tmp_path):
    eng = ORCAEngine(properties=True)
    eng.build_jobspec(_xyz(tmp_path), str(tmp_path / "w"), basis="def2-TZVP", sp_basis="def2-QZVP")
    inp = open(tmp_path / "w" / "job.inp").read()
    assert "def2-TZVP Opt" in inp and "! wB97X-D3 def2-QZVP" in inp


def test_an_empty_solvent_is_gas_phase_not_the_engine_default(tmp_path):
    orca = ORCAEngine(properties=True)                       # defaults to SMD(CH2Cl2)
    orca.build_jobspec(_xyz(tmp_path), str(tmp_path / "o"), solvent="")
    assert "CPCM" not in open(tmp_path / "o" / "job.inp").read()
    orca.build_jobspec(_xyz(tmp_path), str(tmp_path / "d"))
    assert "CPCM(CH2Cl2)" in open(tmp_path / "d" / "job.inp").read()

    g16 = GaussianEngine(properties=True)                    # defaults to SMD(dichloromethane)
    g16.build_jobspec(_xyz(tmp_path), str(tmp_path / "g"), solvent="")
    assert "scrf" not in open(tmp_path / "g" / "mol.gjf").read()


def test_gaussian_single_point_on_the_input_geometry(tmp_path):
    g16 = GaussianEngine(properties=True)
    g16.build_jobspec(_xyz(tmp_path), str(tmp_path / "g"), optimize=False, sp_basis="def2-QZVP")
    gjf = open(tmp_path / "g" / "mol.gjf").read()
    assert "Opt" not in gjf and "Freq" not in gjf
    assert "def2QZVP" in gjf                                 # Gaussian's own spelling


# --- services: what a run records -----------------------------------------------

class _CapturingORCA(ORCAEngine):
    """Real ORCA option handling; records what reached build_jobspec, runs nothing."""
    def __init__(self):
        super().__init__(properties=True)
        self.seen = []

    def build_jobspec(self, input_xyz, workdir, **kw):
        self.seen.append(kw)
        super().build_jobspec(input_xyz, workdir, **kw)      # write the real inputs
        return JobSpec(name="stub", workdir=workdir, command=[sys.executable, "-c", "pass"])


def _run(tmp_path, options, conformer_source="rdkit"):
    eng = _CapturingORCA()
    services = Services(known_engines=("orca",), engines={"orca": eng}, run_root=str(tmp_path))
    ik = services.add_molecule({"canonical_smiles": "O"})["inchikey"]
    rec = services.submit_calculation(ik, "orca", "single_point", options=options,
                                      conformer_source=conformer_source)
    cid = services.calculation_id(rec)
    services._run_calc(cid, ik, "orca", LocalExecutor())
    return services, cid, eng


def test_gas_phase_is_run_and_recorded_as_gas_phase(tmp_path):
    services, cid, eng = _run(tmp_path, {"solvation_model": "none", "n_conformers": "1"})
    assert eng.seen[0]["solvent"] == ""
    lot = services.get_calculation(cid).spec.metadata["level_of_theory"]
    assert "SMD" not in lot and "DCM" not in lot


def test_the_default_run_records_the_engine_solvent(tmp_path):
    services, cid, _ = _run(tmp_path, {"n_conformers": "1"})
    assert "SMD(DCM)" in services.get_calculation(cid).spec.metadata["level_of_theory"]


def test_a_single_point_says_where_its_geometry_came_from(tmp_path):
    services, cid, eng = _run(tmp_path, {"geometry": "input", "sp_basis": "def2-QZVP",
                                         "solvation_model": "SMD", "solvent": "water",
                                         "n_conformers": "1"})
    assert eng.seen[0]["optimize"] is False and eng.seen[0]["sp_basis"] == "def2-QZVP"
    lot = services.get_calculation(cid).spec.metadata["level_of_theory"]
    assert lot == "wB97X-D3/def2-QZVP/SMD(water)//MMFF94"


def test_level_of_theory_shows_both_basis_sets(tmp_path):
    services = Services(known_engines=("orca",), engines={"orca": ORCAEngine(properties=True)})
    lot = services.level_of_theory_for("orca", {"opt_basis": "def2-TZVP", "sp_basis": "def2-QZVP",
                                                "solvation_model": "none"})
    assert lot == "wB97X-D3/def2-QZVP//wB97X-D3/def2-TZVP"
    assert services.level_of_theory_for("orca", {"geometry": "input"}, "crest").endswith("//GFN2-xTB")


# --- validation + the catalog ------------------------------------------------------

@pytest.mark.parametrize("opts,msg", [
    ({"functional": "B3LYP\n%pal nprocs 999 end"}, "not a valid keyword"),
    ({"solvation_model": "SMD"}, "choose a solvent"),
    ({"solvation_model": "PCM", "solvent": "water"}, "does not support"),   # ORCA has no PCM
    ({"geometry": "sideways"}, "geometry must be"),
    ({"n_conformers": "500"}, "between 1 and 50"),
])
def test_bad_options_are_refused_before_anything_is_queued(opts, msg):
    from types import SimpleNamespace
    services = Services(known_engines=("orca",), engines={"orca": ORCAEngine(properties=True)},
                        executor=SimpleNamespace(name="never-reached"))   # clears the compute gate
    c = TestClient(create_app(services))
    ik = services.add_molecule({"canonical_smiles": "O"})["inchikey"]
    r = c.post("/calculations", json={"inchikey": ik, "engine": "orca", "options": opts})
    assert r.status_code == 400 and msg in r.json()["detail"]
    r = c.post("/campaigns/preflight", json={"csv": "O", "engine": "orca", "options": opts})
    assert r.status_code == 400 and msg in r.json()["detail"]


def test_the_catalog_reports_what_will_actually_run():
    services = Services(known_engines=("orca", "gaussian"),
                        engines={"orca": ORCAEngine(properties=True),
                                 "gaussian": GaussianEngine(properties=True)})
    cat = TestClient(create_app(services)).get("/methods").json()
    assert cat["orca"]["defaults"] == {"functional": "wB97X-D3", "opt_basis": "def2-SVP",
                                       "sp_basis": "def2-TZVPP", "solvation_model": "SMD",
                                       "solvent": "CH2Cl2", "geometry": "optimize"}
    g = cat["gaussian"]["defaults"]
    assert g["functional"] == "wB97XD" and g["solvent"] == "Dichloromethane"
    assert "PCM" in cat["gaussian"]["solvation_models"]
    assert "PCM" not in cat["orca"]["solvation_models"]


# --- batches and projects carry the method -----------------------------------------

def test_a_batch_runs_the_method_it_was_given():
    services = Services(known_engines=("orca",), engines={"orca": ORCAEngine(properties=True)})
    c = TestClient(create_app(services))
    opts = {"functional": "M06-2X", "sp_basis": "def2-QZVP", "solvation_model": "none",
            "n_conformers": "3"}
    pf = c.post("/campaigns/preflight", json={"csv": "O\nCC", "engine": "orca",
                                              "conformer_source": "crest", "options": opts}).json()
    assert pf["level_of_theory"] == "M06-2X/def2-QZVP//M06-2X/def2-SVP"
    camp = services.submit_campaign("b", [{"smiles": "O"}], "orca", conformer_source="crest",
                                    options=opts)
    md = services.get_calculation(services._campaigns[camp["id"]]["calc_ids"][0]).spec.metadata
    assert md["conformer_source"] == "crest"
    assert md["options"]["functional"] == "M06-2X" and md["options"]["n_conformers"] == "3"


def test_the_forms_preview_the_recorded_level_of_theory():
    services = Services(known_engines=("orca",), engines={"orca": ORCAEngine(properties=True)})
    c = TestClient(create_app(services))
    r = c.post("/methods/preview", json={"engine": "orca", "conformer_source": "rdkit",
                                         "options": {"geometry": "input", "solvation_model": "none"}})
    assert r.json() == {"level_of_theory": "wB97X-D3/def2-TZVPP//MMFF94", "error": None}
    bad = c.post("/methods/preview", json={"engine": "orca", "options": {"solvation_model": "SMD"}})
    assert bad.json()["level_of_theory"] is None and "solvent" in bad.json()["error"]
