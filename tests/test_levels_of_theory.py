"""Different levels of theory on the same molecule stay apart: in the consistency
panel's counts, in which run the browser opens, and in the exported matrix."""
from fastapi.testclient import TestClient

from autoqchem_plus.api import create_app
from autoqchem_plus.api.services import METHOD_NONE, Services
from autoqchem_plus.execute import JobRecord, JobSpec, JobStatus


def _calc(services, cid, ik, lot, conf, value, status=JobStatus.DONE, energy=None):
    services._register_job(cid, JobRecord(
        spec=JobSpec(name=cid, command=["x"],
                     metadata={"inchikey": ik, "engine": "orca",
                               "level_of_theory": lot, "conformer_source": conf}),
        status=status, executor="local"))
    services._descriptors[cid] = [{"name": "homo_energy", "scope": "global", "atom_index": None,
                                   "atom_label": None, "value": value, "units": ""}]
    services._calc_has_desc[cid] = True
    services._energy[cid] = energy


def _mol(services, ik, smi, tags=("set",)):
    services._molecules[ik] = {"inchikey": ik, "canonical_smiles": smi, "tags": list(tags)}


def test_a_combo_opens_exactly_the_molecules_it_counts():
    """The reported bug: a combo whose conformer source was never recorded said '1'
    and opened as 2 -- the null field was dropped, widening the filter to any source."""
    s = Services()
    _mol(s, "IK1", "CCO")
    _mol(s, "IK2", "CCCO")
    _calc(s, "c1", "IK1", "X/1", None, 1.0)
    _calc(s, "c2", "IK2", "X/1", "rdkit", 2.0)
    c = TestClient(create_app(s))

    combos = c.get("/dataset/methods?tag=set").json()["combos"]
    assert sorted(x["n_molecules"] for x in combos) == [1, 1]
    for combo in combos:
        f = combo["filter"]
        got = c.get(f"/dataset/molecules?tag=set&level_of_theory={f['level_of_theory']}"
                    f"&conformer_source={f['conformer_source']}").json()
        assert got["total"] == combo["n_molecules"], combo
    none_combo = next(x for x in combos if x["conformer_source"] is None)
    assert none_combo["filter"]["conformer_source"] == METHOD_NONE


def test_the_panel_counts_molecules_not_calculations():
    s = Services()
    _mol(s, "IK1", "CCO")
    for i in range(3):                                       # three runs, one molecule
        _calc(s, f"c{i}", "IK1", "X/1", "rdkit", float(i))
    combo = TestClient(create_app(s)).get("/dataset/methods?tag=set").json()["combos"][0]
    assert combo["n_molecules"] == 1 and combo["n_calcs"] == 3


def test_the_browser_opens_the_newest_successful_run_at_the_filtered_method():
    s = Services()
    _mol(s, "IK1", "CCO")
    _calc(s, "old", "IK1", "A/1", "rdkit", 1.0)
    _calc(s, "new", "IK1", "B/2", "rdkit", 2.0)
    _calc(s, "broken", "IK1", "B/2", "rdkit", 9.0, status=JobStatus.FAILED)
    c = TestClient(create_app(s))
    row = c.get("/dataset/molecules?tag=set").json()["items"][0]
    assert row["calc_id"] == "new" and row["level_of_theory"] == "B/2"
    row = c.get("/dataset/molecules?tag=set&level_of_theory=A/1").json()["items"][0]
    assert row["calc_id"] == "old"


def test_an_unfiltered_export_never_averages_across_levels_of_theory():
    """Boltzmann weighting across methods let whichever level had the lowest absolute
    energy take ~all the weight; a plain mean blended incomparable numbers."""
    s = Services()
    _mol(s, "IK1", "CCO")
    _calc(s, "dft", "IK1", "A/1", "rdkit", 1.0, energy=-150.0)
    _calc(s, "xtb", "IK1", "GFN2-xTB", "rdkit", 5.0, energy=-12.0)
    body = TestClient(create_app(s)).get("/export/descriptors.csv?tag=set&aggregation=mean").text
    header, row = [line.split(",") for line in body.strip().splitlines()]
    rec = dict(zip(header, row))
    assert rec["level_of_theory"] == "GFN2-xTB"              # the newest run, labelled
    assert [v for k, v in rec.items() if k.startswith("homo_energy")] == ["5.0"]


def test_runs_at_one_method_still_aggregate_together():
    s = Services()
    _mol(s, "IK1", "CCO")
    _calc(s, "a", "IK1", "A/1", "rdkit", 1.0)
    _calc(s, "b", "IK1", "A/1", "rdkit", 3.0)
    body = TestClient(create_app(s)).get("/export/descriptors.csv?tag=set&aggregation=mean").text
    rec = dict(zip(*[line.split(",") for line in body.strip().splitlines()]))
    assert [v for k, v in rec.items() if k.startswith("homo_energy")] == ["2.0"]


def test_the_panel_uses_the_grids_scope():
    s = Services()
    c = TestClient(create_app(s))
    tok = c.post("/auth/register", json={"accept_terms": True, "username": "alice", "password": "pw"}).json()["token"]
    alice = {"Authorization": f"Bearer {tok}"}
    ik = c.post("/molecules", json={"canonical_smiles": "CCO", "tags": ["set"]},
                headers=alice).json()["inchikey"]                  # staged private
    _calc(s, "c1", ik, "X/1", "rdkit", 1.0)
    assert c.get("/dataset/methods?tag=set", headers=alice).json()["combos"] == []
    mine = c.get("/dataset/methods?tag=set&scope=mine", headers=alice).json()
    assert mine["combos"][0]["n_molecules"] == 1
