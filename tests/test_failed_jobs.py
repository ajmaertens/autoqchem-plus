"""Failed runs: yours to clean up, never counted as data, never exported as results."""
import pytest
from fastapi.testclient import TestClient

from autoqchem_plus.api import create_app
from autoqchem_plus.api.services import Services
from autoqchem_plus.execute import JobRecord, JobSpec, JobStatus


def _auth(c, name):
    tok = c.post("/auth/register", json={"accept_terms": True, "username": name, "password": "pw"}).json()["token"]
    return {"Authorization": f"Bearer {tok}"}


@pytest.fixture
def prod(monkeypatch):
    monkeypatch.setenv("AQP_ADMIN_USERS", "root")
    s = Services(engines={"xtb": object()})             # per-user compute, like production
    c = TestClient(create_app(s))
    return s, c, {u: _auth(c, u) for u in ("alice", "bob", "root")}


def _run(s, cid, ik, status, owner=None, value=1.0, lot="X/1"):
    s._register_job(cid, JobRecord(
        spec=JobSpec(name=cid, command=["x"],
                     metadata={"inchikey": ik, "engine": "xtb", "submitted_by": owner,
                               "level_of_theory": lot, "conformer_source": "rdkit"}),
        status=status, executor="local"))
    # a failed QM run still carries geometry-derived rows (SASA etc.)
    s._descriptors[cid] = [{"name": "sasa", "scope": "global", "atom_index": None,
                            "atom_label": None, "value": value, "units": ""}]
    s._calc_has_desc[cid] = True


def _public(s, smi="CCO", tags=("set",)):
    return s.add_molecule({"canonical_smiles": smi, "tags": list(tags)})["inchikey"]


def test_you_can_delete_your_own_failed_run(prod):
    s, c, u = prod
    ik = _public(s)
    _run(s, "ok", ik, JobStatus.DONE, owner="alice")
    _run(s, "bad", ik, JobStatus.FAILED, owner="alice")

    rows = {r["id"]: r for r in c.get("/calculations", headers=u["alice"]).json()}
    assert rows["bad"]["can_delete"] is True and rows["ok"]["can_delete"] is False
    assert c.delete("/calculations/bad", headers=u["bob"]).status_code == 403
    assert c.delete("/calculations/ok", headers=u["alice"]).status_code == 403   # corpus data
    assert c.delete("/calculations/bad", headers=u["alice"]).status_code == 200
    assert s.successful_calc_ids(ik) == ["ok"]


def test_a_molecule_whose_only_runs_failed_is_its_owners_to_remove(prod):
    s, c, u = prod
    ik = _public(s)
    _run(s, "bad", ik, JobStatus.FAILED, owner="alice")
    assert s.molecule_has_data(ik) is False
    assert c.delete(f"/molecules/{ik}", headers=u["bob"]).status_code == 403
    assert c.delete(f"/molecules/{ik}", headers=u["alice"]).status_code == 200


def test_a_completed_run_still_protects_the_molecule(prod):
    s, c, u = prod
    ik = _public(s)
    _run(s, "ok", ik, JobStatus.DONE, owner="alice")
    assert c.delete(f"/molecules/{ik}", headers=u["alice"]).status_code == 403
    assert c.delete(f"/molecules/{ik}", headers=u["root"]).status_code == 409


def test_the_browser_says_which_molecules_failed(prod):
    s, c, u = prod
    ik = _public(s)
    _run(s, "bad", ik, JobStatus.FAILED, owner="alice")
    row = c.get("/dataset/molecules?tag=set").json()["items"][0]
    assert row["n_failed"] == 1 and row["n_done"] == 0
    assert row["has_descriptors"] is False          # geometry rows of a failed run don't count
    assert row["calc_id"] == "bad"                  # still opens, so the failure can be read


def test_an_export_never_passes_a_failure_off_as_a_result(prod):
    s, c, u = prod
    good, bad = _public(s, "CCO"), _public(s, "CCCO")
    _run(s, "ok", good, JobStatus.DONE, value=1.0)
    _run(s, "fail-on-good", good, JobStatus.FAILED, value=99.0)   # must not blend in
    _run(s, "fail", bad, JobStatus.FAILED, value=42.0)
    r = c.get("/export/descriptors.csv?tag=set&aggregation=mean")
    assert r.headers["X-AQP-Molecules-Without-Result"] == "1"
    lines = r.text.strip().splitlines()
    header = lines[0].split(",")
    rows = {rec["molecule"]: rec for rec in (dict(zip(header, ln.split(","))) for ln in lines[1:])}
    assert rows[good]["status"] == "ok" and rows[good]["sasa"] == "1.0"
    assert rows[bad]["status"] == "failed" and rows[bad]["sasa"] == ""

    methods = c.get("/dataset/methods?tag=set").json()
    assert methods["n_no_result"] == 1
