"""Who sees what, on a deployment shaped like production: engines configured but
no shared cluster, so compute (and the job queue) is per-user.

The job queue is private -- your own jobs, everyone's for an admin. The shared
corpus is the Dataset page: a COMPLETED run on a public molecule is readable by
anyone, with the fields that identify who ran it stripped. A private project's
molecules stay staged until published through Moderation, and all of it survives
a restart.
"""
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from autoqchem_plus.api import create_app
from autoqchem_plus.api.services import Services
from autoqchem_plus.execute import JobStatus
from autoqchem_plus.persistence import SqlStore


def _auth(c, name):
    tok = c.post("/auth/register", json={"accept_terms": True, "username": name, "password": "pw"}).json()["token"]
    return {"Authorization": f"Bearer {tok}"}


def _login(c, name):
    tok = c.post("/auth/login", json={"username": name, "password": "pw"}).json()["token"]
    return {"Authorization": f"Bearer {tok}"}


@pytest.fixture
def prod(monkeypatch):
    """Per-user-compute deployment + alice, bob and an admin."""
    monkeypatch.setenv("AQP_ADMIN_USERS", "root")
    services = Services(engines={"xtb": object()})       # engines, but no shared executor
    c = TestClient(create_app(services))
    users = {u: _auth(c, u) for u in ("alice", "bob", "root")}
    return services, c, users


def _public_molecule(services, smiles="CCO", tags=("demo",)):
    return services.add_molecule({"canonical_smiles": smiles, "tags": list(tags)})["inchikey"]


def _finish(services, cid):
    services.get_calculation(cid).status = JobStatus.DONE


def test_the_job_queue_is_your_own_jobs(prod):
    services, c, u = prod
    ik = _public_molecule(services)
    services.submit_calculation(ik, "xtb", "single_point", user="alice")

    assert c.get("/calculations").json() == []                          # anonymous
    assert c.get("/calculations", headers=u["bob"]).json() == []
    mine = c.get("/calculations", headers=u["alice"]).json()
    assert len(mine) == 1 and mine[0]["submitted_by"] == "alice"
    assert len(c.get("/calculations", headers=u["root"]).json()) == 1   # admin sees all

    assert c.get("/calculations/summary", headers=u["bob"]).json()["total"] == 0
    assert c.get("/calculations/summary", headers=u["alice"]).json()["total"] == 1
    assert c.get("/calculations/summary", headers=u["root"]).json()["total"] == 1


def test_someone_elses_unfinished_job_does_not_exist(prod):
    services, c, u = prod
    ik = _public_molecule(services)
    cid = services.calculation_id(services.submit_calculation(ik, "xtb", "single_point", user="alice"))

    for path in (f"/calculations/{cid}", f"/calculations/{cid}/descriptors",
                 f"/calculations/{cid}/conformers", f"/calculations/{cid}/diagnostics"):
        assert c.get(path).status_code == 404, path
        assert c.get(path, headers=u["bob"]).status_code == 404, path
    assert c.get(f"/calculations/{cid}", headers=u["alice"]).status_code == 200
    assert c.get(f"/calculations/{cid}", headers=u["root"]).status_code == 200
    # and it is not listed on the molecule's page for anyone else either
    assert c.get(f"/calculations?inchikey={ik}", headers=u["bob"]).json() == []


def test_a_finished_public_run_is_corpus_data_without_its_provenance(prod):
    services, c, u = prod
    ik = _public_molecule(services)
    cid = services.calculation_id(services.submit_calculation(ik, "xtb", "single_point", user="alice"))
    _finish(services, cid)

    row = c.get(f"/calculations/{cid}").json()
    assert row["status"] == "done"
    assert row["submitted_by"] is None and row["remote_job_id"] is None
    assert [r["id"] for r in c.get(f"/calculations?inchikey={ik}").json()] == [cid]
    assert c.get(f"/calculations/{cid}/descriptors").status_code == 200
    # the owner still sees who ran it; nobody else's queue gains it
    assert c.get(f"/calculations/{cid}", headers=u["alice"]).json()["submitted_by"] == "alice"
    assert c.get("/calculations", headers=u["bob"]).json() == []
    # the dashboard counts the corpus, not anyone's queue
    assert c.get("/calculations/summary?scope=corpus").json()["done"] == 1
    assert c.get("/calculations/summary").json()["total"] == 0


def test_campaigns_are_their_owners(prod):
    services, c, u = prod
    camp = services.submit_campaign("alice_batch", [{"smiles": "CCO"}], "xtb", owner="alice")

    assert c.get("/campaigns").json() == []
    assert c.get("/campaigns", headers=u["bob"]).json() == []
    assert [x["id"] for x in c.get("/campaigns", headers=u["alice"]).json()] == [camp["id"]]
    assert [x["id"] for x in c.get("/campaigns", headers=u["root"]).json()] == [camp["id"]]
    assert c.get(f"/campaigns/{camp['id']}", headers=u["bob"]).status_code == 404
    assert c.get(f"/campaigns/{camp['id']}", headers=u["alice"]).status_code == 200
    # a campaign's jobs are its owner's, in the queue too
    assert len(c.get("/calculations", headers=u["alice"]).json()) == 1
    assert c.get("/calculations", headers=u["bob"]).json() == []


def test_retry_is_the_owners(prod):
    services, c, u = prod
    ik = _public_molecule(services)
    cid = services.calculation_id(services.submit_calculation(ik, "xtb", "single_point", user="alice"))
    services.get_calculation(cid).status = JobStatus.FAILED
    camp = services.submit_campaign("a", [{"smiles": "CCC"}], "xtb", owner="alice")
    services.executor = SimpleNamespace(name="test-cluster")   # clears the compute gate
    assert c.post(f"/calculations/{cid}/retry", headers=u["bob"]).status_code == 404
    assert c.post(f"/campaigns/{camp['id']}/retry", headers=u["bob"]).status_code == 404


def test_the_live_driver_view_is_admin_only(prod, tmp_path, monkeypatch):
    import json
    services, c, u = prod
    lp = tmp_path / "live.json"
    lp.write_text(json.dumps({"detail": [{"smiles": "CCO", "status": "running"}]}))
    monkeypatch.setenv("AQP_CAMPAIGN_LIVE", str(lp))
    assert c.get("/campaigns/live").json()["active"] is False
    assert c.get("/campaigns/live", headers=u["alice"]).json()["active"] is False
    assert c.get("/campaigns/live", headers=u["root"]).json()["active"] is True


def test_a_private_projects_molecules_stay_staged(prod):
    services, c, u = prod
    proj = c.post("/projects", json={"name": "secret"}, headers=u["alice"]).json()
    c.post(f"/projects/{proj['id']}/molecules/csv",
           json={"csv": "smiles,tags\nc1ccccc1O,phenols\n"}, headers=u["alice"])
    ik = c.get(f"/projects/{proj['id']}", headers=u["alice"]).json()["molecules"][0]

    assert ik not in {m["inchikey"] for m in c.get("/molecules").json()}
    assert c.get(f"/molecules/{ik}", headers=u["bob"]).status_code == 404
    assert c.get(f"/molecules/{ik}/svg").status_code == 404
    assert "phenols" not in c.get("/tags").json()
    assert "phenols" in c.get("/tags", headers=u["alice"]).json()
    assert c.get(f"/molecules/{ik}", headers=u["alice"]).status_code == 200

    # running the project as a campaign must not publish them ("public wins" on re-add)
    services.executor = SimpleNamespace(name="test-cluster")
    assert c.post(f"/projects/{proj['id']}/campaign", json={"engine": "xtb"},
                  headers=u["alice"]).status_code == 202
    assert services.get_molecule(ik)["visibility"] == "private"
    assert "secret" not in c.get("/tags").json()


def test_admin_sees_every_project(prod):
    services, c, u = prod
    proj = c.post("/projects", json={"name": "secret"}, headers=u["alice"]).json()
    assert c.get(f"/projects/{proj['id']}", headers=u["bob"]).status_code == 404
    assert c.get(f"/projects/{proj['id']}", headers=u["root"]).status_code == 200
    assert proj["id"] in {p["id"] for p in c.get("/projects", headers=u["root"]).json()}
    # read access, not write
    assert c.post(f"/projects/{proj['id']}/molecules/csv", json={"csv": "smiles\nCCO\n"},
                  headers=u["root"]).status_code == 403


def test_a_public_project_is_not_anyone_elses_to_run_or_fill(prod):
    services, c, u = prod
    services.executor = SimpleNamespace(name="test-cluster")
    proj = c.post("/projects", json={"name": "open", "is_public": True}, headers=u["alice"]).json()
    c.post(f"/projects/{proj['id']}/molecules/csv", json={"csv": "smiles\nCCO\n"},
           headers=u["alice"])
    assert c.post(f"/projects/{proj['id']}/campaign", json={"engine": "xtb"},
                  headers=u["bob"]).status_code == 403

    # bob can't smuggle alice's staged molecule into his own project
    staged = c.post("/molecules", json={"canonical_smiles": "CCCCO"}, headers=u["alice"]).json()
    mine = c.post("/projects", json={"name": "bobs", "is_public": True}, headers=u["bob"]).json()
    assert c.post(f"/projects/{mine['id']}/molecules", json={"inchikey": staged["inchikey"]},
                  headers=u["bob"]).status_code == 404


def test_privacy_and_ownership_survive_a_restart(tmp_path, monkeypatch):
    url = f"sqlite:///{tmp_path}/aqp.db"
    s1 = Services(store=SqlStore(url))
    c1 = TestClient(create_app(s1))
    alice = _auth(c1, "alice")
    _auth(c1, "root")                                   # registered BEFORE being made admin
    staged = c1.post("/molecules", json={"canonical_smiles": "CCCCO", "tags": ["mine"]},
                     headers=alice).json()["inchikey"]
    pub = s1.add_molecule({"canonical_smiles": "CCO"})["inchikey"]
    s1.store.record_calculation(pub, "xtb", external_id="calc-1", status="failed",
                                submitted_by="alice")

    monkeypatch.setenv("AQP_ADMIN_USERS", "root")
    s2 = Services(store=SqlStore(url), engines={"xtb": object()})   # the restart
    c2 = TestClient(create_app(s2))
    assert s2.get_molecule(staged)["visibility"] == "private"
    assert staged not in {m["inchikey"] for m in c2.get("/molecules").json()}
    assert "mine" not in c2.get("/tags").json()
    alice2, root2 = _login(c2, "alice"), _login(c2, "root")
    assert [r["id"] for r in c2.get("/calculations", headers=alice2).json()] == ["calc-1"]
    assert c2.get("/auth/me", headers=root2).json()["is_admin"] is True
    assert len(c2.get("/calculations", headers=root2).json()) == 1
