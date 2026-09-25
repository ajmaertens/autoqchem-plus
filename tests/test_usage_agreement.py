"""The acceptable-use & data-sharing agreement: accepted at sign-up, re-accepted when
it changes, and required for the things it covers -- never for browsing."""
import re
from pathlib import Path

from fastapi.testclient import TestClient

from autoqchem_plus.api import create_app
from autoqchem_plus.api.services import TERMS_VERSION, Services
from autoqchem_plus.persistence import SqlStore

ROOT = Path(__file__).resolve().parents[1]


def _hdr(tok):
    return {"Authorization": f"Bearer {tok}"}


def test_an_account_cannot_be_created_without_accepting():
    c = TestClient(create_app(Services()))
    r = c.post("/auth/register", json={"username": "ada", "password": "pw"})
    assert r.status_code == 400 and "agreement" in r.json()["detail"]
    ok = c.post("/auth/register", json={"username": "ada", "password": "pw", "accept_terms": True})
    me = c.get("/auth/me", headers=_hdr(ok.json()["token"])).json()
    assert me["accepted_terms_version"] == TERMS_VERSION and me["needs_terms"] is False
    assert me["terms_accepted_at"]


def test_an_account_from_before_the_agreement_must_accept_before_running(tmp_path):
    url = f"sqlite:///{tmp_path}/aqp.db"
    s1 = Services(store=SqlStore(url))
    s1._users.register("old", "pw")                   # predates the agreement
    s1._persist_users()

    s2 = Services(store=SqlStore(url))                # restart
    c = TestClient(create_app(s2))
    tok = c.post("/auth/login", json={"username": "old", "password": "pw"}).json()["token"]
    assert c.get("/auth/me", headers=_hdr(tok)).json()["needs_terms"] is True

    # the gated actions refuse, with a message the UI recognises...
    for path, body in (("/compute/profiles", {"preset": "hoffman2", "username": "x"}),
                       ("/submissions", {"inchikeys": []}),
                       ("/campaigns", {"csv": "CCO", "engine": "xtb"})):
        r = c.post(path, json=body, headers=_hdr(tok))
        assert r.status_code == 403 and "usage agreement" in r.json()["detail"], path
    # ...browsing never does
    assert c.get("/dataset/molecules", headers=_hdr(tok)).status_code == 200

    assert c.post("/auth/accept-terms", json={"version": "1999-01-01"},
                  headers=_hdr(tok)).status_code == 409
    r = c.post("/auth/accept-terms", json={"version": TERMS_VERSION}, headers=_hdr(tok))
    assert r.json()["needs_terms"] is False
    assert c.post("/compute/profiles", json={"preset": "hoffman2", "username": "x"},
                  headers=_hdr(tok)).status_code == 201

    s3 = Services(store=SqlStore(url))                # acceptance survives a restart
    assert s3.needs_terms("old") is False


def test_the_served_agreement_is_the_version_enforced():
    doc = (ROOT / "docs" / "terms.md").read_text()
    assert re.search(rf"Agreement version {re.escape(TERMS_VERSION)}\b", doc)
    c = TestClient(create_app(Services()))
    assert c.get("/terms").json() == {"version": TERMS_VERSION, "url": "/guide#terms"}
    assert 'id="terms"' in c.get("/guide").text
