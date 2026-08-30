"""Tests for auth + projects/folders."""
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from autoqchem_plus.api.app import create_app    # noqa: E402
from autoqchem_plus.api.auth import UserStore, hash_password, verify_password  # noqa: E402
from autoqchem_plus.api.services import Services  # noqa: E402


def _client():
    return TestClient(create_app(Services()))


# --- password hashing ---

def test_password_hash_roundtrip():
    salt, h = hash_password("s3cret")
    assert verify_password("s3cret", salt, h)
    assert not verify_password("wrong", salt, h)


def test_userstore_register_login():
    us = UserStore()
    tok = us.register("alice", "pw")
    assert us.user_for_token(tok) == "alice"
    with pytest.raises(ValueError):
        us.register("alice", "pw2")            # duplicate
    tok2 = us.authenticate("alice", "pw")
    assert us.user_for_token(tok2) == "alice"
    with pytest.raises(ValueError):
        us.authenticate("alice", "nope")       # wrong password


# --- auth endpoints ---

def test_register_login_me():
    c = _client()
    r = c.post("/auth/register", json={"username": "bob", "password": "pw"})
    assert r.status_code == 200
    token = r.json()["token"]
    assert c.post("/auth/register", json={"username": "bob", "password": "x"}).status_code == 400
    assert c.post("/auth/login", json={"username": "bob", "password": "bad"}).status_code == 401
    me = c.get("/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me.status_code == 200 and me.json()["username"] == "bob"
    assert c.get("/auth/me").status_code == 401     # no token


# --- projects: ownership, sharing, public, access control ---

def _auth(c, name):
    tok = c.post("/auth/register", json={"username": name, "password": "pw"}).json()["token"]
    return {"Authorization": f"Bearer {tok}"}


def test_projects_require_auth():
    c = _client()
    assert c.post("/projects", json={"name": "p"}).status_code == 401


def test_project_ownership_sharing_and_public():
    c = _client()
    alice, bob = _auth(c, "alice"), _auth(c, "bob")

    priv = c.post("/projects", json={"name": "private"}, headers=alice).json()
    pub = c.post("/projects", json={"name": "public", "is_public": True}, headers=alice).json()
    assert priv["owner"] == "alice" and priv["is_public"] is False

    # bob sees only the public one; alice sees both
    assert {p["name"] for p in c.get("/projects", headers=bob).json()} == {"public"}
    assert {p["name"] for p in c.get("/projects", headers=alice).json()} == {"private", "public"}
    # anonymous sees only public
    assert {p["name"] for p in c.get("/projects").json()} == {"public"}

    # bob can't read alice's private project (hidden -> 404)
    assert c.get(f"/projects/{priv['id']}", headers=bob).status_code == 404
    # only owner can share
    assert c.post(f"/projects/{priv['id']}/share", json={"username": "alice"}, headers=bob).status_code == 404
    shared = c.post(f"/projects/{priv['id']}/share", json={"username": "bob"}, headers=alice)
    assert shared.status_code == 200 and "bob" in shared.json()["shared_with"]
    # now bob can read it
    assert c.get(f"/projects/{priv['id']}", headers=bob).status_code == 200
    # sharing with an unknown user -> 400
    assert c.post(f"/projects/{priv['id']}/share", json={"username": "nobody"}, headers=alice).status_code == 400


def test_add_molecule_to_project():
    c = _client()
    alice = _auth(c, "alice")
    c.post("/molecules", json={"canonical_smiles": "CCO"})
    ik = c.get("/molecules").json()[0]["inchikey"]
    proj = c.post("/projects", json={"name": "p"}, headers=alice).json()
    r = c.post(f"/projects/{proj['id']}/molecules", json={"inchikey": ik}, headers=alice)
    assert r.status_code == 200 and r.json()["n_molecules"] == 1
    # unknown molecule -> 404
    assert c.post(f"/projects/{proj['id']}/molecules", json={"inchikey": "NOPE"}, headers=alice).status_code == 404


def test_delete_project_is_owner_gated_and_keeps_the_molecules():
    """A project is a folder over the corpus, so deleting it must remove the
    folder and nothing else -- the molecules it collected stay browsable."""
    c = _client()
    alice, bob = _auth(c, "alice"), _auth(c, "bob")
    c.post("/molecules", json={"canonical_smiles": "CCO"})
    ik = c.get("/molecules").json()[0]["inchikey"]
    proj = c.post("/projects", json={"name": "p", "is_public": True}, headers=alice).json()
    c.post(f"/projects/{proj['id']}/molecules", json={"inchikey": ik}, headers=alice)

    assert c.delete(f"/projects/{proj['id']}").status_code == 401          # anonymous
    assert c.delete(f"/projects/{proj['id']}", headers=bob).status_code == 403  # not owner
    r = c.delete(f"/projects/{proj['id']}", headers=alice)
    assert r.status_code == 200 and r.json()["deleted"] == proj["id"]

    assert c.get(f"/projects/{proj['id']}", headers=alice).status_code == 404
    assert c.get("/projects", headers=alice).json() == []
    assert c.get(f"/molecules/{ik}").status_code == 200                    # molecule survives


def test_delete_unknown_or_invisible_project_is_404():
    c = _client()
    alice, bob = _auth(c, "alice"), _auth(c, "bob")
    priv = c.post("/projects", json={"name": "private"}, headers=alice).json()
    assert c.delete("/projects/proj-999", headers=alice).status_code == 404
    # bob cannot even see it, so its existence stays hidden
    assert c.delete(f"/projects/{priv['id']}", headers=bob).status_code == 404


def test_project_detail_lists_its_molecules():
    """The Projects card needs the contents, not just a count."""
    c = _client()
    alice = _auth(c, "alice")
    c.post("/molecules", json={"canonical_smiles": "CCO"})
    ik = c.get("/molecules").json()[0]["inchikey"]
    proj = c.post("/projects", json={"name": "p"}, headers=alice).json()
    c.post(f"/projects/{proj['id']}/molecules", json={"inchikey": ik}, headers=alice)
    detail = c.get(f"/projects/{proj['id']}", headers=alice).json()
    assert detail["molecules"] == [ik]
    assert [m["inchikey"] for m in detail["molecule_details"]] == [ik]
