"""Batch structure export: the selection's geometries as one zip, from the same run
per molecule as the descriptor CSV."""
import csv
import io
import zipfile

from fastapi.testclient import TestClient

from autoqchem_plus.api import create_app
from autoqchem_plus.api.services import Services
from autoqchem_plus.execute import JobRecord, JobSpec, JobStatus
from autoqchem_plus.persistence import SqlStore

WATER = "3\nwater\nO 0.0 0.0 0.0\nH 0.0 0.0 0.96\nH 0.93 0.0 -0.24\n"


def _calc(s, cid, ik, status=JobStatus.DONE, lot="X/1", confs=((-76.4, WATER),)):
    s._register_job(cid, JobRecord(
        spec=JobSpec(name=cid, command=["x"], metadata={"inchikey": ik, "engine": "orca",
                                                          "level_of_theory": lot,
                                                          "conformer_source": "rdkit"}),
        status=status, executor="local"))
    s._descriptors[cid] = [{"name": "homo", "scope": "global", "atom_index": None,
                            "atom_label": None, "value": 1.0, "units": ""}]
    s._calc_has_desc[cid] = True
    s._conformers[cid] = [{"energy_h": e, "xyz": x} for e, x in confs]


def _zip(resp):
    assert resp.status_code == 200, resp.text
    z = zipfile.ZipFile(io.BytesIO(resp.content))
    return z, list(csv.DictReader(io.StringIO(z.read("manifest.csv").decode())))


def test_one_xyz_per_molecule_with_provenance():
    s = Services()
    ik = s.add_molecule({"canonical_smiles": "O", "tags": ["set"]})["inchikey"]
    _calc(s, "old", ik, lot="A/1")
    _calc(s, "new", ik, lot="B/2", confs=((-76.40, WATER), (-76.41, WATER)))
    z, man = _zip(TestClient(create_app(s)).get("/export/structures.zip?tag=set"))
    xyz = z.read(f"structures/{ik}.xyz").decode()
    assert xyz.count("\n3\n") + xyz.startswith("3\n") == 2          # two frames
    assert f"{ik} new conf=0 E=-76.40000000 Eh | B/2" in xyz          # the newest run, labelled
    assert man == [{"molecule": ik, "smiles": "O", "status": "ok", "calc_id": "new",
                    "level_of_theory": "B/2", "conformer_source": "rdkit", "n_conformers": "2",
                    "lowest_energy_h": "-76.41000000", "file": f"structures/{ik}.xyz"}]
    assert "README.txt" in z.namelist()


def test_lowest_only_and_failed_molecules_are_listed_not_filed():
    s = Services()
    ok = s.add_molecule({"canonical_smiles": "O", "tags": ["set"]})["inchikey"]
    bad = s.add_molecule({"canonical_smiles": "CO", "tags": ["set"]})["inchikey"]
    _calc(s, "a", ok, confs=((-76.40, WATER), (-76.45, WATER)))
    _calc(s, "b", bad, status=JobStatus.FAILED)
    r = TestClient(create_app(s)).get("/export/structures.zip?tag=set&conformers=lowest")
    assert r.headers["X-AQP-Molecules-Without-Result"] == "1"
    z, man = _zip(r)
    rows = {m["molecule"]: m for m in man}
    assert rows[ok]["n_conformers"] == "1" and "E=-76.45000000" in z.read(f"structures/{ok}.xyz").decode()
    assert rows[bad]["status"] == "failed" and rows[bad]["file"] == ""
    assert f"structures/{bad}.xyz" not in z.namelist()


def test_the_lazy_corpus_fetches_geometries_in_batches(tmp_path, monkeypatch):
    url = f"sqlite:///{tmp_path}/aqp.db"
    st = SqlStore(url)
    for i, smi in enumerate(["O", "CO", "CCO"]):
        from rdkit import Chem
        ik = Chem.MolToInchiKey(Chem.MolFromSmiles(smi))
        st.upsert_molecule(ik, smi, tags=["set"])
        st.record_calculation(ik, "orca", external_id=f"calc-{i + 1}", status="done",
                              level_of_theory="X/1", conformer_source="rdkit",
                              descriptors=[{"name": "homo", "scope": "global", "value": 1.0}],
                              conformers=[{"energy_h": -1.0, "xyz": WATER}])
    monkeypatch.setenv("AQP_LAZY_CORPUS", "1")
    s = Services(store=SqlStore(url))
    calls = []
    orig = s.store.calc_payload
    s.store.calc_payload = lambda *a, **k: (calls.append(a), orig(*a, **k))[1]
    z, man = _zip(TestClient(create_app(s)).get("/export/structures.zip?tag=set"))
    assert len([m for m in man if m["status"] == "ok"]) == 3
    assert calls == []                                   # no per-calc round trips


def test_staged_molecules_stay_out_of_a_public_export():
    s = Services()
    c = TestClient(create_app(s))
    tok = c.post("/auth/register", json={"accept_terms": True, "username": "alice",
                                         "password": "pw"}).json()["token"]
    ik = c.post("/molecules", json={"canonical_smiles": "O", "tags": ["set"]},
                headers={"Authorization": f"Bearer {tok}"}).json()["inchikey"]
    _calc(s, "c1", ik)
    _, man = _zip(c.get("/export/structures.zip?tag=set"))
    assert man == []
    _, mine = _zip(c.get("/export/structures.zip?tag=set&scope=mine",
                         headers={"Authorization": f"Bearer {tok}"}))
    assert [m["molecule"] for m in mine] == [ik]
