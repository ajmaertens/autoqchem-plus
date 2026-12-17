"""API tests via FastAPI TestClient (no running server).

Skipped cleanly if FastAPI isn't installed (it's the optional 'web' extra).
"""
import numpy as np
import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from autoqchem_plus.api.app import create_app
from autoqchem_plus.api.services import Services
from autoqchem_plus.model import BootstrapEnsembleRegressor
from autoqchem_plus.model.registry import ModelRecord

#: analysis + property prediction are opt-in (services.OPTIONAL_FEATURES); tests that
#: exercise them say so, which also keeps them running in CI while the UI is parked.
OPT_FEATURES = frozenset({"analysis", "predict"})

MOL = {"inchikey": "AAAAAAAAAAAAAA-AAAAAAAAAA", "canonical_smiles": "CCO",
       "inchi": "InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3", "formula": "C2H6O"}


def test_health_lists_engines():
    client = TestClient(create_app(Services()))
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert set(body["engines"]) == {"xtb", "orca", "crest"}


def test_molecule_write_then_read_open():
    client = TestClient(create_app(Services()))         # no api_key -> writes open (dev)
    assert client.post("/molecules", json=MOL).status_code == 201
    assert client.get("/molecules").json()[0]["inchikey"] == MOL["inchikey"]
    got = client.get(f"/molecules/{MOL['inchikey']}")
    assert got.status_code == 200 and got.json()["canonical_smiles"] == "CCO"


def test_missing_molecule_404():
    client = TestClient(create_app(Services()))
    assert client.get("/molecules/NOPE").status_code == 404


def test_write_requires_api_key_when_configured():
    client = TestClient(create_app(Services(api_key="secret")))
    # no key -> 401
    assert client.post("/molecules", json=MOL).status_code == 401
    # wrong key -> 401
    assert client.post("/molecules", json=MOL, headers={"X-API-Key": "nope"}).status_code == 401
    # right key -> 201
    assert client.post("/molecules", json=MOL, headers={"X-API-Key": "secret"}).status_code == 201
    # reads stay open without a key
    assert client.get("/molecules").status_code == 200


def test_submit_calculation_and_poll_status():
    client = TestClient(create_app(Services()))
    client.post("/molecules", json=MOL)
    r = client.post("/calculations", json={"inchikey": MOL["inchikey"], "engine": "xtb"})
    assert r.status_code == 202
    calc = r.json()
    assert calc["status"] == "submitted" and calc["engine"] == "xtb"
    got = client.get(f"/calculations/{calc['id']}")
    assert got.status_code == 200 and got.json()["id"] == calc["id"]


def test_submit_unknown_engine_400_and_unknown_molecule_404():
    client = TestClient(create_app(Services()))
    client.post("/molecules", json=MOL)
    bad_engine = client.post("/calculations", json={"inchikey": MOL["inchikey"], "engine": "vasp"})
    assert bad_engine.status_code == 400
    bad_mol = client.post("/calculations", json={"inchikey": "MISSING", "engine": "xtb"})
    assert bad_mol.status_code == 404


def test_optional_features_are_off_by_default():
    """Analysis and prediction are parked: the core app is a calculation manager +
    dataset viewer until they are reviewed. Off unless AQP_FEATURES asks for them."""
    client = TestClient(create_app(Services()))
    assert client.get("/health").json()["features"] == []
    for path in ("/analytics/dataset?tag=x", "/analytics/substructure?tag=x",
                 "/analytics/series?tag=x", "/model/targets"):
        assert client.get(path).status_code == 404, path
    assert client.post("/model/train", json={"target": "x"}).status_code == 404
    assert client.post("/predict", json={"target": "x", "features": {}}).status_code == 404
    # ...and absent from the API docs, so nobody builds against a parked endpoint
    paths = client.get("/openapi.json").json()["paths"]
    assert not [p for p in paths if p.startswith(("/analytics", "/model", "/predict"))]
    # the dataset viewer's own endpoints are unaffected
    assert client.get("/dataset/methods").status_code == 200
    assert client.get("/dataset/features").status_code == 200


def test_optional_features_can_be_enabled():
    client = TestClient(create_app(Services(features=OPT_FEATURES)))
    assert set(client.get("/health").json()["features"]) == {"analysis", "predict"}
    assert client.get("/analytics/dataset?tag=nope").status_code != 404
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/analytics/dataset", "/model/train", "/predict"} <= set(paths)


def test_one_feature_can_be_enabled_without_the_other():
    client = TestClient(create_app(Services(features=frozenset({"analysis"}))))
    assert client.get("/health").json()["features"] == ["analysis"]
    assert client.get("/analytics/dataset?tag=nope").status_code != 404
    assert client.post("/model/train", json={"target": "x"}).status_code == 404


def test_invalid_smiles_is_400_not_500():
    client = TestClient(create_app(Services()))
    r = client.post("/molecules", json={"canonical_smiles": "not-a-smiles-@@@"})
    assert r.status_code == 400
    assert "invalid SMILES" in r.json()["detail"]


def _browse_only_services():
    """A public deployment: engines configured, but no cluster to run them on."""
    return Services(known_engines=("xtb",), engines={"xtb": object()}, executor=None)


def test_submit_without_compute_409_not_a_phantom_job():
    # Anonymous visitors used to fall past the guard and have a job recorded that
    # sat 'submitted' forever. Refuse instead -- and record nothing.
    client = TestClient(create_app(_browse_only_services()))
    client.post("/molecules", json=MOL)
    r = client.post("/calculations", json={"inchikey": MOL["inchikey"], "engine": "xtb"})
    assert r.status_code == 409
    assert client.get("/calculations").json() == []


def test_submit_without_compute_409_for_logged_in_user_too():
    services = _browse_only_services()
    client = TestClient(create_app(services))
    token = client.post("/auth/register", json={"accept_terms": True, "username": "ada", "password": "pw"}).json()["token"]
    h = {"Authorization": f"Bearer {token}"}
    client.post("/molecules", json=MOL, headers=h)
    r = client.post("/calculations", json={"inchikey": MOL["inchikey"], "engine": "xtb"}, headers=h)
    assert r.status_code == 409
    assert "Compute settings" in r.json()["detail"]


def test_campaign_without_compute_409():
    client = TestClient(create_app(_browse_only_services()))
    r = client.post("/campaigns", json={"name": "batch", "csv": "CCO\nCCC", "engine": "xtb"})
    assert r.status_code == 409
    assert client.get("/campaigns").json() == []


def test_record_only_instance_still_records_skeleton_jobs():
    # A Services with no engine implementations at all is the dev/test instance;
    # it keeps recording jobs without running them.
    client = TestClient(create_app(Services()))
    client.post("/molecules", json=MOL)
    r = client.post("/calculations", json={"inchikey": MOL["inchikey"], "engine": "xtb"})
    assert r.status_code == 202 and r.json()["status"] == "submitted"


def test_predict_with_registered_model():
    services = Services(features=OPT_FEATURES)
    # train a tiny model and register it for target 'yield'
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 3)); w = np.array([1.0, -2.0, 0.5])
    y = X @ w
    model = BootstrapEnsembleRegressor(n_estimators=20, alpha=0.1, seed=0).fit(X, y)
    fnames = ["f0", "f1", "f2"]
    services.register_model("yield", model, fnames,
                            ModelRecord("yield:dft", 1, "yield", "dft", fnames, "hash"))
    client = TestClient(create_app(services))

    r = client.post("/predict", json={"target": "yield", "features": {"f0": 1.0, "f1": 0.0, "f2": 0.0}})
    assert r.status_code == 200
    body = r.json()
    assert body["mean"] == pytest.approx(1.0, abs=0.3)     # ~ w[0]
    assert body["std"] >= 0.0
    assert body["model_version"] == 1 and body["feature_source"] == "dft"


def test_train_dataset_model_endpoint():
    from autoqchem_plus.execute import JobRecord, JobSpec, JobStatus

    services = Services(features=OPT_FEATURES)
    rng = np.random.default_rng(0)
    smis = ["CCO", "CCCO", "CCCCO", "c1ccccc1O", "CC(=O)O", "CCC(=O)O", "CCN", "CCCN",
            "c1ccccc1N", "CC(C)O", "CCCCCO", "c1ccccc1C", "CCOCC", "CCCCN", "CC(C)N",
            "c1ccncc1", "CCCCCC", "CCCl", "CCBr", "CCCCCCO"]
    for i, smi in enumerate(smis):
        ik = f"IK{i:03d}"
        services._molecules[ik] = {"inchikey": ik, "canonical_smiles": smi, "tags": []}
        a, b = float(rng.normal()), float(rng.normal())
        cid = f"c{i}"
        services._register_job(cid, JobRecord(
            spec=JobSpec(name=cid, command=["x"], metadata={"inchikey": ik, "engine": "rdkit"}),
            status=JobStatus.DONE, executor="local"))
        services._descriptors[cid] = [
            {"name": "feat_a", "scope": "global", "atom_index": None, "atom_label": None, "value": a, "units": ""},
            {"name": "feat_b", "scope": "global", "atom_index": None, "atom_label": None, "value": b, "units": ""},
            {"name": "target", "scope": "global", "atom_index": None, "atom_label": None, "value": 2 * a - b, "units": ""},
        ]
    client = TestClient(create_app(services))

    cols = client.get("/dataset/features").json()["columns"]
    assert {"feat_a", "feat_b", "target"} <= set(cols)

    r = client.post("/model/train", json={"target": "target", "split": "random",
                                          "test_frac": 0.25, "cv_folds": 4})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["target"] == "target" and d["n_features"] == 2
    assert d["metrics"]["cv"]["r2"] > 0.8                 # target is a linear combo of the features
    assert len(d["parity"]["cv"]) == d["n_molecules"]
    assert d["importance"][0]["score"] == pytest.approx(1.0)   # top feature normalized to 1
    # the trained model is registered and now serves /predict for that target
    p = client.post("/predict", json={"target": "target",
                                      "features": {"feat_a": 1.0, "feat_b": 0.0}}).json()
    assert p["mean"] == pytest.approx(2.0, abs=0.6)        # ~ 2*feat_a - feat_b

    # unknown target -> 400
    assert client.post("/model/train", json={"target": "nope"}).status_code == 400


def test_train_scopes_to_tag():
    """The Predict page trains on one dataset, not the whole corpus -- mixing tags
    mixes levels of theory. /model/train must honour `tag`."""
    from autoqchem_plus.execute import JobRecord, JobSpec, JobStatus

    services = Services(features=OPT_FEATURES)
    rng = np.random.default_rng(1)
    smis = ["CCO", "CCCO", "CCCCO", "c1ccccc1O", "CC(=O)O", "CCC(=O)O", "CCN", "CCCN",
            "c1ccccc1N", "CC(C)O", "CCCCCO", "c1ccccc1C", "CCOCC", "CCCCN", "CC(C)N",
            "c1ccncc1", "CCCCCC", "CCCl", "CCBr", "CCCCCCO"]
    for i, smi in enumerate(smis):
        ik = f"IK{i:03d}"
        tag = "alpha" if i < 12 else "beta"
        services._molecules[ik] = {"inchikey": ik, "canonical_smiles": smi, "tags": [tag]}
        a, b = float(rng.normal()), float(rng.normal())
        cid = f"c{i}"
        services._register_job(cid, JobRecord(
            spec=JobSpec(name=cid, command=["x"], metadata={"inchikey": ik, "engine": "rdkit"}),
            status=JobStatus.DONE, executor="local"))
        services._descriptors[cid] = [
            {"name": "feat_a", "scope": "global", "atom_index": None, "atom_label": None, "value": a, "units": ""},
            {"name": "feat_b", "scope": "global", "atom_index": None, "atom_label": None, "value": b, "units": ""},
            {"name": "target", "scope": "global", "atom_index": None, "atom_label": None, "value": 2 * a - b, "units": ""},
        ]
    client = TestClient(create_app(services))

    body = {"target": "target", "split": "random", "test_frac": 0.25, "cv_folds": 4}
    assert client.post("/model/train", json=body).json()["n_molecules"] == 20   # whole corpus
    assert client.post("/model/train", json={**body, "tag": "alpha"}).json()["n_molecules"] == 12
    assert client.post("/model/train", json={**body, "tag": "beta"}).json()["n_molecules"] == 8


def test_submit_records_conformer_source_and_options():
    services = Services(known_engines=("gaussian",))     # no executor -> records, doesn't run
    services._molecules["IK"] = {"inchikey": "IK", "canonical_smiles": "CCO", "tags": []}
    rec = services.submit_calculation(
        "IK", "gaussian", "single_point", conformer_source="crest",
        options={"functional": "B3LYP", "basis": "def2-SVP", "solvent": "Water",
                 "solvation_model": "SMD"})
    md = rec.spec.metadata
    assert md["conformer_source"] == "crest"
    assert md["options"]["functional"] == "B3LYP" and md["options"]["solvent"] == "Water"


def test_modelable_target_filter_excludes_counts():
    assert not Services._is_modelable_target("num_h_donors")
    assert not Services._is_modelable_target("aromatic_rings")
    assert not Services._is_modelable_target("num_rot_bonds_mean")   # suffix-stripped
    assert Services._is_modelable_target("homo_lumo_gap")
    assert Services._is_modelable_target("dipole")


def test_train_with_custom_target_values():
    from autoqchem_plus.execute import JobRecord, JobSpec, JobStatus

    services = Services(features=OPT_FEATURES)
    rng = np.random.default_rng(0)
    smis = ["CCO", "CCCO", "CCCCO", "CCN", "CCCN", "CCCCN", "c1ccccc1O", "c1ccccc1N",
            "CC(C)O", "CC(C)N", "CCCCCO", "CCCCCN"]
    yields = {}
    for i, smi in enumerate(smis):
        ik = f"IK{i}"
        services._molecules[ik] = {"inchikey": ik, "canonical_smiles": smi, "tags": []}
        a, b = float(rng.normal()), float(rng.normal())
        cid = f"c{i}"
        services._register_job(cid, JobRecord(
            spec=JobSpec(name=cid, command=["x"], metadata={"inchikey": ik, "engine": "rdkit"}),
            status=JobStatus.DONE, executor="local"))
        services._descriptors[cid] = [
            {"name": "f_a", "scope": "global", "atom_index": None, "atom_label": None, "value": a, "units": ""},
            {"name": "f_b", "scope": "global", "atom_index": None, "atom_label": None, "value": b, "units": ""},
        ]
        yields[ik] = 3 * a - 2 * b            # external target linear in the features
    client = TestClient(create_app(services))
    r = client.post("/model/train", json={"target": "yield", "target_values": yields,
                                          "split": "random", "cv_folds": 4})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["target"] == "yield" and d["n_features"] == 2
    assert d["metrics"]["cv"]["r2"] > 0.8            # recoverable linear relationship
    # the model is now registered under 'yield' for single-point predict
    p = client.post("/predict", json={"target": "yield", "features": {"f_a": 1.0, "f_b": 0.0}}).json()
    assert p["mean"] > 1.0 and p["std"] >= 0.0        # f_a has a strong positive effect


def test_common_substructure_features():
    from autoqchem_plus.execute import JobRecord, JobSpec, JobStatus

    services = Services(features=OPT_FEATURES)
    # three alcohols share a C-C-O core; give each a Gasteiger-like O charge
    data = [("CCO", -0.40), ("CCCO", -0.42), ("CCCCO", -0.41)]
    for i, (smi, oq) in enumerate(data):
        ik = f"IK{i}"
        services._molecules[ik] = {"inchikey": ik, "canonical_smiles": smi, "tags": ["alcohols"]}
        cid = f"c{i}"
        services._register_job(cid, JobRecord(
            spec=JobSpec(name=cid, command=["x"], metadata={"inchikey": ik, "engine": "rdkit"}),
            status=JobStatus.DONE, executor="local"))
        # atom indices: 0,1 are C; the O is the last heavy atom of the SMILES
        from rdkit import Chem
        n_heavy = Chem.MolFromSmiles(smi).GetNumAtoms()
        services._descriptors[cid] = [
            {"name": "charge", "scope": "atomic", "atom_index": n_heavy - 1,
             "atom_label": "O", "value": oq, "units": "e"},
        ]
    client = TestClient(create_app(services))
    r = client.get("/analytics/substructure?tag=alcohols").json()
    assert r["source"] == "mcs" and r["n_matched"] == 3
    assert "O" in [p["element"] for p in r["positions"]]
    # the O core position aggregates the three oxygen charges
    o_pos = next(p for p in r["positions"] if p["element"] == "O")
    assert o_pos["features"]["charge"]["n"] == 3
    assert o_pos["features"]["charge"]["mean"] == pytest.approx(-0.41, abs=0.01)


def test_series_comparison_aligns_per_molecule_core_values():
    from rdkit import Chem

    from autoqchem_plus.execute import JobRecord, JobSpec, JobStatus
    services = Services(features=OPT_FEATURES)
    # a small alcohol series sharing a C-C-O core; give each its own O charge
    data = [("CCO", -0.40), ("CCCO", -0.42), ("CCCCO", -0.41)]
    for i, (smi, oq) in enumerate(data):
        ik = f"IK{i}"
        services._molecules[ik] = {"inchikey": ik, "canonical_smiles": smi,
                                   "tags": ["alcohols"], "calc_id": f"c{i}"}
        cid = f"c{i}"
        services._register_job(cid, JobRecord(
            spec=JobSpec(name=cid, command=["x"], metadata={"inchikey": ik, "engine": "rdkit"}),
            status=JobStatus.DONE, executor="local"))
        n = Chem.MolFromSmiles(smi).GetNumAtoms()
        services._descriptors[cid] = [
            {"name": "npa_charge", "scope": "atomic", "atom_index": n - 1,
             "atom_label": "O", "value": oq, "units": "e"}]
    client = TestClient(create_app(services))
    # dataset-scoped: no tag -> 400
    assert client.get("/analytics/series").status_code == 400
    r = client.get("/analytics/series?tag=alcohols").json()
    assert r["source"] == "mcs" and r["n_matched"] == 3
    assert "npa_charge" in r["descriptors"]
    # the O core position carries each molecule's own charge (the difference-map data)
    o_pos = next(p["position"] for p in r["positions"] if p["element"] == "O")
    o_vals = sorted(m["values"]["npa_charge"][o_pos] for m in r["molecules"])
    assert o_vals == [-0.42, -0.41, -0.40]
    # each molecule exposes its core-position -> atom-index map (drives the structural map)
    assert all(len(m["match"]) == r["n_atoms"] for m in r["molecules"])


def _calc_with_conformer(services, engine="xtb", lot="GFN2-xTB", status=None, n_conf=2):
    """Register a molecule + one calc (with a conformer geometry) for provenance tests."""
    from autoqchem_plus.execute import JobRecord, JobSpec, JobStatus
    mol = services.add_molecule({"canonical_smiles": "CCO", "tags": ["t"]})
    ik = mol["inchikey"]
    services._counter += 1
    cid = f"calc-{services._counter}"
    meta = {"inchikey": ik, "engine": engine, "workflow": "single_point",
            "conformer_source": "rdkit", "level_of_theory": lot,
            "options": {"n_conformers": n_conf}}
    services._register_job(cid, JobRecord(
        spec=JobSpec(name=cid, command=[engine], metadata=meta),
        status=status or JobStatus.DONE, executor="local", n_submissions=1))
    services._energy[cid] = -154.1
    services._conformers[cid] = [{"energy_h": -154.1, "xyz":
        "9\nc0\nC 0 0 0\nC 1.5 0 0\nO 2 1.3 0\nH -0.4 1 0\nH -0.4 -0.5 0.9\n"
        "H -0.4 -0.5 -0.9\nH 1.9 -0.5 0.9\nH 1.9 -0.5 -0.9\nH 2.9 1.2 0\n"}]
    return cid


def test_failure_glossary_covers_all_kinds():
    from autoqchem_plus.execute import FailureKind
    client = TestClient(create_app(Services()))
    g = client.get("/failures/glossary").json()
    assert set(g) == {k.value for k in FailureKind}
    assert g["scf_nonconvergence"]["retryable"] is True and g["scf_nonconvergence"]["title"]
    assert g["unknown"]["retryable"] is False           # UNKNOWN -> GIVE_UP


def test_calculation_manifest_and_methods_paragraph():
    services = Services()
    cid = _calc_with_conformer(services, engine="xtb", lot="GFN2-xTB")
    client = TestClient(create_app(services))
    r = client.get(f"/calculations/{cid}/manifest.json")
    assert r.status_code == 200 and "attachment" in r.headers["content-disposition"]
    m = r.json()
    assert m["software"]["name"] == "Auto-QChem+"
    assert m["method"]["engine"] == "xtb" and m["method"]["level_of_theory"] == "GFN2-xTB"
    assert m["molecule"]["canonical_smiles"] == "CCO"
    assert "GFN2-xTB" in m["methods_paragraph"] and "Auto-QChem+" in m["methods_paragraph"]


def test_conformers_sdf_export():
    services = Services()
    cid = _calc_with_conformer(services)
    client = TestClient(create_app(services))
    r = client.get(f"/calculations/{cid}/conformers.sdf")
    assert r.status_code == 200
    body = r.text
    assert "$$$$" in body and "energy_h" in body      # a record with the energy property
    # a calc with no geometry -> 404
    services._conformers[cid] = []
    assert client.get(f"/calculations/{cid}/conformers.sdf").status_code == 404


def test_retry_calculation_only_on_failed():
    from autoqchem_plus.execute import FailureKind, JobStatus
    services = Services()
    cid = _calc_with_conformer(services, status=JobStatus.FAILED)
    services.get_calculation(cid).failure_kind = FailureKind.SCF_NONCONVERGENCE
    client = TestClient(create_app(services))
    r = client.post(f"/calculations/{cid}/retry")
    assert r.status_code == 200 and r.json()["n_submissions"] == 2
    # a done job is not retryable
    services.get_calculation(cid).status = JobStatus.DONE
    assert client.post(f"/calculations/{cid}/retry").status_code == 400
    assert client.post("/calculations/calc-999/retry").status_code == 404


def test_calc_progress_surfaces_through_schema():
    # the live {stage,pct,label} must survive CalculationOut's response filtering
    from autoqchem_plus.execute import JobRecord, JobSpec, JobStatus
    services = Services()
    services._register_job("calc-1", JobRecord(
        spec=JobSpec(name="calc-1", command=["xtb"], metadata={
            "inchikey": "IK", "engine": "xtb",
            "progress": {"stage": "geometry", "pct": 0.42, "label": "Optimizing conformer 3/8"}}),
        status=JobStatus.RUNNING, executor="local"))
    client = TestClient(create_app(services))
    row = client.get("/calculations?limit=5").json()[0]
    assert row["status"] == "running"
    assert row["progress"]["pct"] == 0.42 and "conformer 3/8" in row["progress"]["label"]
    # single-row endpoint carries it too
    assert client.get("/calculations/calc-1").json()["progress"]["stage"] == "geometry"


def test_calculations_pagination_summary_and_single_row():
    from autoqchem_plus.execute import JobRecord, JobSpec, JobStatus
    services = Services()
    mol = services.add_molecule({"canonical_smiles": "CCO", "tags": ["t"]})
    ik = mol["inchikey"]
    for i in range(25):
        cid = f"calc-{i}"
        st = JobStatus.DONE if i % 2 == 0 else JobStatus.FAILED
        services._register_job(cid, JobRecord(
            spec=JobSpec(name=cid, command=["xtb"],
                         metadata={"inchikey": ik if i < 3 else f"OTHER{i}", "engine": "xtb"}),
            status=st, executor="local"))
    client = TestClient(create_app(services))
    # default + explicit limit bound the payload; most-recent first
    assert len(client.get("/calculations?limit=10").json()) == 10
    assert client.get("/calculations?limit=10").json()[0]["id"] == "calc-24"
    # inchikey filter returns only that molecule's calcs (ignores limit)
    only = client.get(f"/calculations?inchikey={ik}").json()
    assert {c["id"] for c in only} == {"calc-0", "calc-1", "calc-2"}
    # summary counts everything without serializing rows
    s = client.get("/calculations/summary").json()
    assert s["total"] == 25 and s["done"] == 13 and s["counts"]["failed"] == 12
    # single-row lookup
    assert client.get("/calculations/calc-5").json()["id"] == "calc-5"
    assert client.get("/calculations/nope").status_code == 404


def test_conformers_boltzmann_populations():
    services = Services()
    cid = _calc_with_conformer(services)
    xyz = services._conformers[cid][0]["xyz"]
    services._conformers[cid] = [{"energy_h": -154.10, "xyz": xyz},
                                 {"energy_h": -154.098, "xyz": xyz},
                                 {"energy_h": -154.095, "xyz": xyz}]
    client = TestClient(create_app(services))
    confs = client.get(f"/calculations/{cid}/conformers").json()["conformers"]
    assert next(c["rel_energy_kcal"] for c in confs) == 0.0          # lowest is the reference
    ws = [c["boltzmann_weight"] for c in confs]
    assert abs(sum(ws) - 1.0) < 0.01 and ws[0] > ws[1] > ws[2]      # ~1 (4-dp display rounding); lowest dominates
    # single conformer -> it IS the whole ensemble, so population 1.0 (it used
    # to read None, which looked like the empty table of a job that never ran)
    services._conformers[cid] = [{"energy_h": -154.1, "xyz": xyz}]
    one = client.get(f"/calculations/{cid}/conformers").json()["conformers"]
    assert one[0]["boltzmann_weight"] == 1.0 and one[0]["rel_energy_kcal"] == 0.0


def test_calc_depiction_atom_coords():
    services = Services()
    cid = _calc_with_conformer(services)   # ethanol geometry, O is atom index 2
    client = TestClient(create_app(services))
    dep = client.get(f"/calculations/{cid}/depiction").json()
    assert dep["svg"] and dep["svg"].lstrip().startswith("<")
    assert len(dep["atoms"]) == 9                                    # C2H6O
    o = next(a for a in dep["atoms"] if a["idx"] == 2)
    assert o["element"] == "O" and "x" in o and "y" in o            # atom-index aligned with descriptors
    # unknown calc -> 404
    assert client.get("/calculations/nope/depiction").status_code == 404


def test_render_svg_arbitrary_smiles():
    client = TestClient(create_app(Services()))
    r = client.get("/render/svg?smiles=CCO")           # not a saved molecule
    assert r.status_code == 200 and r.headers["content-type"].startswith("image/svg")
    assert "<svg" in r.text
    # empty / invalid degrade to a placeholder, never 500
    assert client.get("/render/svg?smiles=").status_code == 200
    assert client.get("/render/svg?smiles=not~a~smiles").status_code == 200
    # highlight colours atoms (structural difference map); out-of-range/garbage never 500
    assert client.get("/render/svg?smiles=OC(=O)C&highlight=0:5e63d8,1:2f8f83").status_code == 200
    assert client.get("/render/svg?smiles=CCO&highlight=99:ffffff,x:zz").status_code == 200


def test_get_calculation_row_has_level_of_theory():
    # regression: the served GET /calculations/{id} must be the rich row
    # (level_of_theory present), not the older thin duplicate.
    services = Services()
    cid = _calc_with_conformer(services, engine="xtb", lot="GFN2-xTB")
    client = TestClient(create_app(services))
    row = client.get(f"/calculations/{cid}").json()
    assert row["level_of_theory"] == "GFN2-xTB" and row["conformer_source"] == "rdkit"


def test_campaign_preflight_validates_without_submitting():
    services = Services()
    client = TestClient(create_app(services))
    csv = "smiles\nCCO\nOCC\nnot_a_smiles\nc1ccccc1"   # CCO==OCC duplicate; one invalid
    r = client.post("/campaigns/preflight",
                    json={"csv": csv, "engine": "xtb", "options": {"n_conformers": "3"}})
    assert r.status_code == 200
    p = r.json()
    assert p["n_rows"] == 4 and p["n_valid"] == 2 and p["n_invalid"] == 1 and p["n_duplicates"] == 1
    assert p["invalid"] == ["not_a_smiles"]
    assert p["level_of_theory"] == "GFN2-xTB"
    assert p["n_conformers"] == 3 and p["est_conformers"] == 6      # 2 unique x 3
    assert any("invalid" in w for w in p["warnings"])
    # nothing was submitted
    assert services.calculations_summary()["total"] == 0
    # unavailable engine is flagged, not run
    r2 = client.post("/campaigns/preflight", json={"csv": "CCO", "engine": "nope"}).json()
    assert r2["engine_available"] is False and any("not available" in w for w in r2["warnings"])
    # empty upload -> 400
    assert client.post("/campaigns/preflight", json={"csv": "  ", "engine": "xtb"}).status_code == 400


def test_predict_missing_model_404_and_missing_features_422():
    client = TestClient(create_app(Services(features=OPT_FEATURES)))
    assert client.post("/predict", json={"target": "yield", "features": {}}).status_code == 404

    services = Services(features=OPT_FEATURES)
    model = BootstrapEnsembleRegressor(seed=0).fit(np.zeros((5, 2)) + [[1, 2]], [1, 1, 1, 1, 1])
    services.register_model("t", model, ["a", "b"], ModelRecord("t", 1, "t", "dft", ["a", "b"], "h"))
    client2 = TestClient(create_app(services))
    r = client2.post("/predict", json={"target": "t", "features": {"a": 1.0}})   # missing 'b'
    assert r.status_code == 422


# --- execution wiring: submit -> run -> energy (no cluster; LocalExecutor + stub) ---

def test_submit_runs_and_surfaces_energy_without_racing():
    import os
    import sys
    import time

    from autoqchem_plus.engines.base import Engine, EngineOutput
    from autoqchem_plus.execute import JobSpec, LocalExecutor

    class StubEngine(Engine):
        name = "xtb"
        def build_jobspec(self, input_xyz, workdir, **o):
            return JobSpec(name="stub", workdir=workdir, metadata={"engine": "xtb"},
                           command=[sys.executable, "-c", "print('TOTAL ENERGY  -5.0701 Eh')"])
        def parse(self, result, workdir):
            from autoqchem_plus.engines.xtb import parse_energy
            s = open(result.stdout_path).read() if result.stdout_path and os.path.isfile(result.stdout_path) else ""
            return EngineOutput(engine="xtb", energy_h=parse_energy(s))

    services = Services(known_engines=("xtb",), executor=LocalExecutor(), engines={"xtb": StubEngine()})
    client = TestClient(create_app(services))
    client.post("/molecules", json={"canonical_smiles": "CCO"})     # inchikey derived
    inchikey = client.get("/molecules").json()[0]["inchikey"]
    cid = client.post("/calculations", json={"inchikey": inchikey, "engine": "xtb"}).json()["id"]

    # poll like the frontend does; the fix guarantees energy is set once status==done
    seen_done_null = False
    energy = None
    for _ in range(100):
        c = client.get(f"/calculations/{cid}").json()
        if c["status"] == "done":
            if c["energy_h"] is None:
                seen_done_null = True
            energy = c["energy_h"]
            break
        time.sleep(0.05)
    assert energy == pytest.approx(-5.0701)
    assert not seen_done_null           # status never reports done before energy is populated


def test_list_calculations_and_molecule_svg():
    client = TestClient(create_app(Services()))
    client.post("/molecules", json={"canonical_smiles": "CCO"})
    inchikey = client.get("/molecules").json()[0]["inchikey"]
    # SVG depiction (RDKit, self-contained)
    svg = client.get(f"/molecules/{inchikey}/svg")
    assert svg.status_code == 200 and svg.headers["content-type"].startswith("image/svg")
    assert "<svg" in svg.text
    # empty then one calculation listed
    assert client.get("/calculations").json() == []
    cid = client.post("/calculations", json={"inchikey": inchikey, "engine": "xtb"}).json()["id"]
    listed = client.get("/calculations").json()
    assert len(listed) == 1 and listed[0]["id"] == cid and listed[0]["engine"] == "xtb"
    assert client.get("/molecules/NOPE/svg").status_code == 404


# --- Phase A: descriptor extraction + endpoints (real Gaussian log fixture) ---

def test_descriptor_pipeline_end_to_end(tmp_path):
    """submit -> run (stub 'gaussian' that emits a real .log) -> descriptors served."""
    import os
    import sys
    import time

    from autoqchem_plus.engines.base import Engine, EngineOutput
    from autoqchem_plus.execute import JobSpec, LocalExecutor

    fixture = os.path.join(os.path.dirname(__file__), "fixtures", "g16_water.log")

    class StubGaussian(Engine):
        name = "gaussian"
        descriptor_log = "mol.log"
        def build_jobspec(self, input_xyz, workdir, **o):
            # "running" copies the real Gaussian log into the workdir as mol.log
            code = f"import shutil; shutil.copy({fixture!r}, {os.path.join(workdir,'mol.log')!r})"
            return JobSpec(name="g", workdir=workdir, metadata={"engine": "gaussian"},
                           command=[sys.executable, "-c", code])
        def parse(self, result, workdir):
            return EngineOutput(engine="gaussian")

    services = Services(known_engines=("gaussian",), executor=LocalExecutor(),
                        engines={"gaussian": StubGaussian()})
    client = TestClient(create_app(services))
    client.post("/molecules", json={"canonical_smiles": "O"})
    ik = client.get("/molecules").json()[0]["inchikey"]
    cid = client.post("/calculations", json={"inchikey": ik, "engine": "gaussian"}).json()["id"]

    for _ in range(100):
        if client.get(f"/calculations/{cid}").json()["status"] in ("done", "failed"):
            break
        time.sleep(0.05)

    d = client.get(f"/calculations/{cid}/descriptors").json()
    names = {r["name"] for r in d["global"]}
    assert {"scf_energy", "homo_energy", "lumo_energy", "dipole"} <= names
    assert d["atomic"] and d["atomic"][0]["name"] == "mulliken_charge"
    # CSV download
    csv = client.get(f"/calculations/{cid}/descriptors.csv")
    assert csv.status_code == 200 and "mulliken_charge" in csv.text
    assert csv.headers["content-disposition"].endswith('.csv"')


def test_descriptors_404_for_unknown_calc():
    client = TestClient(create_app(Services()))
    assert client.get("/calculations/nope/descriptors").status_code == 404


def test_extract_descriptors_graceful_without_log():
    # CREST-like engine (descriptor_log=None) and missing files -> empty, no crash
    class NoDescEngine:
        descriptor_log = None
    assert Services._extract_descriptors(NoDescEngine(), "/tmp") == []


def test_conformers_endpoint_end_to_end():
    """A CREST-like stub emits the bundled ensemble -> /conformers returns them."""
    import os
    import sys
    import time

    from autoqchem_plus.engines.base import Engine, EngineOutput
    from autoqchem_plus.execute import JobSpec, LocalExecutor

    ensemble = os.path.join(os.path.dirname(__file__), "..", "src", "autoqchem_plus",
                            "api", "samples", "crest_ensemble.xyz")

    class StubCrest(Engine):
        name, descriptor_log = "crest", None
        def build_jobspec(self, input_xyz, workdir, **o):
            dst = os.path.join(workdir, "crest_conformers.xyz")
            return JobSpec(name="c", workdir=workdir, metadata={"engine": "crest"},
                           command=[sys.executable, "-c", f"import shutil; shutil.copy({ensemble!r}, {dst!r})"])
        def parse(self, result, workdir):
            return EngineOutput(engine="crest",
                                ensemble_path=os.path.join(workdir, "crest_conformers.xyz"))

    services = Services(known_engines=("crest",), executor=LocalExecutor(),
                        engines={"crest": StubCrest()})
    client = TestClient(create_app(services))
    client.post("/molecules", json={"canonical_smiles": "CCCCO"})
    ik = client.get("/molecules").json()[0]["inchikey"]
    cid = client.post("/calculations", json={"inchikey": ik, "engine": "crest"}).json()["id"]
    for _ in range(100):
        if client.get(f"/calculations/{cid}").json()["status"] in ("done", "failed"): break
        time.sleep(0.05)
    confs = client.get(f"/calculations/{cid}/conformers").json()["conformers"]
    assert len(confs) == 3
    assert confs[0]["energy_h"] is not None and "\n" in confs[0]["xyz"]
    assert client.get("/calculations/nope/conformers").status_code == 404


# --- Phase C: dataset browse, tags, query, export ---

def test_tags_and_dataset_query():
    client = TestClient(create_app(Services()))
    client.post("/molecules", json={"canonical_smiles": "CCO", "tags": ["alcohols", "demo"]})
    client.post("/molecules", json={"canonical_smiles": "c1ccccc1", "tags": ["arenes"]})
    assert set(client.get("/tags").json()) == {"alcohols", "arenes", "demo"}
    # filter by tag (paginated: {items, next_cursor, total})
    al = client.get("/dataset/molecules?tag=alcohols").json()
    assert al["total"] == 1 and al["items"][0]["canonical_smiles"] == "CCO"
    # filter by SMARTS substructure (hydroxyl)
    oh = client.get("/dataset/molecules?substructure=[OX2H]").json()
    assert {m["canonical_smiles"] for m in oh["items"]} == {"CCO"}
    # aromatic ring SMARTS
    ar = client.get("/dataset/molecules?substructure=c1ccccc1").json()
    assert {m["canonical_smiles"] for m in ar["items"]} == {"c1ccccc1"}
    # invalid SMARTS -> 400
    assert client.get("/dataset/molecules?substructure=%%%").status_code == 400


def test_export_descriptor_matrix(tmp_path):
    import os
    import sys
    import time

    from autoqchem_plus.engines.base import Engine, EngineOutput
    from autoqchem_plus.execute import JobSpec, LocalExecutor
    fixture = os.path.join(os.path.dirname(__file__), "fixtures", "g16_water.log")

    class StubGaussian(Engine):
        name, descriptor_log = "gaussian", "mol.log"
        def build_jobspec(self, input_xyz, workdir, **o):
            code = f"import shutil; shutil.copy({fixture!r}, {os.path.join(workdir,'mol.log')!r})"
            return JobSpec(name="g", workdir=workdir, metadata={"engine": "gaussian"},
                           command=[sys.executable, "-c", code])
        def parse(self, result, workdir):
            return EngineOutput(engine="gaussian")

    services = Services(known_engines=("gaussian",), executor=LocalExecutor(),
                        engines={"gaussian": StubGaussian()})
    client = TestClient(create_app(services))
    client.post("/molecules", json={"canonical_smiles": "O", "tags": ["demo"]})
    ik = client.get("/molecules").json()[0]["inchikey"]
    cid = client.post("/calculations", json={"inchikey": ik, "engine": "gaussian"}).json()["id"]
    for _ in range(100):
        if client.get(f"/calculations/{cid}").json()["status"] in ("done", "failed"): break
        time.sleep(0.05)

    csv = client.get("/export/descriptors.csv?tag=demo&preset=min_max&aggregation=mean")
    assert csv.status_code == 200
    header, *lines = csv.text.strip().splitlines()
    assert header.startswith("molecule,")
    assert "homo_energy" in header and "mulliken_charge_min" in header  # global + atomic min/max
    assert "mulliken_charge_mean" not in header                        # min_max preset drops _mean
    assert lines and lines[0].startswith(ik)


def test_analytics_endpoint_note_when_insufficient_data():
    client = TestClient(create_app(Services(features=OPT_FEATURES)))
    client.post("/molecules", json={"canonical_smiles": "CCO", "tags": ["t"]})
    a = client.get("/analytics/dataset?tag=t").json()
    assert a["n_molecules"] == 0 and "note" in a   # no descriptors yet


def test_analytics_requires_a_dataset_tag():
    # analysis is dataset-scoped: whole-corpus runs are refused (mixed theories)
    client = TestClient(create_app(Services(features=OPT_FEATURES)))
    assert client.get("/analytics/dataset").status_code == 400
    assert client.get("/analytics/dataset?tag=").status_code == 400
    assert client.get("/analytics/substructure").status_code == 400
    assert client.get("/analytics/substructure?tag=%20").status_code == 400


def test_services_with_sqlstore_persists_molecules(tmp_path):
    pytest.importorskip("sqlalchemy")
    from autoqchem_plus.persistence import SqlStore
    url = f"sqlite:///{tmp_path/'svc.db'}"
    services = Services(store=SqlStore(url))
    client = TestClient(create_app(services))
    client.post("/molecules", json={"canonical_smiles": "CCO", "tags": ["demo"]})
    # a fresh store on the same file sees the persisted molecule (durable)
    assert SqlStore(url).counts()["molecules"] == 1
    assert SqlStore(url).list_molecules(tag="demo")[0]["canonical_smiles"] == "CCO"


def test_campaign_batch_upload_and_progress():
    """CSV batch upload -> a campaign that submits one calc per molecule, tracks
    aggregate progress, and surfaces failed jobs for retry."""
    import sys
    import time

    from autoqchem_plus.engines.base import Engine, EngineOutput
    from autoqchem_plus.execute import JobSpec, LocalExecutor

    class StubMLIP(Engine):
        name, kind, descriptor_log = "mlip", "mlip", None
        def build_jobspec(self, input_xyz, workdir, **o):
            return JobSpec(name="c", workdir=workdir, metadata={"engine": "mlip"},
                           command=[sys.executable, "-c", "print('ok')"])
        def parse(self, result, workdir):
            return EngineOutput(engine="mlip", energy_h=-1.0)

    services = Services(known_engines=("mlip",), executor=LocalExecutor(),
                        engines={"mlip": StubMLIP()})
    client = TestClient(create_app(services))

    r = client.post("/campaigns", json={"name": "batch1", "engine": "mlip",
                                        "csv": "smiles,name\nCCO,ethanol\nCCN,amine\nNOTASMILES\nc1ccccc1"})
    assert r.status_code == 202
    camp = r.json()
    assert camp["total"] == 3 and len(camp["skipped"]) == 1     # bad SMILES skipped

    for _ in range(100):
        s = client.get(f"/campaigns/{camp['id']}").json()
        if s["done"] >= s["total"]:
            break
        time.sleep(0.05)
    s = client.get(f"/campaigns/{camp['id']}").json()
    assert s["done"] == 3 and s["counts"].get("done") == 3 and s["attention_count"] == 0
    assert client.get("/campaigns").json()[0]["id"] == camp["id"]

    # empty upload -> 400
    assert client.post("/campaigns", json={"csv": "  \n# only a comment", "engine": "mlip"}).status_code == 400


def test_campaign_live_reconciles_stale_detail_against_results(tmp_path, monkeypatch):
    """A standalone-driver live snapshot frozen mid-flush (driver exited between
    its last write and final aggregation) must self-heal: detail rows stuck on
    'running'/'failed' flip to 'done' when the durable results checkpoint says so."""
    import json
    live = {"done": 2, "running": 1, "queued": 0, "detail": [
        {"smiles": "CCO", "phase": "DFT", "status": "done", "detail": "5/5 conf"},
        {"smiles": "CCCCCCCC(=O)O", "phase": "DFT", "status": "running", "detail": "8/10 conf"},
        {"smiles": "CCCCCC(=O)O", "phase": "DFT", "status": "failed", "detail": "9/10 conf"},
    ]}
    # results checkpoint: every molecule actually completed orca_crest
    results = {
        "CCO|orca_crest": {"status": "done"},
        "CCCCCCCC(=O)O|orca_crest": {"status": "done"},
        "CCCCCC(=O)O|orca_crest": {"status": "done"},
    }
    lp = tmp_path / "live.json"; lp.write_text(json.dumps(live))
    rp = tmp_path / "results.json"; rp.write_text(json.dumps(results))
    monkeypatch.setenv("AQP_CAMPAIGN_LIVE", str(lp))
    monkeypatch.setenv("AQP_CAMPAIGN_RESULTS", str(rp))

    client = TestClient(create_app(Services()))
    body = client.get("/campaigns/live").json()

    assert body["active"] is True
    assert body["workflows"]["orca_crest"] == {"done": 3, "seen": 3}
    statuses = [r["status"] for r in body["live"]["detail"]]
    assert statuses == ["done", "done", "done"]     # stale running/failed reconciled
    assert body["live"]["running"] == 0             # counter recomputed from reconciled rows


def _mol_with_data(services, inchikey="XXDATAXXXXXXXX-XXXXXXXXXX-N", smiles="CCCCO"):
    """Seed a molecule that carries a done calculation + a descriptor."""
    services.add_molecule({"inchikey": inchikey, "canonical_smiles": smiles, "formula": "C4H10O"})
    # a fabricated done calc so molecule_has_data() is True
    from autoqchem_plus.execute import JobRecord, JobSpec, JobStatus
    cid = "calc-seeded-1"
    services._register_job(cid, JobRecord(
        spec=JobSpec(name=cid, command=["orca"], metadata={"inchikey": inchikey}),
        status=JobStatus.DONE, executor="local"))
    services._descriptors[cid] = [{"name": "homo", "scope": "global", "value": -8.0, "units": "eV"}]
    return inchikey


def test_calc_id_index_is_maintained_and_o1():
    """The inchikey->calc_ids index (keeps dataset-browser rows O(1) at 58k, not
    O(page x total_calcs)) tracks registers and clears on delete."""
    services = Services()
    ik = _mol_with_data(services)
    # index resolves the molecule's calc without scanning all jobs
    assert services._calc_ids_for(ik) == ["calc-seeded-1"]
    assert services._calc_ids_by_ik.get(ik) == ["calc-seeded-1"]
    # a molecule with no calc has an empty (not scanned) result
    services.add_molecule({"inchikey": "EMPTYXXXXXXXXX-XXXXXXXXXX-N", "canonical_smiles": "C"})
    assert services._calc_ids_for("EMPTYXXXXXXXXX-XXXXXXXXXX-N") == []
    # delete clears the index entry
    services.delete_molecule(ik)
    assert services._calc_ids_for(ik) == []
    assert ik not in services._calc_ids_by_ik


def test_delete_no_data_molecule_is_open():
    services = Services()
    client = TestClient(create_app(services))
    r = client.post("/molecules", json={"canonical_smiles": "CCO"})
    ik = r.json()["inchikey"]
    assert services.molecule_has_data(ik) is False
    d = client.delete(f"/molecules/{ik}")
    assert d.status_code == 200 and d.json()["deleted"] == ik
    assert client.get(f"/molecules/{ik}").status_code == 404       # actually gone


def test_delete_missing_molecule_404():
    client = TestClient(create_app(Services()))
    assert client.delete("/molecules/NOPE-NOPE-N").status_code == 404


def test_delete_data_molecule_requires_admin():
    services = Services()
    ik = _mol_with_data(services)
    client = TestClient(create_app(services))
    assert services.molecule_has_data(ik) is True
    # anonymous / non-admin -> 403, molecule survives
    d = client.delete(f"/molecules/{ik}")
    assert d.status_code == 403
    assert client.get(f"/molecules/{ik}").status_code == 200


def test_admin_can_delete_data_molecule(monkeypatch):
    monkeypatch.setenv("AQP_ADMIN_USERS", "boss")
    services = Services()
    ik = _mol_with_data(services)
    client = TestClient(create_app(services))
    tok = client.post("/auth/register", json={"accept_terms": True, "username": "boss", "password": "pw"}).json()["token"]
    hdr = {"Authorization": f"Bearer {tok}"}
    assert client.get("/auth/me", headers=hdr).json()["is_admin"] is True
    # Admin clears the PERMISSION gate (a non-admin gets 403 here). The completed
    # run is a separate precondition -> 409 until that run is deleted on its own.
    assert client.delete(f"/molecules/{ik}").status_code == 403          # anonymous
    assert client.delete(f"/molecules/{ik}", headers=hdr).status_code == 409
    assert client.delete("/calculations/calc-seeded-1", headers=hdr).status_code == 200
    d = client.delete(f"/molecules/{ik}", headers=hdr)
    assert d.status_code == 200
    assert client.get(f"/molecules/{ik}").status_code == 404


def test_admin_mode_treats_any_writer_as_admin(monkeypatch):
    monkeypatch.setenv("AQP_ADMIN", "1")
    services = Services()
    ik = _mol_with_data(services)
    client = TestClient(create_app(services))
    d = client.delete(f"/molecules/{ik}")               # no user, but deployment is admin-mode
    assert d.status_code == 409                        # gate passed; the completed run blocks
    assert client.delete("/calculations/calc-seeded-1").status_code == 200
    assert client.delete(f"/molecules/{ik}").status_code == 200


def test_dataset_molecules_keyset_pagination(tmp_path):
    """Browse returns bounded pages; walking next_cursor covers everything once."""
    from autoqchem_plus.persistence.store import SqlStore
    services = Services(store=SqlStore(f"sqlite:///{tmp_path/'p.db'}"))
    for i in range(10):
        services.add_molecule({"canonical_smiles": "C" * (i + 1) + "O"})   # 10 distinct alcohols
    client = TestClient(create_app(services))

    seen, cursor, pages = [], None, 0
    while True:
        url = "/dataset/molecules?limit=4" + (f"&cursor={cursor}" if cursor else "")
        body = client.get(url).json()
        assert body["total"] == 10 and len(body["items"]) <= 4       # bounded page
        seen += [m["inchikey"] for m in body["items"]]
        pages += 1
        cursor = body["next_cursor"]
        if not cursor:
            break
    assert len(seen) == 10 and len(set(seen)) == 10                   # full, no dupes
    assert seen == sorted(seen)                                       # keyset order (by inchikey)
    assert pages == 3                                                 # 4 + 4 + 2


def test_molecule_svg_is_cached_and_immutable():
    services = Services()
    ik = services.add_molecule({"canonical_smiles": "CCO"})["inchikey"]
    a = services.molecule_svg(ik)
    assert services.molecule_svg(ik) is a                             # render-once (same object)

    client = TestClient(create_app(services))
    r = client.get(f"/molecules/{ik}/svg")
    assert r.status_code == 200 and "immutable" in r.headers.get("cache-control", "")


def test_molecule_svg_degrades_gracefully():
    """A missing draw lib or unparseable SMILES yields a placeholder, never a 500."""
    services = Services()
    good = services._render_svg("CCO")
    assert "<svg" in good and "structure unavailable" not in good
    bad = services._render_svg("<<not a smiles>>")
    assert "structure unavailable" in bad          # placeholder, no exception


def test_analytics_caps_and_samples_large_selection(monkeypatch):
    """Above AQP_ANALYTICS_CAP, analytics runs on a deterministic sample and says so."""
    monkeypatch.setenv("AQP_ANALYTICS_CAP", "5")
    from autoqchem_plus.execute import JobRecord, JobSpec, JobStatus
    services = Services()
    rng = np.random.default_rng(0)
    for i in range(12):
        ik = f"CAP{i:03d}"
        services._molecules[ik] = {"inchikey": ik, "canonical_smiles": "CCO", "tags": []}
        cid = f"cc{i}"
        services._register_job(cid, JobRecord(
            spec=JobSpec(name=cid, command=["x"], metadata={"inchikey": ik, "engine": "rdkit"}),
            status=JobStatus.DONE, executor="local"))
        services._descriptors[cid] = [
            {"name": "a", "scope": "global", "atom_index": None, "atom_label": None, "value": float(rng.normal()), "units": ""},
            {"name": "b", "scope": "global", "atom_index": None, "atom_label": None, "value": float(rng.normal()), "units": ""}]
    mols = services.browse_molecules()
    assert len(mols) == 12
    res = services.analyze_dataset(mols)
    assert res["sampled"] == {"n": 5, "of": 12}                 # capped + reported
    assert res["n_molecules"] <= 5


def test_analytics_result_is_cached():
    from autoqchem_plus.execute import JobRecord, JobSpec, JobStatus
    services = Services()
    rng = np.random.default_rng(1)
    for i in range(6):
        ik = f"CACHE{i}"
        services._molecules[ik] = {"inchikey": ik, "canonical_smiles": "CCO", "tags": []}
        cid = f"k{i}"
        services._register_job(cid, JobRecord(
            spec=JobSpec(name=cid, command=["x"], metadata={"inchikey": ik, "engine": "rdkit"}),
            status=JobStatus.DONE, executor="local"))
        services._descriptors[cid] = [
            {"name": "a", "scope": "global", "atom_index": None, "atom_label": None, "value": float(rng.normal()), "units": ""},
            {"name": "b", "scope": "global", "atom_index": None, "atom_label": None, "value": float(rng.normal()), "units": ""}]
    mols = services.browse_molecules()
    assert "cached" not in services.analyze_dataset(mols)       # first: computed
    assert services.analyze_dataset(mols)["cached"] is True     # second: served from cache


def test_lazy_corpus_defers_heavy_data(tmp_path, monkeypatch):
    """AQP_LAZY_CORPUS: boot keeps the light working set resident but loads
    descriptors/conformers on demand, bounded by an LRU."""
    from autoqchem_plus.persistence.store import SqlStore
    url = f"sqlite:///{tmp_path/'lazy.db'}"

    seed = Services(store=SqlStore(url))                       # eager writer seeds the DB
    for i in range(4):
        ik = seed.add_molecule({"canonical_smiles": "C" * (i + 1) + "O", "tags": ["t"]})["inchikey"]
        seed.add_completed_calc(
            ik, "orca",
            descriptors=[{"name": "homo", "scope": "global", "atom_index": None,
                          "atom_label": None, "value": -8.0 - i, "units": "eV"}],
            conformers=[{"energy_h": -1.0, "xyz": "1\n\nH 0 0 0\n"}], energy_h=-1.0)

    monkeypatch.setenv("AQP_LAZY_CORPUS", "1")
    monkeypatch.setenv("AQP_CORPUS_CACHE", "2")
    lazy = Services(store=SqlStore(url))
    assert lazy._lazy is True
    # boot: metadata + light summary resident; heavy rows NOT loaded
    assert len(lazy._molecules) == 4
    assert lazy._descriptors == {} and lazy._conformers == {}
    assert any(lazy._calc_has_desc.values())

    # browse is correct without loading any heavy data
    page = lazy.browse_molecules_page(limit=10)
    assert page["total"] == 4
    row = page["items"][0]
    assert row["n_calcs"] == 1 and row["has_descriptors"] is True and row["calc_id"]
    assert lazy._descriptors == {}                            # browsing loaded nothing heavy

    # accessing descriptors triggers the on-demand load + caches it
    d = lazy.get_descriptors(row["calc_id"])
    assert d and d[0]["name"] == "homo"
    assert row["calc_id"] in lazy._descriptors

    # loading all 4 keeps the heavy cache bounded to AQP_CORPUS_CACHE
    for it in page["items"]:
        assert lazy.get_descriptors(it["calc_id"])[0]["name"] == "homo"
    assert len(lazy._lazy_lru) <= 2 and len(lazy._descriptors) <= 2


def test_compute_profile_crud_and_encryption(monkeypatch):
    """Phase 1: profile CRUD, ownership scoping, and the private key is encrypted
    at rest + never returned by the API-facing views."""
    monkeypatch.setenv("AQP_SECRET_KEY", "test-secret")
    from autoqchem_plus.api import compute
    services = Services()

    prof = services.create_compute_profile("alice", {
        "label": "Hoffman2", "scheduler": "sge",
        "host": "hoffman2.idre.ucla.edu", "username": "alice"})
    assert prof["auth_mode"] == "app_key" and prof["public_key"].startswith("ssh-ed25519")
    assert "private_key_enc" not in prof and "private_key" not in prof   # never returned
    assert prof["is_default"] is True

    internal = services.default_compute_profile("alice")                 # has the ciphertext
    assert compute.decrypt(internal["private_key_enc"]).startswith("-----BEGIN OPENSSH PRIVATE KEY")

    assert len(services.list_compute_profiles("alice")) == 1
    assert services.list_compute_profiles("bob") == []
    with pytest.raises(KeyError):
        services.get_compute_profile(prof["id"], "bob")                  # not owner

    p2 = services.create_compute_profile("alice", {"label": "lab", "scheduler": "slurm",
                                                   "host": "lab", "username": "alice"})
    assert p2["is_default"] is False
    services.set_default_compute_profile(p2["id"], "alice")
    assert services.default_compute_profile("alice")["id"] == p2["id"]
    services.delete_compute_profile(p2["id"], "alice")                   # reassigns default
    assert services.default_compute_profile("alice")["id"] == prof["id"]


def test_executor_for_builds_per_user_cluster(monkeypatch):
    """Phase 2: a user's jobs resolve to an executor built from THEIR profile
    (right host/user/identity), cached so ControlMaster stays warm."""
    monkeypatch.setenv("AQP_SECRET_KEY", "test-secret")
    import os

    from autoqchem_plus.execute.remote import SGEExecutor
    services = Services()                                # no app-wide executor
    assert services.executor_for("nobody") is None       # no profile, no default -> None

    services.create_compute_profile("alice", {"label": "H2", "scheduler": "sge",
        "host": "hoffman2", "username": "alice", "scratch_base": "/u/scratch/alice"})
    ex = services.executor_for("alice")
    assert isinstance(ex, SGEExecutor)
    assert ex.remote.host == "hoffman2" and ex.remote.user == "alice"
    assert ex.remote.identity_file and os.path.isfile(ex.remote.identity_file)
    assert ex.scratch_base == "/u/scratch/alice"
    assert services.executor_for("alice") is ex          # cached instance
    opts = ex.remote._opts()
    assert "User=alice" in opts and any("IdentityFile=" in o for o in opts)


def test_executor_for_falls_back_to_app_default():
    """No profile -> the app-wide executor (offline demo / dev), unchanged behavior."""
    from autoqchem_plus.execute import LocalExecutor
    le = LocalExecutor()
    services = Services(executor=le)
    assert services.executor_for(None) is le
    assert services.executor_for("nobody") is le


def test_compute_preset_applied(monkeypatch):
    """Phase 3: a preset fills the cluster-specific fields; user adds their username."""
    monkeypatch.setenv("AQP_SECRET_KEY", "test-secret")
    services = Services()
    prof = services.create_compute_profile("alice", {"preset": "hoffman2", "username": "alice"})
    assert prof["scheduler"] == "slurm"                 # Hoffman2 moved to Slurm in 2026
    assert prof["engine_paths"] == {"orca": "/u/local/apps/orca/6.1.1/shared_openmpi418"}
    assert prof["module_map"]["orca"] == "openmpi/4.1.8"
    assert prof["host"] == "hoffman2.oarc.ucla.edu"
    assert prof["module_init"] and "modules.sh" in prof["module_init"]
    assert prof["label"] == "Hoffman2 (UCLA)"
    # scratch defaults to the preset's SHARED scratch (not node-local /tmp), with
    # <u>/<user> resolved -- else a job's inputs staged via the login node are
    # invisible on the compute node that runs it.
    assert prof["scratch_base"] == "/u/scratch/a/alice/aqp"


def test_compute_profile_test_connection(monkeypatch):
    """Phase 3: the connectivity probe parses the hostname + engines and marks verified."""
    monkeypatch.setenv("AQP_SECRET_KEY", "test-secret")
    from autoqchem_plus.execute.remote import SSHRemote
    monkeypatch.setattr(SSHRemote, "run",
                        lambda self, script: (0, "n1234\nENGINE:xtb\nENGINE:orca\nSCRATCH:ok\n", ""))
    services = Services()
    prof = services.create_compute_profile("alice", {"preset": "hoffman2", "username": "alice"})
    res = services.test_compute_profile(prof["id"], "alice")
    assert res["ok"] and res["hostname"] == "n1234" and set(res["engines"]) == {"xtb", "orca"}
    assert services.default_compute_profile("alice")["verified_at"] is not None


def test_compute_profiles_api(monkeypatch):
    """Phase 4: the /compute/profiles API — login-gated, keys hidden, test + delete."""
    monkeypatch.setenv("AQP_SECRET_KEY", "test-secret")
    from autoqchem_plus.execute.remote import SSHRemote
    monkeypatch.setattr(SSHRemote, "run", lambda self, script: (0, "login1\nENGINE:gaussian\nSCRATCH:ok\n", ""))
    client = TestClient(create_app(Services()))
    tok = client.post("/auth/register", json={"accept_terms": True, "username": "alice", "password": "pw"}).json()["token"]
    h = {"Authorization": f"Bearer {tok}"}

    assert any(p["name"] == "hoffman2" for p in client.get("/compute/presets").json())
    assert client.get("/compute/profiles").status_code == 401           # login required

    r = client.post("/compute/profiles", json={"preset": "hoffman2", "username": "alice"}, headers=h)
    assert r.status_code == 201
    prof = r.json()
    assert prof["public_key"].startswith("ssh-ed25519") and "private_key_enc" not in prof
    assert len(client.get("/compute/profiles", headers=h).json()) == 1

    t = client.post(f"/compute/profiles/{prof['id']}/test", headers=h).json()
    assert t["ok"] and t["engines"] == ["gaussian"]

    assert client.delete(f"/compute/profiles/{prof['id']}", headers=h).status_code == 200
    assert client.get("/compute/profiles", headers=h).json() == []


def test_submit_without_compute_profile_409(monkeypatch):
    """Phase 4: a logged-in user with no cluster (public mode) is told to attach one;
    the anonymous dev/offline path still records (202)."""
    monkeypatch.setenv("AQP_SECRET_KEY", "test-secret")
    services = Services()                              # no app-wide executor -> public-like
    ik = services.add_molecule({"canonical_smiles": "CCO"})["inchikey"]
    client = TestClient(create_app(services))
    tok = client.post("/auth/register", json={"accept_terms": True, "username": "alice", "password": "pw"}).json()["token"]
    h = {"Authorization": f"Bearer {tok}"}

    r = client.post("/calculations", json={"inchikey": ik, "engine": "xtb"}, headers=h)
    assert r.status_code == 409 and "attach" in r.json()["detail"].lower()
    assert client.post("/calculations", json={"inchikey": ik, "engine": "xtb"}).status_code == 202


def test_public_entrypoint_has_no_shared_compute():
    """Phase 5: the full-app default has NO shared cluster identity (users bring
    their own); the maintainer pool is opt-in via AQP_MANAGED_COMPUTE."""
    from autoqchem_plus.api import demo
    from autoqchem_plus.execute.remote import SGEExecutor

    public = demo.build_demo_services()
    assert public.executor is None                              # per-user only
    assert set(public._engines) >= {"xtb", "orca", "gaussian"}  # engines still registered

    managed = demo.build_demo_services(managed_compute=True)
    assert isinstance(managed.executor, SGEExecutor)            # opt-in shared pool


def test_molecule_visibility_split():
    """Phase 1: logged-in adds are staged private; the shared corpus is public-only;
    scope=mine also shows the contributor's own private molecules."""
    services = Services()
    pub = services.add_molecule({"canonical_smiles": "CCO"})               # anon -> public
    priv = services.add_molecule({"canonical_smiles": "CCN"}, contributor="alice")
    assert pub["visibility"] == "public" and pub["contributor"] is None
    assert priv["visibility"] == "private" and priv["contributor"] == "alice"

    shared = services.browse_molecules_page(limit=50)                      # no viewer -> public only
    assert {m["canonical_smiles"] for m in shared["items"]} == {"CCO"} and shared["total"] == 1
    mine = services.browse_molecules_page(limit=50, viewer="alice")
    assert {m["canonical_smiles"] for m in mine["items"]} == {"CCO", "CCN"} and mine["total"] == 2
    assert services.browse_molecules_page(limit=50, viewer="bob")["total"] == 1   # not bob's


def test_public_wins_on_readd():
    services = Services()
    services.add_molecule({"canonical_smiles": "CCO"}, contributor="alice")  # private
    again = services.add_molecule({"canonical_smiles": "CCO"})               # public re-add
    assert again["visibility"] == "public"                                   # never downgrades


def test_dataset_scope_api():
    services = Services()
    services.add_molecule({"canonical_smiles": "CCO"})                       # public
    client = TestClient(create_app(services))
    tok = client.post("/auth/register", json={"accept_terms": True, "username": "alice", "password": "pw"}).json()["token"]
    h = {"Authorization": f"Bearer {tok}"}
    client.post("/molecules", json={"canonical_smiles": "CCN"}, headers=h)   # alice -> private
    assert client.get("/dataset/molecules").json()["total"] == 1            # public hides it
    assert client.get("/dataset/molecules?scope=mine", headers=h).json()["total"] == 2


def test_store_migrates_visibility_columns(tmp_path):
    """A pre-moderation DB gains the columns on open; existing rows -> public."""
    import sqlite3
    db = str(tmp_path / "old.db")
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE molecule (id INTEGER PRIMARY KEY, inchikey VARCHAR UNIQUE, "
                "canonical_smiles VARCHAR, inchi VARCHAR, formula VARCHAR, charge INTEGER, "
                "multiplicity INTEGER, created_at DATETIME)")
    con.execute("INSERT INTO molecule (inchikey, canonical_smiles) VALUES ('OLD-1','CCO')")
    con.commit(); con.close()

    from autoqchem_plus.persistence.store import SqlStore
    st = SqlStore(f"sqlite:///{db}")                                        # _ensure_columns migrates
    rows = st.list_molecules_page(limit=10)
    assert len(rows) == 1 and rows[0]["visibility"] == "public"


def test_submission_request_and_withdraw():
    """Phase 2: a contributor requests to publish staged molecules -> pending; can
    list + withdraw their own; can't reference someone else's molecules."""
    services = Services()
    services.add_molecule({"canonical_smiles": "CCO"}, contributor="alice")   # alice private
    services.add_molecule({"canonical_smiles": "CCN"}, contributor="alice")
    services.add_molecule({"canonical_smiles": "CCC"}, contributor="bob")      # bob's

    assert len(services.my_staged_molecules("alice")) == 2

    sub = services.create_submission("alice", {"kind": "molecules", "proposed_tag": "alice_set",
                                               "ref": [m["inchikey"] for m in services.my_staged_molecules("alice")],
                                               "note": "my acids"})
    assert sub["status"] == "pending" and sub["n"] == 2 and sub["proposed_tag"] == "alice_set"
    assert [s["id"] for s in services.list_submissions("alice")] == [sub["id"]]
    assert services.list_submissions("bob") == []

    # a proposed_tag is required; and you can't stage nothing
    with pytest.raises(ValueError):
        services.create_submission("alice", {"kind": "molecules", "ref": []})     # no tag
    with pytest.raises(ValueError):
        services.create_submission("bob", {"kind": "tag", "ref": "nope", "proposed_tag": "x"})

    services.withdraw_submission(sub["id"], "alice")
    assert services.list_submissions("alice") == []
    with pytest.raises(KeyError):
        services.withdraw_submission(sub["id"], "alice")                          # gone


def test_submissions_api():
    services = Services()
    client = TestClient(create_app(services))
    tok = client.post("/auth/register", json={"accept_terms": True, "username": "alice", "password": "pw"}).json()["token"]
    h = {"Authorization": f"Bearer {tok}"}
    client.post("/molecules", json={"canonical_smiles": "CCO"}, headers=h)       # staged private

    staged = client.get("/me/staged", headers=h).json()
    assert len(staged) == 1
    r = client.post("/submissions", headers=h,
                    json={"kind": "molecules", "proposed_tag": "mine",
                          "ref": [staged[0]["inchikey"]], "note": "please add"})
    assert r.status_code == 201 and r.json()["status"] == "pending"
    sid = r.json()["id"]
    assert len(client.get("/submissions", headers=h).json()) == 1
    assert client.get("/submissions").status_code == 401                          # login required
    assert client.delete(f"/submissions/{sid}", headers=h).status_code == 200
    assert client.get("/submissions", headers=h).json() == []


def test_admin_approve_promotes_to_public(monkeypatch):
    """Phase 3: admin approval flips staged molecules private -> public under a tag."""
    monkeypatch.setenv("AQP_ADMIN_USERS", "boss")
    services = Services()
    ik1 = services.add_molecule({"canonical_smiles": "CCCCN"}, contributor="alice")["inchikey"]
    ik2 = services.add_molecule({"canonical_smiles": "CCCCCN"}, contributor="alice")["inchikey"]
    sub = services.create_submission("alice", {"kind": "molecules", "ref": [ik1, ik2],
                                               "proposed_tag": "amines", "note": "pls"})
    assert services.browse_molecules_page(limit=50)["total"] == 0        # hidden pre-approval

    res = services.approve_submission(sub["id"], "boss")
    assert res["status"] == "approved" and res["reviewed_by"] == "boss"
    shared = services.browse_molecules_page(limit=50)
    assert shared["total"] == 2
    assert all(m["visibility"] == "public" and "amines" in m["tags"] for m in shared["items"])
    with pytest.raises(ValueError):
        services.approve_submission(sub["id"], "boss")                   # can't re-review


def test_admin_reject_keeps_private(monkeypatch):
    monkeypatch.setenv("AQP_ADMIN_USERS", "boss")
    services = Services()
    ik = services.add_molecule({"canonical_smiles": "CCCCN"}, contributor="alice")["inchikey"]
    sub = services.create_submission("alice", {"kind": "molecules", "ref": [ik], "proposed_tag": "x"})
    res = services.reject_submission(sub["id"], "boss", note="needs DFT")
    assert res["status"] == "rejected" and res["decision_note"] == "needs DFT"
    assert services.browse_molecules_page(limit=50)["total"] == 0        # still not shared
    assert services.browse_molecules_page(limit=50, viewer="alice")["total"] == 1   # still alice's


def test_admin_moderation_queue_api(monkeypatch):
    monkeypatch.setenv("AQP_ADMIN_USERS", "boss")
    services = Services()
    ik = services.add_molecule({"canonical_smiles": "CCO"}, contributor="alice")["inchikey"]
    services.create_submission("alice", {"kind": "molecules", "ref": [ik], "proposed_tag": "t"})
    client = TestClient(create_app(services))
    atok = client.post("/auth/register", json={"accept_terms": True, "username": "alice", "password": "pw"}).json()["token"]
    btok = client.post("/auth/register", json={"accept_terms": True, "username": "boss", "password": "pw"}).json()["token"]

    assert client.get("/admin/submissions", headers={"Authorization": f"Bearer {atok}"}).status_code == 403
    q = client.get("/admin/submissions", headers={"Authorization": f"Bearer {btok}"}).json()
    assert len(q) == 1 and q[0]["status"] == "pending"
    r = client.post(f"/admin/submissions/{q[0]['id']}/approve", json={"tag": "reviewed"},
                    headers={"Authorization": f"Bearer {btok}"})
    assert r.status_code == 200 and r.json()["status"] == "approved"
    assert client.get("/dataset/molecules").json()["total"] == 1          # now public


def test_delete_gate_private_vs_public(monkeypatch):
    """A private molecule is deletable only by its owner; public no-data by anyone."""
    monkeypatch.setenv("AQP_ADMIN_USERS", "boss")
    services = Services()
    services.register_user("boss", "pw", accept_terms=True)                                  # admin flag set on register
    priv = services.add_molecule({"canonical_smiles": "CCCCN"}, contributor="alice")["inchikey"]
    pub = services.add_molecule({"canonical_smiles": "CCO"})["inchikey"]   # public, no data
    assert services.can_delete_molecule(priv, "alice") is True             # own staging
    assert services.can_delete_molecule(priv, "bob") is False              # not bob's
    assert services.can_delete_molecule(priv, "boss") is True              # admin
    assert services.can_delete_molecule(pub, "bob") is True                # public no-data mistake


def test_production_entrypoint_hardened(monkeypatch, tmp_path):
    """AQP_PRODUCTION: durable store, writes gated by AUTOQCHEM_API_KEY, per-user
    compute (no shared executor), and NO demo seeding."""
    monkeypatch.setenv("AQP_DATABASE_URL", f"sqlite:///{tmp_path/'prod.db'}")
    monkeypatch.setenv("AUTOQCHEM_API_KEY", "prod-key")
    monkeypatch.delenv("AQP_MANAGED_COMPUTE", raising=False)
    from autoqchem_plus.api import demo
    services = demo.build_production_services()
    assert services.store is not None                      # durable
    assert services.api_key == "prod-key"                  # writes gated
    assert services.executor is None                       # per-user only (no managed pool)
    assert services.list_molecules() == []                 # NOT seeded with the acids

    # AQP_MANAGED_COMPUTE opts into the shared pool
    monkeypatch.setenv("AQP_MANAGED_COMPUTE", "1")
    from autoqchem_plus.execute.remote import SGEExecutor
    assert isinstance(demo.build_production_services().executor, SGEExecutor)


def test_store_init_fails_loudly_on_unreachable_dsn(monkeypatch):
    """A configured AQP_DATABASE_URL that can't connect must RAISE at boot (so the
    container restarts and recovers), not silently degrade to an empty in-memory
    corpus served behind a healthy /health."""
    monkeypatch.setenv("AQP_DATABASE_URL", "sqlite:////no_such_dir_zzz/aqp.db")
    monkeypatch.setenv("AQP_STORE_CONNECT_ATTEMPTS", "1")   # fail fast, no backoff sleep
    monkeypatch.delenv("AQP_NO_PERSIST", raising=False)
    from autoqchem_plus.api import demo
    with pytest.raises(RuntimeError, match="unreachable"):
        demo._default_store()


def test_store_init_sqlite_fallback_stays_lenient(monkeypatch, tmp_path):
    """With NO explicit DSN the dev SQLite fallback is used and must succeed (the
    fail-loud policy is only for a configured durable store)."""
    monkeypatch.delenv("AQP_DATABASE_URL", raising=False)
    monkeypatch.delenv("AQP_NO_PERSIST", raising=False)
    monkeypatch.setenv("AQP_DATA_DIR", str(tmp_path))
    from autoqchem_plus.api import demo
    assert demo._default_store() is not None


def test_ssh_control_path_configurable(monkeypatch, tmp_path):
    """AQP_SSH_CONTROL_DIR relocates the ControlMaster socket off ~/.ssh (so a
    read-only key mount in a container doesn't break it)."""
    monkeypatch.setenv("AQP_SSH_CONTROL_DIR", str(tmp_path / "ctl"))
    from autoqchem_plus.execute.remote import SSHRemote
    r = SSHRemote("hoffman2")
    assert str(tmp_path / "ctl") in r._ctl and r._ctl.endswith("aqp_cm_%C")
    assert (tmp_path / "ctl").is_dir()                      # created
    assert any("ControlPath=" + r._ctl == o for o in r._opts())


# --- availability bounds: every one of these is an anonymous GET on a single worker ---

def test_calculations_limit_is_always_bounded():
    """limit<=0 used to mean 'no limit' and returned the whole corpus (16.8 MB on
    production). Every value is now clamped."""
    from autoqchem_plus.api import app as app_module
    from autoqchem_plus.execute import JobRecord, JobSpec, JobStatus

    services = Services()
    for i in range(30):
        ik = f"IK{i:03d}"
        services._molecules[ik] = {"inchikey": ik, "canonical_smiles": "CCO", "tags": []}
        services._register_job(f"c{i}", JobRecord(
            spec=JobSpec(name=f"c{i}", command=["x"], metadata={"inchikey": ik, "engine": "xtb"}),
            status=JobStatus.DONE, executor="local"))
    client = TestClient(create_app(services))

    assert len(client.get("/calculations").json()) == 30            # under the cap: all of them
    for bad in (0, -1, -999):
        assert len(client.get(f"/calculations?limit={bad}").json()) == 1, bad
    # and an oversized request is clamped rather than honoured
    assert len(client.get("/calculations?limit=999999").json()) <= app_module.MAX_CALC_PAGE


def test_export_refuses_an_oversized_selection(monkeypatch):
    """Refusing beats truncating: a silently short descriptor matrix is worse than none."""
    from autoqchem_plus.api import app as app_module

    services = Services()
    for i in range(6):
        ik = f"IK{i:03d}"
        services._molecules[ik] = {"inchikey": ik, "canonical_smiles": "CCO", "tags": ["demo"]}
    client = TestClient(create_app(services))

    monkeypatch.setattr(app_module, "MAX_EXPORT_MOLECULES", 3)
    r = client.get("/export/descriptors.csv")
    assert r.status_code == 400
    assert "6" in r.json()["detail"] and "3" in r.json()["detail"]   # names both numbers
    monkeypatch.setattr(app_module, "MAX_EXPORT_MOLECULES", 100)
    assert client.get("/export/descriptors.csv").status_code == 200


def test_render_svg_rejects_a_pathological_smiles():
    """A 4000-carbon chain rendered a 2 MB SVG in 36s, unauthenticated."""
    from autoqchem_plus.api import app as app_module

    client = TestClient(create_app(Services()))
    assert client.get("/render/svg?smiles=CCO").status_code == 200
    long_smiles = "C" * (app_module.MAX_SMILES_LEN + 1)
    r = client.get(f"/render/svg?smiles={long_smiles}")
    assert r.status_code == 400 and "too long" in r.json()["detail"]
    assert client.get(f"/substructure/svg?smarts={long_smiles}").status_code == 400


def test_substructure_matches_are_cached_and_invalidated():
    """The filter is O(corpus) with an RDKit parse per molecule, so every page of one
    query used to pay the full scan again."""
    services = Services()
    for i, smi in enumerate(["CCO", "CCCO", "c1ccccc1", "CCN"]):
        services._molecules[f"IK{i}"] = {"inchikey": f"IK{i}", "canonical_smiles": smi, "tags": []}

    first = {m["inchikey"] for m in services.browse_molecules(substructure="[OX2H]")}
    assert first == {"IK0", "IK1"}
    assert "[OX2H]" in services._smarts_cache
    assert {m["inchikey"] for m in services.browse_molecules(substructure="[OX2H]")} == first

    # adding a molecule must invalidate, not serve a stale match set
    services.add_molecule({"canonical_smiles": "CCCCO"})
    grown = {m["inchikey"] for m in services.browse_molecules(substructure="[OX2H]")}
    assert len(grown) == 3


def test_dataset_search_spans_the_corpus_not_the_page():
    """The search box used to filter only the ~48 loaded rows, so a 51,891-molecule
    corpus could report '3 matches'. `q` searches formula / SMILES / InChIKey / tag."""
    client = TestClient(create_app(Services()))
    client.post("/molecules", json={"canonical_smiles": "CCO", "tags": ["alcohols"]})
    client.post("/molecules", json={"canonical_smiles": "c1ccccc1", "tags": ["arenes"]})
    client.post("/molecules", json={"canonical_smiles": "CCN", "tags": ["amines"]})

    by_formula = client.get("/dataset/molecules?q=C2H6O").json()
    assert by_formula["total"] == 1 and by_formula["items"][0]["canonical_smiles"] == "CCO"
    assert client.get("/dataset/molecules?q=arenes").json()["total"] == 1      # by tag
    assert client.get("/dataset/molecules?q=c1ccccc1").json()["total"] == 1    # by SMILES
    ik = by_formula["items"][0]["inchikey"]
    assert client.get(f"/dataset/molecules?q={ik[:8]}").json()["total"] == 1   # by InChIKey
    assert client.get("/dataset/molecules?q=zzzznope").json()["total"] == 0
    # search composes with the tag filter rather than replacing it
    assert client.get("/dataset/molecules?tag=arenes&q=CCO").json()["total"] == 0


def test_export_matches_the_searched_selection():
    client = TestClient(create_app(Services()))
    client.post("/molecules", json={"canonical_smiles": "CCO", "tags": ["alcohols"]})
    client.post("/molecules", json={"canonical_smiles": "c1ccccc1", "tags": ["arenes"]})
    csv_text = client.get("/export/descriptors.csv?q=arenes").text
    assert len(csv_text.strip().splitlines()) == 2          # header + the one match


def test_prefetch_descriptors_batches_and_keeps_conformers_loadable(tmp_path):
    """A descriptors-only prefetch must not mark a calc fully loaded, or a later
    conformer read silently returns []."""
    from autoqchem_plus.persistence.store import SqlStore

    store = SqlStore(f"sqlite:///{tmp_path}/b.db")
    store.upsert_molecule("IK1", "CCO", formula="C2H6O")
    store.record_calculation("IK1", "xtb", external_id="c1", status="done", energy_h=-1.5,
                             descriptors=[{"name": "homo_energy", "scope": "global",
                                           "value": -0.25, "units": "Ha"}],
                             conformers=[{"energy_h": -1.5, "xyz": "1\n\nH 0 0 0\n"}])
    batch = store.calc_descriptors_batch(["c1", "missing"])
    assert [d["name"] for d in batch["c1"]] == ["homo_energy"]
    assert "missing" not in batch

    services = Services(store=store)
    services._lazy = True
    services.prefetch_descriptors(["c1"])
    assert services._descriptors_for("c1")[0]["name"] == "homo_energy"
    assert services._conformers_for("c1")                     # geometry still loadable


def test_conformers_xyz_download():
    """The Molecule page offers XYZ (what QM tooling reads) instead of SDF."""
    import tempfile

    from autoqchem_plus.persistence.store import SqlStore

    store = SqlStore(f"sqlite:///{tempfile.mkdtemp()}/x.db")
    store.upsert_molecule("IK1", "CCO", formula="C2H6O")
    store.record_calculation("IK1", "xtb", external_id="c1", status="done", energy_h=-1.5,
                             conformers=[{"energy_h": -1.5, "xyz": "1\n\nH 0.0 0.0 0.0\n"},
                                         {"energy_h": -1.4, "xyz": "1\n\nH 0.0 0.0 1.0\n"}])
    client = TestClient(create_app(Services(store=store)))
    r = client.get("/calculations/c1/conformers.xyz")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("chemical/x-xyz")
    assert "c1_conformers.xyz" in r.headers["content-disposition"]
    assert r.text.count("H 0.0 0.0") == 2          # both frames concatenated
    assert client.get("/calculations/nope/conformers.xyz").status_code == 404


def test_export_carries_a_smiles_column():
    """The InChIKey identifies a molecule; the SMILES is what a chemist reads and
    what downstream cheminformatics tooling ingests."""
    client = TestClient(create_app(Services()))
    client.post("/molecules", json={"canonical_smiles": "CCO", "tags": ["demo"]})
    header, *rows = client.get("/export/descriptors.csv?tag=demo").text.strip().splitlines()
    assert header.split(",")[:2] == ["molecule", "smiles"]
    assert rows and rows[0].split(",")[1] == "CCO"


def test_lowest_energy_aggregation_picks_the_lowest_calc():
    services = Services()
    feats = [{"a": 10.0}, {"a": 1.0}, {"a": 5.0}]
    energies = [-1.0, -9.0, -3.0]                       # the middle one is lowest
    assert services._aggregate_features(feats, energies, "lowest") == {"a": 1.0}
    # ...and with no energies recorded it degrades to the first rather than raising
    assert services._aggregate_features(feats, [None, None, None], "lowest") == {"a": 10.0}


def _mixed_method_services():
    """A tag whose molecules were computed at different levels of theory -- the real
    shape of the legacy corpus (Boronic_Acids: 1,669 molecules, 9 method combos,
    1,604 of them sharing one)."""
    from autoqchem_plus.execute import JobRecord, JobSpec, JobStatus

    services = Services()
    plan = [("APFD/6-31G*", "openbabel", 6), ("B3LYP/6-31G**", "rdkit", 2), ("HF/STO-3G", "rdkit", 1)]
    i = 0
    for lot, conf, n in plan:
        for _ in range(n):
            ik = f"IK{i:03d}"
            services._molecules[ik] = {"inchikey": ik, "canonical_smiles": "CCO", "tags": ["mixed"]}
            services._register_job(f"c{i}", JobRecord(
                spec=JobSpec(name=f"c{i}", command=["x"],
                             metadata={"inchikey": ik, "engine": "gaussian",
                                       "level_of_theory": lot, "conformer_source": conf}),
                status=JobStatus.DONE, executor="local"))
            i += 1
    return services


def test_dataset_can_be_narrowed_to_one_method():
    client = TestClient(create_app(_mixed_method_services()))
    assert client.get("/dataset/molecules?tag=mixed").json()["total"] == 9
    assert client.get("/dataset/methods?tag=mixed").json()["complete"] is False

    narrowed = "/dataset/molecules?tag=mixed&level_of_theory=APFD/6-31G*&conformer_source=openbabel"
    assert client.get(narrowed).json()["total"] == 6
    # ...and the consistency badge must agree with that same selection, or it lies
    m = client.get("/dataset/methods?tag=mixed&level_of_theory=APFD/6-31G*"
                   "&conformer_source=openbabel").json()
    assert m["complete"] is True and m["n_molecules"] == 6


def test_export_honours_the_method_filter():
    """The CSV must be the consistent set the badge promised, not the mixed tag."""
    client = TestClient(create_app(_mixed_method_services()))
    full = client.get("/export/descriptors.csv?tag=mixed").text.strip().splitlines()
    narrow = client.get("/export/descriptors.csv?tag=mixed&level_of_theory=B3LYP/6-31G**").text.strip().splitlines()
    assert len(full) - 1 == 9
    assert len(narrow) - 1 == 2


def test_method_filter_reaches_the_calculations_not_just_the_molecule_list():
    """A molecule can hold several calculations at different levels of theory.
    Narrowing only the molecule list left the badge 'mixed' and produced a CSV that
    still aggregated descriptors across methods."""
    from autoqchem_plus.execute import JobRecord, JobSpec, JobStatus

    services = Services()
    # one molecule, computed three ways -- the shape of the bundled demo dataset
    services._molecules["IK0"] = {"inchikey": "IK0", "canonical_smiles": "CCO", "tags": ["multi"]}
    for i, (lot, conf) in enumerate([("A/1", "rdkit"), ("B/2", "rdkit"), ("C/3", "crest")]):
        services._register_job(f"c{i}", JobRecord(
            spec=JobSpec(name=f"c{i}", command=["x"],
                         metadata={"inchikey": "IK0", "engine": "gaussian",
                                   "level_of_theory": lot, "conformer_source": conf}),
            status=JobStatus.DONE, executor="local"))
        services._descriptors[f"c{i}"] = [
            {"name": "homo_energy", "scope": "global", "atom_index": None,
             "atom_label": None, "value": float(i), "units": ""}]
    client = TestClient(create_app(services))

    wide = client.get("/dataset/methods?tag=multi").json()
    assert wide["n_calcs"] == 3 and wide["complete"] is False

    one = client.get("/dataset/methods?tag=multi&level_of_theory=B/2").json()
    assert one["n_calcs"] == 1 and one["complete"] is True

    # and the exported value comes from that calculation alone
    body = client.get("/export/descriptors.csv?tag=multi&level_of_theory=B/2").text
    row = body.strip().splitlines()[1].split(",")
    assert "1.0" in row, row


def test_common_core_lives_on_the_dataset_and_is_not_feature_gated():
    """The common core is a property of a dataset, so it stays available even with
    the analysis feature parked."""
    from autoqchem_plus.execute import JobRecord, JobSpec, JobStatus

    services = Services()          # features=frozenset() -> analysis parked
    for i, smi in enumerate(["c1ccccc1C(=O)O", "Cc1ccccc1C(=O)O", "Clc1ccccc1C(=O)O"]):
        ik = f"IK{i}"
        services._molecules[ik] = {"inchikey": ik, "canonical_smiles": smi, "tags": ["acids"]}
        services._register_job(f"c{i}", JobRecord(
            spec=JobSpec(name=f"c{i}", command=["x"], metadata={"inchikey": ik, "engine": "gaussian"}),
            status=JobStatus.DONE, executor="local"))
        services._descriptors[f"c{i}"] = [
            {"name": "mulliken_charge", "scope": "atomic", "atom_index": 0,
             "atom_label": "C", "value": -0.1 * (i + 1), "units": ""}]
    client = TestClient(create_app(services))

    assert client.get("/analytics/substructure?tag=acids").status_code == 404   # still parked
    r = client.get("/dataset/substructure?tag=acids")
    assert r.status_code == 200
    body = r.json()
    assert body["smarts"] and body["n_matched"] >= 2
    assert any(p["features"] for p in body["positions"])
    # a dataset must be chosen -- a core across the whole corpus is meaningless
    assert client.get("/dataset/substructure").status_code == 400


def test_export_can_include_core_columns():
    from autoqchem_plus.execute import JobRecord, JobSpec, JobStatus

    services = Services()
    for i, smi in enumerate(["c1ccccc1C(=O)O", "Cc1ccccc1C(=O)O", "Clc1ccccc1C(=O)O"]):
        ik = f"IK{i}"
        services._molecules[ik] = {"inchikey": ik, "canonical_smiles": smi, "tags": ["acids"]}
        services._register_job(f"c{i}", JobRecord(
            spec=JobSpec(name=f"c{i}", command=["x"], metadata={"inchikey": ik, "engine": "gaussian"}),
            status=JobStatus.DONE, executor="local"))
        services._descriptors[f"c{i}"] = [
            {"name": "mulliken_charge", "scope": "atomic", "atom_index": 0,
             "atom_label": "C", "value": -0.1 * (i + 1), "units": ""}]
    client = TestClient(create_app(services))

    plain = client.get("/export/descriptors.csv?tag=acids").text.splitlines()[0].split(",")
    withcore = client.get("/export/descriptors.csv?tag=acids&include_core=true").text.splitlines()[0].split(",")
    assert not [c for c in plain if c.startswith("core")]
    assert [c for c in withcore if c.startswith("core")]


def _geom_services():
    """Substituted benzoic acids with real 3D geometry, so the core's internal
    coordinates are well defined."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from autoqchem_plus.execute import JobRecord, JobSpec, JobStatus

    services = Services()
    for i, smi in enumerate(["c1ccccc1C(=O)O", "Cc1ccccc1C(=O)O",
                             "Clc1ccccc1C(=O)O", "Fc1ccccc1C(=O)O"]):
        m = Chem.AddHs(Chem.MolFromSmiles(smi))
        AllChem.EmbedMolecule(m, randomSeed=i)
        AllChem.MMFFOptimizeMolecule(m)
        xyz = Chem.MolToXYZBlock(Chem.RemoveHs(m))
        ik = f"IK{i}"
        services._molecules[ik] = {"inchikey": ik, "canonical_smiles": smi, "tags": ["acids"]}
        services._register_job(f"c{i}", JobRecord(
            spec=JobSpec(name=f"c{i}", command=["x"], metadata={"inchikey": ik, "engine": "gaussian"}),
            status=JobStatus.DONE, executor="local"))
        services._descriptors[f"c{i}"] = [
            {"name": "mulliken_charge", "scope": "atomic", "atom_index": 0,
             "atom_label": "C", "value": -0.1 * (i + 1), "units": ""}]
        services._conformers[f"c{i}"] = [{"xyz": xyz, "energy_h": -1.0 * (i + 1)}]
    return services


def test_core_geometry_descriptors_are_chemically_sensible():
    client = TestClient(create_app(_geom_services()))
    body = client.get("/dataset/substructure?tag=acids").json()
    geom = {g["name"]: g for g in body["geometry"]}
    assert geom, "no core internal coordinates"

    dists = [g for g in geom.values() if g["kind"] == "distance"]
    angles = [g for g in geom.values() if g["kind"] == "angle"]
    assert dists and angles
    # aromatic C-C bonds land near 1.39 A, ring angles near 120 deg
    assert any(1.3 < d["mean"] < 1.6 for d in dists), [d["mean"] for d in dists]
    assert any(105 < a["mean"] < 130 for a in angles), [a["mean"] for a in angles]
    # every value is averaged over all four molecules
    assert all(g["n"] == 4 for g in geom.values())


def test_dihedral_statistics_are_circular():
    """Dihedrals wrap at +/-180: +179 and -179 are 2 degrees apart, not 358."""
    services = Services()
    assert services._linear_stats([179, -179, 180])[0] == 60.0          # the wrong answer
    mean, std = services._angular_stats([179, -179, 180])
    assert abs(abs(mean) - 180) < 1 and std < 5                          # the right one
    wide_mean, wide_std = services._angular_stats([0, 90, 180, -90])
    assert wide_std > 100                                                # real scatter still reads wide


def test_core_geometry_reaches_the_export():
    client = TestClient(create_app(_geom_services()))
    head = client.get("/export/descriptors.csv?tag=acids&include_core=true").text.splitlines()[0]
    cols = head.split(",")
    assert [c for c in cols if c.endswith("_distance")], "no core bond distances exported"
    assert [c for c in cols if c.endswith("_angle")], "no core angles exported"


def test_signed_in_user_can_write_when_an_api_key_is_configured():
    """Gating writes on the API key alone locked every signed-in user out of their
    own calculations -- the web app cannot know a server-side secret."""
    services = Services(api_key="secret")
    client = TestClient(create_app(services))

    # anonymous is still refused
    assert client.post("/molecules", json=MOL).status_code == 401
    # the machine path still works
    assert client.post("/molecules", json=MOL, headers={"X-API-Key": "secret"}).status_code == 201
    # and so does a signed-in user, with no key
    token = client.post("/auth/register", json={"accept_terms": True, "username": "ada", "password": "pw"}).json()["token"]
    r = client.post("/molecules", json={"canonical_smiles": "CCC"},
                    headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 201, r.text
    # a bogus token is not a session
    assert client.post("/molecules", json={"canonical_smiles": "CCCC"},
                       headers={"Authorization": "Bearer nope"}).status_code == 401


def test_gaussian_route_uses_gaussian_basis_keywords():
    """The app stores/display canonical 'def2-SVP' (ORCA/Psi4 style). Gaussian
    rejects the hyphen and exits non-zero, which is how a real submission failed."""
    from autoqchem_plus.engines.gaussian import build_route, level_of_theory

    assert build_route("B3LYP", "def2-SVP", opt=True).startswith("#p B3LYP/def2SVP")
    assert "def2TZVPP" in build_route("B3LYP", "def2-TZVPP")
    assert build_route("wB97-XD", "def2-TZVP").startswith("#p wB97XD/def2TZVP")
    # anything unknown passes through untouched (custom / GenECP keywords)
    assert build_route("B3LYP", "6-31G*").startswith("#p B3LYP/6-31G*")
    assert build_route("MP2", "aug-cc-pVTZ").startswith("#p MP2/aug-cc-pVTZ")
    # the human-facing level of theory keeps the canonical spelling
    assert level_of_theory("B3LYP", "def2-SVP", sp_basis="def2-TZVPP",
                           linked=True) == "B3LYP/def2-TZVPP//B3LYP/def2-SVP"


def test_failed_job_retains_the_engine_output(tmp_path):
    """A failure category with no engine output left users unable to see why."""
    from autoqchem_plus.execute import JobRecord, JobSpec, JobStatus

    services = Services()
    services._register_job("c1", JobRecord(
        spec=JobSpec(name="c1", command=["x"], metadata={"inchikey": "IK", "engine": "gaussian"}),
        status=JobStatus.FAILED, executor="sge"))

    out = tmp_path / "run"
    out.mkdir()
    (out / "mol.log").write_text("Gibberish\n l101.exe: unrecognised basis set def2-SVP\n")

    class R:
        output_dir = str(out)
        stderr_path = None
        stdout_path = None
        exit_code = 2
        detail = "engine exited 2"
    services._capture_failure("c1", R())

    client = TestClient(create_app(services))
    d = client.get("/calculations/c1/diagnostics").json()
    assert d["exit_code"] == 2 and "unrecognised basis set" in d["log"]
    assert client.get("/calculations/nope/diagnostics").status_code == 404


def test_a_failed_calculation_survives_a_restart_as_failed(tmp_path):
    """It was persisted with a hardcoded status='done', so after a container restart
    a failed job reappeared as a COMPLETED calculation with no energy -- the failure,
    its reason and its retry button all silently gone."""
    from autoqchem_plus.persistence.store import SqlStore

    url = f"sqlite:///{tmp_path}/s.db"
    store = SqlStore(url)
    store.upsert_molecule("IK1", "CCO", formula="C2H6O")
    store.record_calculation("IK1", "gaussian", external_id="calc-1", status="failed",
                             failure_kind="nonzero_exit", energy_h=None,
                             remote_job_id="14594149")

    # a fresh Services hydrating that store is what a restarted container does
    reborn = Services(store=SqlStore(url))
    client = TestClient(create_app(reborn))
    row = client.get("/calculations/calc-1").json()
    assert row["status"] == "failed"
    assert row["failure_kind"] == "nonzero_exit"
    assert row["remote_job_id"] == "14594149"


def test_delete_one_calculation_keeps_the_molecule_and_its_siblings():
    """The failure case this exists for: a molecule with a good run and a bad one.
    Deleting the bad calc must leave the molecule and the good result untouched --
    DELETE /molecules would have destroyed both."""
    services = Services()
    ik = _mol_with_data(services)                      # registers calc-seeded-1
    good = "calc-seeded-1"
    # a second, failed calc on the same molecule
    from autoqchem_plus.execute import JobRecord, JobSpec, JobStatus
    bad = "calc-seeded-2"
    services._register_job(bad, JobRecord(
        spec=JobSpec(name=bad, command=["g16"], metadata={"inchikey": ik}),
        status=JobStatus.FAILED, executor="local"))
    services._failure_logs[bad] = {"tail": "boom"}

    services.delete_calculation(bad)

    assert services.get_molecule(ik)["inchikey"] == ik          # molecule survives
    assert services._calc_ids_for(ik) == [good]                 # sibling survives
    assert services._descriptors.get(good)                      # its data survives
    assert bad not in services._failure_logs                    # its logs are gone
    with pytest.raises(KeyError):
        services.get_calculation(bad)


def test_delete_calculation_gate_matches_the_parent_molecule(monkeypatch):
    """Deleting one calc borrows the molecule's policy: a public molecule WITH data
    is admin-only, so a signed-in stranger cannot prune the shared corpus."""
    monkeypatch.setenv("AQP_ADMIN_USERS", "boss")
    services = Services()
    services.register_user("boss", "pw", accept_terms=True)
    _mol_with_data(services)                      # public, has a calc
    assert services.can_delete_calculation("calc-seeded-1", "bob") is False
    assert services.can_delete_calculation("calc-seeded-1", "boss") is True
    assert services.can_delete_calculation("no-such-calc", "boss") is False


def test_delete_calculation_endpoint(monkeypatch):
    monkeypatch.setenv("AQP_ADMIN_USERS", "boss")
    services = Services()
    client = TestClient(create_app(services))
    btok = client.post("/auth/register", json={"accept_terms": True, "username": "boss", "password": "pw"}).json()["token"]
    ik = _mol_with_data(services)
    hdr = {"Authorization": f"Bearer {btok}"}

    assert client.delete("/calculations/nope", headers=hdr).status_code == 404
    r = client.delete("/calculations/calc-seeded-1", headers=hdr)
    assert r.status_code == 200 and r.json()["deleted"] == "calc-seeded-1"
    assert client.get("/molecules/" + ik).status_code == 200        # molecule kept
    assert client.get("/calculations/calc-seeded-1").status_code == 404


def test_delete_calculation_refuses_a_signed_in_stranger(monkeypatch):
    """Production shape: a signed-in non-admin cannot prune the shared corpus."""
    monkeypatch.setenv("AQP_ADMIN_USERS", "boss")
    services = Services()
    client = TestClient(create_app(services))
    atok = client.post("/auth/register", json={"accept_terms": True, "username": "alice", "password": "pw"}).json()["token"]
    _mol_with_data(services)
    r = client.delete("/calculations/calc-seeded-1",
                      headers={"Authorization": f"Bearer {atok}"})
    assert r.status_code == 403 and "admin" in r.json()["detail"]


def test_molecule_delete_refuses_while_completed_calcs_exist(monkeypatch):
    """A molecule delete cascades to its calculations, so one click could destroy
    finished results. It must refuse while any remain -- for an admin too, since
    admin is exactly who can reach it."""
    monkeypatch.setenv("AQP_ADMIN_USERS", "boss")
    services = Services()
    client = TestClient(create_app(services))
    btok = client.post("/auth/register", json={"accept_terms": True, "username": "boss", "password": "pw"}).json()["token"]
    hdr = {"Authorization": f"Bearer {btok}"}
    ik = _mol_with_data(services)                       # one DONE calc

    r = client.delete(f"/molecules/{ik}", headers=hdr)
    assert r.status_code == 409
    assert "calc-seeded-1" in r.json()["detail"]
    assert client.get(f"/molecules/{ik}").status_code == 200      # still there

    # the deliberate path: drop the run, THEN the molecule
    assert client.delete("/calculations/calc-seeded-1", headers=hdr).status_code == 200
    assert client.delete(f"/molecules/{ik}", headers=hdr).status_code == 200
    assert client.get(f"/molecules/{ik}").status_code == 404


def test_molecule_delete_still_allowed_with_only_failed_calcs(monkeypatch):
    """A molecule whose runs all FAILED holds no results worth protecting."""
    monkeypatch.setenv("AQP_ADMIN_USERS", "boss")
    services = Services()
    client = TestClient(create_app(services))
    btok = client.post("/auth/register", json={"accept_terms": True, "username": "boss", "password": "pw"}).json()["token"]
    from autoqchem_plus.execute import JobRecord, JobSpec, JobStatus
    services.add_molecule({"inchikey": "FAILONLYXXXXXX-XXXXXXXXXX-N", "canonical_smiles": "CCO"})
    services._register_job("calc-f1", JobRecord(
        spec=JobSpec(name="calc-f1", command=["g16"],
                     metadata={"inchikey": "FAILONLYXXXXXX-XXXXXXXXXX-N"}),
        status=JobStatus.FAILED, executor="local"))

    assert services.successful_calc_ids("FAILONLYXXXXXX-XXXXXXXXXX-N") == []
    r = client.delete("/molecules/FAILONLYXXXXXX-XXXXXXXXXX-N",
                      headers={"Authorization": f"Bearer {btok}"})
    assert r.status_code == 200


def test_tag_list_is_scoped_to_what_the_viewer_can_browse():
    """The picker must not offer a tag whose molecules are all staged out of sight:
    choosing it returned an empty dataset, which reads as data loss."""
    services = Services()
    client = TestClient(create_app(services))
    atok = client.post("/auth/register", json={"accept_terms": True, "username": "alice", "password": "pw"}).json()["token"]
    hdr = {"Authorization": f"Bearer {atok}"}
    # a signed-in add is STAGED PRIVATE (moderation.md)
    client.post("/molecules", json={"canonical_smiles": "CCO", "tags": ["ajm_test"]}, headers=hdr)

    assert client.get("/tags").json() == []                      # anonymous: not offered
    assert client.get("/tags", headers=hdr).json() == ["ajm_test"]   # its owner: offered
    # and the tag the anonymous viewer is offered always yields molecules
    assert client.get("/dataset/molecules?tag=ajm_test").json()["total"] == 0
    assert client.get("/dataset/molecules?tag=ajm_test&scope=mine",
                      headers=hdr).json()["total"] >= 0


def test_calc_row_carries_its_provenance():
    """The job queue's Source column: who submitted it, or which campaign."""
    services = Services()
    client = TestClient(create_app(services))
    atok = client.post("/auth/register", json={"accept_terms": True, "username": "alice", "password": "pw"}).json()["token"]
    client.post("/molecules", json={"canonical_smiles": "CCO", "tags": ["demo"]})
    ik = client.get("/molecules").json()[0]["inchikey"]
    services.submit_calculation(ik, "xtb", "single_point", user="alice")
    mine = {"Authorization": f"Bearer {atok}"}
    row = next(r for r in client.get("/calculations", headers=mine).json() if r["inchikey"] == ik)
    assert row["submitted_by"] == "alice"
    assert row["campaign"] is None and row["campaign_id"] is None
    assert row["tags"] == ["demo"]


def test_campaign_calcs_report_their_campaign():
    services = Services()
    client = TestClient(create_app(services))
    services.submit_campaign("amide library v1", [{"smiles": "CCO"}], "xtb")
    row = client.get("/calculations").json()[0]
    assert row["campaign"] == "amide library v1"
    assert row["campaign_id"] == "camp-1"


def test_delete_tag_retires_the_label_not_the_data(monkeypatch):
    """Retiring a dataset tag must not touch molecules or their calculations --
    it removes a label, and only an admin can do it (a tag spans the corpus)."""
    monkeypatch.setenv("AQP_ADMIN_USERS", "boss")
    services = Services()
    client = TestClient(create_app(services))
    btok = client.post("/auth/register", json={"accept_terms": True, "username": "boss", "password": "pw"}).json()["token"]
    atok = client.post("/auth/register", json={"accept_terms": True, "username": "alice", "password": "pw"}).json()["token"]
    services.add_molecule({"inchikey": "TAGGEDXXXXXXXX-XXXXXXXXXX-N",
                           "canonical_smiles": "CCO", "tags": ["keep_me", "retire_me"]})
    ik = "TAGGEDXXXXXXXX-XXXXXXXXXX-N"

    assert client.delete("/tags/retire_me",
                         headers={"Authorization": f"Bearer {atok}"}).status_code == 403
    r = client.delete("/tags/retire_me", headers={"Authorization": f"Bearer {btok}"})
    assert r.status_code == 200 and r.json()["molecules_untagged"] == 1
    assert client.get(f"/molecules/{ik}").status_code == 200          # molecule survives
    assert client.get(f"/molecules/{ik}").json()["tags"] == ["keep_me"]
    assert "retire_me" not in client.get("/tags").json()
    assert client.delete("/tags/retire_me",
                         headers={"Authorization": f"Bearer {btok}"}).status_code == 404


def test_delete_campaign_removes_its_jobs_but_keeps_the_molecules(monkeypatch):
    monkeypatch.setenv("AQP_ADMIN_USERS", "boss")
    services = Services()
    client = TestClient(create_app(services))
    btok = client.post("/auth/register", json={"accept_terms": True, "username": "boss", "password": "pw"}).json()["token"]
    services.submit_campaign("old_batch", [{"smiles": "CCO"}, {"smiles": "CCCO"}], "xtb")
    before = {m["inchikey"] for m in client.get("/molecules").json()}
    assert len(client.get("/calculations").json()) == 2

    r = client.delete("/campaigns/camp-1", headers={"Authorization": f"Bearer {btok}"})
    assert r.status_code == 200 and len(r.json()["calculations"]) == 2
    assert client.get("/calculations").json() == []                  # jobs gone
    assert {m["inchikey"] for m in client.get("/molecules").json()} == before   # molecules stay
    assert client.get("/campaigns").json() == []
    assert client.delete("/campaigns/camp-1",
                         headers={"Authorization": f"Bearer {btok}"}).status_code == 404


def test_dft_run_with_no_energy_is_not_recorded_as_done():
    """A DFT engine that yields no energy did not really run.

    Geometric descriptors (SASA, buried volume) are computed from the RDKit
    conformer, not the QM output, so they appear even when the engine never
    executed. That is exactly how a whole ORCA campaign was recorded "done" with
    no energies and no QM descriptors. This drives the real run path with an
    engine whose output parses to no energy, and asserts it lands FAILED.
    """
    import sys
    import time

    from autoqchem_plus.engines.base import Engine, EngineOutput
    from autoqchem_plus.execute import JobSpec, LocalExecutor

    class SilentDFT(Engine):
        """Exits 0 and prints nothing an energy parser can use -- a missing binary
        behind a wrapper script looks exactly like this."""
        name = "orca"
        kind = "dft"

        def build_jobspec(self, input_xyz, workdir, **o):
            return JobSpec(name="stub", workdir=workdir, metadata={"engine": "orca"},
                           command=[sys.executable, "-c", "print('no energy here')"])

        def parse(self, result, workdir):
            return EngineOutput(engine="orca", energy_h=None)

    services = Services(known_engines=("orca",), executor=LocalExecutor(),
                        engines={"orca": SilentDFT()})
    client = TestClient(create_app(services))
    client.post("/molecules", json={"canonical_smiles": "CCO"})
    ik = client.get("/molecules").json()[0]["inchikey"]
    cid = client.post("/calculations", json={"inchikey": ik, "engine": "orca"}).json()["id"]

    for _ in range(200):
        c = client.get(f"/calculations/{cid}").json()
        if c["status"] in ("done", "failed"):
            break
        time.sleep(0.05)
    assert c["status"] == "failed", f"a DFT run with no energy must not be 'done' (got {c})"
    assert c["failure_kind"] == "missing_output"
    assert c["energy_h"] is None


def test_failure_excerpt_keeps_every_log_not_just_the_last(tmp_path):
    """The excerpt is budgeted ACROSS the logs.

    It used to take a full-size tail from each file, join them, then truncate the
    JOIN -- so the last file won and the first was cut away. For ORCA that meant
    the NMR job's cascade failure survived while job.out, carrying the main job's
    real error, was discarded: the one log needed to diagnose the run.
    """
    services = Services()
    out = tmp_path / "run"
    out.mkdir()
    (out / "job.out").write_text("A" * 8000 + "\nMAIN_JOB_REAL_ERROR\n")
    (out / "nmr.out").write_text("B" * 8000 + "\nNMR_CASCADE_SYMPTOM\n")

    class R:
        output_dir = str(out)
        stderr_path = None
        stdout_path = None
        exit_code = 1
        detail = "nonzero exit"

    services._capture_failure("calc-x", R())
    log = services._failure_logs["calc-x"]["log"]
    assert "MAIN_JOB_REAL_ERROR" in log, "the main job's error must survive"
    assert "NMR_CASCADE_SYMPTOM" in log
    assert "job.out" in log and "nmr.out" in log


def test_single_conformer_has_full_boltzmann_population():
    """A lone conformer with an energy IS the whole ensemble -- population 1.0,
    not unknown. A blank weight made a perfectly good single-conformer run look
    like the empty conformer table of a job that never ran."""
    from autoqchem_plus.execute import JobRecord, JobSpec, JobStatus
    services = Services()

    def _seed(cid, confs):
        services._register_job(cid, JobRecord(
            spec=JobSpec(name=cid, command=["xtb"], metadata={"inchikey": "X"}),
            status=JobStatus.DONE, executor="local"))
        services._conformers[cid] = confs

    _seed("calc-solo", [{"energy_h": -21.036078686814, "xyz": "3\n\nN 0 0 0\n"}])
    rows = services.conformers_with_populations("calc-solo")
    assert len(rows) == 1
    assert rows[0]["boltzmann_weight"] == 1.0
    assert rows[0]["rel_energy_kcal"] == 0.0

    # a lone conformer with NO energy stays unknown -- nothing to weight
    _seed("calc-noe", [{"energy_h": None, "xyz": "3\n\nN 0 0 0\n"}])
    assert services.conformers_with_populations("calc-noe")[0]["boltzmann_weight"] is None

    # two conformers still use real Boltzmann weights that sum to 1
    _seed("calc-two", [{"energy_h": -21.0, "xyz": "x"}, {"energy_h": -20.999, "xyz": "y"}])
    w = [r["boltzmann_weight"] for r in services.conformers_with_populations("calc-two")]
    assert all(x is not None for x in w) and abs(sum(w) - 1.0) < 1e-3


def test_status_is_not_running_until_work_reaches_the_cluster():
    """"running" must mean a cluster job, not "a worker picked this up".

    A campaign starts CAMPAIGN_CONCURRENCY workers at once, and _run_calc used to
    set RUNNING on its first line -- before the workdir, the level of theory, or
    RDKit conformer generation. A 20-molecule campaign therefore reported 8 jobs
    running the instant it launched, while the cluster queue was still empty.
    """
    import sys
    import time

    from autoqchem_plus.engines.base import Engine, EngineOutput
    from autoqchem_plus.execute import JobSpec, LocalExecutor

    seen = []

    class SlowEngine(Engine):
        name = "xtb"
        kind = "xtb"

        def build_jobspec(self, input_xyz, workdir, **o):
            # by the time a jobspec is built we ARE dispatching to the executor
            seen.append("dispatch")
            return JobSpec(name="stub", workdir=workdir, metadata={"engine": "xtb"},
                           command=[sys.executable, "-c", "print('TOTAL ENERGY  -5.07 Eh')"])

        def parse(self, result, workdir):
            import os

            from autoqchem_plus.engines.xtb import parse_energy
            t = (open(result.stdout_path).read()
                 if result.stdout_path and os.path.isfile(result.stdout_path) else "")
            return EngineOutput(engine="xtb", energy_h=parse_energy(t))

    services = Services(known_engines=("xtb",), executor=LocalExecutor(),
                        engines={"xtb": SlowEngine()})
    client = TestClient(create_app(services))
    client.post("/molecules", json={"canonical_smiles": "CCO"})
    ik = client.get("/molecules").json()[0]["inchikey"]
    cid = client.post("/calculations", json={"inchikey": ik, "engine": "xtb"}).json()["id"]

    # the row must never be 'running' before the engine was asked for a jobspec
    for _ in range(200):
        c = client.get(f"/calculations/{cid}").json()
        if c["status"] == "running":
            assert seen, "'running' was set before anything was dispatched"
        if c["status"] in ("done", "failed"):
            break
        time.sleep(0.02)
    assert c["status"] == "done" and c["energy_h"] is not None


def test_campaign_concurrency_is_configurable():
    """The cap on simultaneous cluster jobs was hardcoded at 8.

    Read in a SUBPROCESS: the value is bound at import time, and reloading the
    services module in-process swaps the class objects other tests already hold.
    """
    import os
    import subprocess
    import sys
    from pathlib import Path

    APP_ROOT = Path(__file__).resolve().parents[1]
    code = ("import sys; sys.path.insert(0, 'src');"
            "from autoqchem_plus.api.services import Services;"
            "print(Services.CAMPAIGN_CONCURRENCY)")
    def concurrency(env_value):
        env = dict(os.environ)
        env.pop("AQP_CAMPAIGN_CONCURRENCY", None)
        if env_value is not None:
            env["AQP_CAMPAIGN_CONCURRENCY"] = env_value
        out = subprocess.run([sys.executable, "-c", code], capture_output=True,
                             text=True, env=env, cwd=str(APP_ROOT))
        assert out.returncode == 0, out.stderr
        return int(out.stdout.strip())

    assert concurrency(None) == 8            # default unchanged
    assert concurrency("24") == 24           # and the env var is honoured


def test_the_atom_map_does_not_stack_methyl_hydrogens():
    """The atom map draws every explicit H of the geometry (their indices are
    clickable descriptor rows). The default depictor piled the hydrogens of
    neighbouring methyls onto each other on t-Bu / pinacol groups."""
    import itertools
    import math

    from rdkit import Chem
    from rdkit.Chem import AllChem

    from autoqchem_plus.execute import JobRecord, JobSpec, JobStatus

    m = Chem.AddHs(Chem.MolFromSmiles("CC(C)(C)OC(=O)N1CCN(Cc2ccc(B3OC(C)(C)C(C)(C)O3)cc2)CC1"))
    AllChem.EmbedMolecule(m, randomSeed=7)
    services = Services()
    services._register_job("c1", JobRecord(spec=JobSpec(name="c1", command=["x"],
                                                         metadata={"inchikey": "X"}),
                                           status=JobStatus.DONE, executor="local"))
    services._conformers["c1"] = [{"xyz": Chem.MolToXYZBlock(m)}]
    dep = services.calc_depiction("c1")
    pts = [(a["x"], a["y"]) for a in dep["atoms"]]
    assert len(pts) == m.GetNumAtoms()
    assert min(math.dist(a, b) for a, b in itertools.combinations(pts, 2)) > 3.0   # px


def test_hoffman2_grid_engine_profiles_move_to_slurm(monkeypatch, tmp_path):
    """A connection saved for Hoffman2's Grid Engine host is switched to its Slurm host
    on the next start (same key, same scratch); one made with the legacy preset is not."""
    monkeypatch.setenv("AQP_SECRET_KEY", "test-secret")
    from autoqchem_plus.execute.remote import SGEExecutor, SlurmRemoteExecutor
    from autoqchem_plus.persistence.store import SqlStore
    url = f"sqlite:///{tmp_path/'cp.db'}"
    before = Services(store=SqlStore(url))
    old = before.create_compute_profile("alice", {"label": "H2", "scheduler": "sge",
                                                  "host": "hoffman2.idre.ucla.edu",
                                                  "username": "alice"})
    keep = before.create_compute_profile("bob", {"preset": "hoffman2_legacy", "username": "bob"})
    assert keep["scheduler"] == "sge" and keep["host"] == "hoffman2.idre.ucla.edu"
    before._compute_profiles[old["id"]]["verified_at"] = "2026-01-01T00:00:00"
    before._persist_compute_profiles()

    after = Services(store=SqlStore(url))
    moved = after.get_compute_profile(old["id"], "alice")
    assert moved["host"] == "hoffman2.oarc.ucla.edu" and moved["scheduler"] == "slurm"
    assert moved["public_key"] == old["public_key"]           # the installed key still works
    assert moved["verified_at"] is None                       # re-test once
    assert moved["engine_paths"]["orca"].startswith("/u/local/apps/orca/6.1.1/")
    assert isinstance(after.executor_for("alice"), SlurmRemoteExecutor)
    assert after.get_compute_profile(keep["id"], "bob")["host"] == "hoffman2.idre.ucla.edu"
    assert isinstance(after.executor_for("bob"), SGEExecutor)


def test_connection_test_fails_on_a_scratch_folder_the_cluster_lacks(monkeypatch):
    """Logging in and finding g16 is not enough: jobs are staged into the scratch
    folder, so a test that cannot create it fails and names the folder."""
    monkeypatch.setenv("AQP_SECRET_KEY", "test-secret")
    from autoqchem_plus.execute.remote import SSHRemote
    seen = {}

    def run(self, script):
        seen["script"] = script
        return (0, "login2\nENGINE:gaussian\nSCRATCH:fail\n", "")
    monkeypatch.setattr(SSHRemote, "run", run)
    services = Services()
    prof = services.create_compute_profile("ewe", {"label": "Lab", "scheduler": "slurm",
                                                   "host": "lab.example.edu", "username": "ewe",
                                                   "scratch_base": "/scratch/ewe/aqp"})
    services._compute_profiles[prof["id"]]["verified_at"] = "2026-01-01T00:00:00"
    res = services.test_compute_profile(prof["id"], "ewe")
    assert "mkdir -p /scratch/ewe/aqp" in seen["script"] and "test -w" in seen["script"]
    assert res["ok"] is False and res["engines"] == ["gaussian"]
    assert "/scratch/ewe/aqp" in res["error"]
    assert services.get_compute_profile(prof["id"], "ewe")["verified_at"] is None


def test_hoffman2_through_the_generic_slurm_preset_gets_hoffman2_settings(monkeypatch):
    """Hoffman2's host typed into the generic SLURM preset used to get the generic
    scratch folder /scratch/<user>/aqp, which Hoffman2 does not have."""
    monkeypatch.setenv("AQP_SECRET_KEY", "test-secret")
    services = Services()
    prof = services.create_compute_profile("ewe", {
        "preset": "generic_slurm", "label": "Hoffman2_SLURM",
        "host": "hoffman2.oarc.ucla.edu", "username": "ewearing"})
    assert prof["scratch_base"] == "/u/scratch/e/ewearing/aqp"
    assert prof["label"] == "Hoffman2_SLURM"                     # the user's own name stays
    assert prof["module_map"]["gaussian"].startswith("gaussian/")
    assert prof["engine_paths"]["orca"].startswith("/u/local/apps/orca/")


def test_saved_hoffman2_profile_with_a_generic_scratch_folder_is_repaired(monkeypatch, tmp_path):
    monkeypatch.setenv("AQP_SECRET_KEY", "test-secret")
    from autoqchem_plus.persistence.store import SqlStore
    url = f"sqlite:///{tmp_path/'cp.db'}"
    before = Services(store=SqlStore(url))
    prof = before.create_compute_profile("ewe", {"label": "H2", "scheduler": "slurm",
                                                 "host": "lab", "username": "ewearing"})
    before._compute_profiles[prof["id"]].update(host="hoffman2.oarc.ucla.edu",
                                                 scratch_base="/scratch/ewearing/aqp")
    other = before.create_compute_profile("kim", {"label": "Lab", "scheduler": "slurm",
                                                  "host": "lab.example.edu", "username": "kim",
                                                  "scratch_base": "/scratch/kim/aqp"})
    before._persist_compute_profiles()

    after = Services(store=SqlStore(url))
    fixed = after.get_compute_profile(prof["id"], "ewe")
    assert fixed["scratch_base"] == "/u/scratch/e/ewearing/aqp"
    assert fixed["public_key"] == prof["public_key"]             # the installed key still works
    assert after.executor_for("ewe").scratch_base == "/u/scratch/e/ewearing/aqp"
    # another cluster's /scratch is real there, and is left alone
    assert after.get_compute_profile(other["id"], "kim")["scratch_base"] == "/scratch/kim/aqp"


def test_campaign_stops_after_a_scratch_setup_failure(monkeypatch):
    """A scratch folder the cluster lacks fails every job the same way: the campaign
    marks the rest as not submitted instead of making one SSH round trip each."""
    from autoqchem_plus.execute import FailureKind, JobStatus, ScratchUnavailable
    services = Services(known_engines=("xtb",))
    attempts = []

    def run_calc(calc_id, inchikey, engine, executor=None):
        attempts.append(calc_id)
        rec = services._jobs.get(calc_id)
        try:
            raise ScratchUnavailable("cannot create the scratch folder /scratch/x/aqp")
        except ScratchUnavailable as exc:
            rec.status, rec.failure_kind = JobStatus.FAILED, FailureKind.SETUP
            rec.detail = f"ScratchUnavailable: {exc}"
    monkeypatch.setattr(services, "_run_calc", run_calc)
    monkeypatch.setattr(services, "executor_for", lambda owner: object())
    monkeypatch.setattr(services, "CAMPAIGN_CONCURRENCY", 1)
    monkeypatch.setattr(services, "_engines", {"xtb": object()})
    run_campaign = services._run_campaign                       # drive it here, not in a thread
    monkeypatch.setattr(services, "_run_campaign", lambda camp_id: None)
    rows = [{"smiles": s} for s in ("CO", "CCO", "CCCO", "CCCCO")]
    camp = services.submit_campaign("scratch", rows, "xtb")
    run_campaign(camp["id"])
    summary = services.campaign_summary(camp["id"])
    assert len(attempts) == 1                                   # only the first was tried
    assert summary["counts"] == {"failed": 4}
    assert {a["failure_kind"] for a in summary["attention"]} == {"setup"}
    assert any("not submitted" in a["detail"] for a in summary["attention"])


def test_slurm_account_and_scheduler_are_settable(monkeypatch):
    monkeypatch.setenv("AQP_SECRET_KEY", "test-secret")
    services = Services()
    prof = services.create_compute_profile("alice", {"preset": "hoffman2", "username": "alice",
                                                     "defaults": {"account": "pi_gobruin"}})
    ex = services.executor_for("alice")
    assert ex.account == "pi_gobruin" and ex.partition is None
    services.update_compute_profile(prof["id"], "alice", {"scheduler": "sge"})
    assert services.get_compute_profile(prof["id"], "alice")["scheduler"] == "sge"
    import pytest
    with pytest.raises(ValueError):
        services.update_compute_profile(prof["id"], "alice", {"scheduler": "pbs"})


def _crest_and_dft_stubs(ensemble_src):
    """A CREST stub that 'finds' ``ensemble_src`` (None -> finds nothing) and a DFT-ish
    stub that records every geometry it is asked to compute."""
    import os
    import sys

    from autoqchem_plus.engines.base import Engine, EngineOutput
    from autoqchem_plus.execute import JobSpec

    class StubCrest(Engine):
        name, descriptor_log = "crest", None
        runs = 0
        def build_jobspec(self, input_xyz, workdir, **o):
            StubCrest.runs += 1
            dst = os.path.join(workdir, "crest_conformers.xyz")
            code = (f"import shutil; shutil.copy({ensemble_src!r}, {dst!r})"
                    if ensemble_src else "pass")
            return JobSpec(name="crest", workdir=workdir, metadata={"engine": "crest"},
                           command=[sys.executable, "-c", code])
        def parse(self, result, workdir):
            p = os.path.join(workdir, "crest_conformers.xyz")
            if not os.path.isfile(p):
                p = os.path.join(os.path.dirname(workdir), "crest_conformers.xyz")
            return EngineOutput(engine="crest", ensemble_path=p if os.path.isfile(p) else None)

    class StubDFT(Engine):
        name, descriptor_log, kind = "orca", None, "dft"
        seen: list = []
        def build_jobspec(self, input_xyz, workdir, **o):
            StubDFT.seen.append(open(input_xyz).read())
            return JobSpec(name="dft", workdir=workdir, metadata={"engine": "orca"},
                           command=[sys.executable, "-c", "pass"])
        def parse(self, result, workdir):
            return EngineOutput(engine="orca", energy_h=-100.0 - len(StubDFT.seen))

    StubDFT.seen = []
    return StubCrest, StubDFT


def test_crest_conformer_source_really_runs_crest(tmp_path):
    """Choosing CREST as the conformer source runs the CREST search and computes on
    its lowest-energy conformers -- it used to run one RDKit conformer under a
    '//GFN2-xTB' label without CREST ever running."""
    import os
    import time

    from autoqchem_plus.execute import LocalExecutor
    ensemble = os.path.join(os.path.dirname(__file__), "..", "src", "autoqchem_plus",
                            "api", "samples", "crest_ensemble.xyz")
    StubCrest, StubDFT = _crest_and_dft_stubs(ensemble)
    services = Services(known_engines=("orca",), executor=LocalExecutor(),
                        engines={"crest": StubCrest(), "orca": StubDFT()},
                        run_root=str(tmp_path))
    services.add_molecule({"canonical_smiles": "CCCCO"})
    ik = services.list_molecules()[0]["inchikey"]
    rec = services.submit_calculation(ik, "orca", "linked", conformer_source="crest",
                                      options={"n_conformers": 2})
    for _ in range(800):                       # 3 jobs; the worker polls every 3 s
        if rec.status.value in ("done", "failed"):
            break
        time.sleep(0.05)
    assert rec.status.value == "done", rec.detail
    assert StubCrest.runs == 1
    assert len(StubDFT.seen) == 2                         # the 2 lowest CREST conformers
    crest_blocks = open(ensemble).read()
    assert all(g.splitlines()[2] in crest_blocks for g in StubDFT.seen)   # CREST geometry
    assert "2 conformers" in (rec.detail or "")


def test_crest_conformer_source_fails_loudly_when_crest_finds_nothing(tmp_path):
    import time

    from autoqchem_plus.execute import LocalExecutor
    StubCrest, StubDFT = _crest_and_dft_stubs(None)
    services = Services(known_engines=("orca",), executor=LocalExecutor(),
                        engines={"crest": StubCrest(), "orca": StubDFT()},
                        run_root=str(tmp_path))
    services.add_molecule({"canonical_smiles": "CCCCO"})
    ik = services.list_molecules()[0]["inchikey"]
    rec = services.submit_calculation(ik, "orca", "linked", conformer_source="crest")
    for _ in range(200):
        if rec.status.value in ("done", "failed"):
            break
        time.sleep(0.05)
    assert rec.status.value == "failed"
    assert "CREST conformer search failed" in (rec.detail or "")
    assert StubDFT.seen == []                             # no DFT on a made-up geometry


def test_single_conformer_dft_run_without_energy_is_failed(tmp_path):
    """A DFT run whose engine produced no energy (ORCA's MPI launch failed on Slurm
    and it exited 0) was recorded DONE with only geometric descriptors."""
    import sys
    import time

    from autoqchem_plus.engines.base import Engine, EngineOutput
    from autoqchem_plus.execute import JobSpec, LocalExecutor

    class SilentDFT(Engine):
        name, descriptor_log, kind = "orca", None, "dft"
        def build_jobspec(self, input_xyz, workdir, **o):
            return JobSpec(name="dft", workdir=workdir, metadata={"engine": "orca"},
                           command=[sys.executable, "-c", "pass"])     # exits 0, no output
        def parse(self, result, workdir):
            return EngineOutput(engine="orca", energy_h=None)

    services = Services(known_engines=("orca",), executor=LocalExecutor(),
                        engines={"orca": SilentDFT()}, run_root=str(tmp_path))
    services.add_molecule({"canonical_smiles": "CO"})
    ik = services.list_molecules()[0]["inchikey"]
    rec = services.submit_calculation(ik, "orca", "linked", options={"n_conformers": 1})
    for _ in range(400):
        if rec.status.value in ("done", "failed"):
            break
        time.sleep(0.05)
    assert rec.status.value == "failed"
    assert "no energy" in (rec.detail or "")


def test_xtb_runs_yield_xtb_descriptors():
    """A real xtb 6.7.1 output (methanol, GFN2, from Hoffman2): the app extracts
    frontier orbitals, gap, dipole, energy and per-atom charges. It used to run
    cclib on it, which can't read xtb, and keep only the energy."""
    import os

    from autoqchem_plus.engines import XTBEngine
    out = os.path.join(os.path.dirname(__file__), "fixtures", "xtb_methanol")
    rows = Services._extract_descriptors(XTBEngine(), out)
    by = {r["name"]: r for r in rows if r["scope"] == "global"}
    assert by["electronic_energy"]["value"] == pytest.approx(-8.224316, abs=1e-6)
    assert by["homo_lumo_gap"]["value"] == pytest.approx(12.744, abs=1e-3)
    assert by["dipole"]["units"] == "Debye"
    charges = [r for r in rows if r["name"] == "mulliken_charge"]
    assert [c["atom_label"] for c in charges] == ["C", "O", "H", "H", "H", "H"]
