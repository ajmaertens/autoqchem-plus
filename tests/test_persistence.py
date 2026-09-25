"""Tests for the durable persistence layer (SQLite + filesystem blobs)."""
import os

import pytest

pytest.importorskip("sqlalchemy")

from autoqchem_plus.persistence import FilesystemBlobStore, SqlStore, sha256_hex


def test_sqlstore_roundtrip_and_durability(tmp_path):
    url = f"sqlite:///{tmp_path/'aqp.db'}"
    store = SqlStore(url)
    store.upsert_molecule("KEY1", "CCO", inchi="InChI=1S/...", formula="C2H6O",
                          tags=["alcohols", "demo"])
    cid = store.record_calculation("KEY1", "gaussian", energy_h=-76.32, executor="sge",
        descriptors=[{"name": "homo_energy", "scope": "global", "value": -8.2, "units": "eV"},
                     {"name": "mulliken_charge", "scope": "atomic", "atom_index": 0,
                      "atom_label": "O", "value": -0.8, "units": "e"}])

    # NEW store instance on the SAME db file -> data must persist (durability)
    reopened = SqlStore(url)
    mols = reopened.list_molecules()
    assert len(mols) == 1 and mols[0]["inchikey"] == "KEY1"
    assert mols[0]["tags"] == ["alcohols", "demo"] and mols[0]["n_calcs"] == 1
    descs = reopened.calculation_descriptors(cid)
    assert {d["name"] for d in descs} == {"homo_energy", "mulliken_charge"}
    assert reopened.counts() == {"molecules": 1, "calculations": 1, "descriptors": 2}


def test_sqlstore_upsert_merges_tags_no_duplicate(tmp_path):
    store = SqlStore(f"sqlite:///{tmp_path/'a.db'}")
    store.upsert_molecule("K", "CCO", tags=["a"])
    store.upsert_molecule("K", "CCO", tags=["b"])          # same molecule, new tag
    mols = store.list_molecules()
    assert len(mols) == 1 and mols[0]["tags"] == ["a", "b"]
    assert store.list_tags() == ["a", "b"]


def test_sqlstore_query_by_tag_and_substructure(tmp_path):
    store = SqlStore(f"sqlite:///{tmp_path/'q.db'}")
    store.upsert_molecule("A", "CCO", tags=["alcohols"])
    store.upsert_molecule("B", "c1ccccc1", tags=["arenes"])
    assert {m["inchikey"] for m in store.list_molecules(tag="alcohols")} == {"A"}
    assert {m["inchikey"] for m in store.list_molecules(substructure="[OX2H]")} == {"A"}
    with pytest.raises(ValueError):
        store.list_molecules(substructure="%%%")


def test_filesystem_blob_store_content_addressed_dedup(tmp_path):
    blobs = FilesystemBlobStore(str(tmp_path / "blobs"))
    data = b"xtb TOTAL ENERGY -5.07 Eh\n"
    k1 = blobs.put(data)
    k2 = blobs.put(data)                     # identical -> same key, stored once
    assert k1 == k2 == sha256_hex(data)
    assert blobs.get(k1) == data and blobs.exists(k1)
    assert blobs.get("deadbeef") is None
    # exactly one file on disk for the deduped blob
    files = [f for _, _, fs in os.walk(tmp_path / "blobs") for f in fs]
    assert len(files) == 1


def test_legacy_importer_parsing_without_connection():
    """descriptor_rows / geometry_xyz / representative on legacy-shaped docs (no Mongo)."""
    from autoqchem_plus.persistence import LegacyMongoImporter as L
    confs = [
        {"weight": 0.2, "labels": ["O", "H", "H"],
         "descriptors": {"E_scf": -76.4, "homo_energy": -0.3, "converged": True, "stoich": "H2O"},
         "atom_descriptors": {"Mulliken_charge": [-0.8, 0.4, 0.4], "VBur": [10.0, 1.0, 1.0],
                              "X": [0.0, 0.7, -0.7], "Y": [0.0, 0.0, 0.0], "Z": [0.1, -0.5, -0.5]}},
        {"weight": 0.8, "labels": ["O", "H", "H"],
         "descriptors": {"E_scf": -76.41, "homo_energy": -0.31, "converged": True},
         "atom_descriptors": {"Mulliken_charge": [-0.82, 0.41, 0.41],
                              "X": [0.0, 0.75, -0.75], "Y": [0.0, 0.0, 0.0], "Z": [0.12, -0.48, -0.48]}},
    ]
    rep = L.representative(confs)
    assert rep["weight"] == 0.8                          # highest-weight conformer
    rows = L.descriptor_rows(rep)
    g = {r["name"]: r["value"] for r in rows if r["scope"] == "global"}
    assert g["E_scf"] == -76.41 and "converged" not in g  # bools/strings skipped
    atomic = [r for r in rows if r["scope"] == "atomic"]
    assert {r["name"] for r in atomic} == {"Mulliken_charge"}   # X/Y/Z excluded; VBur absent here
    assert atomic[0]["atom_label"] == "O"
    xyz = L.geometry_xyz(rep)
    assert xyz.startswith("3\n") and "O 0.000000" in xyz


def test_seed_services_from_bundle():
    from autoqchem_plus.api.services import Services
    from autoqchem_plus.persistence.bundle import seed_services_from_data

    services = Services(known_engines=("gaussian",))
    data = {"molecules": [
        {"canonical_smiles": "CCN", "tags": ["amines"], "engine": "gaussian", "energy_h": -135.1,
         "descriptors": [{"name": "homo_energy", "scope": "global", "atom_index": None,
                          "atom_label": None, "value": -6.2, "units": "eV"},
                         {"name": "npa_charge", "scope": "atomic", "atom_index": 1,
                          "atom_label": "N", "value": -0.8, "units": "e"}],
         "conformers": [{"energy_h": -135.1, "xyz": "2\n\nC 0 0 0\nN 0 0 1.47\n"}]},
        {"canonical_smiles": "CCCN", "tags": ["amines"], "engine": "gaussian",
         "descriptors": [], "conformers": []},
    ]}
    n = seed_services_from_data(services, data)
    assert n == 2
    mols = services.browse_molecules(tag="amines")
    assert len(mols) == 2
    ccn = next(m for m in mols if m["canonical_smiles"] == "CCN")
    assert ccn["n_calcs"] == 1 and ccn["calc_id"]
    rows = services.get_descriptors(ccn["calc_id"])
    assert any(r["name"] == "homo_energy" for r in rows)


def test_seed_multiengine_bundle_exposes_per_engine_calcs_and_rmsd():
    """A molecule with a `calcs` list becomes one calculation per engine, and the
    xtb/mlip calcs surface their geometry RMSD vs DFT (the multi-engine demo)."""
    from autoqchem_plus.api.services import Services
    from autoqchem_plus.persistence.bundle import seed_services_from_data

    services = Services(known_engines=("gaussian", "xtb", "mlip"))
    data = {"molecules": [{
        "canonical_smiles": "CCN", "tags": ["amines"], "calcs": [
            {"engine": "gaussian", "energy_h": -135.1, "workflow": "linked",
             "level_of_theory": "PBE1PBE/6-311+G(d,p)//PBE1PBE/6-31G(d)",
             "descriptors": [{"name": "homo_energy", "scope": "global", "atom_index": None,
                              "atom_label": None, "value": -6.2, "units": "eV"}],
             "conformers": [{"energy_h": -135.1, "xyz": "2\n\nC 0 0 0\nN 0 0 1.47\n"}]},
            {"engine": "xtb", "energy_h": -11.4, "workflow": "opt", "rmsd_vs_dft": 0.051,
             "descriptors": [], "conformers": [{"energy_h": -11.4, "xyz": "2\n\nC 0 0 0\nN 0 0 1.48\n"}]},
            {"engine": "mlip", "energy_h": -135.2, "workflow": "opt", "rmsd_vs_dft": 0.005,
             "mlip_model": "esen-sm", "conformer_source": "rdkit",
             "descriptors": [], "conformers": [{"energy_h": -135.2, "xyz": "2\n\nC 0 0 0\nN 0 0 1.47\n"}]},
        ]}]}
    for c in data["molecules"][0]["calcs"]:      # all seeded from RDKit geometries
        c.setdefault("conformer_source", "rdkit")
    assert seed_services_from_data(services, data) == 1

    mols = services.browse_molecules(tag="amines")
    assert len(mols) == 1 and mols[0]["n_calcs"] == 3
    # representative calc prefers the one with descriptors (Gaussian)
    assert any(r["name"] == "homo_energy" for r in services.get_descriptors(mols[0]["calc_id"]))

    calcs = {c["engine"]: c for c in services.list_calculations()
             if c["inchikey"] == mols[0]["inchikey"]}
    assert set(calcs) == {"gaussian", "xtb", "mlip"}
    assert calcs["gaussian"]["rmsd_vs_dft"] is None
    assert calcs["xtb"]["rmsd_vs_dft"] == 0.051
    assert calcs["mlip"]["rmsd_vs_dft"] == 0.005
    # DFT level of theory surfaces on the Gaussian calc; None for the cheap engines
    assert calcs["gaussian"]["level_of_theory"] == "PBE1PBE/6-311+G(d,p)//PBE1PBE/6-31G(d)"
    assert calcs["xtb"]["level_of_theory"] is None
    # conformer treatment + the specific MLIP model surface for the detail view
    assert all(calcs[e]["conformer_source"] == "rdkit" for e in ("gaussian", "xtb", "mlip"))
    assert calcs["mlip"]["mlip_model"] == "esen-sm"
    assert calcs["gaussian"]["mlip_model"] is None


def test_services_persist_and_hydrate_round_trip(tmp_path):
    from autoqchem_plus.api.services import Services
    from autoqchem_plus.persistence.store import SqlStore

    url = f"sqlite:///{tmp_path}/rt.db"
    s1 = Services(known_engines=("gaussian",), store=SqlStore(url))
    m = s1.add_molecule({"canonical_smiles": "CCO", "tags": ["alcohols"]})
    s1.add_completed_calc(
        m["inchikey"], "gaussian",
        descriptors=[{"name": "homo_energy", "scope": "global", "atom_index": None,
                      "atom_label": None, "value": -6.1, "units": "eV"}],
        conformers=[{"energy_h": -155.0, "xyz": "3\n\nC 0 0 0\nC 0 0 1.5\nO 0 0 3.0\n"}],
        energy_h=-155.0)
    s1.register_user("alice", "pw123456", accept_terms=True)
    s1.create_project("alice", "proj A", is_public=True)

    # a fresh Services on the same DB must rebuild the whole working set
    s2 = Services(known_engines=("gaussian",), store=SqlStore(url))
    mols = s2.browse_molecules()
    assert len(mols) == 1 and mols[0]["has_descriptors"]
    cid = mols[0]["calc_id"]
    assert s2.calculation_energy(cid) == -155.0
    assert any(d["name"] == "homo_energy" for d in s2.get_descriptors(cid))
    assert s2.get_conformers(cid) and s2.get_conformers(cid)[0].get("xyz")
    assert s2._users.exists("alice")
    assert [p["name"] for p in s2.list_projects("alice")] == ["proj A"]
    # new calc ids continue past the hydrated ones (no collision)
    assert s2._counter >= 1


def test_import_batch_bulk_migration(tmp_path):
    """Bulk legacy-style import: dedups molecules, appends calcs, merges tags,
    and the heavy rows come back via calc_payload (the phase-5 migration path)."""
    st = SqlStore(f"sqlite:///{tmp_path/'imp.db'}")
    n = st.import_batch([
        {"inchikey": "AAA-1", "canonical_smiles": "CCO", "tags": ["t"], "engine": "gaussian",
         "workflow": "legacy", "external_id": "legacy-1", "energy_h": -1.0,
         "descriptors": [{"name": "homo", "scope": "global", "atom_index": None,
                          "atom_label": None, "value": -8.0, "units": "eV"}],
         "conformers": [{"energy_h": -1.0, "xyz": "1\n\nH 0 0 0\n"}]},
        {"inchikey": "BBB-2", "canonical_smiles": "CCN", "tags": ["t"], "engine": "gaussian",
         "workflow": "legacy", "external_id": "legacy-2", "descriptors": [], "conformers": []},
    ])
    assert n == 2 and st.count_molecules() == 2 and st.count_molecules(tag="t") == 2

    pay = st.calc_payload("legacy-1")
    assert pay["descriptors"][0]["name"] == "homo" and pay["conformers"]

    # re-import the same molecule under a new tag -> dedup molecule, merge tag
    st.import_batch([{"inchikey": "AAA-1", "canonical_smiles": "CCO", "tags": ["t2"],
                      "engine": "gaussian", "workflow": "legacy", "external_id": "legacy-3",
                      "descriptors": [], "conformers": []}])
    assert st.count_molecules() == 2
    row = next(r for r in st.list_molecules_page(limit=10) if r["inchikey"] == "AAA-1")
    assert set(row["tags"]) >= {"t", "t2"}


def test_delete_calculation_is_surgical(tmp_path):
    """Dropping one calc takes its descriptors with it and leaves the molecule and
    its other calculations standing -- the durable half of pruning a failed run."""
    store = SqlStore(f"sqlite:///{tmp_path/'aqp.db'}")
    store.upsert_molecule("KEY1", "CCO")
    store.record_calculation("KEY1", "gaussian", external_id="calc-good", energy_h=-76.3,
                             descriptors=[{"name": "homo_energy", "scope": "global",
                                           "value": -8.2, "units": "eV"}])
    store.record_calculation("KEY1", "xtb", external_id="calc-bad", status="failed",
                             failure_kind="nonzero_exit",
                             descriptors=[{"name": "homo_energy", "scope": "global",
                                           "value": -1.0, "units": "eV"}])
    assert store.counts() == {"molecules": 1, "calculations": 2, "descriptors": 2}

    assert store.delete_calculation("calc-bad") is True
    assert store.delete_calculation("calc-bad") is False          # already gone
    assert store.counts() == {"molecules": 1, "calculations": 1, "descriptors": 1}
    assert store.calc_payload("calc-good")["energy_h"] == -76.3   # sibling intact
    assert store.calc_payload("calc-bad") is None


def test_remove_tag_survives_a_restart(tmp_path):
    """upsert_molecule MERGES tags, so it can never remove one. Without a real
    detach the retired tag reappears the moment the app rehydrates."""
    url = f"sqlite:///{tmp_path/'aqp.db'}"
    store = SqlStore(url)
    store.upsert_molecule("KEY1", "CCO", tags=["keep_me", "retire_me"])
    store.upsert_molecule("KEY2", "CCCO", tags=["retire_me"])
    assert set(store.list_tags()) == {"keep_me", "retire_me"}

    assert store.remove_tag("retire_me") == 2
    assert store.remove_tag("retire_me") == 0            # idempotent

    reopened = SqlStore(url)                              # fresh instance = a restart
    assert reopened.list_tags() == ["keep_me"]
    mols = {m["inchikey"]: m for m in reopened.list_molecules()}
    assert mols["KEY1"]["tags"] == ["keep_me"] and mols["KEY2"]["tags"] == []
    assert reopened.counts()["molecules"] == 2            # molecules untouched
