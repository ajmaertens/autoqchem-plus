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
