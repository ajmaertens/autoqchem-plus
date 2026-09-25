"""Engine outputs: archived per run (logs, inputs, final geometry; no checkpoints),
scrubbed of the cluster account, durable across restarts, downloadable per run and
as a batch from the same run the other exports use."""
import csv
import io
import os
import sys
import tarfile
import zipfile

from fastapi.testclient import TestClient

from autoqchem_plus.api import create_app
from autoqchem_plus.api.services import Services
from autoqchem_plus.engines.base import Engine, EngineOutput
from autoqchem_plus.execute import JobSpec, LocalExecutor
from autoqchem_plus.persistence import SqlStore
from autoqchem_plus.persistence.blobs import FilesystemBlobStore

SCRATCH = "/u/scratch/a/jdoe/aqp"


class _Engine(Engine):
    """Writes a log naming the account and scratch path, and a big binary checkpoint."""
    name, kind, descriptor_log = "orca", "xtb", None

    def build_jobspec(self, input_xyz, workdir, **kw):
        code = (
            "import os\n"
            f"open('job.out','w').write('run by jdoe@hoffman2.idre.ucla.edu in {SCRATCH}/calc-1-1-abcd\\n"
            "FINAL SINGLE POINT ENERGY -76.40\\n')\n"
            "open('job.gbw','wb').write(os.urandom(2048))\n")
        return JobSpec(name="stub", workdir=workdir, command=[sys.executable, "-c", code])

    def parse(self, result, workdir):
        return EngineOutput(engine="orca", energy_h=-76.4)


class _ClusterExecutor(LocalExecutor):
    """A local executor that knows the cluster identity a real SSH one would."""
    class remote:
        user, host = "jdoe", "hoffman2.idre.ucla.edu"
    scratch_base = SCRATCH


def _services(tmp_path, url=None):
    return Services(known_engines=("orca",), engines={"orca": _Engine()},
                    run_root=str(tmp_path / "runs"),
                    outputs=FilesystemBlobStore(str(tmp_path / "blobs")),
                    store=SqlStore(url) if url else None)


def _run(s, smiles="O", tags=("set",)):
    ik = s.add_molecule({"canonical_smiles": smiles, "tags": list(tags)})["inchikey"]
    cid = s.calculation_id(s.submit_calculation(ik, "orca", "single_point",
                                                options={"n_conformers": "1"}))
    s._run_calc(cid, ik, "orca", _ClusterExecutor())
    return ik, cid


def _members(blob):
    tar = tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz")
    return {m.name: tar.extractfile(m).read().decode() for m in tar.getmembers()}


def test_a_run_keeps_its_logs_and_inputs_but_not_checkpoints(tmp_path):
    s = _services(tmp_path)
    ik, cid = _run(s)
    files = _members(TestClient(create_app(s)).get(f"/calculations/{cid}/outputs.tar.gz").content)
    names = sorted(os.path.basename(n) for n in files)
    assert "job.out" in names and "mol.xyz" in names
    assert not any(n.endswith(".gbw") for n in names)
    log = next(v for k, v in files.items() if k.endswith("job.out"))
    assert "jdoe" not in log and "hoffman2" not in log and SCRATCH not in log
    assert "<user>@<cluster>" in log and "<scratch>/calc-1-1-abcd" in log
    assert "FINAL SINGLE POINT ENERGY -76.40" in log                   # the chemistry stays


def test_outputs_survive_a_restart(tmp_path):
    url = f"sqlite:///{tmp_path}/aqp.db"
    s1 = _services(tmp_path, url)
    ik, cid = _run(s1)
    s2 = _services(tmp_path, url)
    row = TestClient(create_app(s2)).get(f"/calculations?inchikey={ik}").json()[0]
    assert row["outputs_bytes"] > 0
    assert TestClient(create_app(s2)).get(f"/calculations/{cid}/outputs.tar.gz").status_code == 200


def test_batch_outputs_zip_and_its_dry_run(tmp_path):
    s = _services(tmp_path)
    ik, cid = _run(s, "O")
    other = s.add_molecule({"canonical_smiles": "CO", "tags": ["set"]})["inchikey"]  # no run
    c = TestClient(create_app(s))
    dry = c.get("/export/outputs.zip?tag=set&dry_run=true").json()
    assert dry["n_molecules"] == 2 and dry["n_stored"] == 1 and dry["bytes"] > 0
    r = c.get("/export/outputs.zip?tag=set")
    assert r.status_code == 200 and r.headers["X-AQP-Molecules-Without-Outputs"] == "1"
    z = zipfile.ZipFile(io.BytesIO(r.content))
    assert f"outputs/{ik}/{cid}.tar.gz" in z.namelist()
    man = {m["molecule"]: m for m in csv.DictReader(io.StringIO(z.read("manifest.csv").decode()))}
    assert man[ik]["status"] == "ok" and man[other]["status"] == "no completed run"


def test_nothing_stored_is_a_clear_404(tmp_path):
    s = Services(outputs=FilesystemBlobStore(str(tmp_path / "b")))
    s.add_molecule({"canonical_smiles": "O", "tags": ["set"]})
    r = TestClient(create_app(s)).get("/export/outputs.zip?tag=set")
    assert r.status_code == 404 and "no engine outputs" in r.json()["detail"]


def test_without_an_outputs_store_runs_still_complete(tmp_path):
    s = Services(known_engines=("orca",), engines={"orca": _Engine()}, run_root=str(tmp_path),
                 outputs=None)
    s.outputs = None
    ik = s.add_molecule({"canonical_smiles": "O"})["inchikey"]
    cid = s.calculation_id(s.submit_calculation(ik, "orca", "single_point",
                                                options={"n_conformers": "1"}))
    s._run_calc(cid, ik, "orca", _ClusterExecutor())
    assert s.get_calculation(cid).status.value == "done"
    assert "outputs_blob" not in s.get_calculation(cid).spec.metadata
