import os
import shutil
import json
import pytest


def have(binary: str) -> bool:
    return shutil.which(binary) is not None


pytestmark = pytest.mark.skipif(
    not have("crest"), reason="crest binary not found in PATH"
)


def test_crest_runs_and_writes_artifacts(tmp_path):
    outdir = tmp_path / "job"
    from autoqchem_plus.workflows.conformers import run_crest

    res = run_crest(smiles="O", outdir=str(outdir), gfn=2)
    assert res["engine"] == "crest"
    assert os.path.isfile(os.path.join(outdir, "input.xyz"))
    assert os.path.isdir(os.path.join(outdir, "crest"))
    # Energies may be empty depending on crest version; accept None or list
    energies = res.get("energies_h")
    assert energies is None or isinstance(energies, list)

