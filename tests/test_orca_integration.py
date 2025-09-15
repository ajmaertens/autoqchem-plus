import os
import shutil
import json
import pytest


def have(binary: str) -> bool:
    return shutil.which(binary) is not None


pytestmark = pytest.mark.skipif(
    not have("orca"), reason="orca binary not found in PATH"
)


def test_orca_single_point_smoke(tmp_path):
    outdir = tmp_path / "job"
    from autoqchem_plus.utils.io import smiles_to_xyz
    from autoqchem_plus.engines.orca import single_point

    xyz = outdir / "input.xyz"
    outdir.mkdir(parents=True, exist_ok=True)
    smiles_to_xyz("O", str(xyz), name="ORCA test")

    res = single_point(str(xyz), str(outdir), method="B97-3c", basis=None)
    assert res["engine"] == "orca"
    assert os.path.isfile(os.path.join(outdir, "orca_stdout.txt"))
    # Energy may be None if parse failed, but the run should complete
    assert "energy_h" in res

