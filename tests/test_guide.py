"""The in-app guide is generated from docs/*.md, so it can go stale silently."""
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_guide_html_is_not_stale():
    """Fails if docs/*.md changed without re-running scripts/build_guide.py."""
    pytest.importorskip("markdown")
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_guide.py"), "--check"],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr


def test_guide_is_served_and_self_contained():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from autoqchem_plus.api.app import create_app
    from autoqchem_plus.api.services import Services

    r = TestClient(create_app(Services())).get("/guide")
    assert r.status_code == 200
    body = r.text
    assert "Documentation" in body and "Back to Auto-QChem+" in body
    # the content is really there, not just a shell
    assert "Running your own calculations" in body and "common core" in body.lower()
    # no external assets: the Space serves this page on its own
    assert "http://" not in body.split("</head>")[0]
