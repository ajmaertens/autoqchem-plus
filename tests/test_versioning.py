"""One version, everywhere: pyproject, the package fallback, the changelog's newest
entry, /health -- and the deploy stamp says which commit is live."""
import json
import re
from pathlib import Path

from fastapi.testclient import TestClient

import autoqchem_plus
from autoqchem_plus import build_info as bi
from autoqchem_plus.api import create_app
from autoqchem_plus.api.services import Services

ROOT = Path(__file__).resolve().parents[1]


def _pyproject_version():
    return re.search(r'^version\s*=\s*"([^"]+)"', (ROOT / "pyproject.toml").read_text(), re.M).group(1)


def test_the_version_is_the_same_everywhere():
    v = _pyproject_version()
    assert autoqchem_plus._FALLBACK_VERSION == v
    newest = re.search(r"^## (\S+)", (ROOT / "docs" / "changelog.md").read_text(), re.M).group(1)
    assert newest == v, "add a changelog entry for the new version"


def test_health_reports_the_deploy_stamp(tmp_path, monkeypatch):
    stamp = tmp_path / "build.json"
    stamp.write_text(json.dumps({"version": "9.9.9", "commit": "abc1234",
                                 "built_at": "2026-09-25T18:00:00+00:00"}))
    monkeypatch.setattr(bi, "_STAMP", str(stamp))
    bi.build_info.cache_clear()
    try:
        h = TestClient(create_app(Services())).get("/health").json()
    finally:
        bi.build_info.cache_clear()
    assert h["commit"] == "abc1234" and h["built_at"].startswith("2026-09-25") and h["dirty"] is False
    assert h["version"] == autoqchem_plus.__version__


def test_a_checkout_without_a_stamp_reads_git(monkeypatch, tmp_path):
    monkeypatch.setattr(bi, "_STAMP", str(tmp_path / "missing.json"))
    bi.build_info.cache_clear()
    try:
        info = bi.build_info()
    finally:
        bi.build_info.cache_clear()
    assert info == {} or (info["source"] == "git" and info["commit"])
