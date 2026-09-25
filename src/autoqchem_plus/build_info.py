"""Which build of Auto-QChem+ is running.

A deploy (scripts/deploy_space.py) writes ``build.json`` next to this module with
the release version, the commit it was built from and when. A source checkout has
no stamp, so the commit is read from git instead (and marked dirty when there are
uncommitted changes). The result is cached: it cannot change while the process runs.
"""
from __future__ import annotations

import json
import os
import subprocess
from functools import lru_cache

_STAMP = os.path.join(os.path.dirname(__file__), "build.json")


def _from_git() -> dict:
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    try:
        sha = subprocess.run(["git", "-C", root, "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=2, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", root, "status", "--porcelain",
                                     "--untracked-files=no"],
                                    capture_output=True, text=True, timeout=2).stdout.strip())
    except Exception:
        return {}
    return {"commit": sha or None, "dirty": dirty, "source": "git"}


@lru_cache(maxsize=1)
def build_info() -> dict:
    """{commit, built_at, dirty, source} -- empty when neither a stamp nor git is there."""
    try:
        with open(_STAMP) as f:
            stamp = json.load(f)
        return {"commit": stamp.get("commit"), "built_at": stamp.get("built_at"),
                "dirty": False, "source": "stamp"}
    except (OSError, ValueError):
        return _from_git()
