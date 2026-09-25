"""Deploy the current commit to the Hugging Face Space, stamped with its version.

    python scripts/deploy_space.py            # deploy HEAD of main, wait until live
    python scripts/deploy_space.py --dry-run  # show what would be uploaded

One atomic commit to the Space containing exactly the git-tracked files at HEAD
(so local secrets, databases and scratch files cannot leak), with:

- the Space's front-matter README (deploy/huggingface-space/README.md) in place of
  the repo README;
- ``src/autoqchem_plus/build.json`` -- {version, commit, built_at} -- which /health
  and the app's sidebar report, so the live site always says which build it runs;
- files that are on the Space but no longer tracked removed.

Refuses a dirty tree or a commit that isn't on origin/main (override with
--allow-unmerged), so what is live always matches a commit anyone can check out.
Needs a Hugging Face write token (``hf auth login``).
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPACE = "amaertens/autoqchem-plus"
APP_URL = "https://amaertens-autoqchem-plus.hf.space"
STAMP = "src/autoqchem_plus/build.json"
NEVER_UPLOAD = re.compile(r"(^|/)\.env($|\.)")        # .env, .env.example, .env.legacy ...


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True,
                          check=True).stdout.strip()


def version() -> str:
    m = re.search(r'^version\s*=\s*"([^"]+)"', (ROOT / "pyproject.toml").read_text(), re.M)
    if not m:
        sys.exit("no [project] version in pyproject.toml")
    return m.group(1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--space", default=SPACE)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--allow-unmerged", action="store_true",
                    help="deploy a commit that is not on origin/main")
    ap.add_argument("--no-wait", action="store_true", help="don't wait for the new build to go live")
    args = ap.parse_args()

    if git("status", "--porcelain", "--untracked-files=no"):
        sys.exit("working tree has uncommitted changes -- commit or stash them first")
    full = git("rev-parse", "HEAD")
    short = git("rev-parse", "--short", "HEAD")
    git("fetch", "-q", "origin", "main")
    on_main = subprocess.run(["git", "-C", str(ROOT), "merge-base", "--is-ancestor", full,
                              "origin/main"]).returncode == 0
    if not on_main and not args.allow_unmerged:
        sys.exit(f"{short} is not on origin/main -- merge it first (or --allow-unmerged)")

    ver = version()
    stamp = {"version": ver, "commit": short, "commit_full": full,
             "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    # .gitignore stays out: the Hub skips uploaded paths the repo's own .gitignore
    # ignores -- and ours ignores the build stamp (so it is never committed locally),
    # which silently dropped the stamp from the first versioned deploy. The Docker
    # build reads .dockerignore, not .gitignore.
    files = [f for f in git("ls-files").splitlines()
             if f not in ("README.md", STAMP, ".gitignore") and not NEVER_UPLOAD.search(f)]

    from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi
    api = HfApi()
    live = set(api.list_repo_files(args.space, repo_type="space"))
    keep = set(files) | {"README.md", STAMP, ".gitattributes"}
    stale = sorted(live - keep)
    print(f"v{ver} @ {short}: {len(files)} files + README + build stamp"
          f"{f', removing {len(stale)} stale: {stale[:8]}' if stale else ''}")
    if args.dry_run:
        return

    ops = [CommitOperationAdd(path_in_repo=f, path_or_fileobj=str(ROOT / f)) for f in files]
    ops.append(CommitOperationAdd(path_in_repo="README.md",
                                  path_or_fileobj=str(ROOT / "deploy/huggingface-space/README.md")))
    ops.append(CommitOperationAdd(path_in_repo=STAMP,
                                  path_or_fileobj=json.dumps(stamp, indent=2).encode()))
    ops += [CommitOperationDelete(path_in_repo=f) for f in stale]
    info = api.create_commit(args.space, repo_type="space", operations=ops,
                             commit_message=f"Deploy v{ver} ({short})",
                             commit_description=f"autoqchem-plus {full}")
    print(f"pushed {info.oid[:10]} to {args.space}")
    if args.no_wait:
        return

    print("waiting for the Space to rebuild ...")
    deadline = time.time() + 30 * 60
    while time.time() < deadline:
        time.sleep(20)
        try:
            with urllib.request.urlopen(f"{APP_URL}/health", timeout=10) as r:
                h = json.load(r)
            if h.get("commit") == short:
                print(f"live: v{h.get('version')} @ {h.get('commit')} (built {h.get('built_at')})")
                return
        except Exception:
            pass                                          # rebuilding / restarting
    sys.exit("timed out waiting for the new build -- check the Space's build logs")


if __name__ == "__main__":
    main()
