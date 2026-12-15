# Contributing

## Set up

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements/ci.txt      # the exact versions CI uses
pip install --no-deps -e .
pre-commit install                      # ruff + mypy on every commit
```

## The checks (all run in CI on every pull request)

| Check | Command | Config |
|---|---|---|
| Lint | `ruff check .` | `[tool.ruff.lint]` in `pyproject.toml` |
| Types | `mypy` | `[tool.mypy]` |
| Tests + coverage | `pytest --cov` | `[tool.pytest.ini_options]`, `[tool.coverage.*]` |
| Lock file current | see `requirements/README.md` | |
| Package builds | `python -m build && twine check dist/*` | |

- **Lint** covers bugs and modernization (pyflakes, bugbear, import order, pyupgrade to
  3.10), not formatting. `ruff check --fix .` fixes most findings.
- **Types:** new code is type-checked. `api/services.py` and `persistence/` are on a
  baseline (`[[tool.mypy.overrides]]`) to be paid down; don't add modules to it.
- **Coverage** must stay at or above `fail_under` (80%). New behaviour comes with a test;
  a bug fix comes with a test that fails without it.
- **Dependencies:** change ranges in `pyproject.toml`, then regenerate
  `requirements/ci.txt` (command in `requirements/README.md`).

## Versions and releases

[Semantic versioning](https://semver.org): patch = fixes, minor = features, major =
breaking. The version lives in `pyproject.toml` and must match the top entry of
`docs/changelog.md` (a test enforces it). Releasing and deploying: `deploy/DEPLOY.md`.

## Commits and pull requests

Branch from `main`, one change per pull request, squash-merged. Write the commit
subject as what changed for a user (`fix: ...`, `feat: ...`, `ci: ...`, `docs: ...`).
