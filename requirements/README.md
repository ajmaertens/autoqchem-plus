# Locked dependencies

`ci.txt` pins every package CI installs, for Python 3.10-3.12 (`--universal`), so a
test run is reproducible: the same commit gets the same dependency versions.
`pyproject.toml` keeps the loose ranges users install against.

Regenerate after changing dependencies in `pyproject.toml`, with the uv version pinned
in `[tool.uv] required-version` (`pip install uv==<that version>` if yours differs):

```bash
uv pip compile pyproject.toml --universal --python-version 3.10 \
  --extra web --extra geom --extra db --extra export --extra test --extra docs --extra dev \
  -o requirements/ci.txt
```

CI fails if the lock is out of date with `pyproject.toml`.
