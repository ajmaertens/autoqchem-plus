# `autoqchem_plus.api` — FastAPI backend

Phase 6 of the roadmap (`docs/modernization/autoqchem_plus_architecture.md` §6):
**one API-first interface** over the whole platform, so the web UI, a Python
client, and agentic pipelines all hit the same surface. This is the integration
layer — it wires together `execute`, `engines`, `featurize`, and `model`.

Design: **public read open, write gated** by an API key (§4/§6 — public read,
submit/write behind auth).

## Run it

```bash
pip install fastapi uvicorn            # the 'web' extra (not needed for the rest of the package)
uvicorn autoqchem_plus.api.app:app --reload
# interactive docs at http://127.0.0.1:8000/docs
```

## Endpoints

| Method | Path | Auth | What |
|---|---|---|---|
| GET | `/health` | open | status + available engines |
| GET | `/molecules` · `/molecules/{inchikey}` | open | query molecules |
| POST | `/molecules` | **key** | add a molecule |
| POST | `/calculations` | **key** | submit a calculation (engine + workflow) → job id + status |
| GET | `/calculations/{id}` | open | job status (+ `failure_kind`) |
| POST | `/predict` | open | property prediction from features → `{mean, std}` with uncertainty |

Writes require the `X-API-Key` header when `AUTOQCHEM_API_KEY` is set; if it's
unset the API runs in open dev mode. Reads are always open.

## Architecture
`app.py` is a thin HTTP shell; the logic lives in `Services` (`services.py`),
which holds the molecule store, the executor **job store** (`execute`), the
**model registry** + fitted predictors (`model`), and the **engine** catalog. A
Python client or pipeline can call `Services` methods directly, no HTTP needed —
that's the API-first payoff. The in-memory stores are reference implementations;
Postgres-backed versions implement the same shapes.

```python
from autoqchem_plus.api import create_app, Services
app = create_app(Services(api_key="..."))       # FastAPI app
```

## Scope / next
Skeleton with the core query/submit/predict surface, auth gate, and validation.
Not yet: actually executing submitted calculations through `execute.run_engine`
(the wiring point is in `Services.submit_calculation`), a Postgres-backed
`Services`, pagination/filtering on queries, real user auth (OAuth/JWT + quotas),
and the React/Mol* frontend that consumes this API.

## Tests
```bash
PYTHONPATH=src pytest tests/test_api.py -q       # 8 tests via TestClient, no server
```
(Skipped automatically if FastAPI isn't installed.)
