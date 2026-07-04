# Deploying Auto-QChem+

Two shapes: a public **offline demo** (self-contained, no cluster) and the
**full app** with durable Postgres + real cluster/MLIP compute.

## HuggingFace Spaces (open demo)
1. Create a new **Space** → SDK: **Docker**.
2. Add this repo as the Space source (the root `Dockerfile` builds it) and use
   the front-matter in `deploy/huggingface-space/README.md`.
3. The Space runs the offline demo (`AQP_DEMO_OFFLINE=1`) on port 7860 —
   self-contained (no SSH/cluster), so it works out of the box.

The container runs as a **non-root user** (uid 1000, as HF Spaces requires) and
writes its SQLite store to `AQP_DATA_DIR=/data`, not the read-only source tree.
Spaces' filesystem is ephemeral without paid persistent storage, so the demo
re-seeds bundled sample data on each cold start (idempotent: it seeds only when
the store is empty, otherwise hydrates what's there).

## Offline demo container (anywhere)
```bash
docker build -t autoqchem-plus .
docker run -p 7860:7860 autoqchem-plus            # offline demo, ephemeral
# open http://localhost:7860 ; health at /health
```

## Full app with durable Postgres (docker compose)
The production **persist-by-default** path: the app hydrates from Postgres on
boot and persists every molecule/calculation/user/project, surviving restarts.
```bash
docker compose up --build                          # app on :7860 + postgres:16
```
`docker-compose.yml` wires `AQP_DATABASE_URL` at
`postgresql+psycopg://aqp:aqp@db:5432/autoqchem_plus` (change the credentials for
anything public) and keeps the data in the `pgdata` volume.

## Full app with real compute (ECS/Fargate or a box)
Mount SSH, point at the cluster + MLIP venv + a database:
```bash
docker run -p 7860:7860 \
  -e AQP_DEMO_OFFLINE= \
  -e AQP_DATABASE_URL=postgresql+psycopg://USER:PASS@HOST:5432/autoqchem_plus \
  -e AQP_HOFFMAN2_HOST=hoffman2 -e AQP_NNP_DIR=/nnps \
  -v ~/.ssh:/home/appuser/.ssh:ro autoqchem-plus
```

## Environment reference
| Variable | Purpose |
|---|---|
| `AQP_DEMO_OFFLINE` | `1` = offline demo (LocalExecutor + bundled data); empty = full app |
| `AQP_DATABASE_URL` | Postgres DSN for durable persistence; empty string = ephemeral in-memory |
| `AQP_DATA_DIR` | writable dir for the default SQLite store (containers set `/data`) |
| `AQP_NO_PERSIST` | set to force an ephemeral in-memory app (ignores the store) |
| `AQP_HOFFMAN2_HOST` | ssh_config alias for the SGE/SLURM cluster |
| `AQP_NNP_DIR` / `AQP_MLIP_PYTHON` | MLIP model dir / isolated Python for UMA/eSEN/MACE |

## Dataset (HuggingFace Datasets)
Publish the descriptor corpus as Parquet shards + a dataset card via
`huggingface_hub` once a real dataset is assembled (Postgres → Parquet export).
