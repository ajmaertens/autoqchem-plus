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

## Production v1.0 — HuggingFace Space + managed Postgres (the live setup)

The public app at **https://amaertens-autoqchem-plus.hf.space** runs this shape:
the **app** on a Docker HF Space, the **data** on managed Postgres (AWS RDS). The
app is stateless and reads the corpus lazily, so the Space stays on the free CPU
tier while the database holds the 58k-molecule corpus. Nothing about the image
changes — production is entirely a matter of **Space settings** (the Dockerfile's
`AQP_DEMO_OFFLINE=1` is overridden at runtime because `AQP_PRODUCTION` wins in
`_select_services()`).

**1. Provision a Postgres instance.** Any managed Postgres works (RDS shown):
single-AZ `db.t4g.micro`, 20 GB, storage-encrypted, backups on. Because HF Space
egress IPs are dynamic you can't tightly allowlist them — make the endpoint
publicly reachable but protect it with a **long random password**, `sslmode=require`
in the DSN, **and** force TLS server-side (RDS: a parameter group with
`rds.force_ssl=1`). Create a database `autoqchem_plus`.

**2. Load the corpus.** Either stream the legacy Mongo corpus straight in
(`python scripts/import_legacy.py --url <postgres-dsn>`, read-only on Mongo,
resumable), or copy an existing SqlStore across with a table-by-table SQLAlchemy
copy (both ends share the ORM; reset the Postgres serial sequences afterward).

**3. Configure the Space** (Settings → Variables and secrets). Variables:
`AQP_PRODUCTION=1`, `AQP_ADMIN_USERS=<you>`, `AQP_LAZY_CORPUS=1`,
`AQP_SSH_CONTROL_DIR=/data`. Optionally `AQP_FEATURES=analysis,predict` to expose the
parked analysis + property-prediction features (omit it and they stay off: no nav
entries, 404 on their endpoints, absent from `/docs`). Secrets (masked): `AQP_DATABASE_URL` (the
`postgresql+psycopg://…?sslmode=require` DSN), `AQP_SECRET_KEY` (encrypts each
user's stored cluster key), `AUTOQCHEM_API_KEY` (write-gate). The Space rebuilds
and boots by hydrating the light working set (molecule metadata + calc summaries)
from Postgres; heavy descriptor/conformer rows load on demand.

**4. Claim admin.** Register the username in `AQP_ADMIN_USERS` through the app's
normal signup — it is granted admin on registration (the app login is **not** any
cluster login; see below).

**5. Compute is per-user.** Nothing cluster-side is baked into the deployment.
Each user opens **Compute**, adds their own cluster (Hoffman2 preset or generic
SGE/SLURM), installs the app-shown public key in their `~/.ssh/authorized_keys`,
and their jobs run **under their own account**. Outbound SSH from the Space works;
the transport trusts a cluster's host key on first connect (`accept-new`).

**Boot resilience.** With `AQP_DATABASE_URL` set, the app treats the store as the
corpus: if the DB is briefly unreachable at boot it retries with backoff
(`AQP_STORE_CONNECT_ATTEMPTS`, default 5) and then **fails loudly** so the
container restarts and recovers, rather than silently coming up with an empty
in-memory corpus behind a healthy `/health`.

## Releasing and deploying a version

Auto-QChem+ uses semantic versioning. The version lives in `pyproject.toml`
(`[project].version`, mirrored by `_FALLBACK_VERSION` in `src/autoqchem_plus/__init__.py`),
and every release has an entry at the top of `docs/changelog.md` — the app's *What's new*
page. `tests/test_versioning.py` fails if the three disagree.

1. Bump the version (patch = fixes, minor = features, major = breaking), add the
   changelog entry, and merge to `main`.
2. Deploy from a clean checkout of `main`:

   ```bash
   python scripts/deploy_space.py
   ```

   It uploads exactly the tracked files at HEAD plus `src/autoqchem_plus/build.json`
   (`{version, commit, built_at}`), removes files the Space no longer needs, and waits
   until `/health` reports the new commit. It refuses a dirty tree or a commit that
   isn't on `origin/main`. `--dry-run` shows what would change.
3. Tag the release:

   ```bash
   git tag -a v1.2.0 -m "Auto-QChem+ 1.2.0" && git push origin v1.2.0
   ```

   The push runs `.github/workflows/release.yml`: it refuses a tag that doesn't match
   pyproject's version, has no changelog section, or isn't on `main`; reruns the tests;
   and publishes a GitHub Release with the built wheel/sdist and that version's
   changelog section as its notes. It does not deploy -- step 2 stays manual.

Every PR and push to `main` runs `.github/workflows/ci.yml` (ruff correctness lint,
tests on Python 3.10-3.12, a package build check). Dependabot opens weekly PRs for
the workflow actions and Python dependencies.

The sidebar shows the running version and build (`v1.1.0 · cba0f43`, deploy date on
hover), linking to *What's new*. `/health` returns the same `version`, `commit` and
`built_at`. A local checkout shows its git commit, with `*` when it has uncommitted
changes.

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

## Compute: per-user by default (public), or a shared pool (self-hosted)
The full app runs **per-user HPC** by default (docs/modernization/per-user-hpc.md):
each user attaches their own cluster in **Compute settings** and jobs run under
their account; a user with no profile gets a `409`. **No shared cluster identity
is exposed** — safe for public open access. Set `AQP_SECRET_KEY` (encrypts each
user's stored private key) in any real deployment.

To instead point this box at a **shared maintainer pool** (self-hosted / dev — its
own cluster account is the default for users without a profile), set
`AQP_MANAGED_COMPUTE=1` and mount SSH + a database:
```bash
docker run -p 7860:7860 \
  -e AQP_DEMO_OFFLINE= -e AQP_MANAGED_COMPUTE=1 -e AQP_SECRET_KEY=<random-32+ chars> \
  -e AQP_DATABASE_URL=postgresql+psycopg://USER:PASS@HOST:5432/autoqchem_plus \
  -e AQP_HOFFMAN2_HOST=hoffman2 -e AQP_NNP_DIR=/nnps \
  -v ~/.ssh:/home/appuser/.ssh:ro autoqchem-plus
```

## Environment reference
| Variable | Purpose |
|---|---|
| `AQP_PRODUCTION` | `1` = hardened full app: durable store, **no demo seeding**, writes gated by `AUTOQCHEM_API_KEY`, per-user compute, admins via `AQP_ADMIN_USERS` |
| `AQP_DEMO_OFFLINE` | `1` = offline demo (LocalExecutor + bundled data); empty = dev full app |
| `AUTOQCHEM_API_KEY` | write-gate key (`X-API-Key`); required for writes in production |
| `AQP_SECRET_KEY` | encrypts per-user HPC private keys at rest — **set in any real deployment** |
| `AQP_SSH_CONTROL_DIR` | writable dir for the SSH ControlMaster socket (point off `~/.ssh` when the key is mounted read-only) |
| `AQP_MANAGED_COMPUTE` | `1` = expose this box's own cluster as a shared pool; unset = per-user only (public) |
| `AQP_DATABASE_URL` | Postgres DSN for durable persistence (`postgresql+psycopg://…?sslmode=require`); empty string = ephemeral in-memory |
| `AQP_STORE_CONNECT_ATTEMPTS` | boot retries when a configured `AQP_DATABASE_URL` is unreachable (default `5`); still unreachable → the app fails loudly instead of serving an empty corpus |
| `AQP_LAZY_CORPUS` | `1` = keep only the light working set resident and load heavy descriptor/conformer rows on demand — required to serve the 58k corpus on a small instance |
| `AQP_CORPUS_CACHE` | LRU cap for lazily-loaded calc rows (default `4096`) |
| `AQP_ANALYTICS_CAP` | max molecules a single feature-analytics run samples (default `3000`) |
| `AQP_DATA_DIR` | writable dir for the default SQLite store (containers set `/data`) |
| `AQP_OUTPUTS_BUCKET` | S3 bucket for each run's archived engine outputs (logs, inputs, final geometries; production: `autoqchem-plus-outputs`, us-east-1). Credentials via `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` / `AWS_DEFAULT_REGION` Space secrets for the IAM user `aqp-space-outputs`, which may only put/get `outputs/*`. Unset → `AQP_OUTPUTS_DIR` (a local folder) → not kept |
| `AQP_MAX_OUTPUTS_EXPORT_GB` | cap on one batch engine-outputs download (default `2`) |
| `AQP_NO_PERSIST` | set to force an ephemeral in-memory app (ignores the store) |
| `AQP_HOFFMAN2_HOST` | ssh_config alias for the shared-pool cluster (with `AQP_MANAGED_COMPUTE`) |
| `AQP_ADMIN_USERS` / `AQP_ADMIN` | admin users (delete data molecules); deployment-wide admin |
| `AQP_NNP_DIR` / `AQP_MLIP_PYTHON` | MLIP model dir / isolated Python for UMA/eSEN/MACE |

## Dataset (HuggingFace Datasets)
Publish the descriptor corpus as Parquet shards + a dataset card via
`huggingface_hub` once a real dataset is assembled (Postgres → Parquet export).
