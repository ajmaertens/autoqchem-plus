# Auto-QChem+ — Production v1.0 Roadmap

The goal for **v1.0**: the **58k legacy corpus browsable** and **real per-user
compute** live on a hosted web app, open to users. The architecture for all of
this is **built and tested** (the three gates — scaling, per-user HPC, moderation).
What remains is **operational**: stand it up for real, migrate the data, and close
a few known image/entrypoint gaps.

This doc is the checklist to get from "works on my machine + an offline demo Space"
to "v1.0 live."

---

## Where we are

- **Read at scale** ✅ built + validated (58k served lazily at ~364 MB RSS).
- **Compute under your own identity** ✅ built (per-user encrypted profiles,
  `executor_for(user)`, Hoffman2 preset, Compute UI; no shared identity in the
  public entrypoint).
- **Moderate what becomes shared** ✅ built (stage private → request → admin queue).
- App is **dockerized** (`Dockerfile`, `docker-compose.yml` with Postgres:16).
- The **58k corpus** lives in a **local SQLite** (`aqp_legacy.db`, 308 MB).
- The **HF Space** is the **ephemeral offline demo** (LocalExecutor, 100 acids) —
  no real compute, no durable data.

**The gap is not features — it's a production deployment + the data migration.**

---

## Track 1 — Infrastructure (host it for real)

The HF free tier is ephemeral + tiny-CPU; it can't hold the 58k or run compute.
Provision:

- [ ] **A real host** — a VM (EC2/GCE), ECS/Fargate, or a **paid HF Space with
      persistent storage + a CPU upgrade**. Needs real CPU/RAM and a persistent disk.
- [ ] **Managed Postgres** (RDS / Cloud SQL, or self-hosted) → `AQP_DATABASE_URL`.
      This is the durable store the app hydrates from.
- [ ] **Object storage (S3)** for blobs (conformer geometries, engine logs) — the
      content-addressed blob store already supports FS→S3.
- [ ] **HTTPS + a domain** — a reverse proxy (Caddy / nginx / Traefik) in front;
      never expose `:7860` raw.
- [ ] **Secrets management** — `AQP_SECRET_KEY` (encrypts per-user HPC keys),
      the Postgres DSN, `AQP_ADMIN_USERS`. Out of env files, into a secrets store.

## Track 2 — Image & app hardening (known gaps)

The image was built for the *offline* Space; three concrete gaps block real compute
(all surfaced during this build):

- [ ] **Add `openssh-client` to the `Dockerfile`** — `SSHRemote` shells out to
      `ssh`/`scp`, which `python:3.11-slim` doesn't ship. Without it, no cluster job
      can be submitted.
- [ ] **Make the SSH ControlMaster path writable** — the app opens a mux socket at
      `~/.ssh/aqp_cm_%C`; a read-only `~/.ssh` mount breaks it. Mount it read-write,
      or make the `ControlPath` configurable and point it at a writable dir.
- [ ] **A production entrypoint** — `demo:app` runs writes *open* and seeds demo
      data. Production should **require auth for writes** (`AUTOQCHEM_API_KEY` and/or
      login), **not seed** the acids, and set `AQP_ADMIN_USERS`.
- [ ] (Hardening) per-user **rate limits + quotas**, and an **audit log** of writes
      / approvals / deletes.

## Track 3 — Legacy 58k migration (data live)

- [ ] **Import the 58k into the production Postgres.** `scripts/import_legacy.py`
      already targets any `SqlStore` URL — point `--url` at Postgres and re-run
      (read-only on Mongo; resumable). ~52k molecules / 5.6M descriptor rows.
      - Requires **temporarily re-opening the Mongo security group** to the import
        host's IP (`aws ec2 authorize-security-group-ingress`), then reverting.
- [ ] **Serve lazily** — `AQP_LAZY_CORPUS=1` so the 5.6M descriptor rows stay in the
      DB (validated; ~364 MB RSS vs multi-GB eager).
- [ ] **Build the wide feature table + warm the SVG cache** (the scaling-P3/P5
      deferrals) so analytics/browse over 58k are fast from day one.
- [ ] **Decommission the legacy Mongo at cutover** — the retire-don't-rotate plan:
      once the corpus is in Postgres, shut the old box down; the exposed read-only
      credential dies with it.

## Track 4 — Go-live

- [ ] **Deploy the full app** (`AQP_DEMO_OFFLINE=` empty) with the Track-1 envs.
- [ ] **Verify the three gates end-to-end on the live host:**
      1. **Read** — browse/search/analyze the 58k (paginated + lazy).
      2. **Compute** — a user attaches their own Hoffman2 in Compute settings,
         installs the generated key, "Test connection" passes, and a submitted job
         runs on *their* cluster and returns descriptors.
      3. **Moderate** — a contributor stages molecules → requests to publish → you
         (admin) approve → they join the shared corpus.
- [ ] **Backups + monitoring** — scheduled `pg_dump`; a health check + alerting.
- [ ] **Open registration / make public.**

---

## Deferred scale work (v1.0 can ship without; do as the corpus/usage grows)

- **Postgres RDKit cartridge** (scaling phase 6) — real in-DB substructure /
  similarity search at 1M; today substructure is an app-side filter (fine at 58k,
  slower beyond).
- **Port the in-app campaign manager onto the `run_batch` rolling-window engine** —
  it currently uses a bounded worker pool of 8; the high-throughput
  continuous-submission + CREST→DFT-pipelining engine lives only in the standalone
  script. Needed for users running large campaigns.

## Optional (v1.x, not required for v1.0)

- **HF Model** — the third HF surface: train a descriptor→property predictor on the
  corpus and host it (weights + model card). Rounds out dataset + model + demo.

---

## Suggested sequence

1. **Image hardening** (Track 2) — small, self-contained PR; the image can then run
   real compute. Do this first so everything after can be tested against a cluster.
2. **Stand up infra** (Track 1) — host + Postgres + S3 + TLS + secrets.
3. **Migrate the 58k** (Track 3) into Postgres; serve lazily; build the feature
   table.
4. **Go-live verification** (Track 4) — the three-gate end-to-end test on the host.
5. **Backups + monitoring**, then **open it up**.
6. Fold in the **deferred scale work** as usage grows.

Steps 1 and (later) the campaign-engine port are the only remaining *code* work;
2–5 are deployment/ops. The platform itself is complete.
