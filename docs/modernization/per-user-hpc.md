# Auto-QChem+ — Per-User HPC: bring-your-own compute

This is the implementation spec for letting each user run featurization on **their
own** HPC account instead of a single shared service account. It is the gate to
**public open access**: today every job is submitted under the maintainer's
Hoffman2 login, which cannot survive to a public deployment (it would rent out one
person's cluster allocation to the internet).

Grounded in the current code:

- `execute/remote.py::SSHRemote(host)` — one multiplexed SSH transport to an
  ssh_config **alias**, key-auth (`BatchMode=yes`) + `ControlMaster`.
- `SGEExecutor(remote, scratch_base, module_map, walltime, mem, module_init)` and
  `SlurmRemoteExecutor(...)` — scheduler-specific submit/poll/fetch over a remote.
- `Services.executor` — a **single, app-wide** executor built once in `demo.py`
  (`SGEExecutor(SSHRemote(host), …)`); `submit_calculation` and `_run_campaign`
  use `self.executor`.

The change: **compute runs under the requesting user's own cluster identity**,
resolved per request from that user's stored profile.

---

## 0. Principle

**No job is ever submitted under an identity the requesting user doesn't own.**
The app authenticates a user at the app layer (existing `UserStore`), then submits
their jobs over *their* SSH connection to *their* cluster. The maintainer's service
account is removed from the public code path entirely.

Corollary: a user with **no compute profile** can still browse the corpus, view
descriptors, and run predictions — they just cannot *launch* featurization until
they attach a cluster.

---

## 1. The compute profile (per user)

A new durable, per-user record. One user may have several (e.g. "Hoffman2",
"my-lab-slurm"); one is `default`.

```
ComputeProfile
  id, owner                      -- FK to the app user
  label                          -- "Hoffman2"
  scheduler                      -- "sge" | "slurm"
  host, port, username           -- their cluster login (e.g. maertens@hoffman2)
  auth_mode                      -- "app_key" (recommended) | "uploaded_key"
  public_key                     -- shown to the user to install on their cluster
  private_key_enc                -- Fernet-encrypted; NEVER returned by the API
  scratch_base                   -- e.g. /u/scratch/<user>/aqp
  module_init                    -- cluster module bootstrap (Hoffman2 preset)
  module_map / engine_paths      -- engine -> module name or absolute binary
  defaults                       -- walltime, mem, max_cores, pe/partition
  verified_at                    -- last successful connectivity check
```

**Auth model — app-managed keypair (recommended).** On profile creation the app
generates an **Ed25519** keypair, stores the private key **encrypted at rest**, and
shows the user the **public key** to append to their cluster's
`~/.ssh/authorized_keys`. Connections then use the private key. This never handles
the user's cluster *password* and is revocable (delete the profile → the key is
useless). An `uploaded_key` mode (user pastes their own private key, encrypted at
rest) is offered for users who prefer it.

---

## 2. SSH + executor changes

**`SSHRemote` gains explicit identity** (today it only knows an alias):

```
SSHRemote(host, *, user=None, port=22, identity_file=None, …)
  -> ssh/scp args become:  -i <identity_file> -p <port> <user>@<host>
```

The `ControlPath` template already namespaces by `%C` = hash(host, port, user), so
each user's multiplexed socket is isolated automatically. `BatchMode=yes` stays
(key-only; no interactive prompts). The private key is materialized to a
`0600` temp file for the SSH call and removed after (or held in an ssh-agent keyed
by profile) — never left on disk unencrypted at rest.

**Per-user executor resolution.** Replace the single `Services.executor` on the
submit paths with `Services.executor_for(user)`:

```
def executor_for(user):
    prof = self.compute_profile(user)            # default profile, or None
    if prof is None:
        raise NoComputeConfigured                # 409 -> UI prompts to attach a cluster
    if prof.id in self._executors:               # cache: keep ControlMaster warm
        return self._executors[prof.id]
    remote = SSHRemote(prof.host, user=prof.username, port=prof.port,
                       identity_file=materialize(prof.private_key_enc))
    Exec = SGEExecutor if prof.scheduler == "sge" else SlurmRemoteExecutor
    ex = Exec(remote, prof.scratch_base, module_map=prof.module_map,
              module_init=prof.module_init, **prof.defaults)
    self._executors[prof.id] = ex
    return ex
```

`submit_calculation` and `_run_campaign` take the requesting `user` and call
`executor_for(user)` instead of `self.executor`. Executors are **cached per
profile** so the `ControlMaster` connection and rundir map persist across a
campaign (the throughput work in `run_batch`/`_run_campaign` is unchanged — it just
runs against the caller's cluster and *their* core budget).

---

## 3. Cluster presets

Most users won't hand-configure module maps. Ship presets keyed by cluster:

- **Hoffman2 (UCLA, SGE)** — `module_init=/u/local/Modules/default/init/modules.sh`,
  `module_map={xtb, orca, gaussian, …}`, `scratch_base=/u/scratch/<user>/aqp`. A
  UCLA user picks "Hoffman2", enters their username, installs the public key —
  done.
- **Generic SLURM / SGE** — the user supplies `module load` names *or* absolute
  engine binaries (`gaussian`, `orca`, `crest`) and a scratch dir. No assumption
  that any given engine exists; the profile's engine map defines what's offered.

A **"Test connection"** action runs a cheap remote probe (`ssh … hostname` +
`which <engine>` / module check) and sets `verified_at`, so misconfiguration is
caught before a campaign, not during.

---

## 4. Security

- **Encryption at rest** — `private_key_enc` via Fernet with a server key from
  `AQP_SECRET_KEY` (env/secrets manager, never in the repo). Keys are decrypted
  only to materialize a `0600` temp identity for a live SSH call.
- **Never logged / never returned** — the private key is excluded from every API
  response and log line; only the public key is exposed.
- **Isolation** — each user's jobs run under their own cluster account, scratch,
  and quota; the app cannot cross-submit. Per-profile `ControlMaster` sockets are
  separate.
- **Remove the shared account from the public path** — `demo.py`'s app-wide
  `SGEExecutor(SSHRemote("hoffman2"))` is dev/offline-only; the public entrypoint
  has **no** default cluster identity. `AQP_MANAGED_COMPUTE` may optionally offer a
  maintainer-provided, quota-limited pool for trials — off by default.
- **Revocation** — deleting a profile (or rotating `AQP_SECRET_KEY`) invalidates
  the stored key; app-managed keys are single-purpose and safe to revoke on the
  cluster side.

---

## 5. API + UI

```
GET    /compute/profiles                 -> list (no private material)
POST   /compute/profiles                 -> create (returns public_key to install)
PUT    /compute/profiles/{id}            -> edit
DELETE /compute/profiles/{id}
POST   /compute/profiles/{id}/test       -> connectivity + engine probe
POST   /compute/profiles/{id}/default    -> mark default
```

Submit/campaign endpoints require a logged-in user and resolve their default
profile; **no profile → `409` with a clear "attach a cluster" message**.

UI: a **Compute** settings panel — pick a preset or "custom", enter host/username,
copy the generated public key with install instructions, "Test connection", set
default. The dashboard's "compute on …" chip shows the active profile (or a "Connect
a cluster to run jobs" prompt). Browsing/analytics/prediction are unchanged for
users without a profile.

---

## 6. Sequencing

| Phase | Work |
|---|---|
| **1** | `ComputeProfile` model + store CRUD + Fernet encryption; `AQP_SECRET_KEY`. |
| **2** | `SSHRemote` explicit `user`/`port`/`identity_file`; `executor_for(user)` + per-profile cache; route `submit_calculation` / `_run_campaign` through it. |
| **3** | Presets (Hoffman2 SGE) + "Test connection" probe. |
| **4** | `/compute/profiles` API + the Compute settings UI + the no-profile `409` path. |
| **5** | Remove the shared service account from the public entrypoint; optional `AQP_MANAGED_COMPUTE` trial pool. |

Phases 1–2 are the core (data + per-user submission); 3–4 make it usable; 5 closes
the public-safety gap.

---

## 7. Non-goals

- **Handling users' cluster passwords** — key-based only (app-managed or uploaded).
- **Provisioning clusters** — users bring an account we can SSH into with an engine
  stack; the app orchestrates, it doesn't install ORCA/Gaussian.
- **Cross-user shared compute** beyond the optional opt-in managed pool.

---

## 8. Relationship to the other public-launch tracks

- **Scaling (done, phases 1–5)** made *reading* the corpus scale — the part every
  visitor hits. This makes *computing* safe per user.
- **Admin-moderated sharing (#3)** governs what a user's results contribute to the
  shared corpus.

Together these are the three gates to public open access: read at scale, compute
under your own identity, and moderate what becomes shared.
