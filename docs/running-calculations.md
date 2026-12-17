# Running your own calculations

Auto-QChem+ has **no shared compute pool**. You attach your own HPC account, and your jobs
run there, under your identity, using your allocation. Nobody else's jobs run on your
account and yours do not run on anyone else's.

## 1. Create an account

**Create account** in the top bar. An account gives you projects, the ability to stage your
own molecules, and compute settings.

Creating an account means accepting the [acceptable-use & data-sharing agreement](terms.md):
research use, your cluster under your responsibility, private data kept private until you
publish it, and datasets you generate shared once the work is published. Accounts created
before the agreement existed are asked to accept it once, before their next run.

## 2. Connect your cluster

Go to **Compute** and add a cluster. Supported schedulers:

| Preset | Scheduler | Host |
|---|---|---|
| Hoffman2 (UCLA) | Slurm | `hoffman2.oarc.ucla.edu` |
| Hoffman2 legacy Grid Engine (UCLA) | SGE/UGE | `hoffman2.idre.ucla.edu` |
| Other SGE/UGE cluster | SGE/UGE | you supply |
| SLURM cluster | SLURM | you supply |

You provide your **username on that cluster** and, optionally, a scratch directory. On a
Slurm cluster you can also give the **Slurm account** to charge (`--account`). Some clusters
require it on every job; Hoffman2 needs it only if you belong to more than one account.

> **Hoffman2 moved to Slurm in 2026.** New work goes to `hoffman2.oarc.ucla.edu`; the old
> host is the legacy Grid Engine partition, where OARC accepts new `qsub` jobs only from
> groups with an exception (use the *legacy* preset only then). Connections saved before the
> move are switched to the new host automatically. Your home and scratch directories are
> shared between the two, so the key you installed keeps working: press **Test** once.

Auto-QChem+ then generates an SSH keypair and shows you the **public** key. Log in to your
cluster as you normally do and add it to `~/.ssh/authorized_keys`. The Compute page gives
you these commands with your key already filled in, behind a **Copy commands** button:

```bash
mkdir -p ~/.ssh && chmod 700 ~/.ssh
cat >> ~/.ssh/authorized_keys << 'EOF'
[paste key]
EOF
chmod 600 ~/.ssh/authorized_keys
```

`>>` appends, so any keys already there are kept. The permissions matter: SSH silently
ignores an `authorized_keys` file that other users can write. Then press **Test**. The
private key is encrypted at rest and never leaves the server.

> Use a **shared** scratch path, not `/tmp`. On most clusters `/tmp` is local to each node,
> so a compute node cannot see files staged there by the login node. The presets fill in a
> sensible default: on Hoffman2 that is `/u/scratch/<first letter>/<username>/aqp`. To
> change it later, open **Scratch folder, engines & account** on your connection.

**Test connection** checks, before you submit anything real, that the app can log in,
that it can create and write to your scratch folder, and which engines a job will find.
If a run fails before it reaches the cluster's queue because of the connection's
settings, it is marked **Cluster setup problem** and a campaign stops submitting the
rest: fix the setting the message names, press **Test**, then retry.

### Engines your cluster doesn't provide

Jobs load each engine the way your cluster provides it: as an environment module, or
from a directory you installed it in. Open **Scratch folder, engines & account** on your connection
and give the install directory (or the program itself) for any engine the cluster
has no module for. Then press **Test**: it checks each engine with the same modules
and locations a job uses, and lists any it could not find.

On **Hoffman2** (Slurm), Gaussian is a module, but ORCA, xtb and CREST are not:

| Engine | Where to point |
|---|---|
| Gaussian | nothing to set (module `gaussian/g16c02_avx`; needs Gaussian access in SIM) |
| ORCA | `/u/local/apps/orca/6.1.1/shared_openmpi418` (OARC's build; `openmpi/4.1.8` is loaded for it) |
| xtb | your own install, e.g. the official release unpacked to `~/bin/xtb/bin` |
| CREST | your own install, e.g. `~/bin/crest` |

Choosing **CREST** as the conformer source runs a CREST search on your cluster first,
then computes on its lowest-energy conformers, so CREST must be available.

> **Your cluster must accept SSH keys from outside its network.** Auto-QChem+ logs in
> non-interactively with the key it generated, from the internet. A cluster that requires
> a password plus two-factor approval for every login, or only accepts logins from its
> campus network or VPN, cannot be connected this way. For example, University of
> Michigan's Great Lakes documents that key-based login is not available, and that ARC
> services require the U-M VPN. Ask your cluster's support team whether a key-based or
> automated route exists for your account.

## 3. Submit

On **Calculate**:

- **Single molecule** — type or draw a SMILES, choose an engine, conformer source and
  number of conformers, and the method.
- **Batch campaign** — paste or upload a CSV of SMILES and choose the same method options.
  **Review batch** validates everything and shows what will run before anything is submitted.

The method, for DFT (Gaussian, ORCA):

- **Functional** — a list of common choices per program, or **Custom…** for any keyword.
- **Geometry** — *Optimize* runs Opt + Freq and then the property single point; *Single
  point on the conformer geometry* skips the optimization and computes properties on the
  RDKit (MMFF94) or CREST (GFN2-xTB) conformer as-is — faster, but no thermochemistry.
- **Optimization basis** and **property (single-point) basis**, chosen separately.
- **Solvation** — gas phase, or SMD / CPCM (and PCM in Gaussian) with a solvent.

The form shows the level of theory a run will be recorded as — the same string the job
queue, the Dataset's method filter and the export use — e.g.
`wB97X-D3/def2-TZVPP/SMD(DCM)//wB97X-D3/def2-SVP`, or `…//MMFF94` for a single point on the
conformer geometry. The engines' defaults are SMD(dichloromethane); pick *Gas phase* for a
gas-phase run.

The job queue shows live status per job — queued, running, done or failed — with the level
of theory each one used. The queue is yours alone: you see your own jobs and campaigns,
nobody else's, and nobody sees yours. Finished results on public molecules join the shared
corpus and are browsable by everyone on the Dataset page, without who ran them.

Molecules you add to a **private project** are staged privately to you — including after
you run the project as a campaign — and stay out of the shared corpus until you publish
them through Moderation.

## 4. When something fails

Failures are classified rather than dumped as a stack trace: the queue explains what went
wrong and whether it is retryable, with a **Retry** button where it is.

A failed run is yours to clean up. **✕** in the job queue, or **Delete this run** on the
molecule page, removes it and keeps the molecule and its other runs. A molecule whose only
runs failed can be removed the same way. A *completed* run is part of the shared corpus;
only an admin can delete it.

Failures never pass for results:

- In the Dataset browser a molecule with a failed run carries a **failed** tag. When it has
  no completed run at all, opening it shows the failure, with Retry and technical details.
- The descriptor export keeps one row per molecule, but a molecule with no completed run
  has empty values and `status` *failed* or *no result*, so filter on that column. A failed
  run's numbers are never averaged into a molecule that also has a completed one.

## Engines

| Engine | Use |
|---|---|
| **Gaussian 16** | Full DFT descriptor set, chained `opt → freq → SP → TD-DFT → NMR` |
| **ORCA** | Same chained workflow, open licence |
| **xTB** | GFN2 semiempirical — fast, good for large screens |
| **CREST** | Conformer generation (a conformer source, not a QM engine) |
| **MLIP** | UMA / eSEN / MACE, where configured |

Availability depends on what is installed on *your* cluster; the app shows what the
deployment knows about.

**A note on paths.** ORCA and Gaussian are invoked by the deployment's configured
location or environment module, which is shared by everyone using that deployment — so on
a cluster like Hoffman2, every user gets the same system installation. CREST resolves
through your cluster's own `PATH`/modules by default; if you use a private build, the
deployment can point at it with `AQP_CREST_BIN`.
