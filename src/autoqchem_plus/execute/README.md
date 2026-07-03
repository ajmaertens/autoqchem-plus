# `autoqchem_plus.execute` — pluggable compute executors

Phase 2 of the roadmap: replace legacy auto-qchem's laptop-SSH + per-machine
pickle-cache job model with **one executor interface**, **durable server-side
job state**, and a **structured failure taxonomy** driving tailored restarts
(`docs/modernization/autoqchem_plus_architecture.md` §3).

## What was wrong with the legacy path
- Job state lived in a pickle under the user's home dir, keyed to one machine —
  two people couldn't co-manage a job set, and nothing survived a laptop reboot.
- Restart was one blunt rule ("resubmit incomplete jobs from the last geometry,
  cap at 3"), and the cap **didn't even apply to failed jobs**: the
  `n_submissions >= 3` check `continue`d a loop, then every failed job was
  resubmitted anyway (`slurm_manager.resubmit_incomplete_jobs`).
- Submission was fabric/paramiko from a laptop — fragile and non-reproducible.

## The interface

```python
from autoqchem_plus.execute import LocalExecutor, JobSpec, JobStatus

ex = LocalExecutor()
h = ex.submit(JobSpec(name="opt", command=["xtb", "mol.xyz", "--opt"]))
while ex.poll(h) not in (JobStatus.DONE, JobStatus.FAILED):
    ...
result = ex.result(h)     # exit code, stdout/stderr paths, failure_kind
```

`Executor` is `submit → poll → result` (+ optional `cancel`). Backends:

| Executor | Status | Use |
|---|---|---|
| `LocalExecutor` | **working** | subprocess on this machine — MLIP/xTB, dev, tests (no scheduler) |
| `SlurmExecutor` | skeleton | SLURM clusters (Hoffman2); real sbatch-script + state mapping, runner injected for offline tests; I/O staging is a TODO |
| `GPUExecutor`, `AWSBatchExecutor` | planned | MLIP inference on a GPU box; burst DFT to the cloud |

## Durable job state
`JobRecord` (in `store.py`) has the shape of a `calculation` row in
`db/schema/001_core_schema.sql`. `InMemoryJobStore` is the reference
implementation of the `JobStore` protocol; a `PostgresJobStore` backed by that
table implements the same protocol — at which point job state is durable and
shared across machines and users. `JobStatus` values match the
`calculation.status` CHECK constraint exactly.

## Failure taxonomy → restart (`restart.py`)
Each cause maps to its own strategy instead of one blunt rule, and the attempt
cap is enforced **uniformly, first** (fixing the legacy bug):

| `FailureKind` | `RestartAction` |
|---|---|
| `scf_nonconvergence` | `tighten_scf` |
| `geometry` | `reseed_conformer` |
| `optimization_incomplete` / `negative_frequency` | `retry_from_last_geometry` |
| `walltime` | `escalate_walltime` |
| `node_death` / `missing_output` | `retry_as_is` |
| `nonzero_exit` | `retry_fresh` |
| `unknown`, or attempts ≥ cap | `give_up` |

```python
from autoqchem_plus.execute import decide_restart, FailureKind
decide_restart(FailureKind.WALLTIME, n_submissions=1)   # RestartAction.ESCALATE_WALLTIME
```

## Scope / next
This establishes the interface, a working local backend, the state machine, the
store boundary, and the restart policy. Not yet done (additive): cluster I/O
staging for `SlurmExecutor`, the `PostgresJobStore`, `GPU`/`AWSBatch` backends,
and wiring `RestartAction` values to concrete input-rewriting (e.g.
`retry_from_last_geometry` splicing the last geometry into the next input).

## Tests
```bash
PYTHONPATH=src pytest tests/test_execute.py -q     # 27 tests, no cluster needed
```
