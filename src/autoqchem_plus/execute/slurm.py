"""SlurmExecutor -- lightweight, unit-testable SLURM state machine.

Real sbatch-script generation and squeue/sacct state mapping, but the actual
shell/SSH call is injected as a ``runner`` so this is testable offline. On a
login node the default runner shells out locally; over SSH you pass a runner
that executes remotely (replacing the legacy fabric/paramiko-from-a-laptop model).

This class does no file staging -- it's the state machine, not a full submission
path. For production SLURM (stage workdir -> ``sbatch`` -> poll -> fetch results,
with SSH multiplexing/retries), use ``remote.SlurmRemoteExecutor``, which reuses
``map_slurm_state`` from here. The two share the SLURM state vocabulary.
"""
from __future__ import annotations

import re
import subprocess
from collections.abc import Callable

from .base import (
    Executor,
    FailureKind,
    JobHandle,
    JobResult,
    JobSpec,
    JobStatus,
)

# runner(argv) -> (exit_code, stdout, stderr)
Runner = Callable[[list[str]], "tuple[int, str, str]"]

_SUBMITTED_RE = re.compile(r"Submitted batch job (\d+)")

# SLURM state code -> (our status, failure cause if terminal-bad)
_STATE_MAP: dict[str, tuple[JobStatus, FailureKind | None]] = {
    "PENDING": (JobStatus.SUBMITTED, None),
    "PD": (JobStatus.SUBMITTED, None),
    "CONFIGURING": (JobStatus.SUBMITTED, None),
    "RUNNING": (JobStatus.RUNNING, None),
    "R": (JobStatus.RUNNING, None),
    "COMPLETING": (JobStatus.RUNNING, None),
    "COMPLETED": (JobStatus.DONE, None),
    "CD": (JobStatus.DONE, None),
    "TIMEOUT": (JobStatus.FAILED, FailureKind.WALLTIME),
    "TO": (JobStatus.FAILED, FailureKind.WALLTIME),
    "NODE_FAIL": (JobStatus.FAILED, FailureKind.NODE_DEATH),
    "NF": (JobStatus.FAILED, FailureKind.NODE_DEATH),
    "OUT_OF_MEMORY": (JobStatus.FAILED, FailureKind.NODE_DEATH),
    "OOM": (JobStatus.FAILED, FailureKind.NODE_DEATH),
    "FAILED": (JobStatus.FAILED, FailureKind.NONZERO_EXIT),
    "F": (JobStatus.FAILED, FailureKind.NONZERO_EXIT),
    "CANCELLED": (JobStatus.FAILED, FailureKind.UNKNOWN),
    "CA": (JobStatus.FAILED, FailureKind.UNKNOWN),
}


def map_slurm_state(state: str) -> tuple[JobStatus, FailureKind | None]:
    """Map a raw squeue/sacct state token to (JobStatus, FailureKind|None)."""
    return _STATE_MAP.get(state.strip().upper(), (JobStatus.INSPECT, None))


def _local_runner(argv: list[str]) -> tuple[int, str, str]:
    p = subprocess.run(argv, capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr


def build_sbatch_script(spec: JobSpec) -> str:
    """Render an sbatch script from a JobSpec's resources."""
    r = spec.resources
    lines = ["#!/bin/bash"]
    directives = [
        ("--job-name", spec.name),
        ("--time", r.get("walltime", "23:59:00")),
        ("--nodes", r.get("nodes", 1)),
        ("--ntasks", r.get("ntasks", r.get("cores", 1))),
        ("--mem", r.get("mem")),
        ("--partition", r.get("partition")),
    ]
    for flag, val in directives:
        if val is not None:
            lines.append(f"#SBATCH {flag}={val}")
    for key, val in spec.env.items():
        lines.append(f"export {key}={val}")
    lines.append(" ".join(spec.command))
    return "\n".join(lines) + "\n"


class SlurmExecutor(Executor):
    name = "slurm"

    def __init__(self, runner: Runner = _local_runner):
        self._runner = runner

    def submit(self, spec: JobSpec) -> JobHandle:
        # NOTE: production must stage the sbatch script + inputs to the cluster
        # first; here we build the script and hand it to `sbatch` via the runner.
        script = build_sbatch_script(spec)  # noqa: F841 (staging is the TODO)
        rc, out, err = self._runner(["sbatch", f"--job-name={spec.name}"])
        if rc != 0:
            raise RuntimeError(f"sbatch failed (rc={rc}): {err.strip() or out.strip()}")
        m = _SUBMITTED_RE.search(out)
        if not m:
            raise RuntimeError(f"could not parse sbatch output: {out!r}")
        return JobHandle(executor=self.name, job_id=m.group(1))

    def poll(self, handle: JobHandle) -> JobStatus:
        rc, out, err = self._runner(
            ["squeue", "-j", handle.job_id, "-h", "-o", "%T"]
        )
        state = out.strip()
        if rc == 0 and state:
            return map_slurm_state(state)[0]
        # not in the queue -> ask the accounting DB for the final state
        rc2, out2, _ = self._runner(
            ["sacct", "-j", handle.job_id, "-n", "-o", "State", "-P"]
        )
        final = out2.strip().splitlines()[0] if out2.strip() else ""
        return map_slurm_state(final)[0] if final else JobStatus.INSPECT

    def result(self, handle: JobHandle, local_dir: str | None = None) -> JobResult:
        rc, out, _ = self._runner(
            ["sacct", "-j", handle.job_id, "-n", "-o", "State,ExitCode", "-P"]
        )
        line = out.strip().splitlines()[0] if out.strip() else ""
        if not line:
            return JobResult(status=JobStatus.INSPECT, detail="no sacct record")
        parts = line.split("|")
        state = parts[0]
        exit_code = None
        if len(parts) > 1 and ":" in parts[1]:
            exit_code = int(parts[1].split(":")[0])
        status, failure = map_slurm_state(state)
        return JobResult(status=status, failure_kind=failure,
                         exit_code=exit_code, detail=f"slurm state={state}")

    def cancel(self, handle: JobHandle) -> None:
        self._runner(["scancel", handle.job_id])
