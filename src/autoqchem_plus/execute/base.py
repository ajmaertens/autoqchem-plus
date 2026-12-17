"""Core executor abstractions.

An ``Executor`` is the one interface the rest of Auto-QChem+ codes against;
concrete backends (local subprocess, SLURM, GPU box, AWS Batch) implement it.
The enums here deliberately mirror the ``calculation`` table in
``db/schema/001_core_schema.sql`` so job state can live in Postgres (durable,
multi-user, machine-independent) instead of the legacy per-laptop pickle cache.
"""
from __future__ import annotations

import abc
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum


class JobStatus(str, Enum):
    """Job lifecycle. Values match ``calculation.status`` CHECK constraint."""

    CREATED = "created"
    SUBMITTED = "submitted"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    INCOMPLETE = "incomplete"   # ran, but not all steps finished -> restartable
    INSPECT = "inspect"         # needs human attention
    UPLOADED = "uploaded"


#: statuses that need no further action from the executor/restart loop
TERMINAL_STATUSES = frozenset({JobStatus.DONE, JobStatus.UPLOADED})
#: statuses the restart policy is allowed to act on
RESTARTABLE_STATUSES = frozenset({JobStatus.FAILED, JobStatus.INCOMPLETE})


class FailureKind(str, Enum):
    """Structured failure taxonomy -> stored in ``calculation.failure_kind``.

    Replaces the legacy "everything is either failed or incomplete" split with
    causes that map to *different* restart strategies (see ``restart.py``).
    """

    SCF_NONCONVERGENCE = "scf_nonconvergence"
    GEOMETRY = "geometry"                       # blew up / no geometry in output
    OPTIMIZATION_INCOMPLETE = "optimization_incomplete"
    NEGATIVE_FREQUENCY = "negative_frequency"
    WALLTIME = "walltime"
    NODE_DEATH = "node_death"
    MISSING_OUTPUT = "missing_output"           # scheduler ran but no log came back
    NONZERO_EXIT = "nonzero_exit"
    SETUP = "setup"                             # cluster profile is wrong; no job ran
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class JobSpec:
    """What to run -- engine-agnostic. Backends translate this to their world."""

    name: str
    command: list[str]                                    # argv to execute
    workdir: str | None = None
    env: Mapping[str, str] = field(default_factory=dict)
    timeout_s: float | None = None                     # wall clock; None = unbounded
    resources: Mapping[str, object] = field(default_factory=dict)  # cores/mem/walltime/partition
    metadata: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class JobHandle:
    """Opaque, serializable pointer to a submitted job.

    Being plain data (executor tag + id) is what lets a *different* process or
    machine poll a job the first one submitted -- the multi-user requirement.
    """

    executor: str          # 'local' | 'slurm' | 'gpu' | 'aws_batch'
    job_id: str            # local child token or scheduler job id


@dataclass
class JobResult:
    """Terminal outcome of a job."""

    status: JobStatus
    failure_kind: FailureKind | None = None
    exit_code: int | None = None
    stdout_path: str | None = None
    stderr_path: str | None = None
    #: local directory holding the job's output files (where it ran, or where a
    #: remote executor fetched results to) -- engines read output files from here
    output_dir: str | None = None
    detail: str = ""


class Executor(abc.ABC):
    """Backend interface: submit -> poll -> result (+ optional cancel)."""

    #: short tag stamped into every JobHandle this executor makes
    name: str = "base"

    @abc.abstractmethod
    def submit(self, spec: JobSpec) -> JobHandle:
        """Start the job and return a durable handle to it."""

    @abc.abstractmethod
    def poll(self, handle: JobHandle) -> JobStatus:
        """Cheap status check; advances internal state (e.g. enforces timeout)."""

    @abc.abstractmethod
    def result(self, handle: JobHandle, local_dir: str | None = None) -> JobResult:
        """Full terminal result (reads outputs, classifies failure). Remote executors
        fetch the job's directory into ``local_dir``; local ones may ignore it."""

    def cancel(self, handle: JobHandle) -> None:
        """Best-effort cancellation. Optional; default is unsupported."""
        raise NotImplementedError(f"{self.name} executor does not support cancel()")
