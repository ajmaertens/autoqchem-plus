"""Pluggable compute executors for Auto-QChem+.

One interface (``Executor``: submit -> poll -> result) with swappable backends,
durable server-side job state (``JobStore`` / ``JobRecord``), and a structured
failure taxonomy driving tailored restarts (``restart``).

    >>> from autoqchem_plus.execute import LocalExecutor, JobSpec
    >>> ex = LocalExecutor()
    >>> h = ex.submit(JobSpec(name="hello", command=["echo", "hi"]))
    >>> ex.poll(h)                # JobStatus.RUNNING / DONE
    >>> ex.result(h).status       # JobStatus.DONE
"""
from .base import (
    RESTARTABLE_STATUSES,
    TERMINAL_STATUSES,
    Executor,
    FailureKind,
    JobHandle,
    JobResult,
    JobSpec,
    JobStatus,
)
from .failure_explain import explain_failure, failure_glossary
from .local import LocalExecutor, default_classifier
from .remote import ScratchUnavailable, SGEExecutor, SlurmRemoteExecutor, SSHRemote
from .restart import DEFAULT_MAX_ATTEMPTS, RestartAction, decide_restart
from .slurm import SlurmExecutor, build_sbatch_script, map_slurm_state
from .store import InMemoryJobStore, JobRecord, JobStore

__all__ = [
    "ScratchUnavailable",
    "Executor", "JobSpec", "JobHandle", "JobResult", "JobStatus", "FailureKind",
    "TERMINAL_STATUSES", "RESTARTABLE_STATUSES",
    "LocalExecutor", "default_classifier",
    "SGEExecutor", "SlurmRemoteExecutor", "SSHRemote",
    "SlurmExecutor", "build_sbatch_script", "map_slurm_state",
    "decide_restart", "RestartAction", "DEFAULT_MAX_ATTEMPTS",
    "explain_failure", "failure_glossary",
    "JobStore", "JobRecord", "InMemoryJobStore",
]
