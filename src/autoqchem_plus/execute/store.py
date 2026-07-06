"""Durable job state -- the replacement for the legacy per-laptop pickle cache.

``JobRecord`` is shaped like a row of the ``calculation`` table
(db/schema/001_core_schema.sql). ``InMemoryJobStore`` is the reference
implementation of the ``JobStore`` protocol used in tests and single-process
runs; a ``PostgresJobStore`` backed by that table implements the same protocol,
at which point job state survives process death and is shared across machines
and users (the whole reason job state moves server-side).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol, runtime_checkable

from .base import FailureKind, JobHandle, JobSpec, JobStatus


@dataclass
class JobRecord:
    """One job's durable state. Mirrors a ``calculation`` row."""

    spec: JobSpec
    handle: Optional[JobHandle] = None
    status: JobStatus = JobStatus.CREATED
    failure_kind: Optional[FailureKind] = None
    n_submissions: int = 0
    executor: Optional[str] = None
    remote_job_id: Optional[str] = None
    detail: str = ""


@runtime_checkable
class JobStore(Protocol):
    """Persistence boundary. Swap in-memory for Postgres without touching callers."""

    def put(self, key: str, record: JobRecord) -> None: ...
    def get(self, key: str) -> Optional[JobRecord]: ...
    def by_status(self, status: JobStatus) -> dict[str, JobRecord]: ...
    def all(self) -> dict[str, JobRecord]: ...
    def remove(self, key: str) -> None: ...


class InMemoryJobStore:
    """Reference JobStore. Not durable -- for tests and single-process use."""

    def __init__(self) -> None:
        self._records: dict[str, JobRecord] = {}

    def put(self, key: str, record: JobRecord) -> None:
        self._records[key] = record

    def get(self, key: str) -> Optional[JobRecord]:
        return self._records.get(key)

    def by_status(self, status: JobStatus) -> dict[str, JobRecord]:
        return {k: v for k, v in self._records.items() if v.status == status}

    def all(self) -> dict[str, JobRecord]:
        return dict(self._records)

    def remove(self, key: str) -> None:
        self._records.pop(key, None)
