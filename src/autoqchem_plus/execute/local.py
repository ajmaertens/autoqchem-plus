"""LocalExecutor -- run jobs as local subprocesses.

Fully functional (unlike the SLURM skeleton): great for MLIP/xTB tasks that
need a machine but no scheduler, and for development/testing. Job output is
captured to files so ``result()`` works after the process exits.
"""
from __future__ import annotations

import os
import signal
import subprocess
import tempfile
import time
from typing import Callable, Optional

from .base import (
    Executor,
    FailureKind,
    JobHandle,
    JobResult,
    JobSpec,
    JobStatus,
)

# engine-specific failure classifier: (exit_code, stdout, stderr) -> FailureKind|None
Classifier = Callable[[int, str, str], Optional[FailureKind]]


def default_classifier(exit_code: int, stdout: str, stderr: str) -> Optional[FailureKind]:
    """Best-effort cause from output text; falls back to NONZERO_EXIT.

    Cheap substring checks that work across engines; a real deployment can pass
    an engine-aware classifier to ``LocalExecutor(classify=...)``.
    """
    if exit_code == 0:
        return None
    blob = f"{stdout}\n{stderr}".lower()
    if "scf" in blob and ("not converged" in blob or "convergence failure" in blob):
        return FailureKind.SCF_NONCONVERGENCE
    if "no geometry" in blob or "geometry optimization failed" in blob:
        return FailureKind.GEOMETRY
    return FailureKind.NONZERO_EXIT


class _LocalJob:
    __slots__ = ("proc", "spec", "start", "stdout_path", "stderr_path",
                 "final_status", "failure_kind", "exit_code")

    def __init__(self, proc, spec, start, stdout_path, stderr_path):
        self.proc: subprocess.Popen = proc
        self.spec: JobSpec = spec
        self.start: float = start
        self.stdout_path: str = stdout_path
        self.stderr_path: str = stderr_path
        self.final_status: Optional[JobStatus] = None
        self.failure_kind: Optional[FailureKind] = None
        self.exit_code: Optional[int] = None


class LocalExecutor(Executor):
    name = "local"

    def __init__(self, classify: Classifier = default_classifier, clock: Callable[[], float] = time.monotonic):
        self._jobs: dict[str, _LocalJob] = {}
        self._classify = classify
        self._clock = clock          # injectable for deterministic timeout tests
        self._counter = 0

    def submit(self, spec: JobSpec) -> JobHandle:
        workdir = spec.workdir or tempfile.mkdtemp(prefix="aqp_local_")
        os.makedirs(workdir, exist_ok=True)
        out_path = os.path.join(workdir, f"{spec.name}.stdout")
        err_path = os.path.join(workdir, f"{spec.name}.stderr")
        env = {**os.environ, **spec.env}

        out_f = open(out_path, "w")
        err_f = open(err_path, "w")
        proc = subprocess.Popen(
            spec.command, cwd=workdir, env=env,
            stdout=out_f, stderr=err_f, start_new_session=True,
        )
        out_f.close()
        err_f.close()

        self._counter += 1
        job_id = f"{proc.pid}-{self._counter}"
        self._jobs[job_id] = _LocalJob(proc, spec, self._clock(), out_path, err_path)
        return JobHandle(executor=self.name, job_id=job_id)

    def poll(self, handle: JobHandle) -> JobStatus:
        job = self._require(handle)
        if job.final_status is not None:
            return job.final_status

        rc = job.proc.poll()
        if rc is None:
            # still running -- enforce the wall-clock timeout
            if job.spec.timeout_s is not None and (self._clock() - job.start) > job.spec.timeout_s:
                self._kill(job)
                job.exit_code = job.proc.poll()
                job.final_status = JobStatus.FAILED
                job.failure_kind = FailureKind.WALLTIME
                return job.final_status
            return JobStatus.RUNNING

        # finished on its own
        job.exit_code = rc
        if rc == 0:
            job.final_status = JobStatus.DONE
        else:
            job.final_status = JobStatus.FAILED
            job.failure_kind = self._classify(rc, *self._read_output(job))
        return job.final_status

    def result(self, handle: JobHandle, local_dir: str = None) -> JobResult:
        # local_dir is accepted for interface parity with remote executors
        # (outputs already live locally, so it is ignored here).
        job = self._require(handle)
        status = self.poll(handle)
        if status not in (JobStatus.DONE, JobStatus.FAILED):
            # not finished yet; report the live status without a terminal verdict
            return JobResult(status=status, exit_code=None,
                             stdout_path=job.stdout_path, stderr_path=job.stderr_path,
                             output_dir=job.spec.workdir, detail="job still running")
        return JobResult(
            status=status,
            failure_kind=job.failure_kind,
            exit_code=job.exit_code,
            stdout_path=job.stdout_path,
            stderr_path=job.stderr_path,
            output_dir=job.spec.workdir,     # outputs already live here
            detail="" if status is JobStatus.DONE else f"exit={job.exit_code}",
        )

    def cancel(self, handle: JobHandle) -> None:
        job = self._require(handle)
        if job.final_status is None and job.proc.poll() is None:
            self._kill(job)
            job.exit_code = job.proc.poll()
            job.final_status = JobStatus.FAILED
            job.failure_kind = FailureKind.UNKNOWN

    # --- helpers ---
    def _require(self, handle: JobHandle) -> _LocalJob:
        job = self._jobs.get(handle.job_id)
        if job is None:
            raise KeyError(f"unknown local job {handle.job_id!r}")
        return job

    def _kill(self, job: _LocalJob) -> None:
        try:
            os.killpg(os.getpgid(job.proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            job.proc.kill()
        try:
            job.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass

    @staticmethod
    def _read_output(job: _LocalJob) -> tuple[str, str]:
        def _read(path: str) -> str:
            try:
                with open(path) as f:
                    return f.read()
            except OSError:
                return ""
        return _read(job.stdout_path), _read(job.stderr_path)
