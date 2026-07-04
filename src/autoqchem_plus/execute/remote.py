"""Remote execution over SSH + SGE/UGE (e.g. UCLA Hoffman2).

Fills the gap the SlurmExecutor left: actually *staging* a job to a remote
cluster, submitting it through the scheduler, and pulling results back. Built
and validated against Hoffman2 (SGE/UGE, `qsub`), where the working recipe is:

  * stage the job's workdir into the user's scratch,
  * run the payload in a **login shell** (`bash -l`) so `module load` can find
    its modulefiles (a non-login batch shell has no MODULEPATH), and
  * `qsub` a small script, poll `qstat`, read a STATUS sentinel for the exit code.

``SSHRemote`` is the transport (shells out to ``ssh``/``scp``); it takes an
injectable ``runner`` so the executor's logic is unit-testable with no network.
"""
from __future__ import annotations

import os
import re
import subprocess
import uuid
from typing import Callable, Dict, Optional

from .base import (
    Executor,
    FailureKind,
    JobHandle,
    JobResult,
    JobSpec,
    JobStatus,
)

# runner(argv, input_text) -> (returncode, stdout, stderr)
Runner = Callable[[list, Optional[str]], "tuple[int, str, str]"]

_SUBMITTED_RE = re.compile(r"Your job (\d+)")
_EXIT_RE = re.compile(r"EXIT_CODE=(-?\d+)")

# Hoffman2 default module names per engine (override via SGEExecutor(module_map=...))
DEFAULT_MODULE_MAP = {
    "xtb": "xtb/6.4.1",
    "orca": "orca/6.0.0",
    "gaussian": "gaussian/g16c02_avx",
    "crest": "crest",
}


def _subprocess_runner(argv, input_text=None):
    p = subprocess.run(argv, input=input_text, capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr


class SSHRemote:
    """Minimal SSH/SCP transport to one host (an ssh_config alias).

    Every ssh/scp call carries a connect timeout so a flaky/unreachable cluster
    fails fast instead of hanging a caller (e.g. a poll loop) indefinitely.
    """

    #: options that make ssh/scp fail fast rather than hang or prompt
    _OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
             "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=2"]

    def __init__(self, host: str, runner: Runner = _subprocess_runner):
        self.host = host
        self._runner = runner

    def run(self, script: str) -> "tuple[int, str, str]":
        """Run ``script`` in a login shell on the remote host."""
        return self._runner(["ssh", *self._OPTS, self.host, "bash -l"], script)

    def put_dir(self, local_dir: str, remote_dir: str) -> None:
        rc, out, err = self._runner(
            ["scp", *self._OPTS, "-q", "-r", f"{local_dir}/.", f"{self.host}:{remote_dir}/"], None
        )
        if rc != 0:
            raise RuntimeError(f"scp put failed: {err.strip() or out.strip()}")

    def get_dir(self, remote_dir: str, local_dir: str) -> None:
        os.makedirs(local_dir, exist_ok=True)
        rc, out, err = self._runner(
            ["scp", *self._OPTS, "-q", "-r", f"{self.host}:{remote_dir}/.", f"{local_dir}/"], None
        )
        if rc != 0:
            raise RuntimeError(f"scp get failed: {err.strip() or out.strip()}")


class SGEExecutor(Executor):
    """Submit engine jobs to an SGE/UGE cluster over SSH (built for Hoffman2)."""

    name = "sge"

    def __init__(
        self,
        remote: SSHRemote,
        scratch_base: str,
        *,
        module_map: Optional[Dict[str, str]] = None,
        walltime: str = "00:30:00",
        mem: str = "4G",
        module_init: str = "/u/local/Modules/default/init/modules.sh",
    ):
        self.remote = remote
        self.scratch_base = scratch_base.rstrip("/")
        self.module_map = module_map or dict(DEFAULT_MODULE_MAP)
        self.walltime = walltime
        self.mem = mem
        self.module_init = module_init
        self._rundirs: Dict[str, str] = {}   # job_id -> remote rundir
        self._counter = 0

    # --- helpers ---
    def _remote_command(self, spec: JobSpec) -> str:
        """Command string for the remote workdir: local file args -> basenames."""
        tokens = []
        for tok in spec.command:
            tokens.append(os.path.basename(tok) if os.path.isfile(tok) else tok)
        return " ".join(tokens)

    def _scripts(self, spec: JobSpec, rundir: str) -> "tuple[str, str]":
        engine = str(spec.metadata.get("engine", spec.command[0]))
        module = self.module_map.get(engine)
        walltime = spec.resources.get("walltime", self.walltime)
        mem = spec.resources.get("mem", self.mem)
        pe_shared = spec.resources.get("pe_shared")     # multi-core (e.g. CREST)

        pe_line = f"#$ -pe shared {pe_shared}\n" if pe_shared else ""
        job_sh = (
            "#!/bin/bash\n"
            f"#$ -N {spec.name}\n"
            f"#$ -l h_rt={walltime},h_data={mem}\n"
            f"{pe_line}"
            "#$ -cwd\n#$ -j y\n#$ -o job.sge.out\n"
            f"bash -l {rundir}/run_inner.sh\n"
        )
        # run_inner runs as a login shell so `module load` resolves modulefiles;
        # $? is captured literally here (no nested-quote expansion problems).
        load = f"module load {module}\n" if module else ""
        omp = f"export OMP_NUM_THREADS={pe_shared}\n" if pe_shared else ""
        inner = (
            f"source {self.module_init}\n"
            f"{load}"
            f"{omp}"
            f"export GAUSS_SCRDIR={rundir}\n"     # Gaussian scratch (harmless for others)
            f"cd {rundir}\n"
            f"{self._remote_command(spec)} > engine_stdout.txt 2>&1\n"
            "echo EXIT_CODE=$? > STATUS\n"
        )
        return job_sh, inner

    # --- Executor interface ---
    def submit(self, spec: JobSpec) -> JobHandle:
        if not spec.workdir:
            raise ValueError("SGEExecutor requires spec.workdir (files to stage)")
        self._counter += 1
        # Unique per submission (uuid) so a fresh, empty rundir is guaranteed --
        # otherwise a reused name inherits stale restart files (e.g. ORCA's .gbw),
        # which corrupts the run ("input geometry does not match current geometry").
        rundir = f"{self.scratch_base}/{spec.name}-{self._counter}-{uuid.uuid4().hex[:8]}"
        job_sh, inner = self._scripts(spec, rundir)
        with open(os.path.join(spec.workdir, "job.sh"), "w") as f:
            f.write(job_sh)
        with open(os.path.join(spec.workdir, "run_inner.sh"), "w") as f:
            f.write(inner)

        self.remote.run(f"mkdir -p {rundir}")
        self.remote.put_dir(spec.workdir, rundir)
        rc, out, err = self.remote.run(f"cd {rundir} && qsub job.sh")
        m = _SUBMITTED_RE.search(out)
        if rc != 0 or not m:
            raise RuntimeError(f"qsub failed: {err.strip() or out.strip()}")
        job_id = m.group(1)
        self._rundirs[job_id] = rundir
        return JobHandle(executor=self.name, job_id=job_id)

    def poll(self, handle: JobHandle) -> JobStatus:
        jid = handle.job_id
        rundir = self._rundirs[jid]
        _, out, _ = self.remote.run(
            f"qstat 2>/dev/null | awk '$1==\"{jid}\" {{print $5}}'"
        )
        state = out.strip()
        if state.startswith(("r", "t", "R")):
            return JobStatus.RUNNING
        if state.startswith(("qw", "hqw", "hRwq", "w")):
            return JobStatus.SUBMITTED
        # not in the queue -> read the STATUS sentinel the job writes on exit
        _, status_out, _ = self.remote.run(f"cat {rundir}/STATUS 2>/dev/null")
        m = _EXIT_RE.search(status_out)
        if m is not None:
            return JobStatus.DONE if m.group(1) == "0" else JobStatus.FAILED
        # STATUS missing while gone from the queue: either the shared FS hasn't
        # flushed it yet, or the scheduler KILLED the job (OOM / walltime) before
        # run_inner could write STATUS. Consult accounting -- once qacct has a
        # record the job is truly over, so a still-missing STATUS means it died.
        _, qacct_out, _ = self.remote.run(
            f"qacct -j {jid} 2>/dev/null | grep -E 'exit_status|failed'"
        )
        if qacct_out.strip():
            return JobStatus.FAILED
        return JobStatus.SUBMITTED   # genuinely transient: left queue, STATUS not flushed yet

    def result(self, handle: JobHandle, local_dir: Optional[str] = None,
               fetch_retries: int = 5, fetch_delay: float = 2.0) -> JobResult:
        import time

        jid = handle.job_id
        rundir = self._rundirs[jid]
        status = self.poll(handle)
        local_dir = local_dir or rundir.split("/")[-1]

        # Refetch until the engine output is actually present AND non-empty:
        # on a shared FS the STATUS sentinel can become visible to the login
        # node a beat before the stdout contents do, yielding an empty file.
        stdout_local = os.path.join(local_dir, "engine_stdout.txt")
        for attempt in range(max(1, fetch_retries)):
            self.remote.get_dir(rundir, local_dir)
            if status is not JobStatus.DONE:
                break
            if os.path.isfile(stdout_local) and os.path.getsize(stdout_local) > 0:
                break
            time.sleep(fetch_delay)

        exit_code = None
        try:
            with open(os.path.join(local_dir, "STATUS")) as f:
                m = _EXIT_RE.search(f.read())
                exit_code = int(m.group(1)) if m else None
        except OSError:
            pass

        stdout_path = os.path.join(local_dir, "engine_stdout.txt")
        failure = None
        if status is JobStatus.FAILED:
            failure = FailureKind.WALLTIME if exit_code in (137, 152) else FailureKind.NONZERO_EXIT
        return JobResult(
            status=status, failure_kind=failure, exit_code=exit_code,
            stdout_path=stdout_path if os.path.isfile(stdout_path) else None,
            output_dir=local_dir,            # results were fetched here
            detail=f"sge job {jid}",
        )

    def cancel(self, handle: JobHandle) -> None:
        self.remote.run(f"qdel {handle.job_id}")
