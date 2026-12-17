"""Remote execution over SSH + SGE/UGE or Slurm (e.g. UCLA Hoffman2).

Fills the gap the SlurmExecutor left: actually *staging* a job to a remote
cluster, submitting it through the scheduler, and pulling results back. First
built against Hoffman2's Grid Engine (`qsub`); Hoffman2 moved to Slurm in 2026
(login host ``hoffman2.oarc.ucla.edu``; Grid Engine lives on as the legacy
``hoffman2.idre.ucla.edu``), which ``SlurmRemoteExecutor`` drives. The recipe is:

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
import shlex
import subprocess
import uuid
from collections.abc import Callable

from .base import (
    Executor,
    FailureKind,
    JobHandle,
    JobResult,
    JobSpec,
    JobStatus,
)
from .slurm import map_slurm_state

# runner(argv, input_text) -> (returncode, stdout, stderr)
Runner = Callable[[list, str | None], "tuple[int, str, str]"]

_SUBMITTED_RE = re.compile(r"Your job (\d+)")
_SLURM_SUBMITTED_RE = re.compile(r"Submitted batch job (\d+)")
# `sbatch --parsable` prints "<jobid>" or "<jobid>;<cluster>"
_SLURM_PARSABLE_RE = re.compile(r"^\s*(\d+)(?:;\S+)?\s*$", re.M)
_EXIT_RE = re.compile(r"EXIT_CODE=(-?\d+)")

# Hoffman2 default module names per engine (override via SGEExecutor(module_map=...))
DEFAULT_MODULE_MAP = {
    "xtb": "xtb/6.4.1",
    "orca": "orca/6.0.0",
    "gaussian": "gaussian/g16c02_avx",
    "crest": "crest",
}


def engine_env_lines(engine: str, *, module_init: str | None = None,
                     module_map: dict[str, str] | None = None,
                     engine_paths: dict[str, str] | None = None) -> str:
    """Shell lines that make ``engine`` runnable in a job (and in the Test probe):
    source the module system, load the engine's module(s), and put a self-installed
    engine's directory on PATH / LD_LIBRARY_PATH.

    ``engine_paths`` is for engines the cluster no longer provides as a module (on
    Hoffman2's Slurm: ORCA, xtb, CREST). A value may be the install directory or
    the executable itself; ``module_map`` can still load what it needs alongside
    (e.g. ``openmpi/4.1.8`` for a parallel ORCA)."""
    out = ""
    if module_init:
        out += f"source {module_init}\n"
    module = (module_map or {}).get(engine)
    if module:
        out += f"module load {module}\n"
    path = (engine_paths or {}).get(engine)
    if path:
        q = shlex.quote(path)
        out += (f"_d={q}; [ -d \"$_d\" ] || _d=$(dirname \"$_d\")\n"
                'export PATH="$_d:$PATH" LD_LIBRARY_PATH="$_d${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"\n')
    return out


def _subprocess_runner(argv, input_text=None):
    p = subprocess.run(argv, input=input_text, capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr


class SSHRemote:
    """Minimal SSH/SCP transport to one host (an ssh_config alias).

    Hardened for flaky clusters (e.g. Hoffman2 under batch load):
      * **connection multiplexing** (``ControlMaster``) — every ssh/scp reuses one
        persistent connection, so a poll loop doesn't pay a TCP+auth handshake per
        call and can't trip the server's max-connections limit (the "Connection
        closed" drops seen when submitting many jobs in a tight loop);
      * **retry with backoff** on transient failures;
      * connect timeouts + keepalives so an unreachable host fails fast.
    """

    def __init__(self, host: str, runner: Runner = _subprocess_runner,
                 tries: int = 3, backoff: float = 2.0, *, user: str | None = None,
                 port: int = 22, identity_file: str | None = None):
        self.host = host
        self.user = user
        self.port = port
        self.identity_file = identity_file
        self._runner = runner
        self._tries = tries
        self._backoff = backoff
        # One multiplexed control socket per (host,port,user); %C keeps it short.
        # AQP_SSH_CONTROL_DIR relocates it off ~/.ssh so a read-only key mount (the
        # container case) doesn't break the socket -- point it at a writable dir.
        ctl_dir = os.path.expanduser(os.environ.get("AQP_SSH_CONTROL_DIR", "~/.ssh"))
        try:
            os.makedirs(ctl_dir, exist_ok=True)
        except OSError:
            pass
        self._ctl = os.path.join(ctl_dir, "aqp_cm_%C")
        # Trust-on-first-use known_hosts: a multi-user app can't pre-seed every
        # cluster's host key, and BatchMode suppresses the interactive prompt, so
        # a strict default fails every first connect ("Host key verification
        # failed"). Keep it in the same writable dir as the control socket.
        self._known_hosts = os.path.join(ctl_dir, "aqp_known_hosts")

    def _opts(self) -> list:
        # Per-user identity is passed via -o (accepted by both ssh AND scp, unlike
        # -p/-P which differ) so one SSHRemote works for either transport. When set,
        # only the supplied key is offered (IdentitiesOnly) -> no agent/default-key
        # leakage between users. Absent user/key -> ssh_config alias, as before.
        opts = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
                "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=2",
                # accept-new: trust a cluster's key on first connect but still
                # reject a CHANGED key later (MITM protection); known_hosts must be
                # a writable path since BatchMode can't prompt.
                "-o", "StrictHostKeyChecking=accept-new",
                "-o", f"UserKnownHostsFile={self._known_hosts}",
                "-o", "ControlMaster=auto", "-o", f"ControlPath={self._ctl}",
                "-o", "ControlPersist=120s"]
        if self.user:
            opts += ["-o", f"User={self.user}"]
        if self.port and int(self.port) != 22:
            opts += ["-o", f"Port={self.port}"]
        if self.identity_file:
            opts += ["-o", f"IdentityFile={self.identity_file}", "-o", "IdentitiesOnly=yes"]
        return opts

    def _attempt(self, argv, input_text=None, tries=None):
        import time
        tries = tries or self._tries
        rc, out, err = 1, "", ""
        for a in range(tries):
            rc, out, err = self._runner(argv, input_text)
            if rc == 0:
                return rc, out, err
            if a < tries - 1:
                time.sleep(self._backoff * (a + 1))
        return rc, out, err

    def run(self, script: str) -> tuple[int, str, str]:
        """Run ``script`` in a login shell on the remote host."""
        return self._attempt(["ssh", *self._opts(), self.host, "bash -l"], script, tries=2)

    def put_dir(self, local_dir: str, remote_dir: str) -> None:
        rc, out, err = self._attempt(
            ["scp", *self._opts(), "-q", "-r", f"{local_dir}/.", f"{self.host}:{remote_dir}/"], None)
        if rc != 0:
            raise RuntimeError(f"scp put failed: {err.strip() or out.strip()}")

    def get_dir(self, remote_dir: str, local_dir: str) -> None:
        os.makedirs(local_dir, exist_ok=True)
        rc, out, err = self._attempt(
            ["scp", *self._opts(), "-q", "-r", f"{self.host}:{remote_dir}/.", f"{local_dir}/"], None)
        if rc != 0:
            raise RuntimeError(f"scp get failed: {err.strip() or out.strip()}")


class ScratchUnavailable(RuntimeError):
    """The profile's scratch folder cannot be created on the cluster. Every job of
    the profile would fail the same way, so callers stop instead of retrying."""


def make_rundir(remote: SSHRemote, rundir: str, scratch_base: str) -> None:
    """Create a job's run folder, or say plainly that the scratch folder is wrong.
    The exit code of this ``mkdir`` used to be ignored, so a scratch path that does
    not exist on the cluster surfaced as an scp "No such file" error on upload."""
    rc, out, err = remote.run(f"mkdir -p {rundir}")
    if rc == 255:                    # ssh's own failure: the connection, not the folder
        raise RuntimeError(f"could not reach the cluster: {(err or out).strip()[:200]}")
    if rc != 0:
        reason = (err or out).strip().splitlines()
        raise ScratchUnavailable(
            f"cannot create the scratch folder {scratch_base} on the cluster"
            + (f" ({reason[-1][:200]})" if reason else "")
            + ". Set a folder you can write to on the cluster's shared filesystem "
            "on the Compute page, under Scratch folder, engines & account.")


class SGEExecutor(Executor):
    """Submit engine jobs to an SGE/UGE cluster over SSH (built for Hoffman2)."""

    name = "sge"

    def __init__(
        self,
        remote: SSHRemote,
        scratch_base: str,
        *,
        module_map: dict[str, str] | None = None,
        walltime: str = "00:30:00",
        mem: str = "4G",
        module_init: str = "/u/local/Modules/default/init/modules.sh",
        engine_paths: dict[str, str] | None = None,
    ):
        self.remote = remote
        self.scratch_base = scratch_base.rstrip("/")
        self.module_map = module_map or dict(DEFAULT_MODULE_MAP)
        self.walltime = walltime
        self.mem = mem
        self.module_init = module_init
        self.engine_paths = dict(engine_paths or {})
        self._rundirs: dict[str, str] = {}   # job_id -> remote rundir
        self._counter = 0

    # --- helpers ---
    def _remote_command(self, spec: JobSpec) -> str:
        """Command string for the remote workdir: local file args -> basenames."""
        tokens = []
        for tok in spec.command:
            tokens.append(os.path.basename(tok) if os.path.isfile(tok) else tok)
        return " ".join(tokens)

    def env_lines(self, engine: str) -> str:
        """Environment setup for ``engine`` -- shared by the job and the Test probe."""
        return engine_env_lines(engine, module_init=self.module_init,
                                module_map=self.module_map, engine_paths=self.engine_paths)

    def _scripts(self, spec: JobSpec, rundir: str) -> tuple[str, str]:
        engine = str(spec.metadata.get("engine", spec.command[0]))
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
        omp = f"export OMP_NUM_THREADS={pe_shared}\n" if pe_shared else ""
        inner = (
            f"{self.env_lines(engine)}"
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

        make_rundir(self.remote, rundir, self.scratch_base)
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

    def poll_many(self, handles: list[JobHandle]) -> dict[JobHandle, JobStatus]:
        """Poll many jobs with ONE ``qstat`` (vs one per job) -- essential for
        batches, where per-job polling multiplies SSH round-trips. Jobs still in
        the queue are resolved from the single listing; only those that have left
        it fall back to the per-job STATUS/qacct check."""
        _, out, _ = self.remote.run("qstat 2>/dev/null")
        states: dict[str, str] = {}
        for line in out.splitlines():
            parts = line.split()
            if parts and parts[0].isdigit():
                states[parts[0]] = parts[4] if len(parts) > 4 else ""
        result: dict[JobHandle, JobStatus] = {}
        for h in handles:
            st = states.get(h.job_id)
            if st is None:
                result[h] = self.poll(h)                       # gone from queue -> STATUS/qacct
            elif st.startswith(("r", "t", "R")):
                result[h] = JobStatus.RUNNING
            else:
                result[h] = JobStatus.SUBMITTED
        return result

    def result(self, handle: JobHandle, local_dir: str | None = None,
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
        for _attempt in range(max(1, fetch_retries)):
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


class SlurmRemoteExecutor(Executor):
    """Submit engine jobs to a SLURM cluster over SSH -- the production staged
    path the runner-based ``slurm.SlurmExecutor`` deliberately left as a TODO.

    Same recipe as ``SGEExecutor`` (stage workdir to scratch, run the payload in
    a login shell so ``module load`` resolves, capture the exit code in a STATUS
    sentinel, fetch the rundir back), but driven by ``sbatch``/``squeue``/``sacct``
    instead of ``qsub``/``qstat``/``qacct``. Shares the hardened ``SSHRemote``
    transport (multiplexing + retries), so it inherits the batch-load robustness.
    """

    name = "slurm"

    def __init__(
        self,
        remote: SSHRemote,
        scratch_base: str,
        *,
        module_map: dict[str, str] | None = None,
        walltime: str = "00:30:00",
        mem: str = "4G",
        partition: str | None = None,
        module_init: str | None = None,
        account: str | None = None,
        qos: str | None = None,
        engine_paths: dict[str, str] | None = None,
    ):
        self.remote = remote
        self.scratch_base = scratch_base.rstrip("/")
        self.module_map = module_map or dict(DEFAULT_MODULE_MAP)
        self.walltime = walltime
        self.mem = mem
        self.partition = partition
        # Slurm account (-A) and QOS: Hoffman2 routes a job to a partition from its
        # account (pass -A when you belong to several; --qos=highp for your group's
        # own nodes); Great Lakes-style clusters need --account on every job.
        self.account = account
        self.qos = qos
        # SLURM clusters usually put `module` on PATH via /etc/profile (login
        # shell), so no explicit modules.sh source is needed by default.
        self.module_init = module_init
        self.engine_paths = dict(engine_paths or {})
        self._rundirs: dict[str, str] = {}   # job_id -> remote rundir
        self._counter = 0

    # --- helpers ---
    def _remote_command(self, spec: JobSpec) -> str:
        """Command string for the remote workdir: local file args -> basenames."""
        return " ".join(
            os.path.basename(t) if os.path.isfile(t) else t for t in spec.command
        )

    def env_lines(self, engine: str) -> str:
        """Environment setup for ``engine`` -- shared by the job and the Test probe."""
        return engine_env_lines(engine, module_init=self.module_init,
                                module_map=self.module_map, engine_paths=self.engine_paths)

    def _scripts(self, spec: JobSpec, rundir: str) -> tuple[str, str]:
        engine = str(spec.metadata.get("engine", spec.command[0]))
        walltime = spec.resources.get("walltime", self.walltime)
        mem = spec.resources.get("mem", self.mem)
        partition = spec.resources.get("partition", self.partition)
        account = spec.resources.get("account", self.account)
        qos = spec.resources.get("qos", self.qos)
        # The engines describe a multi-core job in Grid Engine terms: `pe_shared` N
        # slots on one node, `mem` per slot (h_data). In Slurm that is ONE task with
        # N cpus and --mem-per-cpu (Hoffman2's own UGE->Slurm table). Reading only
        # ntasks/--mem here used to give Gaussian/ORCA/CREST 1 core and the per-core
        # memory as the whole job's memory. Explicit `ntasks` is an MPI-style request.
        cpus = spec.resources.get("pe_shared") or spec.resources.get("cpus_per_task") \
            or spec.resources.get("cores")
        ntasks = spec.resources.get("ntasks")

        directives = [
            f"#SBATCH --job-name={spec.name}",
            f"#SBATCH --time={walltime}",
            # always set memory: on Hoffman2 a job without it is given whole nodes
            f"#SBATCH --mem-per-cpu={mem}",
            f"#SBATCH --chdir={rundir}",
            f"#SBATCH --output={rundir}/job.slurm.out",   # #SBATCH paths: absolute
        ]
        mpi = bool(spec.resources.get("mpi"))
        if mpi and cpus and not ntasks:
            # An MPI engine (ORCA) starts one process per core through mpirun, which
            # takes its slot count from Slurm's TASKS: with 1 task x N cpus Open MPI
            # sees one slot and refuses to start N ranks ("not enough slots").
            ntasks, cpus = cpus, None
            directives.append("#SBATCH --nodes=1")
        if ntasks:
            directives.append(f"#SBATCH --ntasks={ntasks}")
        elif cpus:
            directives += ["#SBATCH --nodes=1", "#SBATCH --ntasks=1",
                           f"#SBATCH --cpus-per-task={cpus}"]
        if account:
            directives.append(f"#SBATCH --account={account}")
        if partition:
            directives.append(f"#SBATCH --partition={partition}")
        if qos:
            directives.append(f"#SBATCH --qos={qos}")
        job_sh = "#!/bin/bash\n" + "\n".join(directives) + \
            f"\nbash -l {rundir}/run_inner.sh\n"

        # run_inner runs as a login shell so `module load` resolves modulefiles.
        threads = 1 if mpi else (cpus or ntasks)   # MPI ranks are single-threaded
        omp = f"export OMP_NUM_THREADS={threads}\n" if threads else ""
        inner = (
            f"{self.env_lines(engine)}"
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
            raise ValueError("SlurmRemoteExecutor requires spec.workdir (files to stage)")
        self._counter += 1
        # Unique per submission so a fresh, empty rundir is guaranteed (a reused
        # name would inherit stale restart files, e.g. ORCA's .gbw).
        rundir = f"{self.scratch_base}/{spec.name}-{self._counter}-{uuid.uuid4().hex[:8]}"
        job_sh, inner = self._scripts(spec, rundir)
        with open(os.path.join(spec.workdir, "job.sh"), "w") as f:
            f.write(job_sh)
        with open(os.path.join(spec.workdir, "run_inner.sh"), "w") as f:
            f.write(inner)

        make_rundir(self.remote, rundir, self.scratch_base)
        self.remote.put_dir(spec.workdir, rundir)
        rc, out, err = self.remote.run(f"cd {rundir} && sbatch --parsable job.sh")
        m = _SLURM_PARSABLE_RE.search(out) or _SLURM_SUBMITTED_RE.search(out)
        if rc != 0 or not m:
            raise RuntimeError(f"sbatch failed: {err.strip() or out.strip()}")
        job_id = m.group(1)
        self._rundirs[job_id] = rundir
        return JobHandle(executor=self.name, job_id=job_id)

    def _state_from_sentinel(self, rundir: str, jid: str) -> JobStatus:
        """Job has left the queue -> STATUS sentinel, else sacct's final state."""
        _, status_out, _ = self.remote.run(f"cat {rundir}/STATUS 2>/dev/null")
        m = _EXIT_RE.search(status_out)
        if m is not None:
            return JobStatus.DONE if m.group(1) == "0" else JobStatus.FAILED
        # STATUS missing while gone from the queue: shared FS may not have flushed
        # yet, or the scheduler killed the job (OOM/walltime) before run_inner ran.
        _, sacct_out, _ = self.remote.run(
            f"sacct -j {jid} -n -o State -P 2>/dev/null")
        final = sacct_out.strip().splitlines()[0] if sacct_out.strip() else ""
        if final:
            return map_slurm_state(final)[0]
        return JobStatus.SUBMITTED   # genuinely transient: STATUS not flushed yet

    def poll(self, handle: JobHandle) -> JobStatus:
        jid = handle.job_id
        rundir = self._rundirs[jid]
        _, out, _ = self.remote.run(f"squeue -j {jid} -h -o %T 2>/dev/null")
        state = out.strip().splitlines()[0] if out.strip() else ""
        if state:
            mapped = map_slurm_state(state)[0]
            # still queued/running -> report it; terminal squeue states are rare
            # (jobs usually leave the queue) but map through for completeness.
            if mapped in (JobStatus.SUBMITTED, JobStatus.RUNNING):
                return mapped
        return self._state_from_sentinel(rundir, jid)

    def poll_many(self, handles: list[JobHandle]) -> dict[JobHandle, JobStatus]:
        """Poll many jobs with ONE ``squeue`` (vs one per job) -- essential for
        batches. Jobs still in the queue are resolved from the single listing;
        only those that have left it fall back to the STATUS/sacct check."""
        _, out, _ = self.remote.run("squeue -h -o '%i %T' 2>/dev/null")
        states: dict[str, str] = {}
        for line in out.splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0].split("_")[0].isdigit():
                states[parts[0]] = parts[1]
        result: dict[JobHandle, JobStatus] = {}
        for h in handles:
            st = states.get(h.job_id)
            if st is None:
                result[h] = self._state_from_sentinel(self._rundirs[h.job_id], h.job_id)
            else:
                result[h] = map_slurm_state(st)[0]
        return result

    def result(self, handle: JobHandle, local_dir: str | None = None,
               fetch_retries: int = 5, fetch_delay: float = 2.0) -> JobResult:
        import time

        jid = handle.job_id
        rundir = self._rundirs[jid]
        status = self.poll(handle)
        local_dir = local_dir or rundir.split("/")[-1]

        # Refetch until the engine output is present AND non-empty: on a shared FS
        # the STATUS sentinel can become visible a beat before stdout contents do.
        stdout_local = os.path.join(local_dir, "engine_stdout.txt")
        for _ in range(max(1, fetch_retries)):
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
            output_dir=local_dir,
            detail=f"slurm job {jid}",
        )

    def cancel(self, handle: JobHandle) -> None:
        self.remote.run(f"scancel {handle.job_id}")
