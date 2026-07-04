"""Tests for the executor interface.

LocalExecutor runs real subprocesses; SlurmExecutor is driven by a fake runner
so no cluster is needed. Restart policy and store are pure-unit tested.
"""
import sys
import time

import pytest

from autoqchem_plus.execute import (
    DEFAULT_MAX_ATTEMPTS,
    FailureKind,
    InMemoryJobStore,
    JobRecord,
    JobSpec,
    JobStatus,
    LocalExecutor,
    RestartAction,
    SlurmExecutor,
    build_sbatch_script,
    decide_restart,
    map_slurm_state,
)


def _wait_terminal(ex, handle, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = ex.poll(handle)
        if status in (JobStatus.DONE, JobStatus.FAILED):
            return status
        time.sleep(0.02)
    raise AssertionError(f"job did not finish within {timeout}s (last={status})")


# --- LocalExecutor (real subprocesses) ------------------------------------

def test_local_success_captures_stdout():
    ex = LocalExecutor()
    h = ex.submit(JobSpec(name="ok", command=[sys.executable, "-c", "print('hi there')"]))
    assert _wait_terminal(ex, h) is JobStatus.DONE
    r = ex.result(h)
    assert r.status is JobStatus.DONE
    assert r.exit_code == 0
    assert r.failure_kind is None
    with open(r.stdout_path) as f:
        assert "hi there" in f.read()


def test_local_nonzero_exit_is_failure():
    ex = LocalExecutor()
    h = ex.submit(JobSpec(name="boom", command=[sys.executable, "-c", "import sys; sys.exit(7)"]))
    assert _wait_terminal(ex, h) is JobStatus.FAILED
    r = ex.result(h)
    assert r.exit_code == 7
    assert r.failure_kind is FailureKind.NONZERO_EXIT


def test_local_classifier_detects_scf():
    ex = LocalExecutor()
    cmd = [sys.executable, "-c", "print('SCF has not converged'); import sys; sys.exit(1)"]
    h = ex.submit(JobSpec(name="scf", command=cmd))
    assert _wait_terminal(ex, h) is JobStatus.FAILED
    assert ex.result(h).failure_kind is FailureKind.SCF_NONCONVERGENCE


def test_local_timeout_is_walltime():
    # deterministic clock: submit() reads start=0.0, then poll() reads 100.0 (> timeout)
    ticks = iter([0.0, 100.0, 100.0, 100.0])
    ex = LocalExecutor(clock=lambda: next(ticks))
    h = ex.submit(JobSpec(name="sleepy",
                          command=[sys.executable, "-c", "import time; time.sleep(30)"],
                          timeout_s=1.0))
    status = ex.poll(h)  # clock now reads 100 -> past the 1s timeout -> killed
    assert status is JobStatus.FAILED
    assert ex.result(h).failure_kind is FailureKind.WALLTIME


def test_local_unknown_handle_raises():
    ex = LocalExecutor()
    from autoqchem_plus.execute import JobHandle
    with pytest.raises(KeyError):
        ex.poll(JobHandle(executor="local", job_id="nope"))


# --- restart policy -------------------------------------------------------

@pytest.mark.parametrize("kind,expected", [
    (FailureKind.SCF_NONCONVERGENCE, RestartAction.TIGHTEN_SCF),
    (FailureKind.GEOMETRY, RestartAction.RESEED_CONFORMER),
    (FailureKind.OPTIMIZATION_INCOMPLETE, RestartAction.RETRY_FROM_LAST_GEOMETRY),
    (FailureKind.NEGATIVE_FREQUENCY, RestartAction.RETRY_FROM_LAST_GEOMETRY),
    (FailureKind.WALLTIME, RestartAction.ESCALATE_WALLTIME),
    (FailureKind.NODE_DEATH, RestartAction.RETRY_AS_IS),
    (FailureKind.NONZERO_EXIT, RestartAction.RETRY_FRESH),
    (FailureKind.UNKNOWN, RestartAction.GIVE_UP),
])
def test_restart_policy_per_cause(kind, expected):
    assert decide_restart(kind, n_submissions=0) is expected


def test_restart_cap_applies_uniformly():
    # the legacy bug: failed jobs slipped past the cap. Here every cause gives up.
    for kind in FailureKind:
        assert decide_restart(kind, n_submissions=DEFAULT_MAX_ATTEMPTS) is RestartAction.GIVE_UP


def test_restart_none_cause_gives_up():
    assert decide_restart(None, n_submissions=0) is RestartAction.GIVE_UP


# --- SLURM state mapping + script (no cluster) ----------------------------

@pytest.mark.parametrize("state,status,failure", [
    ("RUNNING", JobStatus.RUNNING, None),
    ("PENDING", JobStatus.SUBMITTED, None),
    ("COMPLETED", JobStatus.DONE, None),
    ("TIMEOUT", JobStatus.FAILED, FailureKind.WALLTIME),
    ("NODE_FAIL", JobStatus.FAILED, FailureKind.NODE_DEATH),
    ("FAILED", JobStatus.FAILED, FailureKind.NONZERO_EXIT),
    ("WEIRD_STATE", JobStatus.INSPECT, None),
])
def test_map_slurm_state(state, status, failure):
    assert map_slurm_state(state) == (status, failure)


def test_build_sbatch_script_has_directives():
    spec = JobSpec(name="g16job", command=["g16", "input.gjf"],
                   resources={"walltime": "12:00:00", "cores": 8, "mem": "16G",
                              "partition": "batch"})
    script = build_sbatch_script(spec)
    assert script.startswith("#!/bin/bash")
    assert "#SBATCH --job-name=g16job" in script
    assert "#SBATCH --time=12:00:00" in script
    assert "#SBATCH --ntasks=8" in script
    assert "#SBATCH --mem=16G" in script
    assert "g16 input.gjf" in script


def test_slurm_submit_parses_job_id_with_fake_runner():
    def fake_runner(argv):
        assert argv[0] == "sbatch"
        return 0, "Submitted batch job 123456\n", ""
    ex = SlurmExecutor(runner=fake_runner)
    h = ex.submit(JobSpec(name="j", command=["echo", "hi"]))
    assert h.executor == "slurm"
    assert h.job_id == "123456"


def test_slurm_submit_raises_on_bad_output():
    ex = SlurmExecutor(runner=lambda argv: (0, "no id here", ""))
    with pytest.raises(RuntimeError):
        ex.submit(JobSpec(name="j", command=["echo", "hi"]))


def test_slurm_poll_maps_squeue_state():
    ex = SlurmExecutor(runner=lambda argv: (0, "RUNNING\n", ""))
    from autoqchem_plus.execute import JobHandle
    assert ex.poll(JobHandle(executor="slurm", job_id="1")) is JobStatus.RUNNING


# --- store ----------------------------------------------------------------

def test_store_roundtrip_and_query():
    store = InMemoryJobStore()
    spec = JobSpec(name="a", command=["echo", "a"])
    store.put("a", JobRecord(spec=spec, status=JobStatus.SUBMITTED))
    store.put("b", JobRecord(spec=spec, status=JobStatus.DONE))
    assert store.get("a").status is JobStatus.SUBMITTED
    assert set(store.by_status(JobStatus.SUBMITTED)) == {"a"}
    assert set(store.all()) == {"a", "b"}
    assert store.get("missing") is None


def test_ssh_retry_on_transient_failure():
    from autoqchem_plus.execute.remote import SSHRemote
    calls = {"n": 0}

    def runner(argv, input_text=None):
        calls["n"] += 1
        return (0, "", "") if calls["n"] >= 2 else (1, "", "Connection closed")

    r = SSHRemote("h", runner=runner, tries=3, backoff=0)
    r.put_dir("/tmp/x", "/remote/y")          # retries past the first failure
    assert calls["n"] == 2


def test_sge_poll_many_batches_qstat():
    from autoqchem_plus.execute import JobHandle, JobStatus
    from autoqchem_plus.execute.remote import SGEExecutor, SSHRemote

    qstat = ("job-ID prior name user state date q\n"
             "-------------------------------------\n"
             "  100 0.5 j1 me r 07/04 q\n"
             "  101 0.5 j2 me qw 07/04 q\n")

    def runner(argv, input_text=None):
        if input_text and input_text.lstrip().startswith("qstat"):
            return 0, qstat, ""
        if input_text and input_text.lstrip().startswith("cat"):
            return 0, "EXIT_CODE=0\n", ""      # job 102 finished (STATUS sentinel)
        return 0, "", ""

    ex = SGEExecutor(SSHRemote("h", runner=runner, backoff=0), "/scratch")
    ex._rundirs = {"100": "/r/100", "101": "/r/101", "102": "/r/102"}
    h1, h2, h3 = (JobHandle("sge", "100"), JobHandle("sge", "101"), JobHandle("sge", "102"))
    res = ex.poll_many([h1, h2, h3])
    assert res[h1] is JobStatus.RUNNING
    assert res[h2] is JobStatus.SUBMITTED
    assert res[h3] is JobStatus.DONE           # absent from qstat -> STATUS check
