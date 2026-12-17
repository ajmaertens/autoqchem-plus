"""Tests for the SSH/SGE remote executor -- no network (stubbed transport)."""
import os

import pytest

from autoqchem_plus.execute import JobHandle, JobSpec, JobStatus
from autoqchem_plus.execute.remote import (
    ScratchUnavailable,
    SGEExecutor,
    SlurmRemoteExecutor,
    SSHRemote,
)


class StubRemote(SSHRemote):
    """SSHRemote whose run() is driven by substring->response rules."""

    def __init__(self, rules):
        self.rules = rules            # list of (substring, (rc, out, err))
        self.runs = []
        self.puts = []
        self.gets = []

    def run(self, script):
        self.runs.append(script)
        for needle, resp in self.rules:
            if needle in script:
                return resp
        return (0, "", "")

    def put_dir(self, local_dir, remote_dir):
        self.puts.append((local_dir, remote_dir))

    def get_dir(self, remote_dir, local_dir):
        self.gets.append((remote_dir, local_dir))
        os.makedirs(local_dir, exist_ok=True)


@pytest.fixture
def workdir(tmp_path):
    (tmp_path / "mol.xyz").write_text("1\n\nH 0 0 0\n")
    return str(tmp_path)


def test_ssh_remote_run_uses_login_shell():
    calls = {}

    def runner(argv, input_text):
        calls["argv"] = argv
        calls["input"] = input_text
        return (0, "ok", "")

    SSHRemote("hoffman2", runner=runner).run("echo hi")
    argv = calls["argv"]
    assert argv[0] == "ssh" and argv[-2:] == ["hoffman2", "bash -l"]
    assert "BatchMode=yes" in argv and "ConnectTimeout=15" in argv   # fail-fast opts
    # trust-on-first-use: a user's first cluster connect must not fail on an
    # unknown host key (BatchMode can't prompt) -> accept-new + writable known_hosts
    assert "StrictHostKeyChecking=accept-new" in argv
    assert any(a.startswith("UserKnownHostsFile=") for a in argv)
    assert calls["input"] == "echo hi"          # script piped to a login shell


def test_submit_stages_writes_scripts_and_parses_job_id(workdir):
    remote = StubRemote([("qsub", (0, "Your job 987654 (\"xtb_sp\") has been submitted", ""))])
    ex = SGEExecutor(remote, "/u/scratch/m/maertens/aqp", module_map={"xtb": "xtb/6.4.1"})
    spec = JobSpec(name="xtb_sp", command=["xtb", os.path.join(workdir, "mol.xyz"), "--sp"],
                   workdir=workdir, metadata={"engine": "xtb"})

    handle = ex.submit(spec)
    assert handle.executor == "sge" and handle.job_id == "987654"
    # staged the workdir and wrote both scripts into it
    assert remote.puts and remote.puts[0][0] == workdir
    job_sh = open(os.path.join(workdir, "job.sh")).read()
    inner = open(os.path.join(workdir, "run_inner.sh")).read()
    assert "#$ -l h_rt=" in job_sh and "bash -l" in job_sh
    assert "module load xtb/6.4.1" in inner
    assert "xtb mol.xyz --sp" in inner            # local path -> basename
    assert "echo EXIT_CODE=$? > STATUS" in inner


def test_submit_requires_workdir():
    ex = SGEExecutor(StubRemote([]), "/scratch")
    with pytest.raises(ValueError):
        ex.submit(JobSpec(name="j", command=["xtb"], metadata={"engine": "xtb"}))


def test_poll_maps_queue_states(workdir):
    def make(state_out, status_file=""):
        rules = [("awk", (0, state_out, "")), ("cat", (0, status_file, ""))]
        remote = StubRemote([("qsub", (0, "Your job 5 has been submitted", ""))] + rules)
        ex = SGEExecutor(remote, "/scratch", module_map={"xtb": "xtb/6.4.1"})
        h = ex.submit(JobSpec(name="j", command=["xtb", os.path.join(workdir, "mol.xyz")],
                              workdir=workdir, metadata={"engine": "xtb"}))
        return ex, h

    ex, h = make("r"); assert ex.poll(h) is JobStatus.RUNNING
    ex, h = make("qw"); assert ex.poll(h) is JobStatus.SUBMITTED
    ex, h = make("", "EXIT_CODE=0\n"); assert ex.poll(h) is JobStatus.DONE
    ex, h = make("", "EXIT_CODE=1\n"); assert ex.poll(h) is JobStatus.FAILED
    ex, h = make("", ""); assert ex.poll(h) is JobStatus.SUBMITTED   # gone but STATUS not flushed


def test_result_fetches_and_reads_exit_code(workdir, tmp_path):
    remote = StubRemote([
        ("qsub", (0, "Your job 42 has been submitted", "")),
        ("awk", (0, "", "")),                       # not in queue
        ("cat", (0, "EXIT_CODE=0\n", "")),          # done
    ])
    ex = SGEExecutor(remote, "/scratch", module_map={"xtb": "xtb/6.4.1"})
    h = ex.submit(JobSpec(name="j", command=["xtb", os.path.join(workdir, "mol.xyz")],
                          workdir=workdir, metadata={"engine": "xtb"}))
    local = str(tmp_path / "fetched")
    # simulate the fetched STATUS file the executor will read
    os.makedirs(local, exist_ok=True)
    open(os.path.join(local, "STATUS"), "w").write("EXIT_CODE=0\n")
    open(os.path.join(local, "engine_stdout.txt"), "w").write("TOTAL ENERGY -5.07 Eh\n")

    res = ex.result(h, local_dir=local)
    assert res.status is JobStatus.DONE and res.exit_code == 0
    assert res.stdout_path.endswith("engine_stdout.txt")
    assert remote.gets                                    # fetched the rundir


# --- SlurmRemoteExecutor: same staged path, sbatch/squeue/sacct -------------

def test_slurm_remote_submit_stages_and_parses_job_id(workdir):
    remote = StubRemote([("sbatch", (0, "Submitted batch job 987654\n", ""))])
    ex = SlurmRemoteExecutor(remote, "/scratch/maertens/aqp",
                             module_map={"xtb": "xtb/6.4.1"}, partition="batch")
    spec = JobSpec(name="xtb_sp", command=["xtb", os.path.join(workdir, "mol.xyz"), "--sp"],
                   workdir=workdir, resources={"cores": 4}, metadata={"engine": "xtb"})

    handle = ex.submit(spec)
    assert handle.executor == "slurm" and handle.job_id == "987654"
    assert remote.puts and remote.puts[0][0] == workdir
    job_sh = open(os.path.join(workdir, "job.sh")).read()
    inner = open(os.path.join(workdir, "run_inner.sh")).read()
    assert "#SBATCH --time=" in job_sh and "#SBATCH --job-name=xtb_sp" in job_sh
    # `cores` are threads of one process: one task, 4 cpus (not 4 MPI tasks)
    assert "#SBATCH --cpus-per-task=4" in job_sh and "#SBATCH --ntasks=1" in job_sh
    assert "#SBATCH --partition=batch" in job_sh
    assert "bash -l" in job_sh
    assert "module load xtb/6.4.1" in inner
    assert "xtb mol.xyz --sp" in inner            # local path -> basename
    assert "echo EXIT_CODE=$? > STATUS" in inner


def test_slurm_remote_submit_requires_workdir():
    ex = SlurmRemoteExecutor(StubRemote([]), "/scratch")
    with pytest.raises(ValueError):
        ex.submit(JobSpec(name="j", command=["xtb"], metadata={"engine": "xtb"}))


def test_slurm_remote_poll_maps_states(workdir):
    def make(squeue_out, status_file="", sacct_out=""):
        rules = [("squeue -j", (0, squeue_out, "")),
                 ("cat", (0, status_file, "")),
                 ("sacct", (0, sacct_out, ""))]
        remote = StubRemote([("sbatch", (0, "Submitted batch job 5\n", ""))] + rules)
        ex = SlurmRemoteExecutor(remote, "/scratch", module_map={"xtb": "xtb/6.4.1"})
        h = ex.submit(JobSpec(name="j", command=["xtb", os.path.join(workdir, "mol.xyz")],
                              workdir=workdir, metadata={"engine": "xtb"}))
        return ex, h

    ex, h = make("RUNNING\n"); assert ex.poll(h) is JobStatus.RUNNING
    ex, h = make("PENDING\n"); assert ex.poll(h) is JobStatus.SUBMITTED
    ex, h = make("", "EXIT_CODE=0\n"); assert ex.poll(h) is JobStatus.DONE
    ex, h = make("", "EXIT_CODE=1\n"); assert ex.poll(h) is JobStatus.FAILED
    # gone from queue, STATUS not flushed, but sacct has the final verdict
    ex, h = make("", "", "TIMEOUT\n"); assert ex.poll(h) is JobStatus.FAILED
    ex, h = make("", "", ""); assert ex.poll(h) is JobStatus.SUBMITTED  # transient


def test_slurm_remote_poll_many_one_squeue(workdir):
    remote = StubRemote([
        ("sbatch", (0, "Submitted batch job 5\n", "")),
        ("squeue -h", (0, "5 RUNNING\n7 PENDING\n", "")),
        ("cat", (0, "EXIT_CODE=0\n", "")),
    ])
    ex = SlurmRemoteExecutor(remote, "/scratch", module_map={"xtb": "xtb/6.4.1"})
    h5 = ex.submit(JobSpec(name="a", command=["xtb", os.path.join(workdir, "mol.xyz")],
                           workdir=workdir, metadata={"engine": "xtb"}))
    # a job that has left the queue -> resolved from its STATUS sentinel
    ex._rundirs["9"] = "/scratch/gone"
    h9 = JobHandle(executor="slurm", job_id="9")
    states = ex.poll_many([h5, h9])
    assert states[h5] is JobStatus.RUNNING
    assert states[h9] is JobStatus.DONE


def test_slurm_multicore_engine_job_maps_grid_engine_resources(workdir):
    """Engines ask for cores as `pe_shared` and memory per slot (Grid Engine terms).
    On Slurm that must be one task with N cpus and --mem-per-cpu -- not 1 core with
    the per-slot memory as the whole job's -- plus the account, and the job id read
    from `sbatch --parsable`."""
    remote = StubRemote([("sbatch", (0, "4242;hoffman2\n", ""))])
    ex = SlurmRemoteExecutor(remote, "/u/scratch/a/alice/aqp", account="pi_gobruin",
                             qos="highp", module_map={"gaussian": "gaussian/g16c02_avx"})
    spec = JobSpec(name="g16_linked", command=["g16", "mol.gjf"], workdir=workdir,
                   resources={"pe_shared": 4, "mem": "6G", "walltime": "24:00:00"},
                   metadata={"engine": "gaussian"})
    h = ex.submit(spec)
    assert h.job_id == "4242"
    assert any("sbatch --parsable" in r for r in remote.runs)
    job_sh = open(os.path.join(workdir, "job.sh")).read()
    inner = open(os.path.join(workdir, "run_inner.sh")).read()
    for d in ("--ntasks=1", "--cpus-per-task=4", "--nodes=1", "--mem-per-cpu=6G",
              "--time=24:00:00", "--account=pi_gobruin", "--qos=highp"):
        assert f"#SBATCH {d}" in job_sh, d
    assert "#SBATCH --mem=" not in job_sh and "--partition" not in job_sh
    assert "#SBATCH --output=/u/scratch/a/alice/aqp/" in job_sh     # absolute path
    assert "export OMP_NUM_THREADS=4" in inner
    assert "module load gaussian/g16c02_avx" in inner


def test_slurm_mpi_engine_gets_one_task_per_core(workdir):
    """ORCA runs N MPI ranks via mpirun, which counts Slurm TASKS: 1 task x 4 cpus
    gave 'not enough slots' on Hoffman2 and ORCA never ran."""
    remote = StubRemote([("sbatch", (0, "77\n", ""))])
    ex = SlurmRemoteExecutor(remote, "/scratch", module_map={})
    ex.submit(JobSpec(name="orca_linked", command=["bash", "orca_run.sh"], workdir=workdir,
                      resources={"pe_shared": 4, "mpi": True, "mem": "6G"},
                      metadata={"engine": "orca"}))
    job_sh = open(os.path.join(workdir, "job.sh")).read()
    inner = open(os.path.join(workdir, "run_inner.sh")).read()
    assert "#SBATCH --nodes=1" in job_sh and "#SBATCH --ntasks=4" in job_sh
    assert "--cpus-per-task" not in job_sh and "#SBATCH --mem-per-cpu=6G" in job_sh
    assert "export OMP_NUM_THREADS=1" in inner


def test_engine_location_puts_the_engine_on_path(tmp_path):
    """The engine_paths lines, run in a real bash: a directory or the executable
    itself both put the engine on PATH and its libraries on LD_LIBRARY_PATH."""
    import subprocess

    from autoqchem_plus.execute.remote import engine_env_lines
    d = tmp_path / "orca 6"                                # a space must survive quoting
    d.mkdir()
    exe = d / "orca"
    exe.write_text("#!/bin/sh\necho ORCA-OK\n")
    exe.chmod(0o755)
    for given in (str(d), str(exe)):
        script = engine_env_lines("orca", engine_paths={"orca": given}) + \
            'orca; case ":$LD_LIBRARY_PATH:" in *":' + str(d) + ':"*) echo LIB-OK;; esac\n'
        out = subprocess.run(["bash", "-c", script], capture_output=True, text=True).stdout
        assert "ORCA-OK" in out and "LIB-OK" in out, (given, out)


def test_orca_run_script_resolves_a_bare_binary_to_its_full_path(tmp_path):
    """Parallel ORCA must be started by its full path; a bare `orca` is resolved on
    the node, after the job's modules / engine location are on PATH."""
    import subprocess

    from autoqchem_plus.engines.orca import write_orca_run_script
    bindir = tmp_path / "bin"
    bindir.mkdir()
    exe = bindir / "orca"
    exe.write_text('#!/bin/sh\necho "ARGV0=$0" > job.out\n')
    exe.chmod(0o755)
    run = tmp_path / "orca_run.sh"
    write_orca_run_script(str(run), "orca")
    env = {"PATH": f"{bindir}:/usr/bin:/bin"}
    subprocess.run(["bash", str(run)], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert f"ARGV0={exe}" in (tmp_path / "job.out").read_text()


@pytest.mark.parametrize("cls", [SGEExecutor, SlurmRemoteExecutor])
def test_submit_names_a_scratch_folder_it_cannot_create(cls, workdir):
    """The mkdir's exit code used to be ignored, so a missing scratch folder came
    back as an scp 'No such file' error on upload."""
    remote = StubRemote([("mkdir -p", (1, "", "mkdir: cannot create directory '/scratch/ewe': Permission denied"))])
    ex = cls(remote, "/scratch/ewe/aqp")
    spec = JobSpec(name="g16_linked", command=["g16", "mol.gjf"], workdir=workdir,
                   metadata={"engine": "gaussian"})
    with pytest.raises(ScratchUnavailable, match=r"/scratch/ewe/aqp.*Permission denied"):
        ex.submit(spec)
    assert remote.puts == []                                    # nothing was uploaded


def test_submit_does_not_blame_scratch_for_a_dropped_connection(workdir):
    remote = StubRemote([("mkdir -p", (255, "", "ssh: connect to host h port 22: timed out"))])
    ex = SlurmRemoteExecutor(remote, "/u/scratch/e/ewe/aqp")
    spec = JobSpec(name="g16", command=["g16", "mol.gjf"], workdir=workdir,
                   metadata={"engine": "gaussian"})
    with pytest.raises(RuntimeError) as err:
        ex.submit(spec)
    assert not isinstance(err.value, ScratchUnavailable) and "reach the cluster" in str(err.value)
