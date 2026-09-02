"""Engine abstraction -- QM/MLIP engines as strategy plug-ins.

An ``Engine`` knows two engine-specific things: how to *build* a job for a given
input (``build_jobspec``) and how to *parse* that job's output
(``parse``). It does NOT run anything itself -- running is the executor's job
(``autoqchem_plus.execute``). That split is the roadmap's "engine as a strategy
plug-in" (docs/modernization §3.2): the same LocalExecutor/SlurmExecutor runs an
xTB, ORCA, or CREST job without knowing anything about the engine.

Harvested and restructured from the earlier ``xtb_test_implementation`` branch,
which had engine wrappers calling a bespoke synchronous runner; here they emit a
``JobSpec`` and reuse the executor + its restart/failure machinery instead.
"""
from __future__ import annotations

import abc
import os
import time
from dataclasses import dataclass, field
from typing import Optional

from ..execute import (
    Executor,
    FailureKind,
    JobResult,
    JobSpec,
    JobStatus,
)


#: Walltime requested for a DFT job. The default was 2 h, which killed the
#: largest molecules mid-TD-DFT (Trp/Arg/Tyr in a 20-amino-acid campaign).
#: Override per deployment with AQP_DFT_WALLTIME (scheduler HH:MM:SS).
DFT_WALLTIME = os.environ.get("AQP_DFT_WALLTIME", "12:00:00")


@dataclass
class EngineOutput:
    """Normalized engine result, independent of which engine produced it."""

    engine: str
    status: JobStatus = JobStatus.CREATED
    energy_h: Optional[float] = None                 # Hartree
    geometry_path: Optional[str] = None              # optimized .xyz, if any
    ensemble_path: Optional[str] = None              # conformer ensemble .xyz (CREST)
    conformer_energies_h: list[float] = field(default_factory=list)
    stdout_path: Optional[str] = None
    failure_kind: Optional[FailureKind] = None
    extra: dict = field(default_factory=dict)


class Engine(abc.ABC):
    """Build a job for an input; parse the job's output. Never runs anything."""

    #: short engine tag, e.g. 'xtb' | 'orca' | 'crest'
    name: str = "base"
    #: maps to ``method.kind`` in db/schema/001_core_schema.sql
    #: (dft|mlip|xtb|semiempirical|ff). CREST samples with GFN-xTB -> 'xtb'.
    kind: str = "xtb"
    #: output file (in the run dir) to feed the cclib featurizer for descriptor
    #: extraction; None if this engine produces no descriptor-bearing output.
    descriptor_log: Optional[str] = "engine_stdout.txt"

    @abc.abstractmethod
    def build_jobspec(self, input_xyz: str, workdir: str, **opts) -> JobSpec:
        """Prepare inputs in ``workdir`` and return a runnable JobSpec."""

    @abc.abstractmethod
    def parse(self, result: JobResult, workdir: str) -> EngineOutput:
        """Turn a finished job's output into a normalized EngineOutput."""


def run_engine(
    engine: Engine,
    input_xyz: str,
    workdir: str,
    executor: Executor,
    *,
    poll_interval: float = 0.05,
    sleep=time.sleep,
    **opts,
) -> EngineOutput:
    """Submit an engine's job to any executor, wait, and parse the result.

    This is the one place engines and executors meet. ``sleep`` is injectable
    for deterministic tests.
    """
    os.makedirs(workdir, exist_ok=True)
    spec = engine.build_jobspec(input_xyz, workdir, **opts)
    handle = executor.submit(spec)
    while executor.poll(handle) not in (JobStatus.DONE, JobStatus.FAILED):
        sleep(poll_interval)
    # fetch (remote executors) / locate (local) outputs into a known dir
    result = executor.result(handle, local_dir=os.path.join(workdir, "_out"))

    out = engine.parse(result, result.output_dir or workdir)
    out.status = result.status
    out.failure_kind = result.failure_kind
    out.stdout_path = result.stdout_path
    return out
