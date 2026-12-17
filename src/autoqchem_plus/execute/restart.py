"""Failure taxonomy -> tailored restart strategy.

Legacy auto-qchem had one blunt rule ("resubmit incomplete jobs from the last
geometry, cap at 3") and a cap that didn't actually apply to *failed* jobs
(the `n_submissions >= 3` check `continue`d a loop, then every failed job was
resubmitted anyway). Here each failure cause maps to its own action, and the
attempt cap is enforced uniformly in one place.
"""
from __future__ import annotations

from enum import Enum

from .base import FailureKind

#: default maximum submissions per job before giving up (was hard-coded 3)
DEFAULT_MAX_ATTEMPTS = 3


class RestartAction(str, Enum):
    RETRY_AS_IS = "retry_as_is"                          # transient; resubmit unchanged
    RETRY_FRESH = "retry_fresh"                          # rebuild input from scratch
    RETRY_FROM_LAST_GEOMETRY = "retry_from_last_geometry"  # continue from last coords
    RESEED_CONFORMER = "reseed_conformer"               # bad start geom -> new conformer
    TIGHTEN_SCF = "tighten_scf"                          # add SCF stabilization/iters
    ESCALATE_WALLTIME = "escalate_walltime"             # resubmit with more walltime
    GIVE_UP = "give_up"


#: cause -> strategy. This is the knowledge the legacy one-liner threw away.
RESTART_POLICY = {
    FailureKind.SCF_NONCONVERGENCE: RestartAction.TIGHTEN_SCF,
    FailureKind.GEOMETRY: RestartAction.RESEED_CONFORMER,
    FailureKind.OPTIMIZATION_INCOMPLETE: RestartAction.RETRY_FROM_LAST_GEOMETRY,
    FailureKind.NEGATIVE_FREQUENCY: RestartAction.RETRY_FROM_LAST_GEOMETRY,
    FailureKind.WALLTIME: RestartAction.ESCALATE_WALLTIME,
    FailureKind.NODE_DEATH: RestartAction.RETRY_AS_IS,
    FailureKind.MISSING_OUTPUT: RestartAction.RETRY_AS_IS,
    FailureKind.NONZERO_EXIT: RestartAction.RETRY_FRESH,
    # A wrong cluster profile fails every job the same way: retrying changes nothing.
    FailureKind.SETUP: RestartAction.GIVE_UP,
    FailureKind.UNKNOWN: RestartAction.GIVE_UP,
}


def decide_restart(
    failure_kind: FailureKind | None,
    n_submissions: int,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
) -> RestartAction:
    """Pick the restart action for a failed job.

    The attempt cap is checked FIRST and uniformly, so no failure cause can slip
    past it (the legacy bug). ``n_submissions`` is the number of times the job
    has already been submitted.
    """
    if n_submissions >= max_attempts:
        return RestartAction.GIVE_UP
    if failure_kind is None:
        return RestartAction.GIVE_UP
    return RESTART_POLICY.get(failure_kind, RestartAction.GIVE_UP)
