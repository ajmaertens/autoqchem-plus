"""Human-readable failure explanations -- the scientific-language layer.

The executor classifies failures into a structured ``FailureKind`` taxonomy
(base.py) and the restart policy (restart.py) already knows the *machine*
action for each cause. This module adds the *human* layer the UI needs: for
each cause, a plain-language title, the likely reason, and the recommended
recovery action, so a failed job reads as "Geometry optimization did not
converge -- retry with more cycles" instead of a raw enum or a Gaussian error
code. Single source of truth for both the API glossary and any docs.
"""
from __future__ import annotations

from .base import FailureKind
from .restart import RESTART_POLICY, RestartAction

# cause -> {title, cause, action}. Phrased for a chemist reading the job queue.
_EXPLANATIONS = {
    FailureKind.SCF_NONCONVERGENCE: {
        "title": "SCF did not converge",
        "cause": "The self-consistent field iterations never settled -- often a "
                 "difficult electronic structure (near-degeneracy, a diffuse anion, "
                 "or a poor initial guess).",
        "action": "Retried with tighter SCF stabilization and more iterations. If it "
                  "persists, try a different initial guess or a more robust functional.",
    },
    FailureKind.GEOMETRY: {
        "title": "Invalid geometry",
        "cause": "The optimizer produced an exploded or non-physical geometry -- "
                 "usually a bad starting conformer.",
        "action": "Reseeded from a fresh conformer. If it recurs, inspect or redraw "
                  "the input structure and check the charge/multiplicity.",
    },
    FailureKind.OPTIMIZATION_INCOMPLETE: {
        "title": "Optimization did not finish",
        "cause": "The geometry optimization hit the step limit while the energy was "
                 "still decreasing.",
        "action": "Resumed from the last geometry with more cycles. Alternatively "
                  "rebuild the conformer or loosen the convergence criteria.",
    },
    FailureKind.NEGATIVE_FREQUENCY: {
        "title": "Imaginary frequency found",
        "cause": "The optimized structure is a saddle point, not a true minimum "
                 "(one or more imaginary vibrational frequencies).",
        "action": "Re-optimized from a perturbed geometry. If it persists, distort "
                  "along the imaginary mode and re-run.",
    },
    FailureKind.WALLTIME: {
        "title": "Ran out of walltime",
        "cause": "The job exceeded the scheduler's wall-clock limit before finishing.",
        "action": "Resubmitted with more walltime. For large systems consider a "
                  "cheaper basis/functional or fewer conformers.",
    },
    FailureKind.NODE_DEATH: {
        "title": "Compute node failed",
        "cause": "The cluster node died mid-run (hardware fault or preemption) -- not "
                 "a chemistry problem.",
        "action": "Resubmitted as-is; this is transient.",
    },
    FailureKind.MISSING_OUTPUT: {
        "title": "No output returned",
        "cause": "The scheduler ran the job but no log came back -- typically an I/O "
                 "or scratch-filesystem issue.",
        "action": "Resubmitted as-is. Check scratch/storage capacity if it repeats.",
    },
    FailureKind.NONZERO_EXIT: {
        "title": "Engine exited with an error",
        "cause": "The quantum-chemistry program terminated with a non-zero status -- "
                 "often an unsupported method/element or a bad keyword.",
        "action": "Rebuilt the input from scratch. Check method/basis/element support "
                  "in the technical details.",
    },
    FailureKind.SETUP: {
        "title": "Cluster setup problem",
        "cause": "The job never reached the scheduler: the cluster profile points at "
                 "something the cluster does not have, such as a scratch folder you "
                 "cannot create.",
        "action": "Fix the cluster profile on the Compute page (the technical details "
                  "name the setting), run Test, then retry the failed runs.",
    },
    FailureKind.UNKNOWN: {
        "title": "Unrecognized failure",
        "cause": "The failure could not be classified from the output.",
        "action": "Inspect the raw log under technical details; a retry may or may "
                  "not help.",
    },
}


def explain_failure(kind: str | None) -> dict:
    """Explanation for one ``FailureKind`` value (or its string). Falls back to
    the UNKNOWN entry for anything unrecognized/None."""
    try:
        fk = FailureKind(kind) if kind is not None else FailureKind.UNKNOWN
    except ValueError:
        fk = FailureKind.UNKNOWN
    action = RESTART_POLICY.get(fk, RestartAction.GIVE_UP)
    return {"kind": fk.value, "restart": action.value,
            "retryable": action != RestartAction.GIVE_UP, **_EXPLANATIONS[fk]}


def failure_glossary() -> dict:
    """The full ``{kind: explanation}`` map -- served once to the frontend."""
    return {fk.value: explain_failure(fk.value) for fk in FailureKind}
