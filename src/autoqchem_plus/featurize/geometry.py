"""Geometric descriptors via morféus (Sterimol, %V_bur).

Folds morféus into the featurizer's main path (roadmap §3.1.4). Legacy
auto-qchem had only a basic buried-volume in the main path and Sterimol in a
disconnected side-script; here both come from a molecule's geometry, engine-
agnostically. morféus is an optional dependency (extra ``geom``); callers get an
empty result if it isn't installed.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

from .descriptors import Descriptor


def _morfeus_available() -> bool:
    try:
        import morfeus  # noqa: F401
        return True
    except Exception:
        return False


def buried_volumes(symbols: Sequence[str], coords, radius: float = 3.5) -> List[Descriptor]:
    """%V_bur around every atom (atomic descriptors), via morféus BuriedVolume.

    Returns [] if morféus is unavailable. morféus uses 1-based atom indices.
    """
    if not _morfeus_available():
        return []
    from morfeus import BuriedVolume

    out: List[Descriptor] = []
    for i, sym in enumerate(symbols):
        try:
            bv = BuriedVolume(list(symbols), coords, i + 1, radius=radius)
            out.append(Descriptor(
                name="percent_buried_volume", scope="atomic",
                value=float(bv.fraction_buried_volume * 100.0),
                units="%", atom_index=i, atom_label=sym,
            ))
        except Exception:
            continue
    return out


def sterimol(symbols: Sequence[str], coords, dummy_index: int, attached_index: int) -> dict:
    """Sterimol L / B1 / B5 along the dummy->attached axis (0-based indices).

    Raises if morféus is unavailable (Sterimol needs an explicit substituent axis,
    so it is opt-in rather than auto-run over a whole molecule).
    """
    from morfeus import Sterimol

    s = Sterimol(list(symbols), coords, dummy_index + 1, attached_index + 1)
    return {
        "sterimol_L": float(s.L_value),
        "sterimol_B1": float(s.B_1_value),
        "sterimol_B5": float(s.B_5_value),
    }


def geometric_descriptors(symbols: Sequence[str], coords) -> List[Descriptor]:
    """Auto geometric descriptors from a geometry: %V_bur per atom (generic).

    Sterimol needs an explicit substituent axis, so it is provided separately
    (``sterimol``) rather than run automatically.
    """
    return buried_volumes(symbols, coords)
