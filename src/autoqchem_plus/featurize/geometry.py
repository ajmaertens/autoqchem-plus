"""Geometric descriptors via morféus + internal coordinates (roadmap §3.1.4).

Expanded to mirror the SigmanGroup ``Get_Properties`` geometric coverage:
  * auto (run over any geometry): %V_bur per atom, molecular SASA area / volume /
    sphericity, and pyramidalization at 3-coordinate centres;
  * on demand (need atom indices): Sterimol, buried-volume scan around a chosen
    centre, and user-specified bond distances / angles / dihedrals.

morféus is an optional dependency (extra ``geom``); the auto path degrades to an
empty result if it isn't installed, while the pure-numpy internal coordinates
(distance / angle / dihedral) always work.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

from .descriptors import Descriptor

# Cordero (2008) single-bond covalent radii (Å) for bond detection; fallback 0.9.
_COV_R = {
    "H": 0.31, "B": 0.84, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57,
    "Si": 1.11, "P": 1.07, "S": 1.05, "Cl": 1.02, "Br": 1.20, "I": 1.39,
    "Se": 1.20, "Te": 1.38, "As": 1.19,
}


def _morfeus_available() -> bool:
    try:
        import morfeus  # noqa: F401
        return True
    except Exception:
        return False


def xyz_to_symbols_coords(xyz_text: str) -> "Tuple[List[str], np.ndarray]":
    """Parse an .xyz block (``natoms`` / comment / ``sym x y z`` lines)."""
    lines = [ln for ln in xyz_text.splitlines() if ln.strip()]
    try:
        n = int(lines[0].strip())
        body = lines[2:2 + n]
    except (ValueError, IndexError):
        body = [ln for ln in lines if len(ln.split()) >= 4]
    symbols, coords = [], []
    for ln in body:
        parts = ln.split()
        if len(parts) < 4:
            continue
        symbols.append(parts[0])
        coords.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return symbols, np.asarray(coords, dtype=float)


def _neighbor_counts(symbols: Sequence[str], coords: np.ndarray, scale: float = 1.3) -> List[int]:
    """Bonded-neighbour count per atom (covalent-radius distance criterion)."""
    coords = np.asarray(coords, dtype=float)
    n = len(symbols)
    counts = [0] * n
    for i in range(n):
        for j in range(i + 1, n):
            d = float(np.linalg.norm(coords[i] - coords[j]))
            rc = _COV_R.get(symbols[i], 0.9) + _COV_R.get(symbols[j], 0.9)
            if 0.1 < d < scale * rc:
                counts[i] += 1
                counts[j] += 1
    return counts


# --------------------------------------------------------------------------- #
# morféus-derived descriptors
# --------------------------------------------------------------------------- #
def buried_volumes(symbols: Sequence[str], coords, radius: float = 3.5) -> List[Descriptor]:
    """%V_bur around every atom (atomic descriptors). morféus uses 1-based indices."""
    if not _morfeus_available():
        return []
    from morfeus import BuriedVolume

    out: List[Descriptor] = []
    for i, sym in enumerate(symbols):
        try:
            bv = BuriedVolume(list(symbols), coords, i + 1, radius=radius)
            out.append(Descriptor("percent_buried_volume", "atomic",
                                  float(bv.fraction_buried_volume * 100.0), units="%",
                                  atom_index=i, atom_label=sym))
        except Exception:
            continue
    return out


def sasa(symbols: Sequence[str], coords) -> List[Descriptor]:
    """Molecular solvent-accessible surface area, enclosed volume, and sphericity.

    Sphericity ψ = π^(1/3)·(6V)^(2/3) / A (1 for a perfect sphere)."""
    if not _morfeus_available():
        return []
    from morfeus import SASA

    try:
        s = SASA(list(symbols), coords)
        area, vol = float(s.area), float(s.volume)
    except Exception:
        return []
    sph = float(np.pi ** (1 / 3) * (6 * vol) ** (2 / 3) / area) if area > 0 else 0.0
    return [
        Descriptor("sasa_area", "global", area, units="A^2"),
        Descriptor("sasa_volume", "global", vol, units="A^3"),
        Descriptor("sasa_sphericity", "global", sph),
    ]


def pyramidalization(symbols: Sequence[str], coords) -> List[Descriptor]:
    """Pyramidalization P and P_angle at each 3-coordinate heavy atom."""
    if not _morfeus_available():
        return []
    from morfeus import Pyramidalization

    counts = _neighbor_counts(symbols, coords)
    out: List[Descriptor] = []
    for i, sym in enumerate(symbols):
        if sym == "H" or counts[i] < 3:
            continue
        try:
            p = Pyramidalization(coords, i + 1)
            if p.P is None:
                continue
            out.append(Descriptor("pyramidalization_P", "atomic", float(p.P),
                                  atom_index=i, atom_label=sym))
            out.append(Descriptor("pyramidalization_angle", "atomic", float(p.P_angle),
                                  units="deg", atom_index=i, atom_label=sym))
        except Exception:
            continue
    return out


def sterimol(symbols: Sequence[str], coords, dummy_index: int, attached_index: int,
             buried: bool = False, sphere_radius: float = 5.5) -> dict:
    """Sterimol L / B1 / B5 along the dummy->attached axis (0-based indices).

    ``buried=True`` returns the buried Sterimol (values within ``sphere_radius``)."""
    from morfeus import Sterimol

    s = Sterimol(list(symbols), coords, dummy_index + 1, attached_index + 1)
    if buried:
        s.bury(sphere_radius=sphere_radius)
    prefix = "buried_sterimol" if buried else "sterimol"
    return {f"{prefix}_L": float(s.L_value),
            f"{prefix}_B1": float(s.B_1_value),
            f"{prefix}_B5": float(s.B_5_value)}


def buried_volume_scan(symbols: Sequence[str], coords, center_index: int,
                       radii: Sequence[float] = (2.0, 3.0, 3.5, 4.0, 5.0, 6.0)) -> dict:
    """%V_bur around ``center_index`` (0-based) across a sweep of radii."""
    from morfeus import BuriedVolume

    scan = {}
    for r in radii:
        bv = BuriedVolume(list(symbols), coords, center_index + 1, radius=float(r))
        scan[round(float(r), 2)] = float(bv.fraction_buried_volume * 100.0)
    return scan


# --------------------------------------------------------------------------- #
# internal coordinates (pure numpy, no morféus)
# --------------------------------------------------------------------------- #
def bond_distance(coords, i: int, j: int) -> float:
    c = np.asarray(coords, dtype=float)
    return float(np.linalg.norm(c[i] - c[j]))


def bond_angle(coords, i: int, j: int, k: int) -> float:
    """Angle (degrees) at vertex ``j`` for atoms i-j-k."""
    c = np.asarray(coords, dtype=float)
    v1, v2 = c[i] - c[j], c[k] - c[j]
    cos = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-12))
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def dihedral(coords, i: int, j: int, k: int, l: int) -> float:
    """Signed dihedral (degrees) about the j-k bond for atoms i-j-k-l."""
    c = np.asarray(coords, dtype=float)
    b1, b2, b3 = c[j] - c[i], c[k] - c[j], c[l] - c[k]
    n1, n2 = np.cross(b1, b2), np.cross(b2, b3)
    m = np.cross(n1, b2 / (np.linalg.norm(b2) + 1e-12))
    x, y = float(np.dot(n1, n2)), float(np.dot(m, n2))
    return float(np.degrees(np.arctan2(y, x)))


def measure(symbols: Sequence[str], coords, kind: str, atoms: Sequence[int],
            radius: Optional[float] = None) -> dict:
    """Dispatch a single user-specified geometric measurement (0-based atom indices)."""
    kind = kind.lower()
    if kind in ("distance", "bond"):
        return {"kind": "distance", "atoms": list(atoms),
                "value": bond_distance(coords, atoms[0], atoms[1]), "units": "A"}
    if kind == "angle":
        return {"kind": "angle", "atoms": list(atoms),
                "value": bond_angle(coords, atoms[0], atoms[1], atoms[2]), "units": "deg"}
    if kind == "dihedral":
        return {"kind": "dihedral", "atoms": list(atoms),
                "value": dihedral(coords, atoms[0], atoms[1], atoms[2], atoms[3]), "units": "deg"}
    if kind == "plane_angle":               # angle between planes (a,b,c) and (d,e,f)
        c = np.asarray(coords, dtype=float)
        n1 = np.cross(c[atoms[1]] - c[atoms[0]], c[atoms[2]] - c[atoms[0]])
        n2 = np.cross(c[atoms[4]] - c[atoms[3]], c[atoms[5]] - c[atoms[3]])
        cos = abs(float(np.dot(n1, n2) / (np.linalg.norm(n1) * np.linalg.norm(n2) + 1e-12)))
        return {"kind": "plane_angle", "atoms": list(atoms),
                "value": float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))), "units": "deg"}
    if kind in ("buried_volume", "vbur"):
        return {"kind": "buried_volume", "atoms": list(atoms), "units": "%",
                "scan": buried_volume_scan(symbols, coords, atoms[0],
                                           radii=(radius,) if radius else (2.0, 3.0, 3.5, 4.0, 5.0, 6.0))}
    if kind == "sterimol":
        return {"kind": "sterimol", "atoms": list(atoms),
                **sterimol(symbols, coords, atoms[0], atoms[1])}
    if kind == "buried_sterimol":
        return {"kind": "buried_sterimol", "atoms": list(atoms),
                **sterimol(symbols, coords, atoms[0], atoms[1], buried=True,
                           sphere_radius=radius or 5.5)}
    raise ValueError(f"unknown measurement kind: {kind!r}")


def geometric_descriptors(symbols: Sequence[str], coords) -> List[Descriptor]:
    """Auto geometric descriptors from a geometry: %V_bur per atom, molecular SASA
    (area / volume / sphericity), and pyramidalization at 3-coordinate centres.

    Sterimol, buried-volume scans, and internal coordinates need explicit atom
    indices, so they are provided on demand (``sterimol`` / ``buried_volume_scan``
    / ``measure``) rather than run automatically."""
    coords = np.asarray(coords, dtype=float)
    out: List[Descriptor] = []
    out += buried_volumes(symbols, coords)
    out += sasa(symbols, coords)
    out += pyramidalization(symbols, coords)
    return out
