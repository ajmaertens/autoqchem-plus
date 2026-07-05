"""Descriptor extraction from an xTB single-point run directory.

cclib does not parse GFN-xTB output, so this reads what xTB actually emits: the
frontier-orbital energies, HOMO-LUMO gap and total dipole from stdout, and the
per-atom Mulliken charges from the ``charges`` file it writes. Enough to make the
xtb_mlip (GFN2-xTB//MLIP) workflow descriptor-bearing at the semiempirical tier
(no basis-set, density-derived descriptors -- those are the DFT tracks' job).
"""
from __future__ import annotations

import os
import re
from typing import List

_HOMO = re.compile(r"(-?\d+\.\d+)\s+\(HOMO\)")
_LUMO = re.compile(r"(-?\d+\.\d+)\s+\(LUMO\)")
_GAP = re.compile(r"HOMO-LUMO gap\s+(-?\d+\.\d+)\s+eV")
_ETOT = re.compile(r"total energy\s+(-?\d+\.\d+)\s+Eh")
# the dipole block's "full:" line -- scoped to the molecular-dipole section so we
# don't grab the molecular-quadrupole block's "full:" line further down.
_DIPOLE_BLOCK = re.compile(r"molecular dipole:(.*?)molecular quadrupole", re.DOTALL)
_FULL = re.compile(r"^\s*full:\s+[-\d.]+\s+[-\d.]+\s+[-\d.]+\s+(-?\d+\.\d+)", re.MULTILINE)


def _dipole(text):
    blk = _DIPOLE_BLOCK.search(text)
    if not blk:
        return None
    m = _FULL.search(blk.group(1))
    return float(m.group(1)) if m else None


def _last(rx, text):
    m = list(rx.finditer(text))
    return float(m[-1].group(1)) if m else None


def _row(name, scope, value, units, atom_index=None, atom_label=None):
    return {"name": name, "scope": scope, "atom_index": atom_index,
            "atom_label": atom_label, "value": value, "units": units}


def descriptors_from_xtb(out_dir: str, stdout_name: str = "engine_stdout.txt",
                         geom_name: str = "geom.xyz") -> List[dict]:
    """Descriptor rows from an xTB run dir (stdout + ``charges`` + input geometry)."""
    path = os.path.join(out_dir, stdout_name)
    if not os.path.isfile(path):
        return []
    text = open(path, errors="ignore").read()
    rows: List[dict] = []
    homo, lumo, gap = _last(_HOMO, text), _last(_LUMO, text), _last(_GAP, text)
    for name, val in (("homo_energy", homo), ("lumo_energy", lumo)):
        if val is not None:
            rows.append(_row(name, "global", val, "eV"))
    if gap is None and homo is not None and lumo is not None:
        gap = lumo - homo
    if gap is not None:
        rows.append(_row("homo_lumo_gap", "global", gap, "eV"))
    etot = _last(_ETOT, text)
    if etot is not None:
        rows.append(_row("electronic_energy", "global", etot, "Eh"))
    dip = _dipole(text)
    if dip is not None:
        rows.append(_row("dipole", "global", dip, "Debye"))

    # per-atom Mulliken charges (charges file) labelled with the element symbol
    charges_path = os.path.join(out_dir, "charges")
    symbols = _symbols(os.path.join(out_dir, geom_name))
    if os.path.isfile(charges_path):
        vals = [ln.strip() for ln in open(charges_path) if ln.strip()]
        for i, v in enumerate(vals):
            try:
                q = float(v.split()[0])
            except (ValueError, IndexError):
                continue
            rows.append(_row("mulliken_charge", "atomic", q, "e", atom_index=i,
                             atom_label=(symbols[i] if i < len(symbols) else None)))
    return rows


def _symbols(xyz_path: str) -> List[str]:
    if not os.path.isfile(xyz_path):
        return []
    try:
        from .geometry import read_xyz  # noqa: F401
    except Exception:
        pass
    try:
        lines = [ln for ln in open(xyz_path) if ln.strip()]
        n = int(lines[0])
        return [ln.split()[0] for ln in lines[2:2 + n]]
    except (ValueError, IndexError):
        return []
