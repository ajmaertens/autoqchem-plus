"""Descriptor extraction from ORCA output (cclib fails on ORCA 6 multi-step logs).

Regex-parses the descriptors ORCA prints — SCF energy, HOMO/LUMO (+ derived),
dipole, thermochemistry (ZPE / H / G), Mulliken / Loewdin / CHELPG / Hirshfeld
charges, and the first TD-DFT transition — plus morféus geometric descriptors
from the optimized geometry. Used as the extraction path for ORCA runs (the
linked opt->freq->SP->TD-DFT chain), mirroring the Gaussian path.
"""
from __future__ import annotations

import re
from typing import List, Optional

import numpy as np

from .descriptors import (
    DESCRIPTOR_UNITS,
    EV_PER_HARTREE,
    Descriptor,
    dipole_magnitude,  # noqa: F401  (kept for parity/imports)
    electronic_descriptors,
)

_DIPOLE = re.compile(r"Magnitude \(Debye\)\s*:\s*(-?\d+\.\d+)")
_ZPE = re.compile(r"Zero point energy.*?(-?\d+\.\d+)\s*Eh")
_ENTHALPY = re.compile(r"Total enthalpy.*?(-?\d+\.\d+)\s*Eh")
_GIBBS = re.compile(r"Final Gibbs free energy.*?(-?\d+\.\d+)\s*Eh")
_ORB = re.compile(r"^\s*\d+\s+(\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s*$")
_CHG_COLON = re.compile(r"^\s*\d+\s+([A-Za-z]{1,2})\s*:\s*(-?\d+\.\d+)")           # Mulliken/Loewdin/CHELPG
_CHG_HIRSH = re.compile(r"^\s*\d+\s+([A-Za-z]{1,2})\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s*$")
_TD = re.compile(r"->.*?\s+(\d+\.\d+)\s+\d+\.\d+\s+\d+\.\d+\s+(\d+\.\d+)")
_XYZ = re.compile(r"^\s*([A-Za-z]{1,2})\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s*$")
# ORCA "CHEMICAL SHIELDING SUMMARY (ppm)":  "   0   C    136.1719    75.6375"
_ORCA_NMR = re.compile(r"^\s*(\d+)\s+([A-Za-z]{1,2})\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s*$")


def is_orca(text: str) -> bool:
    return "O   R   C   A" in text[:6000] or "Program Version" in text[:6000] and "ORCA" in text[:6000]


def _last(pattern: re.Pattern, text: str) -> Optional[float]:
    m = list(pattern.finditer(text))
    return float(m[-1].group(1)) if m else None


def _last_charge_block(text: str, header: str, pattern: re.Pattern, value_group: int) -> list:
    """Last occurrence of a per-atom charge block -> [(element, charge), ...]."""
    lines = text.splitlines()
    result: list = []
    for i, line in enumerate(lines):
        if header not in line:
            continue
        block = []
        for k in range(i + 1, min(i + 400, len(lines))):
            m = pattern.match(lines[k])
            if m:
                block.append((m.group(1), float(m.group(value_group))))
            elif block:
                break
        if block:
            result = block
    return result


def parse_homo_lumo(text: str) -> "tuple[Optional[float], Optional[float]]":
    """HOMO / LUMO (eV) from the last ORBITAL ENERGIES block (occ>1 vs occ<1)."""
    idx = text.rfind("ORBITAL ENERGIES")
    if idx < 0:
        return None, None
    occ, vir = [], []
    for line in text[idx:].splitlines()[1:]:
        m = _ORB.match(line)
        if not m:
            if occ or vir:
                break
            continue
        occup, ev = float(m.group(1)), float(m.group(3))
        (occ if occup > 1.0 else vir).append(ev)
    return (max(occ) if occ else None), (min(vir) if vir else None)


def parse_nmr(text: str) -> list:
    """[(atom_index, element, isotropic, anisotropy)] from CHEMICAL SHIELDING SUMMARY."""
    idx = text.rfind("CHEMICAL SHIELDING SUMMARY")
    if idx < 0:
        return []
    out = []
    started = False
    for line in text[idx:].splitlines():
        if "Nucleus" in line and "Element" in line:
            started = True
            continue
        if not started:
            continue
        m = _ORCA_NMR.match(line)
        if m:
            out.append((int(m.group(1)), m.group(2), float(m.group(3)), float(m.group(4))))
        elif out:
            break
    return out


def parse_geometry(text: str) -> "tuple[list, Optional[np.ndarray]]":
    """Symbols + coords (Å) from the last CARTESIAN COORDINATES (ANGSTROEM) block."""
    idx = text.rfind("CARTESIAN COORDINATES (ANGSTROEM)")
    if idx < 0:
        return [], None
    syms, coords = [], []
    for line in text[idx:].splitlines()[2:]:
        m = _XYZ.match(line)
        if m:
            syms.append(m.group(1))
            coords.append([float(m.group(2)), float(m.group(3)), float(m.group(4))])
        elif syms:
            break
    return syms, (np.asarray(coords, dtype=float) if coords else None)


def descriptors_from_orca_text(text: str) -> List[Descriptor]:
    out: List[Descriptor] = []

    def g(name, value, units=""):
        if value is not None:
            out.append(Descriptor(name, "global", float(value),
                                  units=units or DESCRIPTOR_UNITS.get(name, "")))

    from ..engines.orca import parse_energy   # ground state, not a TD-DFT root
    scf = parse_energy(text)
    g("scf_energy", scf * EV_PER_HARTREE if scf is not None else None, "eV")
    homo, lumo = parse_homo_lumo(text)
    for k, v in electronic_descriptors(homo, lumo).items():
        g(k, v, "eV")
    g("dipole", _last(_DIPOLE, text), "Debye")
    g("zero_point_energy", _last(_ZPE, text), "Hartree")
    g("enthalpy", _last(_ENTHALPY, text), "Hartree")
    g("free_energy", _last(_GIBBS, text), "Hartree")
    td = _TD.search(text[text.find("ABSORPTION SPECTRUM"):]) if "ABSORPTION SPECTRUM" in text else None
    if td:
        g("first_excitation_energy", float(td.group(1)), "eV")
        g("first_oscillator_strength", float(td.group(2)))

    charge_specs = [
        ("MULLIKEN ATOMIC CHARGES", _CHG_COLON, 2, "mulliken_charge"),
        ("LOEWDIN ATOMIC CHARGES", _CHG_COLON, 2, "lowdin_charge"),
        ("CHELPG Charges", _CHG_COLON, 2, "chelpg_charge"),
        ("HIRSHFELD ANALYSIS", _CHG_HIRSH, 2, "hirshfeld_charge"),
    ]
    for header, pattern, vg, name in charge_specs:
        for i, (el, q) in enumerate(_last_charge_block(text, header, pattern, vg)):
            out.append(Descriptor(name, "atomic", q, units="e", atom_index=i, atom_label=el))

    for atom_idx, el, iso, ani in parse_nmr(text):
        out.append(Descriptor("nmr_shielding", "atomic", iso, units="ppm",
                              atom_index=atom_idx, atom_label=el))
        out.append(Descriptor("nmr_anisotropy", "atomic", ani, units="ppm",
                              atom_index=atom_idx, atom_label=el))

    syms, coords = parse_geometry(text)
    if syms and coords is not None and len(coords) >= 2:
        try:
            from .geometry import geometric_descriptors
            out += geometric_descriptors(syms, coords)
        except Exception:
            pass
    return out
