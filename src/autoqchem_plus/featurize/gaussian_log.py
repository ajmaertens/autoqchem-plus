"""Regex fallback for Gaussian sections cclib misses in chained (--Link1--) logs.

cclib parses most of a Gaussian log, but in a multi-step linked job it can drop
the **CHelpG** ESP charges and the **GIAO NMR** shieldings. These small parsers
recover them directly from the text, and ``supplement_from_gaussian_log`` folds
them into an ExtractionResult only when the corresponding descriptor is absent.
"""
from __future__ import annotations

import re
from typing import Dict, Tuple

from .descriptors import Descriptor

# "     1  C    0.184304"  (index, element, value)
_ATOM_VALUE = re.compile(r"^\s*(\d+)\s+([A-Za-z]{1,2})\s+(-?\d+\.\d+)\s*$")
# "      1  C    Isotropic =   136.1719   Anisotropy =    75.6375"
_NMR_ISO = re.compile(r"^\s*(\d+)\s+([A-Za-z]{1,2})\s+Isotropic\s*=\s*(-?\d+\.\d+)"
                      r"(?:\s+Anisotropy\s*=\s*(-?\d+\.\d+))?")
# NBO: "      C    1   -0.33296   1.99954   4.31863   0.01480   6.33296"
_NPA = re.compile(r"^\s*([A-Za-z]{1,2})\s+(\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+"
                  r"(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s*$")
_MOLAR_MASS = re.compile(r"Molecular mass:\s+(-?\d+\.\d+)\s*amu")
_R2 = re.compile(r"Electronic spatial extent \(au\):\s*<R\*\*2>=\s+(-?\d+\.\d+)")


def parse_chelpg_charges(text: str) -> Dict[int, Tuple[str, float]]:
    """{atom_index(0-based): (element, charge)} from the last CHelpG ESP block."""
    lines = text.splitlines()
    out: Dict[int, Tuple[str, float]] = {}
    for i, line in enumerate(lines):
        if "Charges from ESP fit" not in line:
            continue
        block: Dict[int, Tuple[str, float]] = {}
        for k in range(i + 1, min(i + 5000, len(lines))):
            m = _ATOM_VALUE.match(lines[k])
            if m:
                block[int(m.group(1)) - 1] = (m.group(2), float(m.group(3)))
            elif block:                      # end of the contiguous atom rows
                break
        if block:
            out = block                      # keep the last ESP block (highest level)
    return out


def parse_nmr_isotropic(text: str) -> Dict[int, Tuple[str, float]]:
    """{atom_index(0-based): (element, isotropic ppm)} from the GIAO shielding block."""
    out: Dict[int, Tuple[str, float]] = {}
    for line in text.splitlines():
        m = _NMR_ISO.match(line)
        if m:
            out[int(m.group(1)) - 1] = (m.group(2), float(m.group(3)))
    return out


def parse_nmr_anisotropy(text: str) -> Dict[int, Tuple[str, float]]:
    """{atom_index(0-based): (element, anisotropy ppm)} from the GIAO shielding block."""
    out: Dict[int, Tuple[str, float]] = {}
    for line in text.splitlines():
        m = _NMR_ISO.match(line)
        if m and m.group(4) is not None:
            out[int(m.group(1)) - 1] = (m.group(2), float(m.group(4)))
    return out


def parse_apt_charges(text: str) -> Dict[int, Tuple[str, float]]:
    """{atom_index: (element, APT charge)} from the last 'APT charges:' block."""
    lines = text.splitlines()
    out: Dict[int, Tuple[str, float]] = {}
    for i, line in enumerate(lines):
        if "APT charges:" not in line:
            continue
        block: Dict[int, Tuple[str, float]] = {}
        for k in range(i + 1, min(i + 400, len(lines))):
            m = _ATOM_VALUE.match(lines[k])
            if m:
                block[int(m.group(1)) - 1] = (m.group(2), float(m.group(3)))
            elif block:
                break
        if block:
            out = block
    return out


def parse_npa_decomposition(text: str) -> Dict[int, dict]:
    """{atom_index: {core, valence, rydberg, total, charge}} from the NBO NPA summary."""
    lines = text.splitlines()
    out: Dict[int, dict] = {}
    for i, line in enumerate(lines):
        if "Summary of Natural Population Analysis" not in line:
            continue
        block: Dict[int, dict] = {}
        for k in range(i + 1, min(i + 400, len(lines))):
            m = _NPA.match(lines[k])
            if m:
                idx = int(m.group(2)) - 1
                block[idx] = {"element": m.group(1), "npa_charge": float(m.group(3)),
                              "npa_core": float(m.group(4)), "npa_valence": float(m.group(5)),
                              "npa_rydberg": float(m.group(6)), "npa_total": float(m.group(7))}
            elif block:
                break
        if block:
            out = block
    return out


def supplement_from_gaussian_log(path: str, result) -> None:
    """Add CHelpG / NMR descriptors from the raw log if they aren't already present."""
    with open(path, errors="ignore") as f:
        text = f.read()
    if "Gaussian" not in (result.engine or "") and "Entering Gaussian System" not in text[:4000]:
        return
    have = {d.name for d in result.descriptors}

    def atomic(name, mapping, units):
        for idx, (el, val) in mapping.items():
            result.descriptors.append(Descriptor(name, "atomic", val, units=units,
                                                 atom_index=idx, atom_label=el))

    if "chelpg_charge" not in have:
        atomic("chelpg_charge", parse_chelpg_charges(text), "e")
    if "nmr_shielding" not in have:
        atomic("nmr_shielding", parse_nmr_isotropic(text), "ppm")
    if "nmr_anisotropy" not in have:
        atomic("nmr_anisotropy", parse_nmr_anisotropy(text), "ppm")
    if "apt_charge" not in have:                        # auto-qchem APT_charge
        atomic("apt_charge", parse_apt_charges(text), "e")
    if "npa_core" not in have:                          # NBO decomposition (auto-qchem)
        for idx, d in parse_npa_decomposition(text).items():
            el = d["element"]
            for comp in ("npa_core", "npa_valence", "npa_rydberg", "npa_total"):
                result.descriptors.append(Descriptor(comp, "atomic", d[comp], units="e",
                                                     atom_index=idx, atom_label=el))
    # global scalars auto-qchem reports
    if "molar_mass" not in have:
        m = _MOLAR_MASS.search(text)
        if m:
            result.descriptors.append(Descriptor("molar_mass", "global", float(m.group(1)), units="amu"))
    if "electronic_spatial_extent" not in have:
        r2 = list(_R2.finditer(text))
        if r2:
            result.descriptors.append(Descriptor("electronic_spatial_extent", "global",
                                                 float(r2[-1].group(1)), units="au"))
