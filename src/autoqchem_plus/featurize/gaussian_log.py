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
# "      1  C    Isotropic =   136.1719   Anisotropy = ..."
_NMR_ISO = re.compile(r"^\s*(\d+)\s+([A-Za-z]{1,2})\s+Isotropic\s*=\s*(-?\d+\.\d+)")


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


def supplement_from_gaussian_log(path: str, result) -> None:
    """Add CHelpG / NMR descriptors from the raw log if they aren't already present."""
    with open(path, errors="ignore") as f:
        text = f.read()
    if "Gaussian" not in (result.engine or "") and "Entering Gaussian System" not in text[:4000]:
        return
    have = {d.name for d in result.descriptors}
    if "chelpg_charge" not in have:
        for idx, (el, q) in parse_chelpg_charges(text).items():
            result.descriptors.append(Descriptor("chelpg_charge", "atomic", q, units="e",
                                                 atom_index=idx, atom_label=el))
    if "nmr_shielding" not in have:
        for idx, (el, iso) in parse_nmr_isotropic(text).items():
            result.descriptors.append(Descriptor("nmr_shielding", "atomic", iso, units="ppm",
                                                 atom_index=idx, atom_label=el))
