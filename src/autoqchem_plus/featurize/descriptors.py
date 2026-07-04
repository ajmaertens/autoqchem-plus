"""Descriptor data model + engine-agnostic descriptor math.

The functions here operate on plain numpy arrays (not on any parser object),
so the physics is unit-tested without needing a real QM log file. The
cclib-specific glue lives in ``extractor.py``.

Unit convention (documented per descriptor in ``DESCRIPTOR_UNITS``):
  * orbital energies / derived electronic descriptors -> electron-volts (eV),
    which is cclib's normalized unit for ``moenergies``/``scfenergies``.
  * dipole -> Debye.
Legacy auto-qchem reported HOMO/LUMO in Hartree; use ``EV_PER_HARTREE`` to
convert if you need to reproduce legacy values exactly.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

# CODATA 2018
EV_PER_HARTREE = 27.211386245988

DESCRIPTOR_UNITS = {
    "scf_energy": "eV",
    "homo_energy": "eV",
    "lumo_energy": "eV",
    "homo_lumo_gap": "eV",
    "electronegativity": "eV",
    "hardness": "eV",
    "dipole": "Debye",
    "polarizability": "a.u.",
    "mulliken_charge": "e",
    "lowdin_charge": "e",
    "hirshfeld_charge": "e",
    "cm5_charge": "e",
    "npa_charge": "e",
    "chelpg_charge": "e",
    "esp_charge": "e",
    "apt_charge": "e",
    "npa_core": "e",
    "npa_valence": "e",
    "npa_rydberg": "e",
    "npa_total": "e",
    "nmr_shielding": "ppm",
    "nmr_anisotropy": "ppm",
    "molar_mass": "amu",
    "electronic_spatial_extent": "au",
    # thermochemistry -- cclib reads Gaussian's summed values directly, in Hartree
    "zero_point_energy": "Hartree",
    "enthalpy": "Hartree",
    "free_energy": "Hartree",
    "entropy": "Hartree/K",
    # vibrational
    "lowest_frequency": "cm^-1",
    "highest_frequency": "cm^-1",
    "n_imaginary_freq": "",
    # TD-DFT excited states
    "first_excitation_energy": "eV",
    "first_oscillator_strength": "",
}


@dataclass(frozen=True)
class Descriptor:
    """One extracted feature, shaped to the ``descriptor`` DB table.

    ``scope='global'`` => ``atom_index`` is None; ``scope='atomic'`` => it is set.
    ``to_row()`` yields exactly the columns of ``db/schema/001_core_schema.sql``
    (the caller supplies ``conformer_id``).
    """

    name: str
    scope: str  # 'global' | 'atomic'
    value: Optional[float]
    units: str = ""
    atom_index: Optional[int] = None  # 0-based; None for global
    atom_label: Optional[str] = None  # element symbol, e.g. 'C'

    def __post_init__(self) -> None:
        if self.scope not in ("global", "atomic"):
            raise ValueError(f"scope must be 'global' or 'atomic', got {self.scope!r}")
        if self.scope == "global" and self.atom_index is not None:
            raise ValueError("global descriptors must not carry an atom_index")
        if self.scope == "atomic" and self.atom_index is None:
            raise ValueError("atomic descriptors require an atom_index")

    def to_row(self) -> dict:
        """Return a dict matching the ``descriptor`` table columns."""
        return {
            "name": self.name,
            "scope": self.scope,
            "atom_index": self.atom_index,
            "atom_label": self.atom_label,
            "value": None if self.value is None else float(self.value),
        }


def frontier_orbitals(moenergies, homos) -> tuple[Optional[float], Optional[float]]:
    """Return (HOMO, LUMO) energies from cclib-style MO data.

    :param moenergies: list of 1D arrays of MO energies, one per spin channel
        (length 1 restricted, length 2 unrestricted). cclib units: eV.
    :param homos: 1D int array of HOMO indices, one per spin channel.

    Restricted: the single channel's HOMO/LUMO. Unrestricted: HOMO is the
    highest occupied level across both spins and LUMO the lowest virtual across
    both spins -- the general definition that also works for open-shell systems
    (legacy auto-qchem only special-cased multiplicities 1 and 3).
    Returns (None, None) if the arrays are missing/empty, and a None LUMO if
    there is no virtual orbital above the HOMO.
    """
    if moenergies is None or homos is None or len(homos) == 0:
        return None, None

    homo_vals, lumo_vals = [], []
    for spin, homo_idx in enumerate(homos):
        energies = np.asarray(moenergies[spin], dtype=float)
        if homo_idx < 0 or homo_idx >= len(energies):
            continue
        homo_vals.append(float(energies[homo_idx]))
        if homo_idx + 1 < len(energies):
            lumo_vals.append(float(energies[homo_idx + 1]))

    homo = max(homo_vals) if homo_vals else None
    lumo = min(lumo_vals) if lumo_vals else None
    return homo, lumo


def electronic_descriptors(homo: Optional[float], lumo: Optional[float]) -> dict:
    """Derive gap, Mulliken electronegativity, and chemical hardness (eV).

    electronegativity chi = -(HOMO + LUMO)/2 ; hardness eta = (LUMO - HOMO)/2.
    Any output whose inputs are missing is None.
    """
    if homo is None or lumo is None:
        return {
            "homo_energy": homo,
            "lumo_energy": lumo,
            "homo_lumo_gap": None,
            "electronegativity": None,
            "hardness": None,
        }
    return {
        "homo_energy": homo,
        "lumo_energy": lumo,
        "homo_lumo_gap": lumo - homo,
        "electronegativity": -0.5 * (homo + lumo),
        "hardness": 0.5 * (lumo - homo),
    }


def dipole_magnitude(moments) -> Optional[float]:
    """Total dipole (Debye) from cclib ``moments`` ([origin, dipole_vec, ...])."""
    if not moments or len(moments) < 2 or moments[1] is None:
        return None
    return float(np.linalg.norm(np.asarray(moments[1], dtype=float)))
