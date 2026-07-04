"""Engine-agnostic descriptor extraction via cclib.

This is the highest-leverage refactor from the modernization roadmap
(docs/modernization/autoqchem_modernization_report.md, section 3.1): legacy
auto-qchem extracts descriptors by regex-parsing Gaussian ``.log`` files, which
hard-wires the featurizer to one QM engine. Here we parse *any* cclib-supported
program (Gaussian, ORCA, NWChem, Psi4, Q-Chem, ...) into cclib's common
``ccData`` object and compute descriptors from that -- decoupling "which engine"
from "which descriptor".

The output ``ExtractionResult.descriptors`` is a flat list of ``Descriptor``
records whose ``.to_row()`` maps directly onto the ``descriptor`` table in
db/schema/001_core_schema.sql, so extraction feeds straight into the DB layer.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .descriptors import (
    Descriptor,
    DESCRIPTOR_UNITS,
    dipole_magnitude,
    electronic_descriptors,
    frontier_orbitals,
)

# cclib charge-scheme key (as it appears in ccData.atomcharges) -> our descriptor name
_CHARGE_SCHEMES = {
    "mulliken": "mulliken_charge",
    "lowdin": "lowdin_charge",
    "hirshfeld": "hirshfeld_charge",
    "cm5": "cm5_charge",
    "natural": "npa_charge",       # NBO Natural Population Analysis
    "chelpg": "chelpg_charge",     # ESP-fit (CHelpG)
    "esp": "esp_charge",
    "resp": "esp_charge",
}


def _scalar(data, attr) -> Optional[float]:
    """A float ccData attribute (thermo etc.), or None if absent/non-numeric."""
    v = getattr(data, attr, None)
    try:
        return None if v is None else float(v)
    except (TypeError, ValueError):
        return None


def _isotropic_shielding(entry) -> Optional[float]:
    """Isotropic NMR shielding (ppm) from a cclib nmrtensors entry.

    Accepts either an object exposing ``.isotropic`` or a 3x3 tensor (isotropic
    = trace/3), and unwraps the ``{'total': ...}`` dict cclib nests per atom."""
    if isinstance(entry, dict):
        entry = entry.get("total", next(iter(entry.values()), None))
    iso = getattr(entry, "isotropic", None)
    if iso is not None:
        return float(iso)
    try:
        return float(np.trace(np.asarray(entry, dtype=float)) / 3.0)
    except (TypeError, ValueError):
        return None


@dataclass
class ExtractionResult:
    """Everything pulled from one calculation output."""

    engine: Optional[str] = None
    engine_version: Optional[str] = None
    charge: Optional[int] = None
    multiplicity: Optional[int] = None
    n_atoms: Optional[int] = None
    descriptors: list[Descriptor] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def global_descriptors(self) -> list[Descriptor]:
        return [d for d in self.descriptors if d.scope == "global"]

    def atomic_descriptors(self) -> list[Descriptor]:
        return [d for d in self.descriptors if d.scope == "atomic"]

    def to_rows(self) -> list[dict]:
        """DB-ready rows (caller adds conformer_id)."""
        return [d.to_row() for d in self.descriptors]


def _element_symbols(atomnos) -> list[str]:
    """Atomic numbers -> element symbols, without hard-depending on cclib internals."""
    try:
        from cclib.parser.utils import PeriodicTable

        pt = PeriodicTable()
        return [pt.element[int(z)] for z in atomnos]
    except Exception:
        return [str(int(z)) for z in atomnos]


def descriptors_from_ccdata(data) -> ExtractionResult:
    """Compute descriptors from an already-parsed cclib ``ccData`` object.

    Kept separate from file parsing so it can be unit-tested with a synthetic
    ``ccData`` (no real log needed). Missing attributes degrade gracefully to
    a recorded warning rather than an exception.
    """
    result = ExtractionResult()

    meta = getattr(data, "metadata", {}) or {}
    result.engine = meta.get("package")
    result.engine_version = meta.get("package_version")
    result.charge = getattr(data, "charge", None)
    result.multiplicity = getattr(data, "mult", None)

    atomnos = getattr(data, "atomnos", None)
    labels = _element_symbols(atomnos) if atomnos is not None else []
    result.n_atoms = len(labels) if labels else None

    def add_global(name: str, value: Optional[float]) -> None:
        # A tidy/long descriptor store should hold values, not NULL rows: a
        # missing descriptor is simply absent (and warned about), never stored.
        if value is None:
            return
        result.descriptors.append(
            Descriptor(name=name, scope="global", value=value,
                       units=DESCRIPTOR_UNITS.get(name, ""))
        )

    # --- global electronic descriptors ---
    scfenergies = getattr(data, "scfenergies", None)
    if scfenergies is not None and len(scfenergies) > 0:
        add_global("scf_energy", float(scfenergies[-1]))
    else:
        result.warnings.append("no scfenergies in output")

    homo, lumo = frontier_orbitals(getattr(data, "moenergies", None),
                                   getattr(data, "homos", None))
    if homo is None:
        result.warnings.append("could not determine HOMO/LUMO")
    for name, value in electronic_descriptors(homo, lumo).items():
        add_global(name, value)

    dip = dipole_magnitude(getattr(data, "moments", None))
    if dip is None:
        result.warnings.append("no dipole moment in output")
    add_global("dipole", dip)

    # --- atomic descriptors: every charge scheme cclib recovered ---
    atomcharges = getattr(data, "atomcharges", None) or {}
    for scheme, charges in atomcharges.items():
        name = _CHARGE_SCHEMES.get(scheme.lower())
        if name is None:
            continue  # scheme we don't model yet; skip rather than guess
        charges = np.asarray(charges, dtype=float)
        for i, q in enumerate(charges):
            result.descriptors.append(
                Descriptor(
                    name=name, scope="atomic", value=float(q),
                    units=DESCRIPTOR_UNITS.get(name, "e"),
                    atom_index=i,
                    atom_label=labels[i] if i < len(labels) else None,
                )
            )

    if not atomcharges:
        result.warnings.append("no atomic charges in output")

    # --- isotropic polarizability (a.u.) = trace/3 of the tensor ---
    pol = getattr(data, "polarizabilities", None)
    if pol is not None and len(pol):
        try:
            add_global("polarizability", float(np.trace(np.asarray(pol[-1], dtype=float)) / 3.0))
        except (TypeError, ValueError):
            pass

    # --- thermochemistry (freq job): ZPVE / H / G / S, in Hartree ---
    add_global("zero_point_energy", _scalar(data, "zpve"))
    add_global("enthalpy", _scalar(data, "enthalpy"))
    add_global("free_energy", _scalar(data, "freeenergy"))
    add_global("entropy", _scalar(data, "entropy"))

    # --- vibrational summary (freq job): imaginary count + range (cm^-1) ---
    vibfreqs = getattr(data, "vibfreqs", None)
    if vibfreqs is not None and len(vibfreqs):
        v = np.asarray(vibfreqs, dtype=float)
        add_global("n_imaginary_freq", float(int((v < 0).sum())))
        add_global("lowest_frequency", float(v.min()))
        add_global("highest_frequency", float(v.max()))

    # --- TD-DFT lowest excited state (etenergies in cm^-1 -> eV) ---
    etenergies = getattr(data, "etenergies", None)
    if etenergies is not None and len(etenergies):
        add_global("first_excitation_energy", float(etenergies[0]) / 8065.544)
        etoscs = getattr(data, "etoscs", None)
        if etoscs is not None and len(etoscs):
            add_global("first_oscillator_strength", float(etoscs[0]))

    # --- NMR isotropic shielding (GIAO job), per atom (ppm) ---
    nmrtensors = getattr(data, "nmrtensors", None) or {}
    for idx, entry in nmrtensors.items():
        iso = _isotropic_shielding(entry)
        if iso is None:
            continue
        i = int(idx)
        result.descriptors.append(
            Descriptor(name="nmr_shielding", scope="atomic", value=iso, units="ppm",
                       atom_index=i, atom_label=labels[i] if i < len(labels) else None)
        )

    # --- geometric descriptors (morféus %V_bur), best-effort ---
    atomcoords = getattr(data, "atomcoords", None)
    if labels and atomcoords is not None and len(atomcoords):
        from .geometry import geometric_descriptors

        geo = geometric_descriptors(labels, np.asarray(atomcoords[-1], dtype=float))
        result.descriptors.extend(geo)
        if not geo and not _morfeus_installed():
            result.warnings.append("morféus not installed; skipped geometric descriptors")

    return result


def _morfeus_installed() -> bool:
    try:
        import morfeus  # noqa: F401
        return True
    except Exception:
        return False


def extract(path: str) -> ExtractionResult:
    """Parse a QM output file with cclib and return its descriptors.

    Engine is auto-detected by cclib from the file contents; the same call works
    for Gaussian, ORCA, NWChem, Psi4, Q-Chem, and other supported programs.
    """
    import cclib.io

    # ORCA 6 multi-step logs defeat cclib -> use the dedicated ORCA text parser
    with open(path, errors="ignore") as f:
        head = f.read(6000)
    from .orca_log import is_orca
    if is_orca(head):
        from .orca_log import descriptors_from_orca_text
        with open(path, errors="ignore") as f:
            text = f.read()
        res = ExtractionResult(engine="ORCA")
        res.descriptors = descriptors_from_orca_text(text)
        if not res.descriptors:
            res.warnings.append("ORCA output present but no descriptors parsed")
        return res

    data = cclib.io.ccread(path)
    if data is None:
        raise ValueError(
            f"cclib could not parse {path!r} -- unsupported format or truncated output"
        )
    result = descriptors_from_ccdata(data)
    # recover Gaussian sections cclib drops from chained logs (CHelpG, NMR)
    try:
        from .gaussian_log import supplement_from_gaussian_log
        supplement_from_gaussian_log(path, result)
    except Exception:
        pass
    return result
