"""Unit tests for the engine-agnostic featurizer.

The descriptor math is tested on plain numpy arrays; the end-to-end path is
tested on a synthetic cclib ``ccData`` object, so no real QM log file is needed.
"""

import numpy as np
import pytest

from autoqchem_plus.featurize import Descriptor, descriptors_from_ccdata
from autoqchem_plus.featurize.descriptors import (
    dipole_magnitude,
    electronic_descriptors,
    frontier_orbitals,
)

# --- pure descriptor math -------------------------------------------------

def test_frontier_orbitals_restricted():
    moenergies = [np.array([-10.0, -8.0, -5.0, 1.0, 3.0])]
    homos = np.array([1])  # HOMO at index 1 -> -8.0 ; LUMO -> -5.0
    homo, lumo = frontier_orbitals(moenergies, homos)
    assert homo == -8.0
    assert lumo == -5.0


def test_frontier_orbitals_unrestricted_takes_extremes():
    # alpha HOMO -6, beta HOMO -7 -> HOMO = max = -6
    # alpha LUMO -1, beta LUMO -2 -> LUMO = min = -2
    moenergies = [np.array([-9.0, -6.0, -1.0, 2.0]),
                  np.array([-9.0, -7.0, -2.0, 2.0])]
    homos = np.array([1, 1])
    homo, lumo = frontier_orbitals(moenergies, homos)
    assert homo == -6.0
    assert lumo == -2.0


def test_frontier_orbitals_no_virtual_gives_none_lumo():
    moenergies = [np.array([-10.0, -8.0])]  # HOMO is last MO
    homos = np.array([1])
    homo, lumo = frontier_orbitals(moenergies, homos)
    assert homo == -8.0
    assert lumo is None


def test_frontier_orbitals_missing_inputs():
    assert frontier_orbitals(None, None) == (None, None)
    assert frontier_orbitals([np.array([1.0])], np.array([])) == (None, None)


def test_electronic_descriptors_values():
    d = electronic_descriptors(homo=-8.0, lumo=-4.0)
    assert d["homo_lumo_gap"] == 4.0
    assert d["electronegativity"] == pytest.approx(6.0)   # -(-8 + -4)/2
    assert d["hardness"] == pytest.approx(2.0)            # (-4 - -8)/2


def test_electronic_descriptors_missing():
    d = electronic_descriptors(homo=None, lumo=-4.0)
    assert d["electronegativity"] is None
    assert d["hardness"] is None
    assert d["homo_lumo_gap"] is None


def test_dipole_magnitude():
    moments = [np.array([0.0, 0.0, 0.0]), np.array([3.0, 4.0, 0.0])]
    assert dipole_magnitude(moments) == pytest.approx(5.0)
    assert dipole_magnitude(None) is None
    assert dipole_magnitude([np.array([0.0, 0.0, 0.0])]) is None


# --- Descriptor data model ------------------------------------------------

def test_descriptor_to_row_global():
    d = Descriptor("scf_energy", "global", -100.5, units="eV")
    assert d.to_row() == {
        "name": "scf_energy", "scope": "global",
        "atom_index": None, "atom_label": None, "value": -100.5,
    }


def test_descriptor_scope_validation():
    with pytest.raises(ValueError):
        Descriptor("x", "atomic", 0.1)  # atomic requires atom_index
    with pytest.raises(ValueError):
        Descriptor("x", "global", 0.1, atom_index=0)  # global forbids it
    with pytest.raises(ValueError):
        Descriptor("x", "nonsense", 0.1)


# --- end-to-end on a synthetic ccData -------------------------------------

def _synthetic_ccdata():
    from cclib.parser.data import ccData

    return ccData({
        "scfenergies": np.array([-100.5]),                 # eV
        "moenergies": [np.array([-10.0, -8.0, -5.0, 1.0])],  # HOMO -8, LUMO -5
        "homos": np.array([1]),
        "atomnos": np.array([6, 1, 1, 1, 1]),              # CH4
        "atomcharges": {"mulliken": np.array([-0.4, 0.1, 0.1, 0.1, 0.1])},
        "charge": 0,
        "mult": 1,
        "moments": [np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.5])],
        "metadata": {"package": "Gaussian", "package_version": "g16"},
    })


def test_descriptors_from_ccdata_end_to_end():
    result = descriptors_from_ccdata(_synthetic_ccdata())

    assert result.engine == "Gaussian"
    assert result.engine_version == "g16"
    assert result.charge == 0
    assert result.multiplicity == 1
    assert result.n_atoms == 5
    assert result.warnings == []

    g = {d.name: d.value for d in result.global_descriptors()}
    assert g["scf_energy"] == -100.5
    assert g["homo_energy"] == -8.0
    assert g["lumo_energy"] == -5.0
    assert g["homo_lumo_gap"] == 3.0
    assert g["electronegativity"] == pytest.approx(6.5)
    assert g["hardness"] == pytest.approx(1.5)
    assert g["dipole"] == pytest.approx(1.5)

    atomic = result.atomic_descriptors()
    assert len(atomic) == 5
    assert all(d.name == "mulliken_charge" for d in atomic)
    assert atomic[0].atom_label == "C"
    assert atomic[1].atom_label == "H"
    assert atomic[0].value == pytest.approx(-0.4)
    # atomic charges should sum to the molecular charge
    assert sum(d.value for d in atomic) == pytest.approx(0.0, abs=1e-9)


def test_descriptors_from_ccdata_degrades_gracefully():
    from cclib.parser.data import ccData

    result = descriptors_from_ccdata(ccData({"charge": 0, "mult": 1}))
    # no crash; everything missing is recorded as warnings, nothing is stored
    assert "no scfenergies in output" in result.warnings
    assert "could not determine HOMO/LUMO" in result.warnings
    assert "no atomic charges in output" in result.warnings
    # a tidy store holds no NULL rows: missing descriptors are simply absent
    assert result.descriptors == []


def test_to_rows_shape_matches_db_columns():
    rows = descriptors_from_ccdata(_synthetic_ccdata()).to_rows()
    assert rows
    for row in rows:
        assert set(row) == {"name", "scope", "atom_index", "atom_label", "value"}


def test_descriptors_electronic_spectroscopic_thermo():
    """4b: NBO/CHelpG/Hirshfeld charges, thermochemistry, vibrational, NMR shielding."""
    from cclib.parser.data import ccData

    data = ccData({
        "scfenergies": np.array([-100.5]),
        "moenergies": [np.array([-10.0, -8.0, -5.0, 1.0])],
        "homos": np.array([1]),
        "atomnos": np.array([6, 1, 1, 1, 1]),
        "charge": 0, "mult": 1,
        "moments": [np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.5])],
        "atomcharges": {
            "mulliken": np.array([-0.4, 0.1, 0.1, 0.1, 0.1]),
            "natural": np.array([-0.8, 0.2, 0.2, 0.2, 0.2]),
            "chelpg": np.array([-0.5, 0.125, 0.125, 0.125, 0.125]),
            "hirshfeld": np.array([-0.2, 0.05, 0.05, 0.05, 0.05]),
        },
        "polarizabilities": [np.diag([10.0, 12.0, 14.0])],       # isotropic = 12
        "zpve": 0.05, "enthalpy": -100.4, "freeenergy": -100.45, "entropy": 1e-4,
        "vibfreqs": np.array([-15.0, 1200.0, 3000.0]),           # one imaginary mode
        "etenergies": np.array([40000.0, 55000.0]),              # TD-DFT, cm^-1
        "etoscs": np.array([0.02, 0.5]),
        "nmrtensors": {0: {"total": np.diag([100.0, 110.0, 120.0])},   # iso 110
                       1: {"total": np.diag([30.0, 31.0, 32.0])}},      # iso 31
        "metadata": {"package": "Gaussian"},
    })
    res = descriptors_from_ccdata(data)
    g = {d.name: d.value for d in res.global_descriptors()}
    assert g["polarizability"] == pytest.approx(12.0)
    assert g["zero_point_energy"] == pytest.approx(0.05)
    assert g["enthalpy"] == pytest.approx(-100.4)
    assert g["free_energy"] == pytest.approx(-100.45)
    assert g["entropy"] == pytest.approx(1e-4)
    assert g["n_imaginary_freq"] == 1.0
    assert g["lowest_frequency"] == pytest.approx(-15.0)
    assert g["highest_frequency"] == pytest.approx(3000.0)
    assert g["first_excitation_energy"] == pytest.approx(40000.0 / 8065.544)
    assert g["first_oscillator_strength"] == pytest.approx(0.02)

    names = {d.name for d in res.atomic_descriptors()}
    assert {"mulliken_charge", "npa_charge", "chelpg_charge",
            "hirshfeld_charge", "nmr_shielding"} <= names
    nmr = {d.atom_index: d.value for d in res.atomic_descriptors() if d.name == "nmr_shielding"}
    assert nmr[0] == pytest.approx(110.0) and nmr[1] == pytest.approx(31.0)
    units = {d.name: d.units for d in res.descriptors}
    assert units["enthalpy"] == "Hartree" and units["nmr_shielding"] == "ppm"


def test_gaussian_log_extended_descriptors():
    """auto-qchem parity: APT charges, NBO decomposition, NMR anisotropy."""
    from autoqchem_plus.featurize.gaussian_log import (
        parse_apt_charges,
        parse_nmr_anisotropy,
        parse_npa_decomposition,
    )
    apt = parse_apt_charges(" APT charges:\n               1\n"
                            "     1  C    0.500943\n     2  O   -0.584564\n")
    assert apt[0] == ("C", pytest.approx(0.500943))
    npa = parse_npa_decomposition(
        " Summary of Natural Population Analysis:\n"
        "    Atom  No    Charge      Core      Valence   Rydberg    Total\n"
        " ----------------------------------------------------------------\n"
        "      C    1   -0.33296      1.99954     4.31863    0.01480     6.33296\n"
        "      O    2   -0.74641      1.99984     6.73301    0.01356     8.74641\n")
    assert npa[0]["npa_core"] == pytest.approx(1.99954)
    assert npa[1]["npa_valence"] == pytest.approx(6.73301)
    ani = parse_nmr_anisotropy("      1  C    Isotropic =   136.1719   Anisotropy =    75.6375\n")
    assert ani[0] == ("C", pytest.approx(75.6375))


def test_buried_sterimol_measure():
    pytest.importorskip("morfeus")
    import numpy as np

    from autoqchem_plus.featurize.geometry import measure
    sym = ["C", "C", "H", "H", "H", "H", "H", "H"]
    c = np.array([[0, 0, 0], [1.53, 0, 0], [-0.4, 1.0, 0], [-0.4, -0.5, 0.87],
                  [-0.4, -0.5, -0.87], [1.93, 1.0, 0], [1.93, -0.5, 0.87], [1.93, -0.5, -0.87]])
    m = measure(sym, c, "buried_sterimol", [0, 1], radius=5.5)
    assert m["kind"] == "buried_sterimol"
    assert m["buried_sterimol_L"] > 0 and m["buried_sterimol_B5"] > 0


def test_plane_angle_measurement():
    import numpy as np

    from autoqchem_plus.featurize.geometry import measure
    # xy-plane (0,1,2) vs xz-plane (3,4,5) -> 90 degrees
    coords = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0],
                       [0, 0, 0], [1, 0, 0], [0, 0, 1]], dtype=float)
    m = measure(["C"] * 6, coords, "plane_angle", [0, 1, 2, 3, 4, 5])
    assert m["value"] == pytest.approx(90.0, abs=1e-6)


def test_orca_log_parser():
    """ORCA descriptors regex-parsed (cclib fails on ORCA 6 multi-step logs)."""
    from autoqchem_plus.featurize.orca_log import descriptors_from_orca_text
    text = (
        "O   R   C   A\n"
        "FINAL SINGLE POINT ENERGY       -95.824296164748\n"
        "ORBITAL ENERGIES\n"
        "   7   2.0000      -0.319747        -8.7008 \n"
        "   8   2.0000      -0.196679        -5.3519 \n"
        "   9   0.0000       0.020664         0.5623 \n"
        "  10   0.0000       0.105754         2.8777 \n"
        "Magnitude (Debye)      :      1.341691534\n"
        "Zero point energy                ...      0.06301360 Eh      39.54 kcal/mol\n"
        "Total enthalpy                    ...    -95.64454970 Eh \n"
        "Final Gibbs free energy         ...    -95.67181282 Eh\n"
        "ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS\n"
        "  0-1A  ->  1-1A    5.974061   48184.1   207.5   0.004995388   0.03413\n"
        "CHELPG Charges\n--------------------------------\n"
        "  0   C   :       0.241743\n  1   N   :      -0.829977\n"
        "--------------------------------\nTotal charge:     0.000000\n"
        "HIRSHFELD ANALYSIS\n  ATOM     CHARGE      SPIN    \n"
        "   0 C   -0.028012    0.000000\n   1 N   -0.230684    0.000000\n"
    )
    ds = descriptors_from_orca_text(text)
    g = {d.name: d.value for d in ds if d.scope == "global"}
    assert g["homo_energy"] == pytest.approx(-5.3519) and g["lumo_energy"] == pytest.approx(0.5623)
    assert g["homo_lumo_gap"] == pytest.approx(5.9142)
    assert g["dipole"] == pytest.approx(1.341691534)
    assert g["enthalpy"] == pytest.approx(-95.64454970) and g["free_energy"] == pytest.approx(-95.67181282)
    assert g["first_excitation_energy"] == pytest.approx(5.974061)
    chelpg = {d.atom_label: d.value for d in ds if d.name == "chelpg_charge"}
    assert chelpg["N"] == pytest.approx(-0.829977)
    hirsh = {d.atom_label: d.value for d in ds if d.name == "hirshfeld_charge"}
    assert hirsh["C"] == pytest.approx(-0.028012)


def test_gaussian_log_chelpg_nmr_fallback():
    """CHelpG + GIAO NMR recovered by regex when cclib drops them (chained logs)."""
    from autoqchem_plus.featurize.gaussian_log import (
        parse_chelpg_charges,
        parse_nmr_isotropic,
    )
    text = (
        " Charges from ESP fit, RMS=   0.00236 RRMS=   0.15394:\n"
        " ESP charges:\n"
        "               1\n"
        "     1  C    0.184304\n"
        "     2  O   -0.599836\n"
        "     3  H    0.053873\n"
        " Sum of ESP charges =   0.00000\n"
        " SCF GIAO Magnetic shielding tensor (ppm):\n"
        "      1  C    Isotropic =   136.1719   Anisotropy =    75.6375\n"
        "      2  O    Isotropic =   324.9696   Anisotropy =   104.2734\n"
        "      3  H    Isotropic =    28.3246   Anisotropy =     7.3584\n"
    )
    chelpg = parse_chelpg_charges(text)
    assert chelpg[0] == ("C", pytest.approx(0.184304))
    assert chelpg[1][1] == pytest.approx(-0.599836)
    nmr = parse_nmr_isotropic(text)
    assert nmr[0] == ("C", pytest.approx(136.1719))
    assert nmr[2][1] == pytest.approx(28.3246)


# --- geometric descriptors via morféus (Phase pre-D) ---

def test_geometric_descriptors_vbur():
    pytest.importorskip("morfeus")
    import numpy as np

    from autoqchem_plus.featurize.geometry import (
        buried_volumes,
        geometric_descriptors,
        sterimol,
    )
    sym = ["C", "H", "H", "H", "H"]
    coord = np.array([[0, 0, 0], [0.629, 0.629, 0.629], [-0.629, -0.629, 0.629],
                      [-0.629, 0.629, -0.629], [0.629, -0.629, -0.629]])
    bv = buried_volumes(sym, coord)
    assert len(bv) == 5
    assert all(d.name == "percent_buried_volume" and d.scope == "atomic" for d in bv)
    assert all(0.0 <= d.value <= 100.0 for d in bv)
    # Sterimol along C->H axis
    s = sterimol(sym, coord, 0, 1)
    assert set(s) == {"sterimol_L", "sterimol_B1", "sterimol_B5"}
    assert s["sterimol_L"] > 0
    # geometric_descriptors now bundles %V_bur + molecular SASA (area/volume/sphericity)
    gd = geometric_descriptors(sym, coord)
    names = {d.name for d in gd}
    assert sum(1 for d in gd if d.name == "percent_buried_volume") == 5
    assert {"sasa_area", "sasa_volume", "sasa_sphericity"} <= names
    sph = next(d.value for d in gd if d.name == "sasa_sphericity")
    assert 0.0 < sph <= 1.05   # methane is near-spherical


def test_internal_coordinates_and_measure():
    import numpy as np
    import pytest as _pytest

    from autoqchem_plus.featurize.geometry import (
        bond_angle,
        bond_distance,
        dihedral,
        measure,
    )
    coords = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 1]], dtype=float)
    assert abs(bond_distance(coords, 0, 1) - 1.0) < 1e-9
    assert abs(bond_angle(coords, 0, 1, 2) - 90.0) < 1e-6
    assert abs(abs(dihedral(coords, 0, 1, 2, 3)) - 90.0) < 1e-6
    syms = ["C", "C", "C", "C"]
    assert measure(syms, coords, "distance", [0, 1])["value"] == pytest.approx(1.0)
    assert measure(syms, coords, "angle", [0, 1, 2])["value"] == pytest.approx(90.0)
    with _pytest.raises(ValueError):
        measure(syms, coords, "nonsense", [0])


def test_extractor_includes_geometry_when_available():
    pytest.importorskip("morfeus")
    import os
    fixture = os.path.join(os.path.dirname(__file__), "fixtures", "g16_water.log")
    if not os.path.isfile(fixture):
        pytest.skip("fixture missing")
    from autoqchem_plus.featurize import extract
    vbur = [d for d in extract(fixture).descriptors if d.name == "percent_buried_volume"]
    assert len(vbur) == 3   # water: one per atom


def test_generate_conformer_ensemble():
    pytest.importorskip("rdkit")
    from autoqchem_plus.engines.inputs import generate_conformers
    from autoqchem_plus.featurize.geometry import xyz_to_symbols_coords
    confs = generate_conformers("CCCCCCC", n_conformers=5)   # flexible chain
    assert 2 <= len(confs) <= 5
    assert [e for _, e in confs] == sorted(e for _, e in confs)   # lowest-energy first
    assert len({len(xyz_to_symbols_coords(x)[0]) for x, _ in confs}) == 1  # same atom count


def test_boltzmann_aggregate_descriptors():
    from autoqchem_plus.featurize.aggregate import boltzmann_aggregate_descriptors
    c1 = [{"name": "dipole", "scope": "global", "atom_index": None, "atom_label": None, "value": 1.0, "units": "D"}]
    c2 = [{"name": "dipole", "scope": "global", "atom_index": None, "atom_label": None, "value": 3.0, "units": "D"}]
    # c1 much lower energy -> aggregate dominated by its value
    agg = boltzmann_aggregate_descriptors([c1, c2], [-100.0, -99.99])
    assert 1.0 <= next(r for r in agg if r["name"] == "dipole")["value"] < 1.5
    # equal energies -> plain mean
    agg2 = boltzmann_aggregate_descriptors([c1, c2], [-100.0, -100.0])
    assert abs(next(r for r in agg2 if r["name"] == "dipole")["value"] - 2.0) < 1e-9


def test_xtb_descriptor_parser(tmp_path):
    """xtb stdout + charges file -> frontier orbitals, gap, dipole, Mulliken charges.
    The dipole must come from the molecular-dipole block, not the quadrupole one."""
    from autoqchem_plus.featurize.xtb_log import descriptors_from_xtb

    (tmp_path / "engine_stdout.txt").write_text(
        "        9   2.0000   -0.4460475   -12.1376 (HOMO)\n"
        "       10            -0.2597997    -7.0695 (LUMO)\n"
        "         :: total energy   -11.282499056578 Eh ::\n"
        "         :: HOMO-LUMO gap    5.068060272206 eV ::\n"
        "molecular dipole:\n"
        "                 x           y           z       tot (Debye)\n"
        " q only:        0.438      -0.382      -0.134\n"
        "   full:        0.502      -0.424      -0.151       1.714\n"
        "molecular quadrupole (traceless):\n"
        "   full:        1.100      -2.200       0.300       0.581\n")
    (tmp_path / "charges").write_text("  -0.36212443\n   0.33489118\n  -0.35668187\n")
    (tmp_path / "geom.xyz").write_text("3\ncomment\nO 0 0 0\nC 1 0 0\nO 2 0 0\n")

    rows = descriptors_from_xtb(str(tmp_path))
    g = {r["name"]: r["value"] for r in rows if r["scope"] == "global"}
    assert g["homo_energy"] == -12.1376 and g["lumo_energy"] == -7.0695
    assert g["homo_lumo_gap"] == 5.068060272206
    assert g["dipole"] == 1.714                      # dipole block, not quadrupole (0.581)
    charges = [r for r in rows if r["name"] == "mulliken_charge"]
    assert len(charges) == 3 and charges[0]["atom_label"] == "O"
    assert abs(charges[1]["value"] - 0.33489118) < 1e-9


def test_aggregate_descriptors_multi_min_max_boltz_lowe():
    """Per-conformer rows -> min/max/Boltzmann/lowest-energy variants, suffixed."""
    from autoqchem_plus.featurize.aggregate import aggregate_descriptors_multi
    # 2 conformers; conf0 is lower in energy. dipole 1.0 (low-E) and 3.0 (high-E)
    c0 = [{"name": "dipole", "scope": "global", "atom_index": None, "atom_label": None,
           "value": 1.0, "units": "D"}]
    c1 = [{"name": "dipole", "scope": "global", "atom_index": None, "atom_label": None,
           "value": 3.0, "units": "D"}]
    rows = aggregate_descriptors_multi([c0, c1], [-100.0, -99.99])  # conf0 lower
    by = {r["name"]: r["value"] for r in rows}
    assert by["dipole_min"] == 1.0 and by["dipole_max"] == 3.0
    assert by["dipole_lowe"] == 1.0                       # value at the lowest-E conformer
    assert 1.0 < by["dipole_boltz"] < 2.0                 # weighted toward the lower-E conformer
    # single conformer -> all four variants equal (uniform feature space)
    solo = aggregate_descriptors_multi([c0], [-100.0])
    assert {r["value"] for r in solo} == {1.0} and len(solo) == 4
