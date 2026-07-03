"""Tests for the DFT-vs-MLIP benchmark harness."""
import numpy as np
import pytest

from autoqchem_plus.benchmark import (
    PromotionThresholds,
    build_report,
    compare_descriptors,
    energy_parity,
    geometry_parity,
    kabsch_rmsd,
    parity_stats,
    relative_to_min,
)
from autoqchem_plus.featurize.descriptors import Descriptor


# --- metrics --------------------------------------------------------------

def test_parity_stats_perfect_agreement():
    s = parity_stats([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert s.mae == 0.0 and s.rmse == 0.0 and s.bias == 0.0
    assert s.pearson_r == pytest.approx(1.0)


def test_parity_stats_bias_and_error():
    s = parity_stats([1.0, 2.0, 3.0], [1.5, 2.5, 3.5])   # candidate + 0.5
    assert s.bias == pytest.approx(0.5)
    assert s.mae == pytest.approx(0.5)
    assert s.max_abs_error == pytest.approx(0.5)


def test_parity_stats_constant_series_has_no_correlation():
    s = parity_stats([2.0, 2.0, 2.0], [1.0, 3.0, 5.0])
    assert s.pearson_r is None          # reference is constant
    assert s.n == 3


def test_parity_stats_length_mismatch():
    with pytest.raises(ValueError):
        parity_stats([1, 2], [1, 2, 3])


def test_kabsch_invariant_to_rotation_and_translation():
    P = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    theta = 0.7
    Rz = np.array([[np.cos(theta), -np.sin(theta), 0],
                   [np.sin(theta), np.cos(theta), 0], [0, 0, 1]])
    Q = P @ Rz.T + np.array([10.0, -4.0, 2.5])
    assert kabsch_rmsd(P, Q) == pytest.approx(0.0, abs=1e-9)


def test_kabsch_detects_real_displacement():
    P = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    Q = P.copy()
    Q[0, 0] += 0.3
    assert kabsch_rmsd(P, Q) > 0.05


def test_kabsch_shape_validation():
    with pytest.raises(ValueError):
        kabsch_rmsd(np.zeros((3, 3)), np.zeros((4, 3)))


def test_relative_to_min():
    assert relative_to_min([-5.07, -5.06, -5.04]) == pytest.approx([0.0, 0.01, 0.03])
    assert relative_to_min([]) == []


# --- descriptor comparison + promotion ------------------------------------

def _pair(name, ref_v, cand_v, scope="global", atom_index=None):
    return (Descriptor(name, scope, ref_v, atom_index=atom_index),
            Descriptor(name, scope, cand_v, atom_index=atom_index))


def test_compare_descriptors_pools_across_conformers_and_promotes():
    # 4 matched conformers; homo agrees tightly, dipole disagrees badly
    matched = []
    homo_ref = [-6.0, -6.1, -5.9, -6.2]
    homo_cand = [-6.02, -6.08, -5.93, -6.19]     # ~0.02 eV off, strongly correlated
    dip_ref = [1.0, 2.0, 3.0, 4.0]
    dip_cand = [4.0, 1.0, 5.0, 2.0]              # uncorrelated
    for i in range(4):
        r_homo, c_homo = _pair("homo_energy", homo_ref[i], homo_cand[i])
        r_dip, c_dip = _pair("dipole", dip_ref[i], dip_cand[i])
        matched.append(([r_homo, r_dip], [c_homo, c_dip]))

    agreements = compare_descriptors(matched, PromotionThresholds(r_min=0.95, mae_max=0.1))
    by_name = {a.name: a for a in agreements}

    assert by_name["homo_energy"].stats.n == 4
    assert by_name["homo_energy"].promoted is True
    assert by_name["dipole"].promoted is False


def test_compare_descriptors_matches_by_atom_index():
    # atomic charges: two atoms per conformer, matched by atom_index
    matched = []
    for i in range(3):
        ref = [Descriptor("mulliken_charge", "atomic", -0.4 + 0.01 * i, atom_index=0),
               Descriptor("mulliken_charge", "atomic", 0.4 - 0.01 * i, atom_index=1)]
        cand = [Descriptor("mulliken_charge", "atomic", -0.39 + 0.01 * i, atom_index=0),
                Descriptor("mulliken_charge", "atomic", 0.41 - 0.01 * i, atom_index=1)]
        matched.append((ref, cand))
    (agreement,) = compare_descriptors(matched)
    assert agreement.name == "mulliken_charge" and agreement.scope == "atomic"
    assert agreement.stats.n == 6          # 2 atoms x 3 conformers


def test_compare_descriptors_ignores_none_and_unmatched():
    ref = [Descriptor("a", "global", 1.0), Descriptor("b", "global", None)]
    cand = [Descriptor("a", "global", 1.1), Descriptor("c", "global", 9.0)]
    agreements = compare_descriptors([(ref, cand)])
    names = {a.name for a in agreements}
    assert names == {"a"}                  # b is None, c unmatched


# --- geometry + energy parity ---------------------------------------------

def test_geometry_parity_summary():
    P = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float)
    close = P + 0.0
    far = P.copy(); far[0, 0] += 0.5
    gp = geometry_parity([(P, close), (P, far)])
    assert gp.n == 2
    assert gp.mean_rmsd >= 0.0
    assert gp.max_rmsd == pytest.approx(kabsch_rmsd(P, far))


def test_energy_parity_relative_within_molecule():
    # absolute offsets differ per molecule but relative spacing matches -> r=1
    mol1 = ([-100.0, -99.9, -99.8], [-5.0, -4.9, -4.8])
    mol2 = ([-200.0, -199.95], [-9.0, -8.95])
    s = energy_parity([mol1, mol2])
    assert s.pearson_r == pytest.approx(1.0)
    assert s.mae == pytest.approx(0.0, abs=1e-9)


def test_energy_parity_length_mismatch():
    with pytest.raises(ValueError):
        energy_parity([([1.0, 2.0], [1.0])])


# --- full report ----------------------------------------------------------

def test_build_report_end_to_end():
    P = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float)
    matched_desc = [([Descriptor("homo_energy", "global", -6.0)],
                     [Descriptor("homo_energy", "global", -6.01)])]
    report = build_report(
        "dft:wB97XD", "mlip:uma-1.0",
        matched_descriptors=matched_desc,
        matched_geometries=[(P, P)],
        matched_energies=[([-5.0, -4.9], [-5.0, -4.9])],
    )
    assert report.reference_method == "dft:wB97XD"
    assert report.candidate_method == "mlip:uma-1.0"
    assert report.geometry.n == 1
    assert report.energy.pearson_r == pytest.approx(1.0)
    assert len(report.descriptors) == 1
    s = report.summary()
    assert s["candidate_method"] == "mlip:uma-1.0"
    assert "promoted" in s
