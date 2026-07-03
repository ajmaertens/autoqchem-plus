"""Tests for Boltzmann conformer aggregation (harvested)."""
import pytest

from autoqchem_plus.featurize.aggregate import boltzmann_average, boltzmann_weights


def test_weights_sum_to_one_and_favor_low_energy():
    w = boltzmann_weights([-5.0701, -5.0698, -5.0690])
    assert sum(w) == pytest.approx(1.0)
    assert w[0] > w[1] > w[2]           # lowest energy gets the largest weight


def test_degenerate_energies_give_uniform_weights():
    w = boltzmann_weights([-5.0, -5.0, -5.0, -5.0])
    assert w == pytest.approx([0.25, 0.25, 0.25, 0.25])


def test_empty_energies():
    assert boltzmann_weights([]) == []


def test_bad_temperature():
    with pytest.raises(ValueError):
        boltzmann_weights([-5.0, -4.9], temperature_k=0)


def test_boltzmann_average():
    energies = [-5.0701, -5.0698, -5.0690]
    w = boltzmann_weights(energies)
    # averaging the energies with their own weights lands between min and max
    avg = boltzmann_average(energies, w)
    assert min(energies) <= avg <= max(energies)


def test_average_length_mismatch():
    with pytest.raises(ValueError):
        boltzmann_average([1.0, 2.0], [1.0])
