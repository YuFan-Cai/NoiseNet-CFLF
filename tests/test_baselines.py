"""Independent numerical checks for the replacement ISL baseline."""

import numpy as np
import pytest

from noisenet_revision.baselines import (
    _phase_isl_value_gradient,
    gaussian,
    lfm,
    normalized_isl,
    optimize_isl,
    p4,
)


def _direct_isl(tx):
    """Independent small-array definition, with no FFT implementation shared."""
    correlation = np.correlate(tx, tx, mode="full")
    center = len(tx) - 1
    sidelobes = np.concatenate((correlation[:center], correlation[center + 1 :]))
    return float(np.sum(np.abs(sidelobes) ** 2) / abs(correlation[center]) ** 2)


@pytest.mark.parametrize("length", [3, 7, 16, 31])
def test_phase_gradient_against_independent_finite_differences(length):
    phases = np.random.default_rng(91 + length).uniform(-np.pi, np.pi, length)
    objective, gradient = _phase_isl_value_gradient(phases)
    expected = _direct_isl(np.exp(1j * phases))
    assert objective == pytest.approx(expected, rel=1e-12, abs=1e-12)
    epsilon = 1e-6
    numerical = np.zeros(length)
    for index in range(length):
        displacement = np.zeros(length)
        displacement[index] = epsilon
        numerical[index] = (
            _direct_isl(np.exp(1j * (phases + displacement)))
            - _direct_isl(np.exp(1j * (phases - displacement)))
        ) / (2 * epsilon)
    np.testing.assert_allclose(gradient, numerical, atol=2e-8, rtol=2e-6)
    assert abs(np.sum(gradient)) < 1e-12  # Invariance to a common phase.


def test_generators_have_auditable_phase_and_peak_conventions():
    length = 17
    indices = np.arange(length)
    np.testing.assert_allclose(
        p4(length), np.exp(1j * (np.pi * indices**2 / length - np.pi * indices))
    )
    chirp = lfm(length, bandwidth_fraction=0.3)
    # The phase second difference is the constant discrete chirp rate.
    chirp_second_difference = chirp[2:] * chirp[:-2] / chirp[1:-1] ** 2
    np.testing.assert_allclose(
        chirp_second_difference, np.exp(2j * np.pi * 0.3 / (length - 1)), atol=1e-14
    )
    for tx in (p4(length), chirp, gaussian(length, seed=32)):
        assert tx.dtype == np.complex128
        assert tx.shape == (length,)
        assert np.max(np.abs(tx)) == pytest.approx(1)
    np.testing.assert_array_equal(gaussian(length, 32), gaussian(length, 32))
    assert not np.array_equal(gaussian(length, 32), gaussian(length, 33))


def test_general_isl_matches_direct_correlation_and_scaling():
    tx = gaussian(23, seed=9)
    expected = _direct_isl(tx)
    assert normalized_isl(tx) == pytest.approx(expected, rel=1e-12)
    assert normalized_isl(tx * (17 - 4j)) == pytest.approx(expected, rel=1e-12)


def test_optimizer_reduces_objective_and_honors_iteration_budget():
    result = optimize_isl(31, seed=724, max_iterations=100)
    assert result["method"] == "phase_isl_lbfgsb"
    assert 0 <= result["iterations"] <= 100
    assert isinstance(result["success"], bool)
    assert result["objective"] < 0.5 * result["initial_objective"]
    assert result["objective"] == pytest.approx(_direct_isl(result["tx"]), rel=1e-12)
    np.testing.assert_allclose(np.abs(result["tx"]), 1, atol=1e-14)
    repeated = optimize_isl(31, seed=724, max_iterations=100)
    np.testing.assert_allclose(result["tx"], repeated["tx"], atol=1e-14)


def test_optimizer_accepts_explicit_initialization_and_reports_its_objective():
    initial = p4(23)
    result = optimize_isl(23, seed=1, max_iterations=30, initial=initial)
    assert result["initial_objective"] == pytest.approx(_direct_isl(initial), rel=1e-12)
    assert result["objective"] <= result["initial_objective"] + 1e-12


def test_invalid_and_single_sample_inputs():
    with pytest.raises(ValueError, match="positive integer"):
        p4(0)
    with pytest.raises(ValueError, match="bandwidth_fraction"):
        lfm(5, 1.1)
    with pytest.raises(ValueError, match="nonzero amplitude"):
        optimize_isl(3, 1, 10, initial=np.zeros(3))
    assert normalized_isl(p4(1)) == 0
    single = optimize_isl(1, 3, 10)
    assert single["objective"] == 0
    assert single["iterations"] == 0
