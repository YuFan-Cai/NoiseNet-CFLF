"""Independent numerical oracles for radar metrics; no training required."""

import json

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import i0e

from noisenet_revision.metrics import evaluate_pair, diversity_metrics, robustness_metrics, _center_absolute_error


def test_impulse_oracle_and_receiver_scale_invariance():
    tx = np.array([0, 1, 0], dtype=complex)
    first = evaluate_pair(tx, tx, 2.0, reference_noise_db=[0, 10])
    scaled = evaluate_pair(tx, tx * (3 + 4j), 2.0, reference_noise_db=[0, 10])
    assert first["noise_free_focusing_error"] == pytest.approx(0, abs=1e-14)
    assert first["mainlobe_width_3db_s"] == pytest.approx(0.5)
    assert first["pslr_linear"] == pytest.approx(0)
    assert first["islr_linear"] == pytest.approx(0)
    assert first["Pavg"] == pytest.approx(1 / 3)
    assert first["mismatch_loss_db"] == pytest.approx(0)
    assert first["output_snr_db"] == pytest.approx([0, 10])
    assert scaled["output_snr_db"] == pytest.approx(first["output_snr_db"])
    assert scaled["noise"][0]["analytic_focusing_error"] == pytest.approx(first["noise"][0]["analytic_focusing_error"])
    json.dumps(first, allow_nan=False)


def test_no_implicit_transmit_normalization_and_matched_processing_gain():
    tx = np.array([1, 1j, -1, -1j], complex) * 2
    result = evaluate_pair(tx, tx, 100, amplitude_limit=1, reference_noise_db=[0, 10])
    assert result["peak_ratio"] == pytest.approx(2)
    assert result["energy"] == pytest.approx(16)
    assert result["Pavg"] == pytest.approx(4)
    assert result["output_snr_db"] == pytest.approx([10 * np.log10(16), 10 + 10 * np.log10(16)])
    assert result["noise"][0]["effective_input_snr_db"] == pytest.approx(10 * np.log10(4))


def test_mismatch_loss_direct_cauchy_oracle():
    tx = np.array([1, 0], complex)
    rx = np.array([1, 1], complex)
    result = evaluate_pair(tx, rx, 1, reference_noise_db=[0])
    assert result["mismatch_loss_db"] == pytest.approx(10 * np.log10(2))
    assert result["output_snr_db"] == pytest.approx([-10 * np.log10(2)])


def test_barker_four_sidelobe_and_width_oracles():
    # Autocorrelation is [-1,0,1,4,1,0,-1]; power is [1,0,1,16,1,0,1].
    tx = np.array([1, 1, 1, -1], complex)
    result = evaluate_pair(tx, tx, 2, reference_noise_db=[])
    assert result["mainlobe_bounds_samples"] == [1, 5]
    assert result["pslr_linear"] == pytest.approx(1 / 16)
    assert result["islr_linear"] == pytest.approx(2 / 18)
    assert result["mainlobe_width_3db_s"] == pytest.approx(8 / 15)


def test_target_sample_is_separate_from_stronger_displaced_peak():
    tx = np.array([1, 0, 0], complex)
    rx = np.array([0.1, 1, 0], complex)
    result = evaluate_pair(tx, rx, 10, reference_noise_db=[])
    assert result["target_index"] == 2
    assert result["peak_index"] == 1
    assert result["peak_shift_s"] == pytest.approx(-0.1)
    assert result["target_power_relative"] == pytest.approx(1)
    assert result["peak_power_relative"] == pytest.approx(100)


@pytest.mark.parametrize("a", [0.01, 0.2, 1.0, 10.0])
def test_analytic_center_against_independent_rice_density_quadrature(a):
    # N=1: all focusing error is |power-1|. Integrate the Rice power PDF,
    # independently of the scaled-Bessel closed-form implementation.
    def integrand(y):
        bessel_arg = 2 * np.sqrt(y) / a
        density = np.exp(-(np.sqrt(y) - 1) ** 2 / a) * i0e(bessel_arg) / a
        return abs(y - 1) * density
    oracle = quad(integrand, 0, 1, epsabs=1e-11)[0] + quad(integrand, 1, np.inf, epsabs=1e-11)[0]
    result = evaluate_pair([1], [1], 1, reference_noise_db=[-10 * np.log10(a)])
    assert result["noise"][0]["analytic_focusing_error"] == pytest.approx(oracle, rel=1e-9, abs=1e-11)


@pytest.mark.parametrize("a", [1e-5, 0.1, 1.0, 100.0])
def test_center_closed_form_derivative_for_training(a):
    step = a * 1e-5
    numerical = (_center_absolute_error(a + step) - _center_absolute_error(a - step)) / (2 * step)
    expected = (1 + 2 / a) * i0e(2 / a)
    assert numerical == pytest.approx(expected, rel=1e-8)


def test_center_stable_at_extreme_noise_scales():
    assert _center_absolute_error(0) == 0
    assert _center_absolute_error(1e-20) == pytest.approx(2 * np.sqrt(1e-20 / np.pi), rel=1e-12)
    assert _center_absolute_error(1e8) == pytest.approx(1e8, rel=1e-12)


def test_analytic_expectation_matches_mc_including_convolution_edges():
    tx = np.array([1, 0.4j, -0.3, 0.2 + 0.4j], complex)
    rx = np.array([0.9, 0.2j, -0.4, 0.3 + 0.1j], complex)
    result = evaluate_pair(tx, rx, 5, reference_noise_db=[0, 13], mc_trials=18000, seed=713)
    for row in result["noise"]:
        mc = row["monte_carlo"]
        assert abs(mc["mean"] - row["analytic_focusing_error"]) < 5 * mc["standard_error"]


def test_doppler_phase_ramp_uses_actual_receiver_and_fixed_target_reference():
    n, fs, freq = 9, 90.0, 4.0
    tx = np.ones(n, complex)
    rx = np.exp(2j * np.pi * freq * np.arange(n) / fs)
    result = evaluate_pair(tx, rx, fs, reference_noise_db=[], doppler_hz=[0, freq])
    target0 = abs(sum(np.conj(rx))) ** 2
    oracle = n * n / target0
    assert result["doppler"][0]["target_power_ratio"] == pytest.approx(1)
    assert result["doppler"][1]["target_power_ratio"] == pytest.approx(oracle)
    assert result["doppler"][1]["target_attenuation_db"] == pytest.approx(-10 * np.log10(oracle))
    assert result["doppler"][1]["peak_shift_samples"] == 0


def test_full_response_and_focusing_against_direct_convolution():
    tx = np.array([1, -1, 1, 1], complex)
    rx = np.array([1, -0.5, 0.7j, 1], complex)
    y = np.convolve(tx, np.conj(rx[::-1]))
    power = abs(y) ** 2 / abs(np.vdot(rx, tx)) ** 2
    target = np.zeros(len(y)); target[len(tx) - 1] = 1
    result = evaluate_pair(tx, rx, 100, reference_noise_db=[])
    assert result["noise_free_focusing_error"] == pytest.approx(sum(abs(power - target)))
    assert result["peak_index"] == int(np.argmax(power))
    assert result["target_power_relative"] == pytest.approx(1)


def test_diversity_detects_zero_delay_blind_spot_and_excludes_self():
    tx = np.eye(3, dtype=complex)
    result = diversity_metrics(tx, tx)
    assert result["evaluated_pairs"] == 6
    assert all(p["receiver_index"] != p["interferer_index"] for p in result["pairs"])
    assert result["summary"]["zero_delay_coherence"]["max"] == 0
    assert result["summary"]["max_delay_normalized_correlation"]["mean"] == pytest.approx(1)
    assert result["summary"]["received_interference_peak_ratio"]["mean"] == pytest.approx(1)
    assert result["zero_delay_exceedance_fraction"] == 0
    json.dumps(result, allow_nan=False)


def test_diversity_sampling_and_receive_gain_invariance():
    rng = np.random.default_rng(4)
    tx = rng.normal(size=(8, 12)) + 1j * rng.normal(size=(8, 12))
    first = diversity_metrics(tx, tx, max_pairs=11, seed=3)
    second = diversity_metrics(tx, tx * (2 + 3j), max_pairs=11, seed=3)
    assert first["sampled"] and first["evaluated_pairs"] == 11
    assert len({(p["receiver_index"], p["interferer_index"]) for p in first["pairs"]}) == 11
    for a, b in zip(first["pairs"], second["pairs"]):
        assert a["received_interference_peak_ratio"] == pytest.approx(b["received_interference_peak_ratio"])


def test_robustness_zero_ripple_is_identity():
    tx = np.array([1, 1j, -1, 1], complex)
    direct = evaluate_pair(tx, tx, 100, reference_noise_db=[10])
    stress = robustness_metrics(tx, tx, 100, amplitude_ripple_db=[0], phase_ripple_deg=[0], reference_noise_db=[10])
    restored = stress["cases"][0]["metrics"]
    assert restored["noise_free_focusing_error"] == pytest.approx(direct["noise_free_focusing_error"])
    assert restored["output_snr_db"] == pytest.approx(direct["output_snr_db"])
    json.dumps(stress, allow_nan=False)


def test_invalid_pairs_rejected():
    with pytest.raises(ValueError):
        evaluate_pair([1, 0], [0, 1], 1)
    with pytest.raises(ValueError):
        evaluate_pair([0], [1], 1)
    with pytest.raises(ValueError):
        evaluate_pair([1], [1], 0)
