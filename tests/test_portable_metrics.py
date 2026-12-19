"""Independent numerical checks for the portable public evaluation wrapper."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import ncx2

from noisenet_revision.noise_expectation import center_error
from noisenet_revision import refined_metrics as fine

path = Path(__file__).resolve().parents[1] / "scripts/evaluate_pairs.py"
spec = importlib.util.spec_from_file_location("portable_evaluate_pairs", path)
evaluation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluation)


def random_pair(n=17, seed=4):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)+1j*rng.normal(size=n)
    g = x + 0.2*(rng.normal(size=n)+1j*rng.normal(size=n))
    return x, g


def test_fine_delay_replays_exact_linear_correlation():
    x, g = random_pair()
    result = fine.fine_response(x, g, q=32)
    corr = np.correlate(x, g, "full") / np.vdot(g, x)
    lags = np.arange(-len(x)+1, len(x))
    np.testing.assert_allclose(result[(lags*32) % len(result)], corr, rtol=2e-13, atol=2e-13)
    score = (abs(result)**2).sum()-abs(result[0])**2+abs(abs(result[0])**2-1)
    terms = fine.focus_terms(x, g, q=32)
    assert score == pytest.approx(terms["noise_free_focusing_error_raw_sum"], rel=2e-13)


def test_center_error_matches_integrated_power_distribution():
    # For Y = |mu + z|^2, E|Y-1| = E[Y]-1 + 2 * integral_0^1 F_Y(t) dt.
    power = np.array([0.0, 1e-12, 0.4, 1.0, 1.3])
    np.testing.assert_array_equal(center_error(0.0, power), np.abs(power - 1))
    for variance in (0.02, 0.5):
        expected = []
        for b in power:
            def cdf(t):
                return ncx2.cdf(2 * t / variance, df=2, nc=2 * b / variance)

            integral, _ = quad(cdf, 0, 1, epsabs=1e-13, epsrel=1e-13)
            expected.append(variance + b - 1 + 2 * integral)
        np.testing.assert_allclose(center_error(variance, power), expected, atol=1e-12, rtol=1e-12)


def test_noise_split_matches_explicit_31level_aggregation():
    x, g = random_pair()
    result = evaluation.evaluate(x[None], g[None], 245.6e6, 2.)
    reference = fine.focus_terms(x, g, q=32, amplitude_limit=2.)
    levels = np.asarray(reference["noise_by_level_raw_sum"])
    assert result["omega_q_low_noise_mean_rho16_30"] == pytest.approx(levels[16:].mean())
    assert result["omega_q_high_noise_mean_rho0_15"] == pytest.approx(levels[:16].mean())
    assert result["omega_q_31level_mean"] == pytest.approx(levels.mean())


def test_q10_is_bidirectional_strict_and_excludes_singletons():
    matrix = np.full((10, 10), .001)
    threshold = 10**(-13.26/10)
    matrix[0, 1] = threshold
    assert evaluation.maximum_group(matrix)["maximum_group_size"] == 9
    matrix[0, 1] = np.nextafter(threshold, 0)
    assert evaluation.maximum_group(matrix)["group_percent"] == 100
    matrix[:] = 1.
    assert evaluation.maximum_group(matrix)["group_percent"] == 0


def test_cross_peak_normalizes_by_receivers_own_pair_not_cross_peak():
    x, g = random_pair()
    bank = np.array([x, 2*x]); receivers = np.array([g, g])
    peaks = evaluation.directed_cross_peaks(bank, receivers, q=32)
    assert peaks[0, 1] / peaks[1, 0] == pytest.approx(16., rel=1e-12)
    native = abs(np.correlate(2*x, g, "full") / np.vdot(g, x))**2
    assert peaks[0, 1] >= native.max()-1e-12


def test_q10_rejects_implicit_reselection_from_1001_outputs():
    x, g = random_pair()
    with pytest.raises(ValueError, match="exactly 50"):
        evaluation.compatible_groups(np.tile(x, (1001, 1)), np.tile(g, (1001, 1)), policy="multi")


def test_target_doppler_uses_fixed_receiver_and_linear_mean():
    x, g = random_pair()
    tx = np.array([x, x[::-1]]); rx = np.array([g, g[::-1]])
    frequencies = np.linspace(-5300, 5300, 5)
    result = evaluation.target_doppler(tx, rx, 245.6e6, frequencies)
    own = np.sum(tx*rx.conj(), axis=1)
    expected = []
    for f in frequencies:
        shifted = tx*np.exp(2j*np.pi*f*np.arange(len(x))/245.6e6)
        expected.append(np.mean(abs(np.sum(shifted*rx.conj(), axis=1)/own)**2))
    np.testing.assert_allclose(result["mean_target_power_ratio"], expected, rtol=1e-13)
    assert result["target_delay_loss_db"] == pytest.approx(-10*np.log10(min(expected)))


def test_npz_aliases_and_metadata(tmp_path):
    x, g = random_pair()
    path = tmp_path / "pair.npz"
    np.savez(path, x=x, g=g, fs_hz=60e6, amplitude_limit=1.)
    tx, rx, meta = evaluation.load_pairs(path)
    assert tx.shape == rx.shape == (1, len(x))
    assert meta == {"fs_hz": 60e6, "amplitude_limit": 1.}
