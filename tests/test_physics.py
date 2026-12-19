"""Independent numerical checks for the revised waveform physics."""

import math

import numpy as np
import pytest
import torch

from noisenet_revision.physics import (
    constrain_pair,
    diversity_penalty,
    doppler_similarity,
    expected_focusing_error,
    focusing_error,
    gaussian_peak_error,
    linear_response,
    mismatch_efficiency,
    project_band,
    system_mask,
    validation_checks,
)


@pytest.mark.parametrize("length", [63, 64])
def test_mask_removes_correct_positive_and_negative_tones(length):
    fs_hz = float(length)
    n = torch.arange(length, dtype=torch.float64)
    mask = system_mask(length, fs_hz, [(7.5, 8.5)], dtype=torch.bool)
    pass_tone = torch.exp(2j * math.pi * 3 * n / fs_hz)
    for frequency in (8, -8):
        stop_tone = torch.exp(2j * math.pi * frequency * n / fs_hz)
        projected = project_band(pass_tone + 0.7 * stop_tone, mask)
        torch.testing.assert_close(projected, pass_tone, atol=2e-14, rtol=2e-14)


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_post_projection_peak_and_receive_band_constraints(dtype):
    # Removing the Nyquist component raises this unit-peak input to peak 1.5.
    # Normalising only before projection would fail this check.
    tx_raw = torch.tensor([[1, 1, -1, 1]], dtype=dtype)
    rx_raw = torch.tensor([[1, 2j, 0.5, -1j]], dtype=dtype)
    mask = system_mask(4, 4.0, [(1.5, 2.0)], dtype=torch.bool)
    assert project_band(tx_raw, mask).abs().max().item() == pytest.approx(1.5)
    tx, rx = constrain_pair(tx_raw, rx_raw, mask, amplitude_limit=2.0)
    tolerance = 5e-6 if dtype == torch.complex64 else 2e-14
    assert tx.dtype == rx.dtype == dtype
    torch.testing.assert_close(tx.abs().amax(-1), torch.tensor([2.0], dtype=tx.real.dtype))
    torch.testing.assert_close(rx.abs().square().sum(-1), torch.ones(1, dtype=rx.real.dtype))
    for waveform in (tx, rx):
        leakage = torch.fft.fft(waveform)[..., ~mask].abs().max()
        assert leakage.item() < tolerance


def test_receive_band_constraint_can_be_explicitly_disabled():
    tx_raw = torch.tensor([1, 1, -1, 1], dtype=torch.complex128)
    rx_raw = torch.tensor([1, -1, 1, -1], dtype=torch.complex128)
    mask = system_mask(4, 4.0, [(1.5, 2.0)])
    _, rx = constrain_pair(tx_raw, rx_raw, mask, receive_bandlimited=False)
    torch.testing.assert_close(rx, rx_raw / torch.linalg.vector_norm(rx_raw))
    with pytest.raises(ValueError, match="zero"):
        constrain_pair(tx_raw, rx_raw, mask)


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_linear_response_matches_numpy_convolution(dtype):
    rng = np.random.default_rng(17)
    tx_np = rng.normal(size=(3, 7)) + 1j * rng.normal(size=(3, 7))
    rx_np = rng.normal(size=(3, 7)) + 1j * rng.normal(size=(3, 7))
    tx = torch.tensor(tx_np, dtype=dtype)
    rx = torch.tensor(rx_np, dtype=dtype)
    expected = np.stack([np.convolve(a, b[::-1].conj()) for a, b in zip(tx_np, rx_np)])
    actual = linear_response(tx, rx)
    tolerance = 3e-6 if dtype == torch.complex64 else 2e-14
    np.testing.assert_allclose(actual.numpy(), expected, atol=tolerance, rtol=tolerance)
    torch.testing.assert_close(actual[:, 6], (tx * rx.conj()).sum(-1))


def test_focusing_error_has_known_matched_filter_value_and_scale_invariance():
    tx = torch.tensor([[1, 1]], dtype=torch.complex128)
    # Linear autocorrelation power, normalised at the target: [.25, 1, .25].
    torch.testing.assert_close(focusing_error(tx, tx), torch.tensor([0.5], dtype=torch.float64))
    torch.testing.assert_close(focusing_error(tx, 3j * tx), focusing_error(tx, tx))
    torch.testing.assert_close(mismatch_efficiency(tx, 3j * tx), torch.ones(1, dtype=torch.float64))


def test_noisy_focusing_uses_noise_free_target_and_numpy_oracle():
    tx = np.array([1 + 0.2j, 0.3 - 0.1j, -0.2 + 0.5j])
    rx = np.array([0.8 - 0.3j, 0.2 + 0.1j, -0.4 + 0.2j])
    noise = np.array([0.1 + 0.1j, -0.2 + 0.3j, 0.05 - 0.1j])
    response = np.convolve(tx + noise, rx[::-1].conj())
    target = np.zeros(5)
    target[2] = 1
    expected = np.abs(np.abs(response / np.vdot(rx, tx)) ** 2 - target).sum()
    actual = focusing_error(torch.tensor(tx), torch.tensor(rx), torch.tensor(noise))
    assert actual.item() == pytest.approx(expected, rel=2e-14, abs=2e-14)


def test_expected_focusing_matches_independent_numpy_monte_carlo():
    rng = np.random.default_rng(104)
    tx = np.array([1 + 0.1j, 0.4 - 0.2j, -0.3 + 0.7j, 0.2, 0.1j])
    rx = np.array([0.8 + 0.1j, 0.3 - 0.1j, -0.2 + 0.5j, 0.1, -0.1j])
    levels = np.array([5.0, 15.0])
    expected = expected_focusing_error(torch.tensor(tx), torch.tensor(rx), torch.tensor(levels)).numpy()
    e0 = np.vdot(rx, tx)
    kernel_fft = np.fft.fft(rx[::-1].conj(), 2 * tx.size - 1)
    trials = 24000
    for index, rho in enumerate(levels):
        noise = (rng.normal(size=(trials, tx.size)) + 1j * rng.normal(size=(trials, tx.size))) / np.sqrt(2)
        noise *= 10 ** (-rho / 20)
        response = np.fft.ifft(np.fft.fft(tx + noise, 2 * tx.size - 1) * kernel_fft)
        power = np.abs(response / e0) ** 2
        power[:, tx.size - 1] -= 1
        errors = np.abs(power).sum(axis=1)
        tolerance = 6 * errors.std(ddof=1) / np.sqrt(trials)
        assert abs(expected[index] - errors.mean()) < tolerance


def test_gaussian_peak_error_zero_limit_and_gradients():
    assert gaussian_peak_error(torch.tensor(0.0, dtype=torch.float64)).item() == 0
    small = torch.tensor(1e-12, dtype=torch.float64, requires_grad=True)
    value = gaussian_peak_error(small)
    # Leading-order limit provides a reference independent of the Bessel formula.
    assert value.item() == pytest.approx(2 * np.sqrt(small.item() / np.pi), rel=1e-10)
    value.backward()
    assert small.grad.item() == pytest.approx(1 / np.sqrt(np.pi * small.item()), rel=1e-10)
    ratios = torch.tensor([1e-3, 0.1, 3.0], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(gaussian_peak_error, (ratios,), eps=1e-7, atol=1e-6, rtol=1e-5)
    with pytest.raises(ValueError, match="nonnegative"):
        gaussian_peak_error(torch.tensor(-0.1))


def test_expected_focusing_gradient_and_receive_scale_invariance():
    generator = torch.Generator().manual_seed(34)
    tx = torch.randn(1, 4, generator=generator, dtype=torch.complex128, requires_grad=True)
    rx = (tx.detach() + 0.2j).requires_grad_()
    levels = torch.tensor([0.0, 15.0], dtype=torch.float64)
    torch.testing.assert_close(
        expected_focusing_error(tx, rx, levels),
        expected_focusing_error(tx, 2j * rx, levels),
    )
    assert torch.autograd.gradcheck(
        lambda a, b: expected_focusing_error(a, b, levels),
        (tx, rx), eps=1e-6, atol=2e-5, rtol=2e-4,
    )


def test_doppler_similarity_matches_explicit_complex_inner_product():
    tx = torch.tensor([[1 + 1j, 2 - 0.5j, 0.2j, -1j]], dtype=torch.complex128)
    frequencies = torch.tensor([-0.7, 0, 0.7], dtype=torch.float64)
    n = torch.arange(4, dtype=torch.float64)
    shifted = tx[:, None, :] * torch.exp(-2j * math.pi * frequencies[None, :, None] * n / 4)
    expected = (shifted * tx[:, None, :].conj()).sum(-1).real / tx.abs().square().sum(-1)[:, None]
    torch.testing.assert_close(doppler_similarity(tx, frequencies, 4.0), expected)
    assert doppler_similarity(tx, frequencies, 4.0)[0, 1].item() == pytest.approx(1.0)


def test_diversity_modes_expose_energy_scaling():
    a = torch.tensor([[1 + 1j, 2, -1j]], dtype=torch.complex128)
    b = 3 * a
    expected = {"symmetric": 1.0, "legacy_first": 9.0, "paper_second": 1 / 9}
    for mode, value in expected.items():
        assert diversity_penalty(a, b, mode).item() == pytest.approx(value)
    orthogonal_a = torch.tensor([1, 0], dtype=torch.complex128)
    orthogonal_b = torch.tensor([0, 1], dtype=torch.complex128)
    assert mismatch_efficiency(orthogonal_a, orthogonal_b).item() == 0


def test_zero_energy_and_singular_peak_raise_explicitly():
    zero = torch.zeros(4, dtype=torch.complex128)
    one = torch.ones(4, dtype=torch.complex128)
    mask = system_mask(4, 4, [])
    with pytest.raises(ValueError, match="zero"):
        constrain_pair(zero, one, mask)
    with pytest.raises(ValueError, match="zero"):
        doppler_similarity(zero, [0.0], 4)
    with pytest.raises(ValueError, match="zero"):
        diversity_penalty(one, zero)
    with pytest.raises(ValueError, match="singular"):
        focusing_error(one, torch.tensor([1, -1, 1, -1], dtype=torch.complex128))


def test_invalid_system_band_is_rejected_instead_of_being_ignored():
    with pytest.raises(ValueError, match="fs/2"):
        system_mask(400, 40e6, [(40e6, 50e6)])
    with pytest.raises(ValueError, match="binary"):
        project_band(torch.ones(4, dtype=torch.complex128), torch.full((4,), 0.5))


def test_validation_context_restores_checks_and_retains_shape_validation():
    zero = torch.zeros(4, dtype=torch.complex128)
    one = torch.ones(4, dtype=torch.complex128)
    with validation_checks(False):
        # Invalid arithmetic stays visible to the training loop, without a
        # numerical floor converting it into an apparently valid metric.
        assert not torch.isfinite(diversity_penalty(zero, one)).item()
        with pytest.raises(ValueError, match="sequence length"):
            diversity_penalty(zero, one[:3])
        with validation_checks(True):
            with pytest.raises(ValueError, match="zero"):
                diversity_penalty(zero, one)
        assert not torch.isfinite(diversity_penalty(zero, one)).item()
    with pytest.raises(ValueError, match="zero"):
        diversity_penalty(zero, one)

    with pytest.raises(RuntimeError, match="intentional"):
        with validation_checks(False):
            raise RuntimeError("intentional")
    with pytest.raises(ValueError, match="zero"):
        diversity_penalty(zero, one)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device is unavailable")
def test_cuda_forward_and_backward_match_cpu():
    generator = torch.Generator().manual_seed(73)
    tx_data = torch.randn(2, 32, generator=generator, dtype=torch.complex64)
    rx_data = tx_data + 0.1 * torch.randn(2, 32, generator=generator, dtype=torch.complex64)
    noise_data = 0.05 * torch.randn(2, 32, generator=generator, dtype=torch.complex64)
    results = []
    for device in ("cpu", "cuda"):
        tx_raw = tx_data.to(device).detach().requires_grad_()
        rx_raw = rx_data.to(device).detach().requires_grad_()
        mask = system_mask(32, 32.0, [(7.0, 9.0)], device=device)
        with validation_checks(False):
            tx, rx = constrain_pair(tx_raw, rx_raw, mask)
            value = focusing_error(tx, rx, noise_data.to(device)).mean()
            value = value + expected_focusing_error(tx, rx, [0.0, 15.0, 30.0]).mean()
            value.backward()
        results.append((value.detach().cpu(), tx_raw.grad.cpu(), rx_raw.grad.cpu()))
    for actual, expected in zip(results[1], results[0]):
        torch.testing.assert_close(actual, expected, rtol=1e-3, atol=2e-5)


def test_small_complex_gradchecks():
    generator = torch.Generator().manual_seed(19)
    tx = torch.randn(1, 5, generator=generator, dtype=torch.complex128, requires_grad=True)
    rx = (tx.detach() + 0.2 * torch.randn(1, 5, generator=generator, dtype=torch.complex128)).requires_grad_()
    noise = 0.1 * torch.randn(1, 5, generator=generator, dtype=torch.complex128)
    mask = system_mask(5, 5, [(1.5, 2.5)], dtype=torch.bool)
    options = {"eps": 1e-6, "atol": 2e-5, "rtol": 2e-4}
    assert torch.autograd.gradcheck(lambda a, b: constrain_pair(a, b, mask), (tx, rx), **options)
    assert torch.autograd.gradcheck(lambda a, b: focusing_error(a, b, noise), (tx, rx), **options)
    assert torch.autograd.gradcheck(lambda a: doppler_similarity(a, [-0.3, 0.3], 5), (tx,), **options)
    for mode in ("symmetric", "legacy_first", "paper_second"):
        assert torch.autograd.gradcheck(lambda a, b: diversity_penalty(a, b, mode), (tx, rx), **options)
