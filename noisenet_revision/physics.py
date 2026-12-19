"""Differentiable waveform and receiver operations for NoiseNet-CFLF.

The last axis holds time samples. Leading axes are batch dimensions.
Masks follow torch.fft.fftfreq order. The receiver template g corresponds
to the filter kernel conj(flip(g)).
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from contextlib import contextmanager
from contextvars import ContextVar

import torch
from torch import Tensor


# Treat |E0| / (||tx|| ||rx||) <= 16 machine epsilons as numerically singular.
E0_RELATIVE_EPS_MULTIPLIER = 16.0

_SIGNAL_DTYPES = (torch.float32, torch.float64, torch.complex64, torch.complex128)
_VALIDATION_CHECKS: ContextVar[bool] = ContextVar("physics_validation_checks", default=True)


@contextmanager
def validation_checks(enabled: bool = True):
    """Toggle numerical checks without changing shape, dtype or device checks.

    Training can disable these checks to avoid CUDA synchronizations when
    the caller checks the loss and gradients for finite values.
    """
    if not isinstance(enabled, bool):
        raise TypeError("enabled must be bool")
    token = _VALIDATION_CHECKS.set(enabled)
    try:
        yield
    finally:
        _VALIDATION_CHECKS.reset(token)


def _sequence(x: Tensor, name: str) -> None:
    if not isinstance(x, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if x.ndim < 1 or x.shape[-1] == 0:
        raise ValueError(f"{name} must have a nonempty time dimension")
    if x.dtype not in _SIGNAL_DTYPES:
        raise TypeError(f"{name} must use float32/64 or complex64/128")
    if _VALIDATION_CHECKS.get() and not bool(torch.isfinite(x).all()):
        raise ValueError(f"{name} contains nonfinite values")


def _pair(tx: Tensor, rx: Tensor) -> None:
    _sequence(tx, "tx")
    _sequence(rx, "rx")
    if tx.shape[-1] != rx.shape[-1]:
        raise ValueError("tx and rx must have the same sequence length")
    if tx.device != rx.device or tx.dtype != rx.dtype:
        raise ValueError("tx and rx must have the same dtype and device")
    try:
        torch.broadcast_shapes(tx.shape[:-1], rx.shape[:-1])
    except RuntimeError as exc:
        raise ValueError("tx and rx batch dimensions must be broadcastable") from exc


def _positive_energy(x: Tensor, name: str) -> Tensor:
    energy = x.abs().square().sum(dim=-1)
    if _VALIDATION_CHECKS.get() and (
        bool((energy <= 0).any()) or not bool(torch.isfinite(energy).all())
    ):
        raise ValueError(f"{name} has zero, underflowed, or nonfinite energy")
    return energy


def _check_alignment(e0: Tensor, tx_energy: Tensor, rx_energy: Tensor) -> None:
    """Check the shared zero-lag reference before normalizing by E0."""
    relative_e0 = e0.abs() / (tx_energy.sqrt() * rx_energy.sqrt())
    threshold = E0_RELATIVE_EPS_MULTIPLIER * torch.finfo(tx_energy.dtype).eps
    if bool((relative_e0 <= threshold).any()) or not bool(torch.isfinite(relative_e0).all()):
        raise ValueError("target inner product E0 is zero or numerically singular")


def _positive_scalar(value: float, name: str) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def system_mask(
    length: int,
    fs_hz: float,
    stopbands_hz: Iterable[tuple[float, float]],
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Return a binary mask in native FFT order.

    Each interval excludes bins with low <= abs(f) <= high, in Hz.
    Both limits must lie in [0, fs_hz / 2].
    """
    if isinstance(length, bool) or not isinstance(length, int) or length < 1:
        raise ValueError("length must be a positive integer")
    fs_hz = _positive_scalar(fs_hz, "fs_hz")
    if dtype not in (torch.bool, torch.float32, torch.float64):
        raise TypeError("mask dtype must be bool, float32, or float64")
    # Compute band edges in float64 to keep boundary bins stable.
    frequencies = torch.fft.fftfreq(
        length, d=1.0 / fs_hz, device=device, dtype=torch.float64
    ).abs()
    mask = torch.ones(length, device=device, dtype=torch.bool)
    for band in stopbands_hz:
        if len(band) != 2:
            raise ValueError("each stopband must contain a lower and upper bound")
        low, high = map(float, band)
        if not (math.isfinite(low) and math.isfinite(high)):
            raise ValueError("stopband bounds must be finite")
        if not 0 <= low <= high <= fs_hz / 2:
            raise ValueError("stopband bounds must satisfy 0 <= low <= high <= fs/2")
        mask = mask & ~((frequencies >= low) & (frequencies <= high))
    return mask.to(dtype=dtype)


def project_band(x: Tensor, mask: Tensor) -> Tensor:
    """Project the last axis onto the retained FFT bins."""
    _sequence(x, "x")
    if not isinstance(mask, Tensor) or mask.ndim != 1 or mask.shape[0] != x.shape[-1]:
        raise ValueError("mask must be a one-dimensional tensor matching the sequence")
    if mask.is_complex():
        raise ValueError("mask must contain finite real binary values")
    if _VALIDATION_CHECKS.get():
        if not bool(torch.isfinite(mask).all()):
            raise ValueError("mask must contain finite real binary values")
        if not bool(((mask == 0) | (mask == 1)).all()):
            raise ValueError("mask must be binary for an orthogonal band projection")
    mask = mask.to(device=x.device, dtype=x.real.dtype)
    return torch.fft.ifft(torch.fft.fft(x, dim=-1) * mask, dim=-1)


def constrain_pair(
    tx_raw: Tensor,
    rx_raw: Tensor,
    mask: Tensor,
    amplitude_limit: float = 1.0,
    receive_bandlimited: bool = True,
) -> tuple[Tensor, Tensor]:
    """Apply spectral projection and scaling as in Eq. (2).

    The transmitter has peak magnitude amplitude_limit and the receiver
    has unit L2 norm. By default both use the same spectral mask.
    """
    _pair(tx_raw, rx_raw)
    amplitude_limit = _positive_scalar(amplitude_limit, "amplitude_limit")
    tx = project_band(tx_raw, mask)
    rx = project_band(rx_raw, mask) if receive_bandlimited else rx_raw.to(dtype=tx.dtype)
    _positive_energy(tx, "projected tx")
    rx_energy = _positive_energy(rx, "projected rx")
    tx = tx / tx.abs().amax(dim=-1, keepdim=True) * amplitude_limit
    rx = rx / rx_energy.sqrt().unsqueeze(-1)
    return tx, rx


def linear_response(tx: Tensor, rx: Tensor) -> Tensor:
    """Compute the aperiodic correlation in Eq. (1) via FFT convolution.

    For N samples the response has length 2N - 1, with zero lag at N - 1.
    """
    _pair(tx, rx)
    n_fft = 2 * tx.shape[-1] - 1
    tx_fft = torch.fft.fft(tx, n=n_fft, dim=-1)
    rx_fft = torch.fft.fft(rx.conj().flip(-1), n=n_fft, dim=-1)
    return torch.fft.ifft(tx_fft * rx_fft, n=n_fft, dim=-1)


def focusing_error(tx: Tensor, rx: Tensor, noise: Tensor | None = None) -> Tensor:
    """Compute the focusing error in Eq. (4) for each waveform–receiver pair.

    Add receiver noise before filtering as in Eq. (3). Normalize by the
    noise-free target power at zero lag, even when the noisy peak shifts.
    """
    _pair(tx, rx)
    e0 = (tx * rx.conj()).sum(dim=-1)
    if _VALIDATION_CHECKS.get():
        tx_energy = _positive_energy(tx, "tx")
        rx_energy = _positive_energy(rx, "rx")
        _check_alignment(e0, tx_energy, rx_energy)
    if noise is not None:
        _sequence(noise, "noise")
        if noise.device != tx.device or noise.dtype != tx.dtype:
            raise ValueError("noise must have the same dtype and device as tx")
        if noise.shape[-1] != tx.shape[-1]:
            raise ValueError("noise must have the same sequence length as tx")
        try:
            torch.broadcast_shapes(tx.shape, noise.shape)
        except RuntimeError as exc:
            raise ValueError("noise must be broadcastable with tx") from exc
    received = tx if noise is None else tx + noise
    response = linear_response(received, rx)
    power = (response / e0.unsqueeze(-1)).abs().square()
    target = torch.zeros_like(power)
    target[..., tx.shape[-1] - 1] = 1
    return (power - target).abs().sum(dim=-1)


class _GaussianPeakError(torch.autograd.Function):
    @staticmethod
    def forward(ctx, variance_ratio: Tensor) -> Tensor:
        ctx.save_for_backward(variance_ratio)
        # Substitute a safe divisor at zero, then return the exact limit.
        safe_ratio = torch.where(variance_ratio == 0, torch.ones_like(variance_ratio), variance_ratio)
        argument = 2 / safe_ratio
        value = (safe_ratio + 2) * torch.special.i0e(argument) + 2 * torch.special.i1e(argument)
        return torch.where(variance_ratio == 0, torch.zeros_like(value), value)

    @staticmethod
    def backward(ctx, grad_output: Tensor) -> tuple[Tensor]:
        (variance_ratio,) = ctx.saved_tensors
        safe_ratio = torch.where(variance_ratio == 0, torch.ones_like(variance_ratio), variance_ratio)
        argument = 2 / safe_ratio
        # Algebraically simplified derivative avoids cancellation between
        # derivatives of two scaled Bessel terms when variance is small.
        derivative = (1 + argument) * torch.special.i0e(argument)
        derivative = torch.where(
            variance_ratio == 0, torch.full_like(derivative, float("inf")), derivative
        )
        return (grad_output * derivative,)


def gaussian_peak_error(variance_ratio: Tensor) -> Tensor:
    """Return the center term psi(a) in Eq. (6) for a = variance_ratio.

    The scaled Bessel functions give (a+2)*i0e(2/a) + 2*i1e(2/a).
    Its derivative (1+2/a)*i0e(2/a) avoids cancellation at small a.
    At zero the value is zero and the right derivative is infinite.
    Validation rejects subnormal positive inputs to avoid overflow in 2/a.
    """
    if not isinstance(variance_ratio, Tensor) or variance_ratio.dtype not in (torch.float32, torch.float64):
        raise TypeError("variance_ratio must be a float32/64 tensor")
    if _VALIDATION_CHECKS.get():
        if not bool(torch.isfinite(variance_ratio).all()) or bool((variance_ratio < 0).any()):
            raise ValueError("variance_ratio must be finite and nonnegative")
        tiny = torch.finfo(variance_ratio.dtype).tiny
        if bool(((variance_ratio > 0) & (variance_ratio < tiny)).any()):
            raise ValueError("variance_ratio is subnormal; use a higher precision or a supported noise range")
    return _GaussianPeakError.apply(variance_ratio)


def expected_focusing_error(
    tx: Tensor,
    rx: Tensor,
    reference_noise_db: Tensor,
    amplitude_limit: float = 1.0,
) -> Tensor:
    """Evaluate Eq. (6) for every pair and reference noise level.

    For N white complex Gaussian noise samples, the expected error is
    the noise-free sidelobe power plus (N-1)*a + gaussian_peak_error(a),
    where a = sigma**2 * ||rx||**2 / abs(E0)**2. One correlation serves
    all levels. The last output axis indexes the reference noise levels.
    """
    _pair(tx, rx)
    amplitude_limit = _positive_scalar(amplitude_limit, "amplitude_limit")
    rho = torch.as_tensor(reference_noise_db, dtype=tx.real.dtype, device=tx.device)
    if rho.ndim != 1 or rho.numel() == 0:
        raise ValueError("reference_noise_db must be a nonempty one-dimensional sequence")
    if _VALIDATION_CHECKS.get() and not bool(torch.isfinite(rho).all()):
        raise ValueError("reference_noise_db must be finite")
    rx_energy = _positive_energy(rx, "rx")
    e0 = (tx * rx.conj()).sum(dim=-1)
    if _VALIDATION_CHECKS.get():
        tx_energy = _positive_energy(tx, "tx")
        _check_alignment(e0, tx_energy, rx_energy)
    response = linear_response(tx, rx)
    power = (response / e0.unsqueeze(-1)).abs().square()
    center = tx.shape[-1] - 1
    sidelobe_power = power[..., :center].sum(-1) + power[..., center + 1 :].sum(-1)
    noise_variance = amplitude_limit**2 * torch.pow(10.0, -rho / 10)
    ratio = (rx_energy / e0.abs().square()).unsqueeze(-1) * noise_variance
    return sidelobe_power.unsqueeze(-1) + center * ratio + gaussian_peak_error(ratio)


def doppler_similarity(tx: Tensor, frequencies_hz: Tensor, fs_hz: float) -> Tensor:
    """Compute the transmit waveform similarity S(f) in Eq. (7).

    The final axis indexes Doppler frequencies. Time starts at sample zero.
    For the paired receiver's power loss, see target_doppler in scripts/evaluate_pairs.py.
    """
    _sequence(tx, "tx")
    fs_hz = _positive_scalar(fs_hz, "fs_hz")
    energy = _positive_energy(tx, "tx")
    frequencies = torch.as_tensor(frequencies_hz, dtype=tx.real.dtype, device=tx.device)
    if frequencies.ndim != 1:
        raise ValueError("frequencies_hz must be a finite one-dimensional sequence")
    if _VALIDATION_CHECKS.get() and not bool(torch.isfinite(frequencies).all()):
        raise ValueError("frequencies_hz must be a finite one-dimensional sequence")
    time_samples = torch.arange(tx.shape[-1], dtype=tx.real.dtype, device=tx.device)
    cosine = torch.cos((2 * math.pi / fs_hz) * frequencies[:, None] * time_samples)
    return (tx.abs().square() @ cosine.transpose(-1, -2)) / energy.unsqueeze(-1)


def diversity_penalty(tx_a: Tensor, tx_b: Tensor, mode: str = "symmetric") -> Tensor:
    """Compute the squared zero-lag inner product with the selected normalization.

    For energies Ea and Eb, the denominator is Ea**2 for legacy_first
    (Eq. (10), used by SM and VM), Ea*Eb for symmetric, and Eb**2 for
    paper_second. The mode names are retained for saved configurations.
    """
    _pair(tx_a, tx_b)
    if mode not in ("symmetric", "legacy_first", "paper_second"):
        raise ValueError("mode must be symmetric, legacy_first, or paper_second")
    energy_a = _positive_energy(tx_a, "tx_a")
    energy_b = _positive_energy(tx_b, "tx_b")
    a_unit = tx_a / energy_a.sqrt().unsqueeze(-1)
    b_unit = tx_b / energy_b.sqrt().unsqueeze(-1)
    coherence = (a_unit * b_unit.conj()).sum(dim=-1).abs().square()
    if mode == "legacy_first":
        return coherence * (energy_b / energy_a)
    if mode == "paper_second":
        return coherence * (energy_a / energy_b)
    return coherence


def mismatch_efficiency(tx: Tensor, rx: Tensor) -> Tensor:
    """Return SNR efficiency relative to matched filtering in white noise.

    The value is ``|<tx,rx>|^2/(||tx||^2*||rx||^2)``.  The mismatch
    loss is ``-10*log10(efficiency)`` and is infinite for an orthogonal pair.
    """
    return diversity_penalty(tx, rx, mode="symmetric")
