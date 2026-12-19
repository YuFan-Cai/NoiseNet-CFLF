"""Differentiable waveform physics for the NoiseNet revision.

Sequences use their final dimension for time; leading dimensions are batch
dimensions.  Complex64 and complex128 are retained throughout.  No function
sets a global device, changes a random seed, or silently changes a metric by
clamping its denominator.

The system mask uses the *unshifted* ordering of ``torch.fft.fftfreq``.  Peak
normalisation is performed after band projection.  Receive responses represent
``g`` in the paper, so the filtering kernel is ``conj(flip(g))``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from contextlib import contextmanager
from contextvars import ContextVar

import torch
from torch import Tensor


# A relative inner product at or below this multiple of machine epsilon is
# numerically singular for the peak-normalised focusing metric.  The caller
# must handle a singular pair explicitly (e.g. by a separately named alignment
# penalty during training), rather than treating a clamped value as the metric.
E0_RELATIVE_EPS_MULTIPLIER = 16.0

_SIGNAL_DTYPES = (torch.float32, torch.float64, torch.complex64, torch.complex128)
_VALIDATION_CHECKS: ContextVar[bool] = ContextVar("physics_validation_checks", default=True)


@contextmanager
def validation_checks(enabled: bool = True):
    """Temporarily enable or disable numerical validity checks.

    Public calls validate by default.  A training loop can use
    ``with validation_checks(False):`` after validating its configuration and
    masks, and check loss/gradients for finiteness itself.  This avoids the CUDA
    host synchronisations required by finite-value, binary-mask, positive-energy
    and near-zero-E0 checks.  Shape, dtype, device and Python scalar checks remain
    active.  Disabling validation does not clamp denominators or replace invalid
    results: invalid arithmetic remains nonfinite and must be caught by the
    caller.  Nested contexts and exceptions restore the previous setting.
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

    Each closed interval ``(low, high)`` excludes frequencies whose absolute
    value is in that interval.  Bounds must lie in ``[0, fs_hz / 2]``; invalid
    bands raise instead of silently producing an ineffective constraint.
    ``dtype`` may be bool, float32, or float64.
    """
    if isinstance(length, bool) or not isinstance(length, int) or length < 1:
        raise ValueError("length must be a positive integer")
    fs_hz = _positive_scalar(fs_hz, "fs_hz")
    if dtype not in (torch.bool, torch.float32, torch.float64):
        raise TypeError("mask dtype must be bool, float32, or float64")
    # Double precision avoids moving a band boundary through a bin because of
    # a float32 frequency-grid rounding error.  The returned dtype is explicit.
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
    """Apply a binary orthogonal spectral projection to the final dimension.

    The mask must already be in native FFT order.  An all-zero result is valid
    here; functions that normalise a waveform reject zero-energy results.
    """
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
    """Project, then normalise the final transmit and receive sequences.

    The transmit sequence has peak magnitude ``amplitude_limit`` (up to
    floating-point roundoff); a single scalar per waveform preserves its
    stopbands.  The receive sequence has unit L2 norm.  By default both branches
    use the same system projection.  Zero-energy branches raise ``ValueError``.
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
    """Return the complete linear convolution with ``conj(flip(rx))``.

    The response length is ``2 * L - 1`` and the zero-delay sample is ``L - 1``.
    Batch dimensions are broadcast as in ordinary torch arithmetic.
    """
    _pair(tx, rx)
    n_fft = 2 * tx.shape[-1] - 1
    tx_fft = torch.fft.fft(tx, n=n_fft, dim=-1)
    rx_fft = torch.fft.fft(rx.conj().flip(-1), n=n_fft, dim=-1)
    return torch.fft.ifft(tx_fft * rx_fft, n=n_fft, dim=-1)


def focusing_error(tx: Tensor, rx: Tensor, noise: Tensor | None = None) -> Tensor:
    """Return the paper's L1 error of normalised detected power per pair.

    Noise is added to the already constrained transmit sequence, before receive
    convolution.  Normalisation always uses the *noise-free target* inner
    product, not the largest noisy sample.  The receive sequence is assumed to
    include the selected receive-chain constraint.

    Zero-energy signals and numerically singular target inner products raise
    ``ValueError``.  Singularity means ``abs(E0)/(||tx||*||rx||) <= 16*eps``
    for the real component dtype.  No denominator is silently clamped.
    """
    _pair(tx, rx)
    e0 = (tx * rx.conj()).sum(dim=-1)
    if _VALIDATION_CHECKS.get():
        tx_energy = _positive_energy(tx, "tx")
        rx_energy = _positive_energy(rx, "rx")
        relative_e0 = e0.abs() / (tx_energy.sqrt() * rx_energy.sqrt())
        threshold = E0_RELATIVE_EPS_MULTIPLIER * torch.finfo(tx.real.dtype).eps
        if bool((relative_e0 <= threshold).any()) or not bool(torch.isfinite(relative_e0).all()):
            raise ValueError("target inner product E0 is zero or numerically singular")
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
        # The value at zero is its exact continuous limit.  Using one solely
        # in this unused branch prevents division by zero; positive inputs
        # are never floored or otherwise altered.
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
    """Exact ``E[abs(abs(1 + sqrt(a)*Z)**2 - 1)]`` for ``Z ~ CN(0,1)``.

    With ``a=variance_ratio``, the value is
    ``(a+2)*i0e(2/a) + 2*i1e(2/a)`` and its derivative is
    ``(1+2/a)*i0e(2/a)``.  Scaled Bessel functions prevent exponential overflow;
    a custom backward avoids cancellation for small positive ``a``.

    ``a`` must be a finite nonnegative float32/64 tensor.  The exact value at
    zero is zero; the right derivative is infinite.  Positive subnormal ratios
    are rejected with validation enabled, because reciprocal formation can
    overflow at that scale.  No positive variance is silently clamped.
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
    """Exact Gaussian expectation of equation (1), per pair and noise level.

    Output shape is the broadcast batch shape followed by the number of noise
    levels.  Assumptions match ``focusing_error``: an L-sample white proper
    complex Gaussian disturbance is added before the receive convolution, the
    complete ``2L-1`` linear response is evaluated, and every delay has unit
    weight.  This is not valid unchanged for coloured noise, another noise
    window, or custom delay weights.

    Let ``a = sigma**2 * ||rx||**2 / abs(E0)**2``, with
    ``sigma**2 = amplitude_limit**2 * 10**(-rho/10)``.  The expectation is the
    noise-free off-target power plus ``(L-1)*a + gaussian_peak_error(a)``.
    Only one noise-free convolution is needed for all noise levels.  This
    function does not average or sum levels or pairs; callers must preserve
    the intended objective weighting explicitly.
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
        relative_e0 = e0.abs() / (tx_energy.sqrt() * rx_energy.sqrt())
        threshold = E0_RELATIVE_EPS_MULTIPLIER * torch.finfo(tx.real.dtype).eps
        if bool((relative_e0 <= threshold).any()) or not bool(torch.isfinite(relative_e0).all()):
            raise ValueError("target inner product E0 is zero or numerically singular")
    response = linear_response(tx, rx)
    power = (response / e0.unsqueeze(-1)).abs().square()
    center = tx.shape[-1] - 1
    sidelobe_power = power[..., :center].sum(-1) + power[..., center + 1 :].sum(-1)
    noise_variance = amplitude_limit**2 * torch.pow(10.0, -rho / 10)
    ratio = (rx_energy / e0.abs().square()).unsqueeze(-1) * noise_variance
    return sidelobe_power.unsqueeze(-1) + center * ratio + gaussian_peak_error(ratio)


def doppler_similarity(tx: Tensor, frequencies_hz: Tensor, fs_hz: float) -> Tensor:
    """Evaluate equation (3) directly, with time origin at sample zero.

    Output shape is ``tx.shape[:-1] + (number_of_frequencies,)``.  This is the
    paper's energy-envelope surrogate, not the actual mismatched ambiguity
    response.  Frequencies may be supplied as a one-dimensional sequence.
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
    """Return normalised zero-delay correlation, with explicit legacy modes.

    ``symmetric``: ``|<a,b>|^2 / (Ea*Eb)``.
    ``legacy_first``: ``|<a,b>|^2 / Ea^2`` (legacy implementation).
    ``paper_second``: ``|<a,b>|^2 / Eb^2`` (submitted equation (5)).

    Energies are measured after any caller-selected system projection.  Zero
    energy raises; no epsilon changes the definition or conceals zero outputs.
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

    The value is ``|<tx,rx>|^2/(||tx||^2*||rx||^2)``.  The corresponding mismatch
    loss is ``-10*log10(efficiency)``; an orthogonal pair correctly has infinite
    loss rather than a hidden numerical floor.
    """
    return diversity_penalty(tx, rx, mode="symmetric")
