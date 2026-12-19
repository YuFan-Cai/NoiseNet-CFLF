"""Auditable waveform references and a phase-only ISL optimizer.

All generators return one-dimensional complex128 arrays with unit peak amplitude.
They do not apply a system-band projection.  The caller must apply the same final
band/peak constraint operator and evaluation protocol to every compared method.

``optimize_isl`` is an L-BFGS-B implementation of normalized, two-sided,
aperiodic integrated sidelobe level for a unit-modulus sequence.  It is not FCGA,
LMGA, an implementation of either cited paper, or a same-CFLF architecture
control.  Applying a band projection afterwards does not turn it into a
band-constrained optimizer.
"""

from __future__ import annotations

from numbers import Integral
from typing import Any

import numpy as np


def _positive_integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _correlation_fft_length(length: int) -> int:
    """Smallest power of two that accommodates 2*length-1 linear lags."""
    return 1 << (2 * length - 2).bit_length()


def p4(length: int) -> np.ndarray:
    """Return the P4 code exp(j * (pi*n**2/N - pi*n)), n=0,...,N-1."""
    length = _positive_integer(length, "length")
    indices = np.arange(length, dtype=np.float64)
    return np.exp(1j * (np.pi * indices**2 / length - np.pi * indices))


def lfm(length: int, bandwidth_fraction: float = 1.0) -> np.ndarray:
    """Return a centered, unit-modulus discrete linear-frequency chirp.

    ``bandwidth_fraction`` is B/fs, not an inferred physical bandwidth.  The
    phase is pi*(B/fs)*n_centered**2/(N-1), so the derivative of the phase sweeps
    from -B/2 to B/2 over N-1 sample intervals.  The default B/fs=1 matches the
    legacy LFM reference with T=(N-1)/fs and both pulse endpoints sampled.
    """
    length = _positive_integer(length, "length")
    bandwidth_fraction = float(bandwidth_fraction)
    if not np.isfinite(bandwidth_fraction) or not 0 < bandwidth_fraction <= 1:
        raise ValueError("bandwidth_fraction must be finite and in (0, 1]")
    if length == 1:
        return np.ones(1, dtype=np.complex128)
    centered = np.arange(length, dtype=np.float64) - (length - 1) / 2
    return np.exp(1j * np.pi * bandwidth_fraction * centered**2 / (length - 1))


def gaussian(length: int, seed: int | None) -> np.ndarray:
    """Return a peak-normalized complex Gaussian sequence from a local RNG.

    This is a waveform reference, not receiver-noise generation: peak
    normalization changes the sample distribution and the sequence energy.
    """
    length = _positive_integer(length, "length")
    rng = np.random.default_rng(seed)
    values = rng.standard_normal(length) + 1j * rng.standard_normal(length)
    return np.asarray(values / np.max(np.abs(values)), dtype=np.complex128)


def normalized_isl(tx: np.ndarray) -> float:
    """Return sum_{k != 0}|r[k]|**2 / r[0]**2 for linear autocorrelation.

    This accepts general finite nonzero waveforms, including variable amplitude
    references, and is invariant to a nonzero uniform amplitude scale.
    """
    tx = np.asarray(tx, dtype=np.complex128)
    if tx.ndim != 1 or tx.size == 0 or not np.all(np.isfinite(tx)):
        raise ValueError("tx must be a nonempty finite one-dimensional waveform")
    peak = float(np.max(np.abs(tx)))
    if peak == 0:
        raise ValueError("tx must have nonzero energy")
    # Avoid overflow from an irrelevant uniform waveform scale.
    tx = tx / peak
    spectrum = np.fft.fft(tx, _correlation_fft_length(tx.size))
    correlation = np.fft.ifft(np.abs(spectrum) ** 2)
    energy = float(np.vdot(tx, tx).real)
    return float(2 * np.sum(np.abs(correlation[1 : tx.size]) ** 2) / energy**2)


def _phase_isl_value_gradient(phases: np.ndarray) -> tuple[float, np.ndarray]:
    """ISL and its exact phase gradient, evaluated with zero-padded FFTs.

    With x=exp(j*phi), F=FFT(x), and h=IFFT(|F|**2*F),
    d(ISL)/d(phi) = 4/N**2 * imag(conj(x)*h[:N]).  The zero-lag energy is
    constant on this unit-modulus parameterization.  Padding to at least 2N-1
    is essential to obtain aperiodic rather than circular correlation.
    """
    phases = np.asarray(phases, dtype=np.float64)
    if phases.ndim != 1 or phases.size == 0 or not np.all(np.isfinite(phases)):
        raise ValueError("phases must be a nonempty finite one-dimensional array")
    length = phases.size
    tx = np.exp(1j * phases)
    spectrum = np.fft.fft(tx, _correlation_fft_length(length))
    power = np.abs(spectrum) ** 2
    correlation = np.fft.ifft(power)
    objective = float(2 * np.sum(np.abs(correlation[1:length]) ** 2) / length**2)
    convolution = np.fft.ifft(power * spectrum)[:length]
    gradient = 4 / length**2 * np.imag(np.conj(tx) * convolution)
    return objective, gradient


def optimize_isl(
    length: int,
    seed: int | None,
    max_iterations: int,
    initial: np.ndarray | None = None,
) -> dict[str, Any]:
    """Minimize unit-modulus aperiodic ISL with analytic-gradient L-BFGS-B.

    ``initial`` supplies phases only: any nonzero input amplitudes are discarded
    deliberately.  Otherwise phases are uniform on [-pi, pi), using ``seed``.
    No Doppler, diversity, receiver-noise, spectral-mask, or mismatched-receive
    objective is present.  ``success=False`` may simply mean that the explicit
    iteration budget was reached; the status message is returned unchanged.
    """
    # Keep waveform generation and metrics usable without importing an optimizer.
    from scipy.optimize import minimize

    length = _positive_integer(length, "length")
    max_iterations = _positive_integer(max_iterations, "max_iterations")
    if initial is None:
        phases = np.random.default_rng(seed).uniform(-np.pi, np.pi, length)
    else:
        initial = np.asarray(initial, dtype=np.complex128)
        if initial.shape != (length,) or not np.all(np.isfinite(initial)):
            raise ValueError("initial must be finite and have shape (length,)")
        if np.any(np.abs(initial) == 0):
            raise ValueError("initial must have nonzero amplitude at every sample")
        phases = np.angle(initial)

    initial_objective, _ = _phase_isl_value_gradient(phases)
    result = minimize(
        _phase_isl_value_gradient,
        phases,
        method="L-BFGS-B",
        jac=True,
        options={
            "maxiter": max_iterations,
            "gtol": 1e-8,
            "ftol": 1e-12,
            "maxls": 30,
        },
    )
    tx = np.exp(1j * np.asarray(result.x, dtype=np.float64))
    return {
        "tx": tx,
        "iterations": int(result.nit),
        "success": bool(result.success),
        "objective": normalized_isl(tx),
        "initial_objective": initial_objective,
        "evaluations": int(result.nfev),
        "message": str(result.message),
        "method": "phase_isl_lbfgsb",
        "seed": seed,
    }
