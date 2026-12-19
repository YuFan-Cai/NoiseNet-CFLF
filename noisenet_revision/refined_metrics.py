"""Common ideal fine-delay metrics; original N-input noise and fixed target.

This module never trains, renormalizes Tx, or substitutes a measured channel.
FFT guards are fixed by native length.  Dq is the raw power-delta sum on the
declared grid and must not be relabelled as the original discrete Omega.
"""
from __future__ import annotations
import os
for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_name, '2')
import numpy as np
from scipy.fft import fft, ifft
from scipy.signal import find_peaks
from .noise_expectation import center_error

GUARDS = {247: 4096, 2457: 32768, 600: 16384}
NOISE_LEVELS = np.arange(31, dtype=float)


def guard_length(n):
    return GUARDS.get(int(n), 1 << int(np.ceil(np.log2(max(64, 8 * int(n))))))


def _vectors(tx, rx):
    tx, rx = np.asarray(tx, dtype=np.complex128), np.asarray(rx, dtype=np.complex128)
    if tx.ndim != 1 or tx.shape != rx.shape or not len(tx):
        raise ValueError('Equal nonempty one-dimensional Tx/g required')
    if not np.isfinite(tx).all() or not np.isfinite(rx).all():
        raise ValueError('Nonfinite Tx/g')
    return tx, rx


def response_spectrum(tx, rx, m=None, reference=None):
    """Normalized native Fourier spectrum; native zero lag is array index0."""
    tx, rx = _vectors(tx, rx)
    m = guard_length(len(tx)) if m is None else int(m)
    if m < 2 * len(tx) - 1:
        raise ValueError('Guard must contain the full linear correlation')
    e0 = np.vdot(rx, tx) if reference is None else complex(reference)
    if not np.isfinite(e0) or abs(e0) == 0:
        raise ValueError('Nonzero finite prescribed reference required')
    return fft(tx, m, workers=2) * fft(rx, m, workers=2).conj() / e0


def interpolate_spectrum(spectrum, q=32):
    """Complex IFFT with SciPy-compatible even-M Nyquist splitting.

    Returns an unshifted complete protected period.  Integer-lag locations
    are response[::q], and negative lags occupy its tail.
    """
    spectrum = np.asarray(spectrum, dtype=np.complex128)
    if spectrum.ndim != 1 or not isinstance(q, int) or q < 1:
        raise ValueError('One spectrum and positive integer q required')
    m = len(spectrum)
    if q == 1:
        return ifft(spectrum, workers=2)
    expanded = np.zeros(m * q, dtype=np.complex128)
    if m % 2 == 0:
        half = m // 2
        expanded[:half] = spectrum[:half]
        expanded[half] = spectrum[half] / 2
        expanded[-half] = spectrum[half] / 2
        expanded[-half + 1:] = spectrum[half + 1:]
    else:
        positive = (m + 1) // 2
        expanded[:positive] = spectrum[:positive]
        expanded[-(m - positive):] = spectrum[positive:]
    return ifft(expanded, workers=2) * q


def fine_response(tx, rx, q=32, m=None, reference=None):
    return interpolate_spectrum(response_spectrum(tx, rx, m, reference), q)


def db10(value):
    return float(10 * np.log10(value)) if value > 0 else None


def shape_metrics(power, q, fs_hz, *, shifted=False, target_index=None):
    """Shape on the full protected grid; nearest minima, inclusive mainlobe.

    Power is already relative to the prescribed target reference.  Shape
    ratios use the actual peak; the focusing-score reference is not changed.
    """
    power = np.asarray(power, dtype=np.float64)
    if not shifted:
        power = np.fft.fftshift(power)
    power = power.copy()
    peak = int(np.argmax(power)); peak_power = float(power[peak])
    if not np.isfinite(power).all() or peak_power <= 0:
        raise ValueError('Finite positive response required')
    power[power < peak_power * 1e-28] = 0
    minima = find_peaks(-power)[0]
    lefts, rights = minima[minima < peak], minima[minima > peak]
    left = int(lefts[-1]) if len(lefts) else 0
    right = int(rights[0]) if len(rights) else len(power) - 1
    main = float(power[left:right + 1].sum())
    side = float(power[:left].sum() + power[right + 1:].sum())
    side_peak = max(float(power[:left].max()) if left else 0.,
                    float(power[right + 1:].max()) if right + 1 < len(power) else 0.)
    def crossing(direction):
        near = peak
        while 0 <= near + direction < len(power) and power[near + direction] >= peak_power / 2:
            near += direction
        far = near + direction
        if not 0 <= far < len(power):
            return None
        return near + direction * (peak_power / 2 - power[near]) / (power[far] - power[near])
    lc, rc = crossing(-1), crossing(1)
    width = None if lc is None or rc is None else float((rc - lc) / (q * fs_hz))
    center = len(power) // 2 if target_index is None else int(target_index)
    return {
        'pslr_linear': side_peak / peak_power, 'pslr_db': db10(side_peak / peak_power),
        'islr_linear': side / main, 'islr_db': db10(side / main),
        'mainlobe_width_3db_s': width, 'mainlobe_width_ns': None if width is None else width * 1e9,
        'peak_shift_samples': float((peak - center) / q),
        'peak_shift_s': float((peak - center) / (q * fs_hz)),
        'peak_power_relative': peak_power,
        'side_peak_relative_to_target_reference': side_peak,
        'mainlobe_bounds_relative_samples': [(left - center) / q, (right - center) / q],
        'main_energy_native_sample_intervals': main / q,
        'side_energy_native_sample_intervals': side / q,
    }


def focus_terms(tx, rx, *, q=32, m=None, amplitude_limit=2000., noise_db=NOISE_LEVELS,
                reference=None, spectrum=None):
    """Exact full-grid signal sum and noise expectation, using Parseval.

    Optional fixed reference permits the Doppler case b != 1.  The target is
    zero lag, never the argmax.  Arbitrary fractional target locations require
    a separate noise coefficient calculation and are intentionally not guessed.
    """
    tx, rx = _vectors(tx, rx)
    n = len(tx); m = guard_length(n) if m is None else int(m)
    e = np.vdot(rx, tx); e0 = e if reference is None else complex(reference)
    p0 = float(abs(e0) ** 2)
    if p0 <= 0:
        raise ValueError('Zero target reference')
    spec = response_spectrum(tx, rx, m, e0) if spectrum is None else np.asarray(spectrum)
    if spec.shape != (m,):
        raise ValueError('Spectrum shape mismatch')
    native_total = float(np.sum(abs(spec) ** 2) / m)
    correction = float(abs(spec[m // 2]) ** 2 / (2 * m)) if q > 1 and m % 2 == 0 else 0.
    total = float(q * (native_total - correction))
    b = 1. if reference is None else float(abs(e / e0) ** 2)
    off = max(0., total - b)
    clean = off + abs(b - 1)
    eg = float(np.vdot(rx, rx).real)
    gpi2 = float(abs(np.sum(rx * (-1.) ** np.arange(n))) ** 2)
    noise_correction = n * gpi2 / (2 * m) if q > 1 and m % 2 == 0 else 0.
    trace_coefficient = q * (n * eg - noise_correction) / p0
    levels = np.asarray(noise_db, dtype=float)
    variances = float(amplitude_limit) ** 2 * 10. ** (-levels / 10)
    a = variances * eg / p0
    trace = variances * trace_coefficient
    noisy = off + trace - a + center_error(a, b)
    return {
        'D32_noiseless' if q == 32 else 'Dq_noiseless': float(clean),
        'D32_noisy_mean' if q == 32 else 'Dq_noisy_mean': float(noisy.mean()),
        'noise_free_focusing_error_raw_sum': float(clean),
        'noisy_focusing_error_raw_sum_mean': float(noisy.mean()),
        'noise_by_level_raw_sum': noisy.tolist(),
        'noise_db': levels.tolist(), 'target_power_ratio': b,
        'target_reference_power': p0, 'target_noise_variance_ratio': a.tolist(),
        'fine_noise_trace_normalized': trace.tolist(),
        'normalized_signal_energy_native_grid': native_total,
        'normalized_signal_energy_fine_grid': total,
        'signal_nyquist_split_correction': correction,
        'native_noise_free_error': native_total - b + abs(b - 1),
        'reference_snr_db_at_rho0': db10(p0 / (float(amplitude_limit) ** 2 * eg)),
        'output_snr_db_at_rho0': db10(abs(e) ** 2 / (float(amplitude_limit) ** 2 * eg)),
    }


def evaluate_pair(tx, rx, fs_hz=245.6e6, amplitude_limit=2000., *, q=32, m=None,
                  noise_db=NOISE_LEVELS, reference=None, explicit_audit=False):
    tx, rx = _vectors(tx, rx)
    m = guard_length(len(tx)) if m is None else int(m)
    spec = response_spectrum(tx, rx, m, reference)
    response = interpolate_spectrum(spec, q)
    power = abs(response) ** 2
    focus = focus_terms(tx, rx, q=q, m=m, amplitude_limit=amplitude_limit,
                        noise_db=noise_db, reference=reference, spectrum=spec)
    shape = shape_metrics(power, q, fs_hz)
    if explicit_audit:
        base = ifft(spec)
        replay = float(np.max(abs(response[::q] - base)))
        b = focus['target_power_ratio']
        direct_score = float(power.sum() - power[0] + abs(power[0] - 1))
        assert replay < 1e-10
        assert np.isclose(power[0], b, rtol=1e-12, atol=1e-12)
        assert np.isclose(direct_score, focus['noise_free_focusing_error_raw_sum'], rtol=2e-12, atol=2e-10)
        focus['explicit_replay_max_abs_error'] = replay
        focus['explicit_Dq_abs_error'] = abs(direct_score - focus['noise_free_focusing_error_raw_sum'])
    energy = float(np.vdot(tx, tx).real)
    receive_energy = float(np.vdot(rx, rx).real)
    efficiency = float(abs(np.vdot(rx, tx)) ** 2 / (energy * receive_energy))
    return {'length': len(tx), 'q': q, 'fft_guard_length': m, 'fs_hz': float(fs_hz),
            'amplitude_limit': float(amplitude_limit), 'energy': energy,
            'receive_energy': receive_energy, 'Pavg': energy / (len(tx) * amplitude_limit ** 2),
            'mismatch_loss_db': -db10(efficiency) if efficiency > 0 else None,
            **focus, **shape}
