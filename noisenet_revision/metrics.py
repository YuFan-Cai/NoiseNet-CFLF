"""Radar evaluation of final waveform/filter pairs, without implicit rescaling.

The receive operation is linear convolution with ``conj(rx[::-1])``. Noise is
independent proper complex Gaussian noise on the N received input samples,
with E|n|^2 = amplitude_limit**2 * 10**(-reference_noise_db/10).
All focusing scores use the *noise-free target-delay* response as reference.
Returned objects contain only JSON values. At a zero linear ratio, a dB
value of None denotes minus infinity (plus infinity for attenuation).
"""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np
from scipy.fft import fft, ifft, next_fast_len
from scipy.signal import fftconvolve, find_peaks
from scipy.special import i0e, i1e


def _vector(value, name):
    arr = np.asarray(value, dtype=np.complex128)
    if arr.ndim != 1 or not arr.size:
        raise ValueError(f"{name} must be a nonempty one-dimensional sequence")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains nonfinite samples")
    if not np.any(np.abs(arr) > 0):
        raise ValueError(f"{name} must have nonzero energy")
    return arr


def _db10(value):
    return float(10.0 * np.log10(value)) if value > 0 else None


def _pair(tx, rx):
    tx, rx = _vector(tx, "tx"), _vector(rx, "rx")
    if tx.shape != rx.shape:
        raise ValueError("tx and rx must have the same length")
    target = complex(np.vdot(rx, tx))
    energy_tx = float(np.vdot(tx, tx).real)
    energy_rx = float(np.vdot(rx, rx).real)
    target_power = float(abs(target) ** 2)
    if not np.isfinite([energy_tx, energy_rx, target_power]).all() or target_power <= 0:
        raise ValueError("energies and nonzero target power must be representable as finite float64 values")
    return tx, rx, target_power


def _response(tx, rx):
    return fftconvolve(tx, np.conj(rx[::-1]), mode="full")


def _mainlobe_bounds(power, peak):
    """Nearest local minima on each side; otherwise use the support edges."""
    minima = find_peaks(-power)[0]
    left = minima[minima < peak]
    right = minima[minima > peak]
    return int(left[-1]) if left.size else 0, int(right[0]) if right.size else len(power) - 1


def _half_power_width(power, peak, fs_hz):
    """Interpolate the first half-power crossings around the actual peak."""
    half = 0.5 * power[peak]
    left, right = peak, peak
    while left > 0 and power[left] > half:
        left -= 1
    while right < len(power) - 1 and power[right] > half:
        right += 1
    if power[left] > half or power[right] > half or left == right:
        return None
    lden = power[left + 1] - power[left]
    rden = power[right - 1] - power[right]
    lc = left + (half - power[left]) / lden if lden else float(left)
    rc = right - (half - power[right]) / rden if rden else float(right)
    return float((rc - lc) / fs_hz)


def _shape_metrics(power, target_index, fs_hz, reference_power):
    # FFT roundoff must not manufacture numerical sidelobes around exact zeros.
    power = np.asarray(power, dtype=float).copy()
    power[power < np.max(power) * 1e-28] = 0.0
    peak = int(np.argmax(power))
    left, right = _mainlobe_bounds(power, peak)
    main_energy = float(np.sum(power[left:right + 1]))
    side = np.concatenate((power[:left], power[right + 1:]))
    side_peak = float(np.max(side)) if side.size else 0.0
    side_energy = float(np.sum(side))
    peak_power = float(power[peak])
    pslr = side_peak / peak_power if peak_power else 0.0
    islr = side_energy / main_energy if main_energy else 0.0
    return {
        "target_index": int(target_index), "peak_index": peak,
        "peak_shift_samples": int(peak - target_index),
        "peak_shift_s": float((peak - target_index) / fs_hz),
        "target_power_relative": float(power[target_index] / reference_power),
        "peak_power_relative": float(peak_power / reference_power),
        "mainlobe_bounds_samples": [left, right],
        "mainlobe_width_3db_s": _half_power_width(power, peak, fs_hz),
        "pslr_linear": float(pslr), "pslr_db": _db10(pslr),
        "islr_linear": float(islr), "islr_db": _db10(islr),
        "side_peak_relative_to_target_reference": float(side_peak / reference_power),
    }


def _center_absolute_error(noise_to_target_power):
    """E abs(|1+z|^2-1), z~CN(0,a), in stable closed form.

    For Y=(a/2) chi2_2(2/a), E[Y 1(Y<1)] = a F_4(2/a;2/a)
    + F_6(2/a;2/a). Combining this truncated moment with the noncentral-chi2
    recurrences gives (a+2)*i0e(2/a) + 2*i1e(2/a), without CDF subtraction.
    Its derivative is (1+2/a)*i0e(2/a), useful for differentiable training.
    """
    a = float(noise_to_target_power)
    if a == 0:
        return 0.0
    if a < np.finfo(float).tiny * 4:
        return float(2.0 * math.sqrt(a / math.pi))
    arg = 2.0 / a
    return float((a + 2.0) * i0e(arg) + 2.0 * i1e(arg))


def _mc_focusing(tx, rx, target_power, sigma2, trials, seed):
    n = len(tx)
    fft_len = next_fast_len(2 * n - 1)
    # Bound working arrays to a few MiB, irrespective of the trial count.
    chunk = max(1, min(128, 4_000_000 // (16 * fft_len * 4)))
    receiver_spectrum = fft(np.conj(rx[::-1]), fft_len)
    rng = np.random.default_rng(seed)
    count, mean, m2 = 0, 0.0, 0.0
    while count < trials:
        batch = min(chunk, trials - count)
        normal = rng.standard_normal((batch, n, 2))
        received = tx[None, :] + math.sqrt(sigma2 / 2.0) * (normal[:, :, 0] + 1j * normal[:, :, 1])
        response = ifft(fft(received, fft_len, axis=1) * receiver_spectrum, axis=1)[:, :2 * n - 1]
        power = np.abs(response) ** 2 / target_power
        center = power[:, n - 1]
        scores = np.sum(power, axis=1) - center + np.abs(center - 1.0)
        batch_mean = float(np.mean(scores))
        batch_m2 = float(np.sum((scores - batch_mean) ** 2))
        delta = batch_mean - mean
        total = count + batch
        m2 += batch_m2 + delta * delta * count * batch / total
        mean += delta * batch / total
        count = total
    se = math.sqrt(max(0.0, m2) / (count - 1) / count) if count > 1 else None
    return {"trials": int(count), "mean": float(mean), "standard_error": se}


def evaluate_pair(tx, rx, fs_hz: float, amplitude_limit: float = 1.0,
                  reference_noise_db: Iterable[float] = range(31),
                  mc_trials: int = 0, seed: int = 0, doppler_hz=None) -> dict:
    """Evaluate an already-constrained waveform and its effective receive vector.

    Positive Doppler multiplies tx[n] by exp(+2j*pi*f*n/fs). PSLR is the
    largest sidelobe power / actual peak power; ISLR is sidelobe energy /
    mainlobe energy. The mainlobe spans the nearest local minima around the
    actual peak, falling back to support edges. Target delay is always N-1.
    No normalization, clipping, projection, or quantization is applied to tx/rx.
    """
    tx, rx, target_power = _pair(tx, rx)
    if not np.isfinite(fs_hz) or fs_hz <= 0:
        raise ValueError("fs_hz must be finite and positive")
    if not np.isfinite(amplitude_limit) or amplitude_limit <= 0:
        raise ValueError("amplitude_limit must be finite and positive")
    if not isinstance(mc_trials, (int, np.integer)) or mc_trials < 0:
        raise ValueError("mc_trials must be a nonnegative integer")
    noise_levels = [float(r) for r in reference_noise_db]
    if not np.isfinite(noise_levels).all():
        raise ValueError("reference noise levels must be finite")
    energy = float(np.vdot(tx, tx).real)
    rx_energy = float(np.vdot(rx, rx).real)
    peak = float(np.max(np.abs(tx)))
    n = len(tx)
    power = np.abs(_response(tx, rx)) ** 2
    reference = np.zeros(2 * n - 1)
    reference[n - 1] = 1.0
    omega0 = float(np.sum(np.abs(power / target_power - reference)))
    mismatch_ratio = min(1.0, target_power / (energy * rx_energy))
    mismatch_loss = float(-10.0 * np.log10(mismatch_ratio))
    metrics = _shape_metrics(power, n - 1, fs_hz, target_power)
    result = {
        "length": n, "fs_hz": float(fs_hz), "amplitude_limit": float(amplitude_limit),
        "peak_amplitude": peak, "peak_ratio": peak / float(amplitude_limit),
        "energy": energy, "receive_energy": rx_energy,
        "Pavg": energy / (n * amplitude_limit ** 2),
        "target_response_power": target_power,
        "mc_trials": int(mc_trials), "seed": int(seed),
        "noise_free_focusing_error": omega0,
        "mismatch_loss_db": mismatch_loss,
        **metrics,
        "definitions": {
            "focusing_error": "sum_k abs(|r[k]|^2/|<rx,tx>|^2-delta[k-(N-1)])",
            "noise": "CN(0, amplitude_limit^2*10^(-reference_noise_db/10)) independently on N input samples",
            "output_snr": "desired power at fixed target delay divided by noise power at that delay",
            "mismatch_loss": "SNR loss relative to a matched receiver for the same tx and white input noise",
            "pslr": "largest sidelobe power divided by actual main peak power",
            "islr": "sum sidelobe power divided by sum mainlobe power",
            "mainlobe": "inclusive nearest local minima on both sides of actual peak; support edge if no minimum",
            "width": "linearly interpolated half-power crossings around actual peak; null if not bracketed",
            "db_null": "minus infinity for zero linear gain, plus infinity for zero-gain attenuation; width null means unbracketed",
            "mc": "same seed and standard-normal samples at each noise level and across equally sized pairs",
        },
        "noise": [], "doppler": [],
    }
    # The noise-free central normalized power is exactly one analytically.
    sidelobe_error = float((np.sum(power[:n - 1]) + np.sum(power[n:])) / target_power)
    for rho in noise_levels:
        sigma2 = float(amplitude_limit ** 2 * 10.0 ** (-rho / 10.0))
        if not np.isfinite(sigma2) or sigma2 <= 0:
            raise ValueError("reference noise level produces nonrepresentable noise power")
        a = sigma2 * rx_energy / target_power
        expected = sidelobe_error + (n - 1) * a + _center_absolute_error(a)
        row = {
            "reference_noise_db": rho, "noise_variance": sigma2,
            "effective_input_snr_db": float(10 * np.log10(energy / (n * sigma2))),
            "output_snr_db": float(10 * np.log10(target_power / (sigma2 * rx_energy))),
            "mismatch_loss_db": mismatch_loss,
            "analytic_focusing_error": float(expected),
        }
        if mc_trials:
            row["monte_carlo"] = _mc_focusing(tx, rx, target_power, sigma2, int(mc_trials), int(seed))
        result["noise"].append(row)
    result["output_snr_db"] = [row["output_snr_db"] for row in result["noise"]]
    if doppler_hz is not None:
        t = np.arange(n) / fs_hz
        for f in doppler_hz:
            f = float(f)
            if not np.isfinite(f):
                raise ValueError("Doppler frequencies must be finite")
            shifted = tx * np.exp(2j * np.pi * f * t)
            dp = np.abs(_response(shifted, rx)) ** 2
            row = _shape_metrics(dp, n - 1, fs_hz, target_power)
            ratio = float(dp[n - 1] / target_power)
            # A positive attenuation means loss; a negative value means gain.
            row.update({"doppler_hz": f, "target_power_ratio": ratio,
                        "target_attenuation_db": -_db10(ratio) if ratio > 0 else None})
            result["doppler"].append(row)
    return result


def diversity_metrics(tx_bank, rx_bank, max_pairs: int = 1000, seed: int = 0) -> dict:
    """Ordered pair statistics, excluding self-pairs.

    Pair (i,j) means interfering transmit waveform j into the receiver for i.
    Correlation is squared magnitude divided by the two transmit energies.
    Interference is max_delay |<shift(tx_j),rx_i>|^2 / |<tx_i,rx_i>|^2.
    """
    tx_bank = np.asarray(tx_bank, dtype=np.complex128)
    rx_bank = np.asarray(rx_bank, dtype=np.complex128)
    if tx_bank.ndim != 2 or tx_bank.shape != rx_bank.shape:
        raise ValueError("tx_bank and rx_bank must have equal [waveforms, samples] shapes")
    if len(tx_bank) < 2:
        raise ValueError("at least two waveform/filter pairs are required")
    if not isinstance(max_pairs, (int, np.integer)) or max_pairs < 1:
        raise ValueError("max_pairs must be a positive integer")
    m, n = tx_bank.shape
    target_powers, energies = [], []
    for tx, rx in zip(tx_bank, rx_bank):
        _, _, target = _pair(tx, rx)
        target_powers.append(target)
        energies.append(float(np.vdot(tx, tx).real))
    total = m * (m - 1)
    count = min(total, int(max_pairs))
    rng = np.random.default_rng(seed)
    indices = np.arange(total) if count == total else rng.choice(total, size=count, replace=False)
    pairs = []
    for flat in indices:
        i, offset = divmod(int(flat), m - 1)
        j = offset if offset < i else offset + 1
        denominator = energies[i] * energies[j]
        corr = np.abs(_response(tx_bank[j], tx_bank[i])) ** 2 / denominator
        zero = float(abs(np.vdot(tx_bank[i], tx_bank[j])) ** 2 / denominator)
        cross = np.abs(_response(tx_bank[j], rx_bank[i])) ** 2 / target_powers[i]
        pairs.append({
            "receiver_index": i, "interferer_index": j,
            "zero_delay_coherence": zero,
            "max_delay_normalized_correlation": float(np.max(corr)),
            "max_correlation_delay_samples": int(np.argmax(corr) - (n - 1)),
            "received_interference_peak_ratio": float(np.max(cross)),
            "received_interference_peak_delay_samples": int(np.argmax(cross) - (n - 1)),
        })
    summaries = {}
    for key in ("zero_delay_coherence", "max_delay_normalized_correlation", "received_interference_peak_ratio"):
        values = np.asarray([p[key] for p in pairs])
        summaries[key] = {"mean": float(np.mean(values)), "median": float(np.median(values)),
                          "p95": float(np.quantile(values, 0.95)), "max": float(np.max(values))}
    return {
        "waveform_count": m, "total_ordered_pairs": total, "evaluated_pairs": count,
        "sampled": count < total, "seed": int(seed),
        "coherence_threshold": 0.01,
        "zero_delay_exceedance_fraction": float(np.mean([p["zero_delay_coherence"] > 0.01 for p in pairs])),
        "definitions": {"pair_direction": "transmit j interferes with receiver i; i != j",
                        "sampling": "uniform ordered pairs without replacement when capped",
                        "normalization": "correlation uses transmit energy product; received interference uses desired target power"},
        "summary": summaries, "pairs": pairs,
    }


def robustness_metrics(tx, rx, fs_hz: float, amplitude_limit: float = 1.0,
                       amplitude_ripple_db=(0.0, 0.5, 1.0),
                       phase_ripple_deg=(0.0, 5.0, 15.0), reference_noise_db=(0.0, 15.0, 30.0)) -> dict:
    """Deterministic input-chain frequency-ripple stress test, fixed receiver.

    Each case changes only one factor. The N-point periodic frequency response
    is H=10**(a*cos(2*pi*f/fs)/20)*exp(j*p*sin(2*pi*f/fs)). This tests a simple
    effective channel mismatch, not a calibrated RF model or finite FIR filter.
    Noise is injected after this response and rx is held fixed; no rescaling.
    """
    tx, rx, _ = _pair(tx, rx)
    if not np.isfinite(fs_hz) or fs_hz <= 0:
        raise ValueError("fs_hz must be finite and positive")
    levels = tuple(reference_noise_db)
    bins = np.fft.fftfreq(len(tx))
    cases = [("amplitude_ripple", float(a), 0.0) for a in amplitude_ripple_db]
    cases += [("phase_ripple", 0.0, float(p)) for p in phase_ripple_deg if float(p) != 0.0]
    results = []
    for kind, adb, pdeg in cases:
        if not np.isfinite([adb, pdeg]).all():
            raise ValueError("ripple levels must be finite")
        h = 10.0 ** (adb * np.cos(2 * np.pi * bins) / 20.0) * np.exp(1j * np.deg2rad(pdeg) * np.sin(2 * np.pi * bins))
        disturbed = np.fft.ifft(np.fft.fft(tx) * h)
        results.append({"case": kind, "amplitude_ripple_db": adb, "phase_ripple_deg": pdeg,
                        "metrics": evaluate_pair(disturbed, rx, fs_hz, amplitude_limit, levels)})
    return {"model": "deterministic N-point periodic frequency ripple; fixed receiver; additive noise after ripple; no renormalization",
            "limitation": "sensitivity study only, not measured RF hardware or a finite-order filter model",
            "cases": results}
