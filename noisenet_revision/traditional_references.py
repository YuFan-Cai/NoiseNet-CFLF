"""CPU reference generators extracted from the supplied historical designs.

Return raw complex128 Tx only. The common runner owns FSC projection, final peak
scaling and matched reception; this module performs no integer I/Q quantization.
FMeth follows the published complex-ACF equations. An unspecified negative target
PSD is a reported failure, never silently replaced by the old envelope algorithm.
"""
from __future__ import annotations

import hashlib
from numbers import Integral
from time import perf_counter

import numpy as np

from .baselines import lfm, p4

FS_HZ = 245.6e6
M_TAPS = {8: (1, 1, 0, 0, 0, 0, 1, 1),
          12: (1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1)}


def _integer(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _waveform(values):
    x = np.asarray(values, dtype=np.complex128)
    if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all() or np.max(abs(x)) == 0:
        raise ValueError("Expected finite, nonzero, one-dimensional waveform of length >= 2")
    return x


def m_sequence_bits(order, initial_state):
    """Full maximal period, original shift direction and output convention.

    state[0] is output before each update; feedback=dot(state,taps) modulo 2;
    the old state shifts toward the larger index. In this convention the forward
    output recurrence polynomials are reciprocal to the manuscript polynomials.
    """
    if order not in M_TAPS:
        raise ValueError("Only the original M8/M12 recurrences are defined")
    state = np.asarray(initial_state)
    if state.shape != (order,) or not np.isin(state, [0, 1]).all() or not np.any(state):
        raise ValueError("initial_state must be a nonzero binary register")
    state = state.astype(np.uint8).copy()
    taps = np.asarray(M_TAPS[order], dtype=np.uint8)
    bits = np.empty(2**order - 1, dtype=np.uint8)
    for i in range(len(bits)):
        bits[i] = state[0]
        feedback = int(np.dot(state, taps)) % 2
        state[1:] = state[:-1]
        state[0] = feedback
    return bits


def quartic_phase(length, fs_hz=FS_HZ, *, kr_hz_per_s=None):
    """Manuscript Eq.18, with an explicit slope and declared nominal sample-time map.

    None retains the earlier B-variable=100 MHz comparison choice. Passing
    0.5e12 implements the slope stated in the manuscript appendix instead.
    These are different parameterizations; metadata never conflates them.
    """
    if length not in (247, 2457):
        raise ValueError("Legacy quartic design is frozen only for 247/2457 samples")
    duration = 1e-6 if length == 247 else 1e-5
    coefficient = 2e12 if length == 247 else 2e10
    b_variable = 100e6
    kr = b_variable / (2 * duration) if kr_hz_per_s is None else float(kr_hz_per_s)
    if not np.isfinite(kr) or kr <= 0:
        raise ValueError("kr_hz_per_s must be positive and finite")
    t_nominal = np.linspace(-duration / 2, duration / 2, length)
    phase = 2 * np.pi * kr * (t_nominal**2 + coefficient * t_nominal**4) + np.pi / 2
    actual_span = (length - 1) / fs_hz
    time_mapping = duration / actual_span
    edge_nominal_hz = 2 * kr * duration / 2 + 4 * coefficient * kr * (duration / 2)**3
    metadata = {
        "phase_formula": "2*pi*Kr*(t_nominal^2+c*t_nominal^4)+pi/2",
        "nominal_duration_s": duration, "actual_sample_span_s": actual_span,
        "nominal_time_to_physical_time_derivative": time_mapping,
        "B_variable_hz": 2 * duration * kr, "Kr_hz_per_s": kr, "quartic_coefficient_per_s2": coefficient,
        "slope_parameter_source": "old implementation B-variable=100 MHz" if kr_hz_per_s is None else "explicit caller slope; manuscript appendix uses 0.5e12",
        "nominal_continuous_frequency_endpoints_hz": [-edge_nominal_hz, edge_nominal_hz],
        "physical_time_continuous_frequency_endpoints_hz": [-edge_nominal_hz*time_mapping, edge_nominal_hz*time_mapping],
        "physical_time_continuous_sweep_hz": 2 * edge_nominal_hz * time_mapping,
        "frequency_scope": "Derivative of the deterministic continuous chirp under the declared sample-time map; not occupied bandwidth or the derivative of iid phase noise.",
        "design_identity": "Original custom quartic phase; not a named optimized NLFM/window-design reproduction.",
    }
    return phase, metadata


def circular_lag_window(length, low, high):
    """Native circular FFT order, zero at index 0, symmetric strict low<|lag|<high."""
    length = _integer(length, "length", 2)
    low, high = _integer(low, "low", 0), _integer(high, "high")
    if not low < high <= length // 2:
        raise ValueError("Require 0 <= low < high <= floor(N/2)")
    indices = np.arange(length)
    lags = np.where(indices <= length // 2, indices, indices - length)
    window = (abs(lags) > low) & (abs(lags) < high)
    if not window.any():
        raise ValueError("The open suppression interval contains no sample")
    return lags, window


class NegativeTargetSpectrumError(ValueError):
    """Published Eq.34 is undefined as a real spectral factor for this input."""

    def __init__(self, diagnostics):
        self.diagnostics = diagnostics
        super().__init__("FMeth Eq.34 target PSD contains negative bins; the paper does not specify their treatment: " + str(diagnostics))


def fmeth_complex_acf_step(x, window, *, negative_psd_policy="error", spectral_phase=None):
    """Eq.29--35, with real nonnegative spectral factor and explicit domain check.

    Default: only roundoff negatives are clipped; material negatives raise.
    Explicit ``clip0`` projects the real target to the nonnegative orthant.
    That numerical convention is not specified by the paper. No abs(ACF),
    abs(target PSD), or complex-square-root substitution is made.
    """
    x = _waveform(x)
    if negative_psd_policy not in ("error", "clip0"):
        raise ValueError("negative_psd_policy must be error or explicitly chosen clip0")
    window = np.asarray(window, dtype=bool)
    if window.shape != x.shape or window[0]:
        raise ValueError("Suppression mask must match Tx and retain zero lag")
    spectrum = np.fft.fft(x)
    correlation = np.fft.ifft(abs(spectrum)**2)
    target_correlation = correlation.copy()
    target_correlation[window] = 0
    target = np.fft.fft(target_correlation)
    tolerance = 128 * np.finfo(float).eps * float(abs(target).max())
    if float(abs(target.imag).max()) > tolerance:
        raise ValueError("Target spectrum is not real; circular-lag mask must preserve conjugate symmetry")
    negative = target.real < -tolerance
    diagnostics = {"negative_target_bins": int(negative.sum()), "minimum_target_psd": float(target.real.min()),
                   "maximum_target_psd": float(target.real.max()), "roundoff_tolerance": tolerance,
                   "maximum_imaginary_residual": float(abs(target.imag).max()),
                   "negative_psd_policy": negative_psd_policy,
                   "negative_target_mass": float(-target.real[target.real < 0].sum()),
                   "target_absolute_mass": float(abs(target.real).sum())}
    if negative.any() and negative_psd_policy == "error":
        raise NegativeTargetSpectrumError(diagnostics)
    desired_magnitude = np.sqrt(np.maximum(target.real, 0))
    # Where old and desired spectra are both zero, the contribution is zero.
    # Creating energy from a zero old spectrum would require an unspecified phase.
    amplitude_tolerance = 128 * np.finfo(float).eps * float(abs(spectrum).max())
    absent = abs(spectrum) <= amplitude_tolerance
    if spectral_phase is None and np.any(absent & (desired_magnitude > np.sqrt(tolerance))):
        raise ValueError("FMeth Eq.34 divides by zero at a bin with positive target power; unspecified inverse-filter regularization")
    if spectral_phase is None:
        phase = np.ones_like(spectrum)
        np.divide(spectrum, abs(spectrum), out=phase, where=abs(spectrum) > 0)
    else:
        phase = np.asarray(spectral_phase, dtype=np.complex128)
        if phase.shape != x.shape or not np.allclose(abs(phase), 1, rtol=1e-12, atol=1e-14):
            raise ValueError("spectral_phase must be a finite unit-modulus vector")
        diagnostics["phase_at_zero_bins"] = "Caller-supplied persistent initial spectral phase"
    return np.fft.ifft(desired_magnitude * phase), diagnostics


def _circular_window_score(x, window):
    correlation = np.fft.ifft(abs(np.fft.fft(x))**2)
    energy = float(np.vdot(x, x).real)
    return float(np.sum(abs(correlation[window])**2) / energy**2)


def fmeth_paper(initial, *, low, high, iterations=2000, history_every=100, negative_psd_policy="error"):
    """Published complex-ACF/no-PAPR branch, stopping on unspecified operations.

    Caller supplies spectrally shaped Gaussian input. The no-PAPR-constraint
    branch is explicitly studied in Sec.3.2.1; this function does not substitute
    a guessed alternating-projection algorithm for the optional PAPR stage.
    """
    x = _waveform(initial).copy()
    iterations = _integer(iterations, "iterations", 0)
    history_every = _integer(history_every, "history_every")
    if negative_psd_policy not in ("error", "clip0"):
        raise ValueError("negative_psd_policy must be error or explicitly chosen clip0")
    lags, window = circular_lag_window(len(x), low, high)
    initial_energy = float(np.vdot(x, x).real)
    x /= np.sqrt(initial_energy)
    initial_spectrum = np.fft.fft(x)
    persistent_phase = np.ones_like(initial_spectrum)
    np.divide(initial_spectrum, abs(initial_spectrum), out=persistent_phase, where=abs(initial_spectrum)>0)
    negative_bin_updates = 0
    negative_iterations = 0
    history = [{"iteration": 0, "normalized_circular_window_isl": _circular_window_score(x, window)}]
    for step in range(1, iterations + 1):
        try:
            x, diagnostics = fmeth_complex_acf_step(x, window, negative_psd_policy=negative_psd_policy,
                spectral_phase=persistent_phase if negative_psd_policy == "clip0" else None)
        except NegativeTargetSpectrumError as exc:
            exc.diagnostics["iteration"] = step
            exc.diagnostics["length"] = len(x)
            raise
        negative_bin_updates += diagnostics["negative_target_bins"]
        negative_iterations += int(diagnostics["negative_target_bins"] > 0)
        energy = float(np.vdot(x, x).real)
        if not np.isfinite(x).all() or not np.isfinite(energy) or energy <= 0:
            raise FloatingPointError(f"FMeth iteration became invalid at step {step}")
        x /= np.sqrt(energy)
        if step % history_every == 0 or step == iterations:
            history.append({"iteration": step, "normalized_circular_window_isl": _circular_window_score(x, window),
                            "target_spectrum_diagnostics": diagnostics})
    x *= np.sqrt(initial_energy)
    return {"tx": x, "history": history,
            "stop": {"reason": "fixed_iteration_budget_completed", "iterations": iterations, "convergence_claimed": False},
            "metadata": {
                "method_label": "FMeth complex-ACF equations; no-PAPR branch" + ("; explicit PSD projection" if negative_psd_policy == "clip0" else ""),
                "update": "IFFT(sqrt(FFT(q*IFFT(abs(FFT(x))^2)))*phase(FFT(x))) for nonnegative target PSD",
                "correlation_model_during_generation": "N-point circular; zero lag index 0",
                "delay_bounds_samples": [low, high], "delay_interval": "strict low < abs(circular_lag) < high",
                "suppressed_signed_lags": sorted(int(v) for v in lags[window]),
                "window_sample_count": int(window.sum()), "iterations": iterations,
                "history_every": history_every,
                "negative_spectrum_policy": negative_psd_policy,
                "negative_spectrum_rule": "Reject materially negative target PSD; clip roundoff only." if negative_psd_policy == "error" else "Explicit max(real(target),0) PSD projection; not a numerical rule stated in the source paper.",
                "negative_target_bin_updates": negative_bin_updates, "iterations_with_negative_targets": negative_iterations,
                "zero_spectrum_rule": "Reject positive target power at zero input spectral amplitude." if negative_psd_policy == "error" else "Retain the initial spectral phase across all iterations (real nonnegative filtering preserves it); at exactly zero initial bins use +1. Explicit phase continuation avoids division by zero and is not specified in the paper.",
                "initial_exact_zero_spectral_bins": int(np.count_nonzero(abs(initial_spectrum)==0)),
                "numerical_scale_rule": "Unit-energy rescaling each iteration, initial energy restored at return; homogeneous shape update unchanged.",
                "objective_scope": "History is a descriptive circular-window ISL, not proof of descent or aperiodic full-lag optimization.",
                "paper_mapping": "De Palo et al. 2020 Eq29-35 and Sec3.2.1 no-PAPR branch. No abs(ACF) operation.",
                "PAPR_target": None, "PAPR_stage": "None, explicitly selecting the published unconstrained branch, not claiming the PAPR-controlled version.",
                "FSC": "No native FSC constraint; common runner postprojection only.",
            }}


def generate_reference(method, length, seed=41, *, fs_hz=FS_HZ, fmeth_iterations=2000,
                       fmeth_initial=None, history_every=100, kr_hz_per_s=None,
                       fmeth_negative_psd_policy="error"):
    """Generate one raw Tx; return dict(tx, metadata[, history, stop]).

    Methods: LFM, P4, M/M8/M12, NLFM, Noise-FM, CWGN, FMeth. M chooses M8 for
    N<=255 and M12 otherwise, with a complete period generated before truncation.
    Stochastic methods use the one supplied local RNG seed; this API does not
    create a multi-seed study or optimize any generator hyperparameters.
    """
    started = perf_counter()
    length = _integer(length, "length", 2)
    seed = _integer(seed, "seed", 0)
    fs_hz = float(fs_hz)
    if not np.isfinite(fs_hz) or fs_hz <= 0:
        raise ValueError("fs_hz must be positive and finite")
    rng = np.random.default_rng(seed)
    method = str(method)
    metadata = {"method": method, "length": length, "fs_hz": fs_hz,
                "actual_sample_span_s": (length - 1) / fs_hz, "seed": seed,
                "rng": "numpy.default_rng/PCG64 (stochastic methods only)",
                "processing": "raw Tx only; no FSC, final peak scaling, receiver design or integer quantization"}
    result = {}
    if method == "LFM":
        tx = lfm(length, bandwidth_fraction=.5)
        metadata.update(bandwidth_hz=fs_hz/2, bandwidth_fraction=.5, duration_s=(length-1)/fs_hz,
                        phase_formula="pi*(B/T)*t^2, centered physical t, B=fs/2",
                        endpoint_frequencies_hz=[-fs_hz/4, fs_hz/4],
                        parameter_scope="New explicit user decision: half sampling bandwidth (122.8 MHz at fs=245.6 MHz). Not a reproduction of old appendix Kr or prior W07 full-band reference; old results remain unchanged.")
    elif method == "P4":
        tx = p4(length)
        metadata["phase_formula"] = "pi*n^2/N - pi*n, n=0..N-1"
    elif method in ("M", "M8", "M12"):
        order = (8 if length <= 255 else 12) if method == "M" else int(method[1:])
        if length > 2**order - 1:
            raise ValueError("Requested waveform exceeds the selected complete m-sequence period")
        initial = rng.integers(0, 2, order, dtype=np.uint8)
        repaired_zero = not bool(initial.any())
        if repaired_zero:
            initial[-1] = 1
        full = m_sequence_bits(order, initial)
        tx = (1 - 2 * full[:length].astype(np.int16)).astype(np.complex128)
        metadata.update(method_label=f"M{order} (truncated)", order=order, taps=list(M_TAPS[order]),
                        initial_state=initial.tolist(), zero_state_repaired=repaired_zero,
                        full_period=2**order-1, emitted_chips=length, mapping="one binary chip per output sample; first N of full period",
                        manuscript_polynomial="x^8+x^7+x^2+x+1" if order == 8 else "x^12+x^6+x^4+x+1",
                        forward_output_recurrence_polynomial="x^8+x^7+x^6+x+1" if order == 8 else "x^12+x^11+x^8+x^6+1",
                        polynomial_convention="Reciprocal polynomials under the historical shift/output convention.",
                        sequence_scope="Nonzero states select shifts of one maximal sequence; truncated aperiodic correlation/separation must be evaluated, not inferred from full-period properties. Not a Gold family.")
    elif method in ("NLFM", "Noise-FM"):
        phase, info = quartic_phase(length, fs_hz, kr_hz_per_s=kr_hz_per_s)
        metadata.update(info)
        if method == "Noise-FM":
            amplitude = rng.rayleigh(scale=.5, size=length)
            perturbation = rng.uniform(-np.pi, np.pi, size=length)
            tx = amplitude * np.exp(1j * (phase + .78 * perturbation))
            metadata.update(alpha=.78, amplitude_distribution="Rayleigh(scale=0.5)",
                            phase_noise_distribution="iid Uniform[-pi,pi), multiplied by alpha=0.78; manuscript Eq18",
                            mean_perturbation_phasor_abs=float(abs(np.sinc(.78))),
                            noise_meaning="Samplewise phase perturbation, not integrated stochastic frequency; nonzero mean phasor remains. The old Uniform[0,2pi) convention differs only by a common phase for paired draws.")
        else:
            tx = np.exp(1j * phase)
    elif method in ("CWGN", "FMeth"):
        initial = (rng.normal(0, np.sqrt(.5), length) + 1j*rng.normal(0, np.sqrt(.5), length))
        metadata["initial_distribution"] = "Proper complex Gaussian: independent I,Q~N(0,0.5), E|z|^2=1"
        if method == "CWGN":
            tx = initial
        else:
            if length not in (247, 2457):
                raise ValueError("FMeth manuscript delay windows are frozen only for N=247 or 2457")
            if fmeth_initial is not None:
                initial = _waveform(fmeth_initial)
                if initial.shape != (length,):
                    raise ValueError("fmeth_initial shape does not match length")
                metadata["initial_distribution"] = "Explicit caller-provided initial waveform"
            metadata["initial_complex128_sha256"] = hashlib.sha256(np.asarray(initial, dtype=np.complex128).tobytes()).hexdigest()
            result = fmeth_paper(initial, low=20 if length == 247 else 200,
                                    high=50 if length == 247 else 500, iterations=fmeth_iterations,
                                    history_every=history_every, negative_psd_policy=fmeth_negative_psd_policy)
            tx = result.pop("tx")
            metadata.update(result.pop("metadata"))
            metadata["spectral_shaping"] = "Full Nyquist-band rectangular ensemble PSD; identity filter for iid proper Gaussian input. Not the paper's 50 MHz Hamming/Blackman-Nuttall numerical example."
    else:
        raise ValueError(f"Unknown reference method: {method}")
    tx = _waveform(tx)
    metadata["raw_peak"] = float(abs(tx).max())
    metadata["raw_energy"] = float(np.vdot(tx, tx).real)
    metadata["generation_seconds"] = perf_counter() - started
    return {"tx": tx, "metadata": metadata, **result}
