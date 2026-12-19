"""Additional traditional radar waveforms and an FFT-based ADMM solver.

Golomb's periodic autocorrelation property applies to the full sequence
before truncation.
"""
from dataclasses import asdict, dataclass
import math
import numpy as np
from .traditional_references import m_sequence_bits, quartic_phase

METHODS = ("ADMM", "Barker", "Frank", "ZC", "NLFM", "Golomb")


def barker13(length):
    chips = np.array([1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1], dtype=np.complex128)
    repeat = math.ceil(length / 13)
    return (
        np.repeat(chips, repeat)[:length],
        {
            "chips": 13,
            "samples_per_chip": repeat,
            "original_sample_length": 13 * repeat,
            "prefix_samples": length,
            "full_chip_train_retained": length == 13 * repeat,
            "definition": "Repeat each of the 13 Barker chips ceil(N/13) times and retain N samples.",
        },
        chips,
    )


def frank_chips(order):
    if not isinstance(order, int) or isinstance(order, bool) or order < 1:
        raise ValueError("Positive integer Frank order required")
    phase_indices = (np.arange(order)[:, None] * np.arange(order)[None, :]) % order
    return np.exp(2j * np.pi * phase_indices.reshape(-1) / order)


def frank100(length):
    m = 10
    chips = frank_chips(m)
    repeat = math.ceil(length / (m * m))
    return (
        np.repeat(chips, repeat)[:length],
        {
            "order": m,
            "chips": m * m,
            "samples_per_chip": repeat,
            "original_sample_length": m * m * repeat,
            "prefix_samples": length,
            "complete_chips_retained": length // repeat,
            "final_partial_chip_samples": length % repeat,
            "full_chip_train_retained": length == m * m * repeat,
            "definition": "Row-major Frank phases. Repeat each chip ceil(N/chip_count) times and keep the first N samples.",
        },
        chips,
    )


def zadoff_chu(length, root=1):
    if (
        length < 2
        or not isinstance(root, int)
        or not 0 < root < length
        or math.gcd(root, length) != 1
    ):
        raise ValueError("ZC requires N>=2 and integer0<root<N coprime toN")
    k = np.arange(length, dtype=np.int64)
    phase_indices = (root * k * (k + (length % 2))) % (2 * length)
    x = np.exp(-1j * np.pi * phase_indices / length)
    return (
        x,
        {
            "root": root,
            "cyclic_shift": 0,
            "parity": length % 2,
            "formula": "exp(-j*pi*root*k*(k+N%2)/N)",
            "scope": "Perfect full-period cyclic autocorrelation; not zero aperiodic sidelobes.",
        },
    )


def golomb_m_sequence(length, seed=41):
    if length not in (247, 2457):
        raise ValueError("Supported lengths are 247 and 2457")
    order = 8 if length == 247 else 12
    period = 2 ** order - 1
    rng = np.random.default_rng(seed)
    state = rng.integers(0, 2, order, dtype=np.uint8)
    if not state.any():
        state[-1] = 1
    bits = m_sequence_bits(order, state)
    phi = math.acos(-(period - 1) / (period + 1))
    full = np.where(bits == 0, 1 + 0j, np.exp(1j * phi)).astype(np.complex128)
    periodic = np.fft.ifft(abs(np.fft.fft(full)) ** 2)
    metadata = {
        "seed": seed,
        "LFSR_order": order,
        "initial_state": state.tolist(),
        "full_period": period,
        "retained_prefix": length,
        "phase_rad": phi,
        "cos_phase": -(period - 1) / (period + 1),
        "mapping": "bit0->1,bit1->exp(j*phi)",
        "full_period_max_nonzero_periodic_AC_abs": float(abs(periodic[1:]).max()),
        "full_period_max_nonzero_periodic_AC_normalized": float(abs(periodic[1:]).max() / period),
        "derivation": "For each nonzero periodic lag an m-sequence has (P-1)/2 same-bit pairs and (P+1)/4 pairs in each opposite direction. R=(P-1)/2+(P+1)/2*cos(phi)=0.",
        "limitation": "Truncation and spectral projection can change periodic and aperiodic sidelobes.",
        "source_doi": "10.1109/7.144563",
        "source_full_text_verified": False,
        "source_scope": "Independent two-phase construction verified over the full m-sequence period.",
    }
    return (
        full[:length].copy(),
        metadata,
        {"full_period_tx": full, "full_period_bits": bits, "full_period_periodic_AC": periodic},
    )


@dataclass(frozen=True)
class ADMMConfig:
    iterations: int = 10000
    rho: float = 0.1
    history_every: int = 100

    def __post_init__(self):
        for key in ("iterations", "history_every"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(key)
        if not np.isfinite(self.rho) or self.rho <= 0:
            raise ValueError("rho")


def admm_A(z, length):
    """A2=[F[:,1:N],-sqrt(N)*I_2N], unnormalized2N DFT."""
    z = np.asarray(z, dtype=np.complex128)
    if z.shape != (3 * length - 1,):
        raise ValueError("ADMM vector dimension")
    return (
        np.fft.fft(np.r_[0 + 0j, z[: length - 1], np.zeros(length)])
        - math.sqrt(length) * z[length - 1 :]
    )


def admm_AH(v, length):
    v = np.asarray(v, dtype=np.complex128)
    if v.shape != (2 * length,):
        raise ValueError("ADMM range dimension")
    return np.r_[(2 * length * np.fft.ifft(v))[1:length], -math.sqrt(length) * v]


def admm_shifted_normal_solve(b, length, tau):
    """Exact block elimination for (A2^H*A2+tau*I)y=b in O(NlogN).

    F1^H F1=2N I, hence the first block Schur complement is
    tau*(3N+tau)/(N+tau). No dense matrix or approximate inner solve.
    """
    b = np.asarray(b, dtype=np.complex128)
    if b.shape != (3 * length - 1,) or tau <= 0:
        raise ValueError("solve input")
    bx, bu = b[: length - 1], b[length - 1 :]
    cross = (2 * length * np.fft.ifft(bu))[1:length]
    yx = ((length + tau) * bx + math.sqrt(length) * cross) / (tau * (3 * length + tau))
    yu = (bu + math.sqrt(length) * np.fft.fft(np.r_[0 + 0j, yx, np.zeros(length)])) / (length + tau)
    return np.r_[yx, yu]


def admm_step(y, z, dual, length, rho):
    c = admm_AH(np.ones(2 * length), length)
    q = 2 * c - dual - rho * y
    amplitude = abs(q)
    new_z = np.array(z, dtype=np.complex128, copy=True)
    nonzero = amplitude > 0
    new_z[nonzero] = -q[nonzero] / amplitude[nonzero]
    # At q=0 every unit phase is an exact minimizer; retain the previous one.
    new_y = admm_shifted_normal_solve((rho * new_z - dual) / 2, length, rho / 2)
    new_dual = dual + rho * (new_y - new_z)
    return new_y, new_z, new_dual, int((~nonzero).sum())


def admm_diagnostics(y, z, dual, length, rho, previous_y=None):
    x = np.r_[1 + 0j, z[: length - 1]]
    corr = np.fft.ifft(abs(np.fft.fft(x, 2 * length)) ** 2)
    isl = 2 * float(np.sum(abs(corr[1:length]) ** 2))
    residual = admm_A(z, length) + 1
    return {
        "joint_primal_objective": float(np.vdot(residual, residual).real),
        "spectral_amplitude_surrogate": float(
            np.sum((abs(np.fft.fft(x, 2 * length)) - math.sqrt(length)) ** 2)
        ),
        "isl_two_sided": isl,
        "normalized_isl": isl / length ** 2,
        "primal_residual_l2": float(np.linalg.norm(y - z)),
        "dual_residual_l2": None
        if previous_y is None
        else float(rho * np.linalg.norm(y - previous_y)),
        "dual_l2": float(np.linalg.norm(dual)),
        "unit_modulus_max_error": float(abs(abs(x) - 1).max()),
    }


def optimize_admm(length, config=ADMMConfig(), seed=41, callback=None):
    if length < 2:
        raise ValueError("N>=2 required")
    rng = np.random.default_rng(seed)
    initial = np.exp(1j * rng.uniform(-np.pi, np.pi, length))
    initial /= initial[0]
    initial[0] = 1
    auxiliary = np.exp(1j * rng.uniform(0, 2 * np.pi, 2 * length))
    z = np.r_[initial[1:], auxiliary]
    y = z.copy()
    dual = rng.uniform(0, 1, 3 * length - 1) + 1j * rng.uniform(0, 1, 3 * length - 1)
    initial_state = {
        "initial_tx": initial.copy(),
        "initial_y": y.copy(),
        "initial_z": z.copy(),
        "initial_dual": dual.copy(),
    }
    history = [{"iteration": 0, **admm_diagnostics(y, z, dual, length, config.rho)}]
    zero_ties = 0
    if callback:
        callback(history[-1])
    for step in range(1, config.iterations + 1):
        previous_y = y
        y, z, dual, ties = admm_step(y, z, dual, length, config.rho)
        zero_ties += ties
        if not (np.isfinite(y).all() and np.isfinite(z).all() and np.isfinite(dual).all()):
            raise FloatingPointError(f"Nonfinite ADMM state at step {step}")
        if step % config.history_every == 0 or step == config.iterations:
            history.append(
                {"iteration": step, **admm_diagnostics(y, z, dual, length, config.rho, previous_y)}
            )
            if callback:
                callback(history[-1])
    tx = np.r_[1 + 0j, z[: length - 1]]
    return {
        "tx": tx,
        "history": history,
        "state": {**initial_state, "final_y": y, "final_z": z, "final_dual": dual},
        "metadata": {
            "config": asdict(config),
            "seed": seed,
            "iterations": config.iterations,
            "stop_reason": "fixed_budget",
            "convergence_claimed": False,
            "rho": config.rho,
            "zero_projection_ties": zero_ties,
            "first_chip_fixed": 1,
            "objective": "min ||a1+A2*z||^2 subject to |z_i|=1; auxiliary split f(z)=2Re(c^H z)+indicatorCM,g(y)=||A2*y||^2,y=z",
            "update": "q=2c-lambda-rho*y; z=-q/|q|; y=(A2^HA2+rho/2 I)^-1*(rho*z-lambda)/2; lambda+=rho*(y-z)",
            "initialization": "Rotate the random constant-modulus sequence to start at 1. Draw the auxiliary phases independently and each dual component uniformly on [0, 1].",
            "solver": "Exact FFT Schur-complement block elimination; no large dense matrix or inexact inner iterations",
            "source_doi": "10.1109/TSP.2016.2597123",
            "source_full_text_verified": False,
            "source_scope": "FFT implementation of the quadratic and constant-modulus split in the supplied ADMM code.",
            "native_FSC": False,
            "native_noise_loss": False,
            "returned_iterate": "final",
        },
    }


def generate(method, length, seed=41, *, admm_config=ADMMConfig(), fs_hz=245.6e6):
    if length not in (247, 2457):
        raise ValueError("Frozen lengths247/2457 only")
    if method == "ADMM":
        return optimize_admm(length, admm_config, seed)
    extras = {}
    history = []
    if method == "Barker":
        tx, metadata, chips = barker13(length)
        extras["code_chips"] = chips
    elif method == "Frank":
        tx, metadata, chips = frank100(length)
        extras["code_chips"] = chips
    elif method == "ZC":
        tx, metadata = zadoff_chu(length, 1)
    elif method == "NLFM":
        phase, metadata = quartic_phase(length, fs_hz)
        tx = np.exp(1j * phase)
        extras["unwrapped_phase"] = phase
        metadata = {
            **metadata,
            "identity": "Deterministic quartic NLFM phase with a 100 MHz bandwidth parameter.",
            "difference_from_other_runs": "LFM uses half the sampling rate as its sweep bandwidth.",
        }
    elif method == "Golomb":
        tx, metadata, extras = golomb_m_sequence(length, seed)
    else:
        raise ValueError(method)
    return {"tx": tx, "metadata": metadata, "state": extras, "history": history}
