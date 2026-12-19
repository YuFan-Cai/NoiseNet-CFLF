"""Auditable CPU implementations of four phase-only aperiodic design methods.

CAN: Stoica, He, Li (2009), Sec. III, Eqs. (35)--(37).
MISL: Song, Babu, Palomar (2015), Algorithm 2 (unaccelerated).
FCGA: Tang, Zhu, Fu (2018), Algorithm 1, Eqs. (29), (42), (46).
LM_BFGS: Savci (2022) LBSD, Algorithm 1 and Appendix Eqs. (61)--(62).

Only the native ISL setting is implemented: Ntilde=2N and lambda=0.
There is no receive-filter optimization, noisy loss, stopband training, or
postprojection here. The caller supplies the initial unit-modulus sequence
and subsequently applies the common system adapter and matched filter.

The LBSD paper contains conflicting indices/symbols. We use phase increment
s=mu*d, the c3 linear cubic coefficient, beta=rho*y.T@b, and the newest m
secant pairs (Appendix Eq. 61). Taylor startup/reset and subsequent unit steps
are preserved, including finite negative-curvature secant pairs. Singular
curvature ends the run explicitly; no generic line search, skipped pair,
history reset, or best-iterate selection is substituted.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Callable

import numpy as np


METHODS = ("CAN", "MISL", "FCGA", "LM_BFGS")


@dataclass(frozen=True)
class OptimizerConfig:
    max_iterations: int = 10000
    relative_isl_tolerance: float = 1e-8
    patience: int = 5
    lbfgs_memory: int = 3
    gradient_tolerance: float = 1e-12
    curvature_relative_tolerance: float = 64 * np.finfo(float).eps
    root_imaginary_tolerance: float = 1e-8

    def __post_init__(self):
        for key in ("max_iterations", "patience", "lbfgs_memory"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        for key in ("relative_isl_tolerance", "gradient_tolerance",
                    "curvature_relative_tolerance", "root_imaginary_tolerance"):
            value = getattr(self, key)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be finite and nonnegative")


@dataclass
class OptimizationResult:
    tx: np.ndarray
    history: list[dict]
    iterations: int
    stop_reason: str
    diagnostics: dict
    config: dict


def _sequence(x: np.ndarray, *, unit_modulus: bool = False) -> np.ndarray:
    result = np.asarray(x, dtype=np.complex128)
    if result.ndim != 1 or result.size < 2 or not np.isfinite(result).all():
        raise ValueError("sequence must be a finite one-dimensional array of length >=2")
    if unit_modulus and not np.allclose(np.abs(result), 1, rtol=0, atol=1e-12):
        raise ValueError("optimizer requires an actual unit-modulus initial sequence")
    return result


def aperiodic_isl(x: np.ndarray) -> float:
    """Both nonzero-lag sides, without normalization; O(N log N), no subtraction."""
    x = _sequence(x)
    f = np.fft.fft(x, 2 * x.size)
    r = np.fft.ifft(f * f.conj())
    return float(2 * np.vdot(r[1:x.size], r[1:x.size]).real)


def can_surrogate(x: np.ndarray) -> float:
    """Eliminated CAN amplitude-spectrum surrogate, not the true ISL."""
    x = _sequence(x)
    return float(np.mean((np.abs(np.fft.fft(x, 2*x.size)) - np.sqrt(x.size))**2))


def phase_objective_gradient(x: np.ndarray) -> tuple[float, np.ndarray]:
    """J=sum|FFT_2N(x)|^4/(4N); grad wrt phases, native FCGA/LBSD scaling.

    On |x|=1, J = one-sided aperiodic ISL + N^2/2. The constant is
    retained to match the original objective; stopping uses true ISL.
    """
    x = _sequence(x)
    n = x.size
    f = np.fft.fft(x, 2*n)
    p = np.abs(f)**2
    h = np.fft.ifft(p*f)[:n]
    return float(np.dot(p, p)/(4*n)), 2*np.imag(x.conj()*h)


def can_step(x: np.ndarray) -> np.ndarray:
    x = _sequence(x, unit_modulus=True)
    v = np.exp(1j*np.angle(np.fft.fft(x, 2*x.size)))
    # The positive sqrt(N) amplitude in the paper cancels under phase projection.
    return np.exp(1j*np.angle(np.fft.ifft(v)[:x.size]))


def misl_step(x: np.ndarray) -> np.ndarray:
    x = _sequence(x, unit_modulus=True)
    f = np.fft.fft(x, 2*x.size)
    p = np.abs(f)**2
    # Paper A@A.H = 2N I; divide y by positive 2N, which preserves its phase.
    y = (p.max()+x.size**2)*x - np.fft.ifft(p*f)[:x.size]
    return np.exp(1j*np.angle(y))


def taylor_cubic_coefficients(x: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Descending powers [a,b,c,d] in J'(mu) approx -4*(a mu^3+...+d)."""
    x = _sequence(x)
    direction = np.asarray(direction, dtype=np.float64)
    if direction.shape != x.shape or not np.isfinite(direction).all():
        raise ValueError("direction must be a finite real vector matching x")
    n = x.size
    f = np.fft.fft(x, 2*n)
    f1 = np.fft.fft(x*direction, 2*n)
    f2 = np.fft.fft(x*direction**2, 2*n)
    t1 = (f.conj()*f2).real - np.abs(f1)**2
    t2 = (f.conj()*f1).imag
    p = np.abs(f)**2
    return np.array([-np.dot(t1,t1), -3*np.dot(t1,t2),
                     -2*np.dot(t2,t2)+np.dot(p,t1), np.dot(p,t2)])/(4*n)


def smallest_positive_real_root(coefficients: np.ndarray, imaginary_tolerance: float = 1e-8) -> float | None:
    coefficients = np.asarray(coefficients, dtype=np.float64)
    if coefficients.shape != (4,) or not np.isfinite(coefficients).all():
        raise ValueError("four finite real cubic coefficients are required")
    nonzero = np.flatnonzero(coefficients)
    if not len(nonzero):
        return None
    polynomial = coefficients[nonzero[0]:]
    roots = np.roots(polynomial/np.max(np.abs(polynomial)))
    candidates = [float(z.real) for z in roots if z.real > 0 and
                  abs(z.imag) <= imaginary_tolerance*max(1.0, abs(z.real))]
    return min(candidates) if candidates else None


def taylor_step(x: np.ndarray, direction: np.ndarray, imaginary_tolerance: float = 1e-8) -> float | None:
    # Compute with max|direction|=1 to avoid badly scaled polynomial roots.
    # The returned step is transformed back; this does not change phase motion.
    scale = float(np.max(np.abs(direction)))
    if not math.isfinite(scale) or scale == 0:
        return None
    root = smallest_positive_real_root(taylor_cubic_coefficients(x, direction/scale), imaginary_tolerance)
    return None if root is None else root/scale


def lbfgs_direction(gradient: np.ndarray, pairs: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """Newest retained secant pair is pairs[-1]; no zero placeholders or dense H."""
    gradient = np.asarray(gradient, dtype=np.float64)
    if gradient.ndim != 1 or not np.isfinite(gradient).all():
        raise ValueError("gradient must be a finite real vector")
    if not pairs:
        return -gradient.copy()
    q = gradient.copy()
    coefficients = []
    for s, y in reversed(pairs):
        if s.shape != q.shape or y.shape != q.shape:
            raise ValueError("secant pair shape mismatch")
        sy = float(np.dot(s,y))
        if not math.isfinite(sy) or sy == 0:
            raise ValueError("secant pairs must have finite nonzero curvature")
        alpha = float(np.dot(s,q))/sy
        q -= alpha*y
        coefficients.append((s,y,sy,alpha))
    s, y = pairs[-1]
    b = q * (np.dot(s,y)/np.dot(y,y))
    for s, y, sy, alpha in reversed(coefficients):
        beta = float(np.dot(y,b))/sy
        b += s*(alpha-beta)
    return -b


def optimize_sequence(method: str, initial: np.ndarray, config: OptimizerConfig | None = None,
                      callback: Callable[[dict], None] | None = None) -> OptimizationResult:
    """Return the final native iterate. No RNG, threads, GPU, files, or test selection.

    The shared bounded stop rule is this revision's protocol, not an author
    default: |ISL_new-ISL_old|/max(1,|ISL_old|) <= tolerance for patience steps.
    CAN can increase actual ISL while decreasing its own surrogate. FCGA and
    LBSD approximate steps are not silently replaced by an Armijo/Wolfe search.
    Finite increases are recorded and retained; hard numerical failure returns
    the last valid iterate and an explicit non-convergence stop_reason.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    config = OptimizerConfig() if config is None else config
    if not isinstance(config, OptimizerConfig):
        raise TypeError("config must be OptimizerConfig")
    x = _sequence(initial, unit_modulus=True).copy()
    n = len(x)
    isl = aperiodic_isl(x)
    objective, gradient = phase_objective_gradient(x)
    direction = -gradient
    history = []
    pairs = []
    reset = False
    stable = 0
    diagnostics = dict(isl_increase_steps=0, native_objective_increase_steps=0,
                       direction_resets=0, singular_curvature_stops=0, negative_curvature_pairs=0, taylor_steps=0,
                       unit_steps=0, best_isl=isl, best_isl_iteration=0,
                       returned_iterate="final", native_lambda=0.0,
                       fft_length=2*n, receiver_design="none; common MF downstream",
                       native_stopband_optimization=False,
                       native_objective="CAN amplitude-spectrum surrogate" if method=="CAN" else "one-sided aperiodic ISL plus N^2/2")
    native = can_surrogate(x) if method == "CAN" else objective
    def row(k, mu, kind, relative, change):
        return dict(iteration=k, isl_two_sided=isl, normalized_isl=isl/n**2,
                    native_objective=native, relative_isl_change=relative,
                    waveform_change_l2=change, gradient_linf=float(np.max(np.abs(gradient))),
                    step_size=mu, step_kind=kind)
    history.append(row(0, None, "initial", None, 0.0))
    if callback:
        callback(history[-1].copy())
    stop = "max_iterations"
    completed = 0
    for k in range(config.max_iterations):
        pending_stop = None
        if method in ("FCGA", "LM_BFGS") and np.max(np.abs(gradient)) <= config.gradient_tolerance:
            stop = "stationary_gradient"
            break
        if method in ("CAN", "MISL"):
            next_x = can_step(x) if method == "CAN" else misl_step(x)
            mu, kind = None, "alternating_projection" if method == "CAN" else "majorization"
        else:
            if method == "FCGA" or k < config.lbfgs_memory or reset:
                mu = taylor_step(x, direction, config.root_imaginary_tolerance)
                kind = "taylor_cubic"
                reset = False
                if mu is None or not math.isfinite(mu) or mu <= 0:
                    stop = "no_positive_taylor_root"
                    break
                diagnostics["taylor_steps"] += 1
            else:
                mu, kind = 1.0, "unit"
                diagnostics["unit_steps"] += 1
            next_x = x*np.exp(1j*mu*direction)
        if not np.isfinite(next_x).all():
            stop = "nonfinite_iterate"
            break
        next_isl = aperiodic_isl(next_x)
        next_objective, next_gradient = phase_objective_gradient(next_x)
        if not (math.isfinite(next_isl) and math.isfinite(next_objective) and np.isfinite(next_gradient).all()):
            stop = "nonfinite_objective_or_gradient"
            break
        next_native = can_surrogate(next_x) if method == "CAN" else next_objective
        diagnostics["isl_increase_steps"] += int(next_isl > isl + 1e-12*max(1.0, isl))
        diagnostics["native_objective_increase_steps"] += int(next_native > native + 1e-12*max(1.0, native))
        relative = abs(next_isl-isl)/max(1.0, abs(isl))
        change = float(np.linalg.norm(next_x-x))
        if method == "FCGA":
            denominator = float(np.dot(gradient,gradient))
            beta = float(np.dot(next_gradient-gradient,next_gradient))/denominator
            candidate = -next_gradient + beta*direction
            if not np.isfinite(candidate).all() or np.dot(next_gradient,candidate) >= 0:
                candidate = -next_gradient
                diagnostics["direction_resets"] += 1
            direction = candidate
        elif method == "LM_BFGS":
            s, y = mu*direction, next_gradient-gradient
            curvature = float(np.dot(s,y))
            threshold = config.curvature_relative_tolerance*np.linalg.norm(s)*np.linalg.norm(y)
            if not math.isfinite(curvature) or abs(curvature) <= threshold:
                # Do not invent an omitted-pair / history-reset algorithm.
                pending_stop = "singular_lbfgs_curvature"
                diagnostics["singular_curvature_stops"] += 1
            else:
                diagnostics["negative_curvature_pairs"] += int(curvature < 0)
                pairs.append((s.copy(),y.copy()))
                pairs = pairs[-config.lbfgs_memory:]
                candidate = lbfgs_direction(next_gradient,pairs)
                if not np.isfinite(candidate).all() or np.dot(next_gradient,candidate) >= 0:
                    candidate = -next_gradient
                    reset = True
                    diagnostics["direction_resets"] += 1
                direction = candidate
        x, isl, objective, gradient, native = next_x, next_isl, next_objective, next_gradient, next_native
        completed = k+1
        if isl < diagnostics["best_isl"]:
            diagnostics["best_isl"], diagnostics["best_isl_iteration"] = isl, completed
        history.append(row(completed,mu,kind,relative,change))
        if callback:
            callback(history[-1].copy())
        if method in ("FCGA", "LM_BFGS") and np.max(np.abs(gradient)) <= config.gradient_tolerance:
            stop = "stationary_gradient"
            break
        if pending_stop:
            stop = pending_stop
            break
        stable = stable+1 if relative <= config.relative_isl_tolerance else 0
        if stable >= config.patience:
            stop = "relative_isl_plateau"
            break
    diagnostics["unit_modulus_max_error"] = float(np.max(np.abs(np.abs(x)-1)))
    diagnostics["converged_by_declared_rule"] = stop in ("relative_isl_plateau", "stationary_gradient")
    return OptimizationResult(x.copy(), history, completed, stop, diagnostics, asdict(config))
