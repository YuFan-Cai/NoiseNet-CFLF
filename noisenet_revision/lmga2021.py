"""Pishrow--Abouei--Ghaferi (2021) Algorithm 1 and Eq. (11).

The continuous-phase LMGA is a genetic Tx design, NOT the legacy directory's
FCGA/RMLP hybrid. Missing paper settings and pseudocode indexing conventions
are explicit below. No local gradient refinement is inserted into the GA.

The equal-length (M=L) MMF solves the paper's convex problem with a matrix-free
Chambolle--Pock solver, not the paper's YALMIP implementation. Independent
primal/dual bounds certify numerical accuracy without dense O(N^2) matrices.
The returned g is the receive template; the physical kernel is conj(g[::-1]).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Callable

import numpy as np
from scipy.fft import fft, ifft, next_fast_len
from scipy.special import logsumexp


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _vector(x, name):
    x=np.asarray(x,dtype=np.complex128)
    if x.ndim!=1 or len(x)<2 or not np.isfinite(x).all() or not np.any(x):
        raise ValueError(f"{name} must be a finite, nonzero vector of length >=2")
    return x


@dataclass(frozen=True)
class LMGAConfig:
    population_size: int = 64
    keep_count: int = 32
    mutation_rate: float = 0.01
    max_generations: int = 10000
    stopping_epsilon: float = 1e-8
    selection: str = "linear_rank_roulette"
    initial_log2_p: int = 1

    def __post_init__(self):
        for name in ("population_size","keep_count","max_generations","initial_log2_p"):
            _positive_int(getattr(self,name),name)
        if self.population_size<4 or not 2<=self.keep_count<self.population_size:
            raise ValueError("require population>=4 and 2<=keep_count<population")
        if (self.population_size-self.keep_count)%2:
            raise ValueError("an even number of offspring is required")
        if not math.isfinite(self.mutation_rate) or not 0<=self.mutation_rate<=1:
            raise ValueError("mutation_rate must lie in [0,1]")
        if not math.isfinite(self.stopping_epsilon) or self.stopping_epsilon<0:
            raise ValueError("stopping_epsilon must be finite and nonnegative")
        if self.selection!="linear_rank_roulette" or self.initial_log2_p!=1:
            raise ValueError("this implementation freezes linear rank selection and initial p=2")


@dataclass
class LMGAResult:
    tx: np.ndarray
    population_phases: np.ndarray
    fitness: np.ndarray
    history: list[dict]
    generations: int
    stop_reason: str
    seed: int
    rng_state: dict
    config: dict


def linear_rank_probabilities(keep_count: int) -> np.ndarray:
    """Implementation convention: probability proportional to descending rank."""
    _positive_int(keep_count,"keep_count")
    weights=np.arange(keep_count,0,-1,dtype=float)
    return weights/weights.sum()


def stable_lp(magnitudes: np.ndarray, log2_p: int) -> np.ndarray:
    """Positive-lag Lp norm for p=2**log2_p, including the machine-limit case.

    Scaling by each row's maximum avoids overflow. Once log(m)/p < eps/4,
    the difference from max is below double precision; return that limit.
    No arbitrary finite p cap is introduced into the paper's doubling rule.
    """
    a=np.asarray(magnitudes,dtype=float)
    if a.ndim<1 or a.shape[-1]<1 or np.any(a<0) or not np.isfinite(a).all():
        raise ValueError("finite nonnegative sidelobe magnitudes are required")
    if isinstance(log2_p,bool) or not isinstance(log2_p,int) or log2_p<0:
        raise ValueError("log2_p must be a nonnegative integer")
    inverse_p=math.ldexp(1.0,-log2_p)
    maximum=a.max(axis=-1)
    if math.log(a.shape[-1])*inverse_p < np.finfo(float).eps/4:
        return maximum
    ratio=np.divide(a,maximum[...,None],out=np.zeros_like(a),where=maximum[...,None]>0)
    with np.errstate(divide="ignore"):
        logarithms=np.log(ratio)/inverse_p
    value=maximum*np.exp(logsumexp(logarithms,axis=-1)*inverse_p)
    return np.where(maximum>0,value,0.0)


def population_fitness(phases: np.ndarray, log2_p: int) -> tuple[np.ndarray,np.ndarray]:
    phases=np.asarray(phases,dtype=float)
    if phases.ndim!=2 or phases.shape[1]<2 or not np.isfinite(phases).all():
        raise ValueError("phases must be a finite population-by-length array")
    x=np.exp(1j*phases)
    n=x.shape[1]
    f=fft(x,2*n,axis=-1,workers=1)
    positive=np.abs(ifft(f*f.conj(),axis=-1,workers=1)[:,1:n])
    return stable_lp(positive,log2_p),positive


def single_point_children(parent_a: np.ndarray, parent_b: np.ndarray, cut: int) -> np.ndarray:
    """Two reciprocal offspring per pair, all using the paper's one global cut."""
    a,b=np.asarray(parent_a,dtype=float),np.asarray(parent_b,dtype=float)
    if a.ndim!=2 or a.shape!=b.shape or not 1<=cut<a.shape[1]:
        raise ValueError("parent banks must match and cut must lie inside the chromosome")
    children=np.empty((2*len(a),a.shape[1]),dtype=float)
    children[0::2,:cut],children[0::2,cut:]=a[:,:cut],b[:,cut:]
    children[1::2,:cut],children[1::2,cut:]=b[:,:cut],a[:,cut:]
    return children


def run_lmga(length: int, config: LMGAConfig | None = None, *, seed: int = 41,
             callback: Callable[[dict],None] | None = None) -> LMGAResult:
    """Algorithm 1 continuous phases, with disclosed missing-parameter choices.

    Initial i=0,p=2. First generation evaluates at p=2; after generation i,
    the next p is 2**(i+1), following the printed bottom-of-loop assignment.
    The printed absolute difference of successive best fitness is used even
    though p changes. There is no minimum-generation override or polishing.
    """
    _positive_int(length,"length")
    if length<2:
        raise ValueError("length must be >=2")
    config=LMGAConfig() if config is None else config
    if not isinstance(config,LMGAConfig):
        raise TypeError("config must be LMGAConfig")
    rng=np.random.default_rng(seed)
    phases=2*np.pi*rng.random((config.population_size,length))
    exponent=1
    fitness,sidelobes=population_fitness(phases,exponent)
    order=np.argsort(fitness,kind="stable")
    phases,fitness,sidelobes=phases[order],fitness[order],sidelobes[order]
    def record(i,cut,change):
        return dict(generation=i,evaluated_log2_p=exponent,next_log2_p=i+1,
                    best_fitness=float(fitness[0]),best_psl=float(sidelobes[0].max()),
                    best_normalized_psl=float(sidelobes[0].max()/length),
                    best_normalized_isl=float(2*np.dot(sidelobes[0],sidelobes[0])/length**2),
                    absolute_best_fitness_change=change,crossover_cut=cut,
                    infinity_limit_used=math.log(length-1)*math.ldexp(1.0,-exponent)<np.finfo(float).eps/4)
    history=[record(0,None,None)]
    if callback:
        callback(history[-1].copy())
    probabilities=linear_rank_probabilities(config.keep_count)
    cdf=np.cumsum(probabilities); cdf[-1]=1.0
    pair_count=(config.population_size-config.keep_count)//2
    mutation_count=math.ceil((config.population_size-1)*length*config.mutation_rate)
    stop="max_generations"
    generations=0
    for generation in range(1,config.max_generations+1):
        previous_best=float(fitness[0])
        # Independent roulette draws; missing leading-zero CDF index is resolved
        # as ordinary inverse-CDF sampling over the retained sorted parents.
        parents_a=np.searchsorted(cdf,rng.random(pair_count),side="right")
        parents_b=np.searchsorted(cdf,rng.random(pair_count),side="right")
        cut=int(rng.integers(1,length))
        children=single_point_children(phases[parents_a],phases[parents_b],cut)
        phases=np.concatenate((phases[:config.keep_count].copy(),children),axis=0)
        # Paper mutates all but best chromosome, including non-best retained
        # parents. Draw with replacement; repeated gene positions use last draw.
        rows=rng.integers(1,config.population_size,size=mutation_count)
        cols=rng.integers(0,length,size=mutation_count)
        values=2*np.pi*rng.random(mutation_count)
        for row,col,value in zip(rows,cols,values):
            phases[row,col]=value
        fitness,sidelobes=population_fitness(phases,exponent)
        order=np.argsort(fitness,kind="stable")
        phases,fitness,sidelobes=phases[order],fitness[order],sidelobes[order]
        difference=abs(float(fitness[0])-previous_best)
        history.append(record(generation,cut,difference))
        if callback:
            callback(history[-1].copy())
        generations=generation
        if difference<=config.stopping_epsilon:
            stop="paper_best_fitness_difference"
            break
        exponent=generation+1
    return LMGAResult(np.exp(1j*phases[0]),phases,fitness,history,generations,stop,
                      int(seed),rng.bit_generator.state,asdict(config))


class SidelobeCorrelationOperator:
    """Complex-linear A z = corr(z,u), full lags with the center set to zero.

    The physical corr(u,z) is the conjugate time-reversal of this vector;
    both have identical nonzero-lag maximum magnitude. This convention makes
    A and its complex Hilbert adjoint genuinely linear for the convex solver.
    """
    def __init__(self,template: np.ndarray):
        self.u=_vector(template,"template").copy()
        self.n=len(self.u); self.output_size=2*self.n-1
        self.fft_length=next_fast_len(self.output_size)
        self.spectrum=fft(self.u.conj()[::-1],self.fft_length,workers=1)
        self.norm_upper_bound=float(np.max(np.abs(self.spectrum)))

    def forward(self,z: np.ndarray) -> np.ndarray:
        z=np.asarray(z,dtype=complex)
        if z.shape!=(self.n,):
            raise ValueError("operator input length mismatch")
        result=ifft(fft(z,self.fft_length,workers=1)*self.spectrum,workers=1)[:self.output_size].copy()
        result[self.n-1]=0
        return result

    def adjoint(self,y: np.ndarray) -> np.ndarray:
        y=np.asarray(y,dtype=complex)
        if y.shape!=(self.output_size,):
            raise ValueError("adjoint input length mismatch")
        y=y.copy(); y[self.n-1]=0
        return ifft(fft(y,self.fft_length,workers=1)*self.spectrum.conj(),workers=1)[:self.n].copy()


def project_complex_l1_ball(y: np.ndarray, radius: float = 1.0) -> np.ndarray:
    """Euclidean projection onto sum(abs(y))<=radius in complex coordinates."""
    y=np.asarray(y,dtype=np.complex128)
    if y.ndim!=1 or not np.isfinite(y).all() or not math.isfinite(radius) or radius<0:
        raise ValueError("finite vector and nonnegative radius required")
    magnitude=np.abs(y)
    if magnitude.sum()<=radius:
        return y.copy()
    if radius==0:
        return np.zeros_like(y)
    descending=np.sort(magnitude)[::-1]
    threshold_candidates=(np.cumsum(descending)-radius)/np.arange(1,len(y)+1)
    active=np.flatnonzero(descending>threshold_candidates)
    threshold=threshold_candidates[active[-1]]
    shrunk=np.maximum(magnitude-threshold,0)
    result=y*np.divide(shrunk,magnitude,out=np.zeros_like(magnitude),where=magnitude>0)
    # Enforce feasibility despite summation roundoff; negligible scalar correction.
    total=float(np.abs(result).sum())
    if total>radius:
        result*=radius/total
    return result


@dataclass(frozen=True)
class MMFConfig:
    delta: float = 10**0.08
    max_iterations: int = 20000
    check_every: int = 100
    absolute_gap_tolerance: float = 1e-5
    step_fraction: float = 0.99

    def __post_init__(self):
        for name in ("max_iterations","check_every"):
            _positive_int(getattr(self,name),name)
        if not math.isfinite(self.delta) or self.delta<1:
            raise ValueError("delta must be finite and >=1")
        if not math.isfinite(self.absolute_gap_tolerance) or self.absolute_gap_tolerance<0:
            raise ValueError("gap tolerance must be finite and nonnegative")
        if not 0<self.step_fraction<1:
            raise ValueError("step_fraction must lie strictly between 0 and 1")


@dataclass
class MMFResult:
    rx: np.ndarray
    dual: np.ndarray
    history: list[dict]
    iterations: int
    stop_reason: str
    certificate: dict
    config: dict


def mmf_certificate(tx: np.ndarray,rx: np.ndarray,dual: np.ndarray,delta: float) -> dict:
    """Independent feasible primal/dual bounds in units |corr(tx,rx)|/Etx."""
    s,g=_vector(tx,"tx"),_vector(rx,"rx")
    if s.shape!=g.shape:
        raise ValueError("only M=L is implemented")
    energy=float(np.vdot(s,s).real)
    u=s/np.sqrt(energy); z=g/np.sqrt(energy)
    norm2=float(np.vdot(u,u).real)
    center=u/norm2
    radius=0.0 if delta==1 else math.sqrt(max(0.0,delta-1/norm2))
    op=SidelobeCorrelationOperator(u)
    y=np.asarray(dual,dtype=complex)
    if y.shape!=(op.output_size,) or not np.isfinite(y).all():
        raise ValueError("dual shape or values invalid")
    q=op.adjoint(y)
    perpendicular=q-u*(np.vdot(u,q)/norm2)
    dual_bound=float(np.vdot(q,center).real-radius*np.linalg.norm(perpendicular))
    primal=float(np.max(np.abs(op.forward(z))))
    equality=float(abs(np.vdot(s,g)/energy-1))
    norm_ratio=float(np.vdot(g,g).real/energy)
    dual_l1=float(np.abs(y).sum())
    feasible=equality<=1e-10 and norm_ratio<=delta+1e-10 and dual_l1<=1+1e-10
    return dict(normalized_primal_upper_bound=primal,normalized_dual_lower_bound=dual_bound,
                normalized_gap=primal-dual_bound,raw_psl_upper_bound=primal*energy,
                raw_psl_lower_bound=dual_bound*energy,relative_equality_residual=equality,
                receive_energy_over_transmit_energy=norm_ratio,delta=delta,
                dual_l1=dual_l1,dual_center_abs=float(abs(y[len(s)-1])),
                loss_processing_gain_db=float(10*np.log10(norm_ratio)),
                paper_lpg_db=float(-10*np.log10(norm_ratio)),
                constraint_feasible=bool(feasible),transmit_energy=energy,
                convention="rx is template g; kernel is conj(reverse(g)); dual operator uses corr(z,u)")


def solve_mmf(tx: np.ndarray,config: MMFConfig | None = None,
              callback: Callable[[dict],None] | None = None) -> MMFResult:
    """Solve Eq.11 at M=L with FFT primal-dual iterations and a gap certificate.

    min ||A z||inf, u.H z=1, ||z||^2<=delta. Dual y has complex l1 norm<=1.
    Its lower bound is Re((A.H y).H center)-R||Pperp(A.H y)||. The best
    feasible primal and largest feasible dual bound are retained separately;
    their gap is a genuine weak-duality error bound, not a loss-change proxy.
    Last and ergodic-average iterates are both eligible at predeclared checks.
    """
    config=MMFConfig() if config is None else config
    if not isinstance(config,MMFConfig):
        raise TypeError("config must be MMFConfig")
    s=_vector(tx,"tx").copy()
    energy=float(np.vdot(s,s).real)
    u=s/np.sqrt(energy); norm2=float(np.vdot(u,u).real)
    center=u/norm2
    radius=0.0 if config.delta==1 else math.sqrt(max(0.0,config.delta-1/norm2))
    op=SidelobeCorrelationOperator(u)
    step=config.step_fraction/op.norm_upper_bound
    def project(z):
        perpendicular=z-u*(np.vdot(u,z)/norm2)
        magnitude=float(np.linalg.norm(perpendicular))
        if magnitude>radius:
            perpendicular*=radius/magnitude
        return center+perpendicular
    z=center.copy(); zbar=z.copy(); y=np.zeros(op.output_size,dtype=complex)
    average_z=np.zeros_like(z); average_y=np.zeros_like(y)
    best_z=z.copy(); best_y=y.copy(); best_primal=float(np.abs(op.forward(z)).max()); best_dual=0.0
    history=[]
    def assess(iteration):
        nonlocal best_z,best_y,best_primal,best_dual
        primals=[z] if iteration==0 else [z,project(average_z)]
        duals=[y] if iteration==0 else [y,project_complex_l1_ball(average_y)]
        for candidate in primals:
            objective=float(np.max(np.abs(op.forward(candidate))))
            if objective<best_primal:
                best_primal,best_z=objective,candidate.copy()
        for candidate in duals:
            q=op.adjoint(candidate)
            perpendicular=q-u*(np.vdot(u,q)/norm2)
            lower=float(np.vdot(q,center).real-radius*np.linalg.norm(perpendicular))
            if lower>best_dual:
                best_dual,best_y=lower,candidate.copy()
        item=dict(iteration=iteration,normalized_primal_upper_bound=best_primal,
                  normalized_dual_lower_bound=best_dual,normalized_gap=best_primal-best_dual)
        history.append(item)
        if callback:
            callback(item.copy())
        return best_primal-best_dual
    assess(0)
    stop="max_iterations"; completed=0
    if config.delta==1:
        response=op.forward(center); index=int(np.argmax(np.abs(response)))
        best_y[index]=response[index]/abs(response[index]) if response[index]!=0 else 0
        best_z=center
        stop="singleton_constraint"
    else:
        for iteration in range(1,config.max_iterations+1):
            y=project_complex_l1_ball(y+step*op.forward(zbar))
            previous=z
            z=project(z-step*op.adjoint(y))
            zbar=2*z-previous
            average_z+=(z-average_z)/iteration
            average_y+=(y-average_y)/iteration
            completed=iteration
            if iteration%config.check_every==0 or iteration==config.max_iterations:
                gap=assess(iteration)
                if gap < -1e-9:
                    raise FloatingPointError("weak duality violated beyond numerical tolerance")
                if gap<=config.absolute_gap_tolerance:
                    stop="primal_dual_gap"
                    break
    rx=np.sqrt(energy)*best_z
    certificate=mmf_certificate(s,rx,best_y,config.delta)
    certificate.update(solver="matrix-free Chambolle-Pock, not original YALMIP",
                       operator_norm_upper_bound=op.norm_upper_bound,primal_step=step,dual_step=step,
                       fft_length=op.fft_length,storage="O(N), no dense correlation matrix",
                       selection="best feasible checked last/ergodic primal and best feasible dual bound",
                       converged=bool(certificate["constraint_feasible"] and
                                      certificate["normalized_gap"]<=config.absolute_gap_tolerance and
                                      certificate["normalized_gap"]>=-1e-9))
    return MMFResult(rx,best_y,history,completed,stop,certificate,asdict(config))
