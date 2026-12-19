"""Independent implementation of Zheng et al., Remote Sensing 15:2747 (2023).

The primary objective follows Algorithm 1 / Eq.27--40 literally: transmit
channels are summed coherently, and the two multipath terms in Eq.28 are added
before power is measured. Eq.20 instead sums their separate powers and uses a
Hermitian steering vector; that inconsistent printed formulation is exposed as
a diagnostic only, never silently substituted for the algorithm's loss.

This is a spatial MIMO SINR design, not an autocorrelation/focusing objective.
No frequency mask, receive-filter design, or NoiseNet loss appears here.
"""
from dataclasses import asdict, dataclass
import math

import torch
from torch import nn

PAPER_DOI = "10.3390/rs15112747"
PAPER_URL = "https://www.mdpi.com/2072-4292/15/11/2747"


@dataclass(frozen=True)
class SINRCMConfig:
    length: int = 16
    transmit_antennas: int = 20
    hidden_size: int = 128
    residual_blocks: int = 10
    pulses: int = 16
    target_angle_deg: float = 20.
    multipath_angle_deg: float = -10.
    clutter_angle_deg: float = -5.
    target_amplitude: float = 1.
    clutter_amplitude: float = 1.
    reflection_amplitude: float = .8
    reflection_phase_rad: float = math.pi / 4
    noise_variance: float = .01
    objective: str = "algorithm1_eq27_40_coherent_transpose"
    phase_normalization: str = "minmax_joint"

    def __post_init__(self):
        for name in ("length", "transmit_antennas", "hidden_size", "residual_blocks", "pulses"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.residual_blocks < 2:
            raise ValueError("At least input and output residual blocks are needed")
        for name in ("target_angle_deg", "multipath_angle_deg", "clutter_angle_deg",
                     "target_amplitude", "clutter_amplitude", "reflection_amplitude",
                     "reflection_phase_rad", "noise_variance"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if self.target_amplitude <= 0 or self.noise_variance <= 0 or self.clutter_amplitude < 0 or self.reflection_amplitude < 0:
            raise ValueError("Invalid amplitude or noise variance")
        if self.objective != "algorithm1_eq27_40_coherent_transpose" or self.phase_normalization not in ("modulo_one", "minmax_joint"):
            raise ValueError("Only the explicitly documented implementation is supported")

    @property
    def input_size(self):
        return self.length * self.transmit_antennas

    def to_dict(self):
        return asdict(self)


class ResidualBlock(nn.Module):
    """Two stated FC layers plus the dimension-matching residual projection.

    Hidden activations are not specified in Sec.3.2.2 or Figure2. None are
    invented here. The phase-to-complex map makes the optimization nonlinear.
    This declared choice does not establish the authors' unpublished code.
    """
    def __init__(self, input_size, hidden_size, output_size, *, projection=False):
        super().__init__()
        self.first = nn.Linear(input_size, hidden_size)
        self.second = nn.Linear(hidden_size, output_size)
        self.skip = nn.Linear(input_size, output_size) if projection or input_size != output_size else nn.Identity()

    def forward(self, value):
        return self.second(self.first(value)) + self.skip(value)


class SINRCMNetwork(nn.Module):
    def __init__(self, config: SINRCMConfig):
        super().__init__()
        self.config = config
        d, j = config.input_size, config.hidden_size
        self.input_block = ResidualBlock(d, j, j, projection=True)
        self.middle_blocks = nn.Sequential(*[ResidualBlock(j, j, j) for _ in range(config.residual_blocks - 2)])
        self.output_block = ResidualBlock(j, j, d, projection=True)

    def forward_raw(self, normalized_input):
        if normalized_input.shape[-1] != self.config.input_size:
            raise ValueError("Input last dimension must be NT*L")
        return self.output_block(self.middle_blocks(self.input_block(normalized_input)))

    def forward(self, normalized_input):
        return normalize_phase(self.forward_raw(normalized_input), self.config.phase_normalization)

    def waveform(self, normalized_input):
        return phase_to_waveforms(self(normalized_input), self.config)


def normalize_phase(values, mode="minmax_joint"):
    """Explicit completion of the paper's unspecified [0,1] normalizer.

    Min-max is per full NT*L joint vector, not separately by antenna. Dividing
    by the maximum magnitude first is algebraically the same affine min-max
    map, while avoiding overflow in max-min for finite extreme float values.
    No trainable/selected scale, clipping, LR change, or focusing loss is added.
    A constant vector maps to 0.5 with zero gradient; the runner diagnoses that
    degenerate span rather than silently treating it as a successful optimum.
    Modulo is retained solely for reproducible earlier-implementation diagnosis.
    """
    if not values.is_floating_point() or not bool(torch.isfinite(values).all()):
        raise FloatingPointError("Phase normalization requires finite real values")
    if mode == "modulo_one":
        return torch.remainder(values, 1.)
    if mode != "minmax_joint":
        raise ValueError("Unknown phase normalization")
    scale = values.abs().amax(dim=-1, keepdim=True)
    scaled = values / torch.where(scale > 0, scale, torch.ones_like(scale))
    low = scaled.amin(dim=-1, keepdim=True)
    span = scaled.amax(dim=-1, keepdim=True) - low
    safe_span = torch.where(span > 0, span, torch.ones_like(span))
    mapped = (scaled - low) / safe_span
    return torch.where(span > 0, mapped, torch.full_like(mapped, .5))


def phase_to_waveforms(normalized_phase, config):
    if normalized_phase.shape[-1] != config.input_size:
        raise ValueError("Expected phase vector of length NT*L")
    # Inverse of column-wise vec(S): adjacent values correspond to antennas.
    phase = normalized_phase.reshape(*normalized_phase.shape[:-1], config.length, config.transmit_antennas).transpose(-1, -2)
    radians = 2 * math.pi * phase
    return torch.complex(torch.cos(radians), torch.sin(radians))


def steering_vector(antennas, angle_deg, *, device=None, dtype=torch.float64):
    indices = torch.arange(antennas, dtype=dtype, device=device)
    phase = -math.pi * indices * math.sin(math.radians(angle_deg))
    return torch.complex(torch.cos(phase), torch.sin(phase))


def _beams(waveforms, config, conjugate=False):
    if waveforms.shape[-2:] != (config.transmit_antennas, config.length) or not waveforms.is_complex():
        raise ValueError("Expected complex [...,NT,L] waveforms")
    beams = []
    for angle in (config.target_angle_deg, config.multipath_angle_deg, config.clutter_angle_deg):
        a = steering_vector(config.transmit_antennas, angle, device=waveforms.device, dtype=waveforms.real.dtype)
        if conjugate:
            a = a.conj()
        beams.append(torch.einsum("n,...nl->...l", a, waveforms))
    return beams


def sinr_powers(waveforms, config):
    """Algorithm 1 power definitions, with exact unit-Doppler/delay elimination.

    Doppler factors have unit magnitude and zero-padding delays retain the full
    support, so neither changes these separately integrated component powers.
    Keeping their explicit padded pulse arrays would give the same values.
    The printed PN=P*NT*L*sigma^2 is retained, including its length scaling.
    """
    direct, multipath, clutter = _beams(waveforms, config)
    factor = config.pulses / config.length
    pd = factor * config.target_amplitude**2 * direct.abs().square().sum(-1)
    pm = factor * (config.target_amplitude * config.reflection_amplitude)**2 * (direct + multipath).abs().square().sum(-1)
    pc = factor * config.clutter_amplitude**2 * clutter.abs().square().sum(-1)
    pn = torch.full_like(pd, config.pulses * config.transmit_antennas * config.length * config.noise_variance)
    signal, disturbance = pd + pm, pc + pn
    return {"direct_power": pd, "multipath_power": pm, "clutter_power": pc, "noise_power": pn,
            "sinr": signal / disturbance, "inverse_sinr": disturbance / signal}


def inverse_sinr_loss(waveforms, config):
    return sinr_powers(waveforms, config)["inverse_sinr"].mean()


def printed_eq20_diagnostic(waveforms, config):
    """Separate, explicitly non-equivalent printed problem diagnostic."""
    direct, multipath, clutter = _beams(waveforms, config, conjugate=True)
    factor = config.pulses / config.length
    ed, em, ec = [v.abs().square().sum(-1) for v in (direct, multipath, clutter)]
    signal = factor * config.target_amplitude**2 * ((1 + config.reflection_amplitude**2)*ed + config.reflection_amplitude**2*em)
    disturbance = factor * config.clutter_amplitude**2 * ec + config.pulses * config.transmit_antennas * config.length * config.noise_variance
    return signal / disturbance


def fixed_input(config, seed=41, *, dtype=torch.float32):
    """One fixed normalized input, as the Algorithm1 input specifies."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.rand((1, config.input_size), dtype=dtype, generator=generator)
