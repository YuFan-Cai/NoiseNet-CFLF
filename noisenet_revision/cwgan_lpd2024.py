"""Independent P4-conditioned adaptation of Ziemann--Metzler (2024/2025).

This is not the authors' RF-background/LPD experiment.  Figure 3 supplies stage
counts and endpoint shapes, not every channel/kernel/cardinality.  Internal
channels and cardinality below are explicit choices inherited from the inspected
legacy P4 implementation; parameter-count equivalence is not asserted.
"""
from dataclasses import asdict, dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class CWGANConfig:
    length: int = 247
    latent_size: int = 512
    cardinality: int = 8
    channel_divisor: int = 1  # >1 is a reduced CPU-test architecture, not formal.
    gp_weight: float = 10.0
    af_eta: float = 1e-4
    af_gamma: float = 1000.0  # amplitude weight inside squared norm (Eq. 14).
    af_chi_reference: float = 1000.0
    af_reference_length: int = 1024
    af_doppler_points: int = 257
    af_doppler_limit: float = 0.1  # cycles/sample; +/-10% interpreted as +/-0.1 fs.
    af_doppler_chunk: int = 8
    condition_snr_db: tuple = (-10.0, 0.0, 10.0, 30.0)

    def __post_init__(self):
        if self.length < 2 or self.latent_size < 1 or self.cardinality < 1:
            raise ValueError("Invalid sequence/latent length or cardinality")
        if self.channel_divisor < 1:
            raise ValueError("channel_divisor must be positive")
        if self.af_doppler_points < 3 or self.af_doppler_points % 2 != 1:
            raise ValueError("An odd Doppler grid >=3 is required to include zero")
        if not (0 < self.af_doppler_limit <= .5) or self.af_doppler_chunk < 1:
            raise ValueError("Invalid normalized Doppler support/chunk")
        if min(self.gp_weight, self.af_eta, self.af_gamma, self.af_chi_reference) < 0:
            raise ValueError("Loss weights must be nonnegative")
        if self.af_reference_length < 1 or not self.condition_snr_db:
            raise ValueError("Invalid reference length or SNR choices")

    @property
    def padded_length(self):
        return 256 * math.ceil(self.length / 256)

    @property
    def af_chi(self):
        return self.af_chi_reference * self.length / self.af_reference_length

    def to_dict(self):
        return asdict(self)


def _channels(value, config, grouped=False):
    result = max(2, value // config.channel_divisor)
    if grouped:
        result = max(config.cardinality,
                     math.ceil(result / config.cardinality) * config.cardinality)
    return result


def _norm(channels, length, kind):
    if kind == "batch":
        return nn.BatchNorm1d(channels)
    if kind == "layer":
        # Per sample over channel and time, never across a batch dimension.
        return nn.LayerNorm((channels, length))
    raise ValueError(kind)


class ResidualGroupedBlock(nn.Module):
    """Explicit legacy-derived cardinality choice, with critic-specific norm."""
    def __init__(self, channels, length, cardinality, norm):
        super().__init__()
        self.skip = nn.Sequential(nn.Conv1d(channels, channels, 1),
                                  _norm(channels, length, norm), nn.ReLU())
        self.path = nn.Sequential(
            nn.Conv1d(channels, channels, 1, groups=cardinality),
            _norm(channels, length, norm), nn.ReLU(),
            nn.Conv1d(channels, channels, 3, padding=1, groups=cardinality),
            _norm(channels, length, norm), nn.ReLU(),
            nn.Conv1d(channels, channels, 1),
            _norm(channels, length, norm), nn.ReLU())
        self.aggregate = nn.Sequential(_norm(channels, length, norm), nn.ReLU())

    def forward(self, x):
        return self.aggregate(self.skip(x) + self.path(x))


class P4ConditionalGenerator(nn.Module):
    def __init__(self, config: CWGANConfig):
        super().__init__()
        self.config = config
        base_length = config.padded_length // 256
        bottleneck = _channels(128, config, True)
        self.dense = nn.Sequential(nn.Linear(config.latent_size, bottleneck * base_length),
                                   nn.BatchNorm1d(bottleneck * base_length), nn.ReLU())
        down = []
        previous = 2
        for value in (4, 8, 16, 32, 64, 128, 128, 128):
            current = _channels(value, config, value == 128)
            down.extend((nn.Conv1d(previous, current, 2, stride=2),
                         nn.BatchNorm1d(current), nn.ReLU()))
            previous = current
        self.condition = nn.Sequential(*down)
        up = []
        previous, length = 2 * bottleneck, base_length
        for value in (128, 64, 64, 64, 64, 64, 64, 64):
            current = _channels(value, config, True)
            length *= 2
            up.extend((nn.ConvTranspose1d(previous, current, 2, stride=2),
                       ResidualGroupedBlock(current, length, config.cardinality, "batch")))
            previous = current
        self.stem = nn.Sequential(*up)
        self.output = nn.Conv1d(previous, 2, 1)
        self.bottleneck = bottleneck
        self.base_length = base_length

    def forward(self, latent, condition):
        c = self.config
        if condition.shape != (latent.shape[0], 2, c.length):
            raise ValueError("Expected condition [batch,2,length]")
        if latent.shape[1:] != (c.latent_size,):
            raise ValueError("Expected latent [batch,latent_size]")
        y = F.pad(condition, (0, c.padded_length - c.length))
        z = self.dense(latent).reshape(latent.shape[0], self.bottleneck, self.base_length)
        value = self.output(self.stem(torch.cat((z, self.condition(y)), dim=1)))
        return 2 * torch.tanh(value[..., :c.length] / 2)


class ConditionalCritic(nn.Module):
    def __init__(self, config: CWGANConfig):
        super().__init__()
        self.config = config
        first_channels = _channels(16, config)
        length = config.padded_length // 2
        def branch():
            return nn.Sequential(nn.Conv1d(2, first_channels, 2, stride=2),
                                 _norm(first_channels, length, "layer"), nn.ReLU())
        self.waveform, self.condition = branch(), branch()
        stem = []
        previous = first_channels * 2
        for value in (64, 128, 256, 512):
            current = _channels(value, config, True)
            length //= 2
            stem.extend((nn.Conv1d(previous, current, 2, stride=2),
                         ResidualGroupedBlock(current, length, config.cardinality, "layer")))
            previous = current
        self.stem = nn.Sequential(*stem)
        self.output = nn.Linear(previous * length, 1)

    def forward(self, waveform, condition):
        c = self.config
        if waveform.ndim != 3 or waveform.shape[1:] != (2, c.length):
            raise ValueError("Expected waveform [batch,2,length]")
        if condition.shape != waveform.shape:
            raise ValueError("Condition must match waveform shape")
        pad = (0, c.padded_length - c.length)
        combined = torch.cat((self.waveform(F.pad(waveform, pad)),
                              self.condition(F.pad(condition, pad))), dim=1)
        return self.output(self.stem(combined).flatten(1)).squeeze(-1)


def iq_to_complex(iq):
    if iq.ndim != 3 or iq.shape[1] != 2:
        raise ValueError("Expected IQ [batch,2,length]")
    return torch.complex(iq[:, 0], iq[:, 1])


def p4_conditioned_batch(config, batch_size, *, generator, device="cpu", dtype=torch.float32):
    """Clean fixed P4 targets; independent noisy P4 conditions and Gaussian z.

    Sampling happens on the RNG's device and is then moved to the requested
    model device. No global RNG, raw legacy code, or real RF data is used.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    source_device = generator.device
    # Form the deterministic polynomial phase in float64 before casting IQ;
    # float32 n^2 would accumulate avoidable long-code phase roundoff.
    n = torch.arange(config.length, dtype=torch.float64, device=source_device)
    phase = torch.pi * n.square() / config.length - torch.pi * n
    clean = torch.stack((phase.cos(), phase.sin())).to(dtype).unsqueeze(0).expand(batch_size, -1, -1)
    choices = torch.tensor(config.condition_snr_db, dtype=dtype, device=source_device)
    indices = torch.randint(len(choices), (batch_size,), device=source_device, generator=generator)
    snr = choices[indices]
    sigma = torch.sqrt(0.5 * torch.pow(10., -snr / 10))
    noise = torch.randn((batch_size, 2, config.length), dtype=dtype,
                        device=source_device, generator=generator) * sigma[:, None, None]
    z = torch.randn((batch_size, config.latent_size), dtype=dtype,
                    device=source_device, generator=generator)
    return clean.clone().to(device), (clean + noise).to(device), z.to(device), snr.to(device)


def conditional_gradient_penalty(critic, real, fake, condition, *, generator=None, alpha=None):
    """WGAN-GP gradient only with respect to waveform; condition is held fixed."""
    if alpha is None:
        rng_device = generator.device if generator is not None else real.device
        alpha = torch.rand((real.shape[0], 1, 1), device=rng_device,
                           dtype=real.dtype, generator=generator).to(real.device)
    interpolated = (alpha * real.detach() + (1 - alpha) * fake.detach()).requires_grad_(True)
    score = critic(interpolated, condition.detach())
    gradient, = torch.autograd.grad(score.sum(), interpolated, create_graph=True)
    return (gradient.flatten(1).norm(2, dim=1) - 1).square().mean()


def ambiguity_surface(x, doppler_cycles_per_sample, delays):
    """A[f,tau] = sum_n x[n] conj(x[n-tau]) exp(+j*2*pi*f*n).

    The sum uses the entire finite waveform. FFT length is >=2*N-1, never 257
    unless that also spans the signal. Negative delays are explicit FFT indices.
    Returned complex tensor shape is [batch, doppler_count, delay_count].
    """
    if x.ndim != 2 or not x.is_complex():
        raise ValueError("Expected complex [batch,length]")
    n = x.shape[-1]
    freq = torch.as_tensor(doppler_cycles_per_sample, device=x.device, dtype=x.real.dtype)
    delays = torch.as_tensor(delays, device=x.device)
    if freq.ndim != 1 or delays.ndim != 1 or delays.dtype.is_floating_point:
        raise ValueError("Frequency/delays must be vectors, with integral delays")
    if delays.numel() == 0 or torch.any(delays.abs() >= n):
        raise ValueError("Delay outside finite support")
    nfft = 1 << (2 * n - 2).bit_length()
    phase = 2 * torch.pi * freq[:, None] * torch.arange(n, device=x.device, dtype=x.real.dtype)
    modulation = torch.polar(torch.ones_like(phase), phase)
    modulated_fft = torch.fft.fft(x[:, None, :] * modulation[None, :, :], n=nfft)
    response = torch.fft.ifft(modulated_fft * torch.fft.fft(x, n=nfft).conj()[:, None, :])
    return response.index_select(-1, delays.to(torch.long).remainder(nfft))


def af_grid(config, x):
    frequencies = torch.linspace(-config.af_doppler_limit, config.af_doppler_limit,
                                 config.af_doppler_points, device=x.device, dtype=x.real.dtype)
    frequencies[config.af_doppler_points // 2] = 0
    # N positive/zero delays preserves the paper's N x 257 image dimensions.
    # It includes every nonnegative aperiodic delay; no circular wrap survives.
    return frequencies, torch.arange(config.length, device=x.device)


def _side_chunk(x, frequencies, delays, gamma):
    af = ambiguity_surface(x, frequencies, delays)
    weights = torch.where(frequencies == 0, gamma, 1.0).square()
    weights = weights[:, None].expand(-1, len(delays)).clone()
    weights[(frequencies[:, None] == 0) & (delays[None, :] == 0)] = 0
    return (af.abs().square() * weights[None, :, :]).sum((1, 2)).mean()


def ambiguity_loss_components(x, config):
    """Differentiable Eq13--15 convention; no normalization by pixel count."""
    if x.shape[-1] != config.length:
        raise ValueError("Waveform length/config mismatch")
    main = F.relu(config.af_chi - x.abs().square().sum(-1)).square().mean()
    frequencies, delays = af_grid(config, x)
    side = x.real.sum() * 0
    for f in frequencies.split(config.af_doppler_chunk):
        side = side + _side_chunk(x, f, delays, config.af_gamma)
    return {"main": main, "side": side, "total": main + side}


def ambiguity_loss_and_iq_gradient(iq, config):
    """Exact first derivative with each Doppler graph freed before next chunk.

    Detaching here permits one final generator backward with the accumulated
    waveform gradient. It is not a gradient approximation or pixel subsample.
    """
    leaf = iq.detach().requires_grad_(True)
    energy = leaf.square().sum((1, 2))
    main = F.relu(config.af_chi - energy).square().mean()
    gradient, = torch.autograd.grad(main, leaf)
    side_value = leaf.new_zeros(())
    frequencies, delays = af_grid(config, iq_to_complex(leaf))
    for f in frequencies.split(config.af_doppler_chunk):
        loss = _side_chunk(iq_to_complex(leaf), f, delays, config.af_gamma)
        part, = torch.autograd.grad(loss, leaf)
        gradient = gradient + part
        side_value = side_value + loss.detach()
    return {"main": main.detach(), "side": side_value,
            "total": main.detach() + side_value}, gradient


def parameter_counts(generator, critic):
    return {"generator": sum(p.numel() for p in generator.parameters()),
            "critic": sum(p.numel() for p in critic.parameters())}
