"""Independent implementation of the core of Saarinen & Koivunen, MLSP 2023.

Paper: doi:10.1109/MLSP55844.2023.10285933. This is not author code and has
not yet reproduced the reported results. See W09_GAN2023_implementation_notes.md
for the paper-to-code map, unresolved critic-layout detail, and Eq. (5) repair.
All public waveform tensors use real IQ layout [batch, time, 2]. No receiver,
frequency projection, trainer, or automatic hyperparameter sweep is included.
"""
from dataclasses import asdict, dataclass
import math
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F


PAPER_DOI = "10.1109/MLSP55844.2023.10285933"
PAPER_URL = "https://acris.aalto.fi/ws/portalfiles/portal/171614595/MIMO_GAN_Synthesis.pdf"


@dataclass(frozen=True)
class MIMOGAN2023Config:
    """Paper defaults plus explicitly recorded implementation choices.

    hidden_size != 512 or critic_channels != 128 is a reduced/debug architecture,
    not the paper architecture. Training-update budget is deliberately absent:
    the inspected paper reports the D:G ratio, but not a total update count.
    """

    length: int = 31
    num_classes: int = 31
    hidden_size: int = 512
    critic_channels: int = 128
    lambda_gp: float = 10.0
    lambda_orth: float = 0.65
    critic_noise_std: float = 0.2
    learning_rate: float = 1e-4
    critic_steps: int = 5
    oppermann_m: float = 2.0
    oppermann_p: float = 1.0
    oppermann_n_center: float = 2.007
    oppermann_n_delta: float = 0.005
    oppermann_n_step: float = 0.001
    # The following defaults resolve details not specified in the paper.
    latent_distribution: str = "standard_normal"
    leaky_relu_slope: float = 0.2
    normalization_epsilon: float = 1e-12
    upsample_mode: str = "nearest"
    critic_layout: str = "same_2d_mean_iq"

    def __post_init__(self):
        for name in ("length", "num_classes", "hidden_size", "critic_channels", "critic_steps"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.length < 2:
            raise ValueError("Oppermann family requires length >= 2")
        for name in ("lambda_gp", "lambda_orth", "critic_noise_std", "oppermann_n_delta"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        for name in ("learning_rate", "oppermann_n_step", "normalization_epsilon"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("oppermann_m", "oppermann_p", "oppermann_n_center", "leaky_relu_slope"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if self.leaky_relu_slope < 0:
            raise ValueError("leaky_relu_slope must be nonnegative")
        if self.latent_distribution != "standard_normal":
            raise ValueError("Only the documented standard_normal latent choice is implemented")
        if self.upsample_mode != "nearest" or self.critic_layout != "same_2d_mean_iq":
            raise ValueError("Unsupported critic implementation choice")
        intervals = self.oppermann_n_delta / self.oppermann_n_step
        if not math.isclose(intervals, round(intervals), rel_tol=0, abs_tol=1e-8):
            raise ValueError("oppermann_n_delta must be an integer multiple of n_step")

    def to_dict(self):
        return asdict(self)

    @property
    def uses_paper_network_widths(self):
        return self.hidden_size == 512 and self.critic_channels == 128


def _check_iq(value, name="waveforms"):
    if value.ndim != 3 or value.shape[-1] != 2 or min(value.shape[:2]) < 1:
        raise ValueError(f"{name} must have nonempty shape [batch, time, 2]")
    if not value.is_floating_point():
        raise TypeError(f"{name} must be a real floating-point IQ tensor")


def iq_to_complex(waveforms):
    """Convert [B,N,2] real IQ to [B,N] complex, preserving differentiation."""
    _check_iq(waveforms)
    if waveforms.dtype not in (torch.float32, torch.float64):
        raise TypeError("Complex physics requires float32 or float64 IQ")
    return torch.view_as_complex(waveforms.contiguous())


def complex_to_iq(waveforms):
    if waveforms.ndim != 2 or not waveforms.is_complex() or min(waveforms.shape) < 1:
        raise ValueError("waveforms must have nonempty complex shape [batch, time]")
    return torch.view_as_real(waveforms.resolve_conj()).contiguous()


def make_oppermann_dataset(config=None, *, device="cpu", dtype=torch.float32):
    """Eq. (7), n-major / k-minor order; native output shape is [330,31,2].

    The native data enumerate k=1,...,N-1 and chip index i=0,...,N-1.
    These are not all distinct: for native m=2,p=1 and odd N, k and N-k
    produce identical codes. Keep the printed formula and all rows; do not
    silently deduplicate or reinterpret the paper's maximal-family statement.
    Phase construction uses float64 before the requested final cast. At composite
    lengths the formula remains defined, but maximal-family claims do not follow.
    No augmentation is baked into this finite deterministic training dataset.
    """
    config = config or MIMOGAN2023Config()
    if dtype not in (torch.float32, torch.float64):
        raise TypeError("Training data dtype must be float32 or float64")
    intervals = round(config.oppermann_n_delta / config.oppermann_n_step)
    ns = config.oppermann_n_center + config.oppermann_n_step * torch.arange(
        -intervals, intervals + 1, dtype=torch.float64)
    k = torch.arange(1, config.length, dtype=torch.float64)[None, :, None]
    chip = torch.arange(1, config.length + 1, dtype=torch.float64)[None, None, :]
    phase = math.pi * (k.pow(config.oppermann_m) * chip.pow(config.oppermann_p)
                       + chip.pow(ns[:, None, None])) / config.length
    phase = phase + math.pi * k * chip  # exact (-1)**(k*(i+1)) phase factor
    values = torch.stack((torch.cos(phase), torch.sin(phase)), dim=-1)
    return values.reshape(-1, config.length, 2).to(device=device, dtype=dtype)


def sample_generator_inputs(config=None, batch_size=None, *, device="cpu",
                            dtype=torch.float32, generator: Optional[torch.Generator] = None):
    """Standard-normal latent [B,N] and distinct integer labels [B].

    Draw order is latent then label permutation. Native B=K=N=31 has each label
    exactly once. A supplied torch.Generator must match the requested device.
    """
    config = config or MIMOGAN2023Config()
    batch_size = config.num_classes if batch_size is None else batch_size
    if isinstance(batch_size, bool) or not isinstance(batch_size, int):
        raise ValueError("batch_size must be an integer")
    if not 1 <= batch_size <= config.num_classes:
        raise ValueError("Distinct class labels require 1 <= batch_size <= num_classes")
    if dtype not in (torch.float32, torch.float64):
        raise TypeError("Latent dtype must be float32 or float64")
    latent = torch.randn(batch_size, config.length, device=device, dtype=dtype,
                         generator=generator)
    labels = torch.randperm(config.num_classes, device=device, generator=generator)[:batch_size]
    return latent, labels


class MIMOGAN2023Generator(nn.Module):
    """Table 1: three sequence LSTMs, tiled one-hot labels, per-chip IQ norm."""

    def __init__(self, config=None):
        super().__init__()
        self.config = config or MIMOGAN2023Config()
        width = self.config.hidden_size
        self.lstm1 = nn.LSTM(self.config.num_classes + 1, width, batch_first=True)
        self.lstm2 = nn.LSTM(width, width, batch_first=True)
        self.lstm3 = nn.LSTM(width, 2, batch_first=True)

    def forward(self, latent, labels):
        if latent.ndim != 2 or latent.shape[1] != self.config.length or latent.shape[0] < 1:
            raise ValueError("latent must have shape [batch, config.length]")
        if not latent.is_floating_point():
            raise TypeError("latent must be a real floating-point tensor")
        if labels.ndim != 1 or labels.shape[0] != latent.shape[0] or labels.dtype != torch.long:
            raise ValueError("labels must be int64 with shape [batch]")
        if labels.device != latent.device:
            raise ValueError("labels and latent must be on the same device")
        # F.one_hot also checks the label range, without a separate CUDA sync.
        classes = F.one_hot(labels, num_classes=self.config.num_classes).to(latent.dtype)
        classes = classes[:, None, :].expand(-1, self.config.length, -1)
        features = torch.cat((latent[..., None], classes), dim=-1)
        features, _ = self.lstm1(features)
        features, _ = self.lstm2(features)
        iq, _ = self.lstm3(features)
        norm = torch.linalg.vector_norm(iq, dim=-1, keepdim=True)
        normalized = iq / norm.clamp_min(self.config.normalization_epsilon)
        fallback = torch.zeros_like(iq)
        fallback[..., 0] = 1.0
        # Only exactly/tiny zero outputs use the documented unit-real fallback.
        return torch.where(norm > self.config.normalization_epsilon, normalized, fallback)


def _same_pad_2d(value, kernel, stride):
    pads = []
    for length, window, step in zip(reversed(value.shape[-2:]), reversed(kernel), reversed(stride)):
        total = max((math.ceil(length / step) - 1) * step + window - length, 0)
        pads.extend((total // 2, total - total // 2))
    return F.pad(value, tuple(pads))


class MIMOGAN2023Critic(nn.Module):
    """Table-2-inspired critic with a disclosed resolution of omitted IQ axes.

    Keep both (36,2) Conv2D kernels literally; use SAME padding, including the IQ
    width, and average the retained width before temporal global averaging. The
    paper omits this axis/padding detail, so this is an implementation choice,
    not a verified reconstruction of the unavailable author's source code.
    """

    def __init__(self, config=None):
        super().__init__()
        self.config = config or MIMOGAN2023Config()
        channels = self.config.critic_channels
        self.conv1 = nn.Conv2d(1, channels, kernel_size=(36, 2), stride=(2, 1))
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=(36, 2), stride=(2, 1))
        self.output = nn.Linear(channels, 1)

    def forward(self, waveforms):
        _check_iq(waveforms)
        if waveforms.shape[1] != self.config.length:
            raise ValueError("waveform length differs from config.length")
        features = waveforms.unsqueeze(1).repeat_interleave(6, dim=2)
        for conv in (self.conv1, self.conv2):
            features = conv(_same_pad_2d(features, conv.kernel_size, conv.stride))
            features = F.leaky_relu(features, negative_slope=self.config.leaky_relu_slope)
        # Width reduction is explicit; temporal global average then matches GAP1D.
        features = features.mean(dim=-1).mean(dim=-1)
        return self.output(features).squeeze(-1)


def add_critic_noise(waveforms, std=0.2, *, generator: Optional[torch.Generator] = None):
    """Independent N(0,std**2) noise per real IQ component; never renormalize.

    Whether std=.2 refers to a component or total complex RMS is not specified
    by the paper. This componentwise convention is an explicit implementation
    choice. Use for both real and fake critic inputs, not for Gram evaluation.
    """
    _check_iq(waveforms)
    if not math.isfinite(std) or std < 0:
        raise ValueError("std must be finite and nonnegative")
    if std == 0:
        return waveforms
    noise = torch.randn(waveforms.shape, dtype=waveforms.dtype,
                        device=waveforms.device, generator=generator)
    return waveforms + std * noise


def gram_orthogonality_loss(waveforms):
    """Eq. (10): ||X^H X/N-I||_F, unsquared and without a batch divisor.

    Input rows are waveforms, whereas paper X stores them as columns. This
    conversion is important: the Gram matrix is complex, not an IQ-real Gram.
    """
    signals = iq_to_complex(waveforms)
    gram = signals.conj() @ signals.transpose(0, 1) / signals.shape[1]
    identity = torch.eye(signals.shape[0], dtype=gram.dtype, device=gram.device)
    return torch.linalg.vector_norm(gram - identity)


def gradient_penalty(critic, real, fake, *, generator: Optional[torch.Generator] = None):
    """Eq. (4) WGAN-GP; scalar convex interpolation and per-sample IQ L2 norm.

    Corrects printed Eq. (5)'s (theta-1)*fake to (1-theta)*fake, as required by
    the paper's straight-line description. Endpoint tensors are detached: this
    function trains the critic, not the generator. Pass consistently augmented
    real/fake endpoints if augmentation is used in the critic objective.
    """
    _check_iq(real, "real")
    _check_iq(fake, "fake")
    if real.shape != fake.shape or real.dtype != fake.dtype or real.device != fake.device:
        raise ValueError("real/fake endpoints must have equal shape, dtype, and device")
    theta = torch.rand(real.shape[0], 1, 1, dtype=real.dtype,
                       device=real.device, generator=generator)
    interpolated = (theta * real.detach() + (1.0 - theta) * fake.detach()).requires_grad_(True)
    scores = critic(interpolated)
    if scores.shape != (real.shape[0],):
        raise ValueError("critic must return one scalar per sample, shape [batch]")
    gradients, = torch.autograd.grad(scores.sum(), interpolated, create_graph=True)
    norms = torch.linalg.vector_norm(gradients.flatten(1), dim=1)
    return (norms - 1.0).square().mean()


def critic_objective(real_scores, fake_scores, gp, lambda_gp=10.0):
    """Minimize E[D(fake)]-E[D(real)]+lambda_gp*GP, as in Eq. (4)."""
    return fake_scores.mean() - real_scores.mean() + lambda_gp * gp


def generator_objective(fake_scores, waveforms, lambda_orth=0.65):
    """Minimize -E[D(fake)]+lambda_orth*L_orth, as in Eq. (12)."""
    return -fake_scores.mean() + lambda_orth * gram_orthogonality_loss(waveforms)
