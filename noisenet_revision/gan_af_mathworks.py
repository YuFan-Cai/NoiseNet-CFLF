"""PyTorch adaptation of the MathWorks GAN-AF example.

The critic uses normalized ambiguity magnitudes in a central Doppler
window to limit memory use.
"""
from __future__ import annotations
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

FAMILIES = ('Frank', 'P1', 'P2', 'P3', 'P4', 'Zadoff-Chu')


def phase_code(family, length, root=1):
    """Generate one phase code, taking a length-N prefix for square families.

    P1, P2 and positive-phase Zadoff–Chu follow PhaseCodedWaveform.
    The separate Frank baseline uses a fixed 100-chip code.
    """
    if family not in FAMILIES or length < 2:
        raise ValueError('Unknown family or invalid length')
    k = np.arange(length, dtype=np.float64)
    if family in ('Frank', 'P1', 'P2'):
        m = math.ceil(math.sqrt(length))
        if family == 'P2' and m % 2:
            m += 1
        row = np.arange(m)[:, None]
        col = np.arange(m)[None, :]
        if family == 'Frank':
            cycles = row * col / m
        elif family == 'P1':
            cycles = -(0.5 * (m - 1) - row) * (row * m + col) / m
        else:
            cycles = (0.5 * (m - 1) - row) * (0.5 * (m - 1) - col) / m
        phase = 2 * np.pi * cycles.ravel()[:length]
    elif family == 'P3':
        phase = np.pi * k * k / length
    elif family == 'P4':
        phase = np.pi * k * (k - length) / length
    else:
        if not isinstance(root, int) or root < 1 or math.gcd(length, root) != 1:
            raise ValueError('Zadoff-Chu root must be positive and coprime to N')
        phase = np.pi * root * k * (k + length % 2) / length
    return np.exp(1j * phase).astype(np.complex128)


def create_training_bank(length, count=13700, seed=141):
    """Fixed synthetic bank using the six-family public data recipe."""
    rng = np.random.default_rng(seed)
    family_ids = rng.integers(0, len(FAMILIES), size=count)
    roots = np.array([q for q in (1, 5, 7) if math.gcd(length, q) == 1])
    zc_roots = rng.choice(roots, size=count)
    bank = np.empty((count, length), dtype=np.complex64)
    templates = {
        (f, q): phase_code(f, length, int(q))
        for f in FAMILIES
        for q in (roots if f == 'Zadoff-Chu' else [1])
    }
    for i in range(count):
        f = FAMILIES[family_ids[i]]
        q = int(zc_roots[i]) if f == 'Zadoff-Chu' else 1
        bank[i] = templates[f, q] * np.exp(1j * rng.uniform(-np.pi / 8, np.pi / 8, size=length))
    return bank, family_ids, np.where(family_ids == 5, zc_roots, 0)


class SameTranspose(nn.Module):
    """MATLAB 'same' cropping: odd excess is removed on bottom/right."""

    def __init__(self, cin, cout, width_stride):
        super().__init__()
        self.conv = nn.ConvTranspose2d(cin, cout, 5, stride=(1, width_stride), padding=0)
        self.width_stride = width_stride

    def forward(self, x):
        h, w = x.shape[-2:]
        y = self.conv(x)
        left = (5 - self.width_stride) // 2
        return y[..., 2 : 2 + h, left : left + w * self.width_stride]


class Generator(nn.Module):
    def __init__(
        self,
        length,
        latent_dim=128,
        fc_width=4096,
        project_channels=128,
        channels=(512, 256, 128, 64, 32),
    ):
        super().__init__()
        if length < 2 or len(channels) != 5:
            raise ValueError('Expected N>=2 and five upsampling blocks')
        self.length, self.latent_dim = length, latent_dim
        self.initial_width = math.ceil(length / 32)
        self.project_channels = project_channels
        self.fc = nn.Linear(latent_dim, fc_width)
        self.project = nn.Linear(fc_width, 2 * self.initial_width * project_channels)
        layers = []
        cin = project_channels
        for c in channels:
            layers.extend([SameTranspose(cin, c, 2), nn.LeakyReLU(0.3)])
            cin = c
        layers.extend([SameTranspose(cin, 1, 1), nn.LeakyReLU(0.3)])
        self.convs = nn.Sequential(*layers)
        self.apply(glorot)

    def forward(self, z):
        if z.ndim != 2 or z.shape[-1] != self.latent_dim:
            raise ValueError('Expected [B,latent_dim]')
        v = self.project(self.fc(z))
        # MATLAB reshape([2,width,channels,batch]) is column-major.
        x = v.reshape(-1, self.project_channels, self.initial_width, 2).transpose(-1, -2)
        iq = self.convs(x)[:, 0, :, : self.length]
        norm = torch.linalg.vector_norm(iq, dim=1, keepdim=True)
        if bool((norm <= 0).any()):
            raise FloatingPointError('Zero I/Q chip before constant-modulus mapping')
        iq = iq / norm
        return torch.complex(iq[:, 0], iq[:, 1])


def glorot(layer):
    if isinstance(layer, (nn.Linear, nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.xavier_uniform_(layer.weight)
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)


class Critic(nn.Module):
    def __init__(self, length, doppler_points=129, base_channels=64, dropout=0.3):
        super().__init__()
        h, w = doppler_points, 2 * length - 1
        layers = []
        cin = 1
        for c in (base_channels, 2 * base_channels, 4 * base_channels, 8 * base_channels):
            layers.extend(
                [nn.Conv2d(cin, c, 6, stride=2, padding=2), nn.LeakyReLU(0.3), nn.Dropout(dropout)]
            )
            cin = c
            h //= 2
            w //= 2
        if min(h, w) < 1:
            raise ValueError('AF image too small for four critic convolutions')
        self.features = nn.Sequential(*layers)
        self.head = nn.Linear(cin * h * w, 1)
        self.expected_shape = (doppler_points, 2 * length - 1)
        self.apply(glorot)

    def forward(self, af):
        if af.ndim != 4 or af.shape[1] != 1 or tuple(af.shape[-2:]) != self.expected_shape:
            raise ValueError('Expected [B,1,Doppler,2N-1] magnitude AF')
        return self.head(self.features(af).flatten(1)).squeeze(1)


def ambiguity_magnitude(x, nu_grid):
    """A(f,k)=|sum x[n] conj(x[n-k]) exp(+j2pi*f*n/fs)| / E.

    nu=f*T, T=N/fs. ALL N samples and all lags -(N-1)..N-1 are
    included. FFT merely evaluates the finite linear correlations.
    """
    if x.ndim != 2 or not x.is_complex():
        raise ValueError('Expected complex [B,N]')
    n = x.shape[-1]
    nu = torch.as_tensor(nu_grid, device=x.device, dtype=x.real.dtype)
    if nu.ndim != 1 or nu.numel() < 1:
        raise ValueError('Invalid Doppler grid')
    energy = x.abs().square().sum(-1)
    if bool((energy <= 0).any()):
        raise ValueError('AF requires nonzero energy')
    sample = torch.arange(n, device=x.device, dtype=x.real.dtype)
    phase = 2 * torch.pi * nu[:, None] * sample[None, :] / n
    phasor = torch.polar(torch.ones_like(phase), phase)
    fft_length = 1 << (2 * n - 2).bit_length()
    a = torch.fft.fft(x[:, None, :] * phasor[None, :, :], fft_length, dim=-1)
    b = torch.fft.fft(x, fft_length, dim=-1).conj()
    circular = torch.fft.ifft(a * b[:, None, :], dim=-1)
    full = torch.cat([circular[..., -(n - 1) :], circular[..., :n]], dim=-1)
    return (full.abs() / energy[:, None, None]).unsqueeze(1)


def critic_loss(critic, real_af, fake_af, penalty_weight=10.0, epsilon=None):
    """WGAN-GP on AF images. AFs are detached from the generator."""
    real_af = real_af.detach()
    fake_af = fake_af.detach()
    if epsilon is None:
        epsilon = torch.rand((len(real_af), 1, 1, 1), device=real_af.device, dtype=real_af.dtype)
    interpolated = (epsilon * real_af + (1 - epsilon) * fake_af).requires_grad_(True)
    pred = critic(interpolated)
    gradient = torch.autograd.grad(pred.sum(), interpolated, create_graph=True)[0]
    norms = gradient.flatten(1).norm(2, dim=1)
    penalty = (norms - 1).square().mean()
    wasserstein = critic(fake_af).mean() - critic(real_af).mean()
    return (
        wasserstein + penalty_weight * penalty,
        {
            'wasserstein': wasserstein,
            'gradient_penalty': penalty,
            'gradient_norm_mean': norms.mean(),
        },
    )


def generator_loss(generator, critic, z, nu_grid):
    return -critic(ambiguity_magnitude(generator(z), nu_grid)).mean()
