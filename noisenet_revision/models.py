"""The manuscript dual-output network and explicit same-objective controls."""
import math
import torch
from torch import nn

from .baselines import gaussian


def p4_tensor(length):
    n = torch.arange(length, dtype=torch.float64)
    return torch.exp(1j * (math.pi * n.square() / length - math.pi * n)).to(torch.complex64)


class Block(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(input_size, output_size, bias=False),
                                    nn.LayerNorm(output_size), nn.PReLU(),
                                    nn.Linear(output_size, output_size, bias=False))

    def forward(self, value):
        return self.layers(value)


class NoiseNet(nn.Module):
    def __init__(self, length, prior="none", compact_width=None):
        super().__init__()
        self.length = length
        if compact_width is None:
            self.trunk = nn.Sequential(Block(length, length), Block(length, 2 * length),
                                       Block(2 * length, 2 * length))
        else:
            # An architecture control, not a claimed reproduction of a published baseline.
            self.trunk = nn.Sequential(Block(length, compact_width),
                                       Block(compact_width, compact_width),
                                       nn.Linear(compact_width, 2 * length))
        self.amplitude_a = nn.Parameter(torch.ones(length))
        self.amplitude_b = nn.Parameter(torch.ones(length))
        self.register_buffer("prior", p4_tensor(length) if prior == "p4"
                             else torch.ones(length, dtype=torch.complex64))

    def forward(self, latent):
        # Tensor Core matmuls may use FP16; complex phase/FFT physics remains FP32.
        phase_a, phase_b = self.trunk(latent).float().chunk(2, dim=-1)
        candidate = self.amplitude_a * torch.exp(1j * phase_a) * self.prior
        residual = self.amplitude_b * torch.exp(1j * phase_b)
        return candidate, candidate - residual


class DirectPairs(nn.Module):
    """Explicit complex waveform/filter variables; a finite bank in diversity mode."""
    def __init__(self, length, count=1, prior="none", seed=0, initialization="legacy"):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        if initialization not in {"legacy", "gaussian"}:
            raise ValueError("Unknown direct initialization")
        if initialization == "gaussian":
            if prior != "none":
                raise ValueError("Gaussian initialization requires prior=none")
            # A fixed, saved waveform reference, distinct from receiver noise
            # and the legacy constant-modulus random-phase initialization.
            initial = torch.stack([torch.as_tensor(gaussian(length, seed + i),
                                                   dtype=torch.complex64)
                                   for i in range(count)])
        elif prior == "p4":
            initial = p4_tensor(length).expand(count, -1).clone()
            if count > 1:
                initial *= torch.exp(0.1j * torch.randn(count, length, generator=gen))
        else:
            initial = torch.exp(2j * math.pi * torch.rand(count, length, generator=gen))
        self.tx = nn.Parameter(torch.view_as_real(initial).clone())
        self.rx = nn.Parameter(torch.view_as_real(initial).clone())
        self.count = count
        self.length = length

    def forward(self, indices):
        return torch.view_as_complex(self.tx)[indices], torch.view_as_complex(self.rx)[indices]


def make_model(config):
    if config.freeze_transmit and config.architecture != "direct":
        raise ValueError("freeze_transmit is supported only for architecture=direct")
    if config.architecture == "direct":
        model = DirectPairs(config.length, config.direct_bank_size, config.prior, config.seed,
                            config.direct_initialization)
        # Fix the initialized raw waveform; the shared final constraint operator
        # still projects/normalizes it in training, validation and export.
        if config.freeze_transmit:
            model.tx.requires_grad_(False)
        return model
    return NoiseNet(config.length, config.prior,
                    config.compact_width if config.architecture == "compact_mlp" else None)
