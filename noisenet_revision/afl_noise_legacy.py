"""AFL Eq. (7), with the supplied one-token complex CTF implementation.

This is an explicit repair/adaptation of the supplied AFL_Noise/model.py,
not a newly designed time-token Transformer. No learned receiver, receive
noise objective or training-time spectral constraint is introduced.
"""
from __future__ import annotations

import copy
import math
import numpy as np
import torch
from torch import nn


class ComplexLinear(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.real_linear = nn.Linear(n, n, bias=False)
        self.imag_linear = nn.Linear(n, n, bias=False)

    def forward(self, x):
        return torch.complex(self.real_linear(x.real) - self.imag_linear(x.imag),
                             self.real_linear(x.imag) + self.imag_linear(x.real))


class ComplexDropout(nn.Module):
    """Preserve the legacy magnitude/phase operation without in-place writes."""
    def __init__(self, p=0.):
        super().__init__()
        self.drop = nn.Dropout(p)

    def forward(self, x):
        shifted = torch.complex(x.real, x.imag + 1e-10)
        mag, phase = self.drop(shifted.abs()), shifted.angle()
        return torch.complex(mag * phase.cos(), mag * phase.sin())


class ComplexLayerNorm(nn.Module):
    def __init__(self, n, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.empty(n, 3))
        self.bias = nn.Parameter(torch.zeros(n, 2))
        nn.init.constant_(self.weight[:, :2], math.sqrt(2.))
        nn.init.zeros_(self.weight[:, 2])

    def forward(self, x):
        r, i = x.real, x.imag
        r = r - r.mean(-1, keepdim=True)
        i = i - i.mean(-1, keepdim=True)
        crr = r.square().mean(-1, keepdim=True) + self.eps
        cii = i.square().mean(-1, keepdim=True) + self.eps
        cri = (r * i).mean(-1, keepdim=True)
        s = (crr * cii - cri.square()).sqrt()
        inv = 1. / (s * (cii + crr + 2 * s).sqrt())
        rr, ii, ri = (cii + s) * inv, (crr + s) * inv, -cri * inv
        a, b = rr * r + ri * i, ii * i + ri * r
        a = self.weight[:, 0] * a + self.weight[:, 2] * b + self.bias[:, 0]
        # Deliberately retain the supplied layer's sequential affine convention:
        # its imaginary output uses the already transformed real output.
        b = self.weight[:, 2] * a + self.weight[:, 1] * b + self.bias[:, 1]
        return torch.complex(a, b)


class ComplexScaledDotProductAttention(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.temperature = math.sqrt(n)
        self.dropout = nn.Dropout(.1)

    def forward(self, q, k, v):
        scores = ((q / self.temperature) @ k.conj().transpose(-1, -2)).abs()
        weights = self.dropout(scores.softmax(-1))
        return torch.complex(weights @ v.real, weights @ v.imag), weights


class ComplexMultiHeadAttention(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.w_qs, self.w_ks, self.w_vs, self.fc = [ComplexLinear(n) for _ in range(4)]
        self.attention = ComplexScaledDotProductAttention(n)
        self.dropout = ComplexDropout()
        self.layer_norm = ComplexLayerNorm(n)

    def forward(self, x):
        q, k, v = [layer(x).unsqueeze(1) for layer in (self.w_qs, self.w_ks, self.w_vs)]
        out, weights = self.attention(q, k, v)
        out = self.dropout(self.fc(out.squeeze(1)))
        return self.layer_norm(out + x), weights


class ComplexPositionwiseFeedForward(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.w_1, self.w_2 = ComplexLinear(n), ComplexLinear(n)
        self.l_norm, self.dropout = ComplexLayerNorm(n), ComplexDropout()

    def forward(self, x):
        return self.l_norm(x + self.dropout(self.w_2(self.w_1(x))))


class ComplexSelfAttention(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.slf_attn = ComplexMultiHeadAttention(n)
        self.pos_ffn = ComplexPositionwiseFeedForward(n)

    def forward(self, x):
        x, weights = self.slf_attn(x)
        return self.pos_ffn(x), weights


class ComplexTransformerLayer(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.self_attn = ComplexSelfAttention(n)
        self.linear1, self.linear2 = ComplexLinear(n), ComplexLinear(n)
        self.dropout, self.dropout1, self.dropout2 = [ComplexDropout() for _ in range(3)]
        self.norm1, self.norm2 = ComplexLayerNorm(n), ComplexLayerNorm(n)

    def forward(self, x):
        x = self.norm1(x + self.dropout1(self.self_attn(x)[0]))
        h = self.linear1(x)
        h = torch.complex(h.real.relu(), h.imag.relu())
        return self.norm2(x + self.dropout2(self.linear2(self.dropout(h))))


class PositionalEncoding(nn.Module):
    def __init__(self, n):
        super().__init__()
        # Legacy code always uses position zero for one independent waveform.
        # No unused 5000-position buffer or index-dependent batch encoding.
        pe = torch.zeros(1, 1, n)
        pe[..., 1::2] = 1.
        self.register_buffer('pe', pe)
        self.dropout = ComplexDropout()

    def forward(self, x):
        return self.dropout(x + self.pe)


class Encoder(nn.Module):
    def __init__(self, n):
        super().__init__()
        layer = ComplexTransformerLayer(n)
        # nn.TransformerEncoder clones one initialized layer in the old code.
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(3)])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class AFLNoiseLegacy(nn.Module):
    def __init__(self, length):
        super().__init__()
        if not isinstance(length, int) or length < 2:
            raise ValueError('length must be an integer >= 2')
        self.length = length
        self.pos = PositionalEncoding(length)
        self.dense_layers = Encoder(length)
        self.head = ComplexLinear(length)

    def forward(self, x):
        if x.ndim != 2 or x.shape[-1] != self.length or not x.is_complex():
            raise ValueError('Expected complex [independent_waveforms, length]')
        # B independent sequences, each containing ONE token of N features.
        # This reproduces separate legacy [1,1,N] calls without batch mixing.
        return self.head(self.dense_layers(self.pos(x[:, None, :]))).squeeze(1)


def afl_terms(x, alpha=1.):
    """Paper Eq. (7), per waveform. FFT is exact aperiodic ACF at 2N-1."""
    if x.ndim < 1 or not x.is_complex() or x.shape[-1] < 2:
        raise ValueError('Expected complex waveform(s), length >= 2')
    if not math.isfinite(alpha) or alpha < 0:
        raise ValueError('alpha must be finite and nonnegative')
    n = x.shape[-1]
    power = x.abs().square()
    energy = power.sum(-1)
    if not bool(torch.isfinite(energy).all()) or bool((energy <= 0).any()):
        raise ValueError('Waveform energy must be finite and positive')
    spectrum = torch.fft.fft(x, 2 * n - 1)
    correlation = torch.fft.ifft(spectrum.abs().square())
    lr = correlation.abs().square().sum(-1) / energy.square()
    lf = torch.fft.fft(power, 2 * n - 1).abs().sum(-1) / energy
    return {'combined': (alpha * lr + lf) / (alpha + 1.) - 1.,
            'range_excess': lr - 1., 'velocity_excess': lf - 1.,
            'legacy_range_selection': (lr - 1.) * 1000. / (2 * n - 2)}


def sample_inputs(length, count, rng, *, fs_hz=245.6e6, bandwidth_hz=100e6,
                  nominal_duration_s=None, phase_coefficient=1., rayleigh_scale=.5):
    """Paper Eq. (3), with all input randomness generated on the CPU.

    Nominal duration defaults to the supplied experiment's 1/10 us at
    N=247/2457. Physical evaluation retains fs; their small time-grid
    discrepancy is explicitly reported by the training CLI.
    """
    if length < 2 or count < 1 or fs_hz <= 0 or bandwidth_hz <= 0 or rayleigh_scale <= 0:
        raise ValueError('Invalid sampling parameters')
    duration = nominal_duration_s
    if duration is None:
        duration = {247: 1e-6, 2457: 1e-5}.get(length, (length - 1) / fs_hz)
    if not math.isfinite(duration) or duration <= 0 or not math.isfinite(phase_coefficient):
        raise ValueError('Invalid duration or phase coefficient')
    t = np.linspace(-duration / 2, duration / 2, length)
    amp = rng.rayleigh(rayleigh_scale, size=(count, length))
    perturbation = phase_coefficient * rng.uniform(-np.pi, np.pi, size=(count, length))
    phase = np.pi * bandwidth_hz / duration * t ** 2 + perturbation
    return (amp * np.exp(1j * phase)).astype(np.complex64)
