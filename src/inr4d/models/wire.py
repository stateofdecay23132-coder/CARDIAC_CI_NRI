"""WIRE: Wavelet Implicit Neural Representations (Saragadam et al., CVPR 2023).

Uses real Gabor wavelet activations:
    psi(x) = cos(omega_0 * (W x + b)) * exp(-(s_0 * (W x + b))^2)

Unlike SIREN's globally supported sinusoids, Gabor wavelets are localised in both space
and frequency, reducing ringing artefacts and improving robustness to MRI noise and
sparse temporal/spatial sampling.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class RealGaborLayer(nn.Module):
    """Linear layer followed by a localised real Gabor wavelet activation."""

    def __init__(self, in_features: int, out_features: int, omega_0: float = 10.0,
                 sigma_0: float = 10.0, is_first: bool = False):
        super().__init__()
        self.omega_0 = float(omega_0)
        self.sigma_0 = float(sigma_0)
        self.is_first = is_first
        self.linear = nn.Linear(in_features, out_features)
        self.reset_parameters()

    def reset_parameters(self):
        n = self.linear.in_features
        bound = 1.0 / n if self.is_first else math.sqrt(6.0 / n) / max(self.omega_0, 1.0)
        with torch.no_grad():
            self.linear.weight.uniform_(-bound, bound)
            self.linear.bias.uniform_(-1.0 / math.sqrt(n), 1.0 / math.sqrt(n))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.linear(x)
        omega = self.omega_0 * z
        scale = self.sigma_0 * z
        return torch.cos(omega) * torch.exp(-(scale * scale))


class WIRE(nn.Module):
    """Real-Gabor WIRE coordinate network with linear output head (VarPro-compatible)."""

    def __init__(self, in_features: int = 4, hidden_features: int = 256, hidden_layers: int = 3,
                 out_features: int = 1, omega_0: float = 10.0, sigma_0: float = 10.0):
        super().__init__()
        layers = [RealGaborLayer(in_features, hidden_features, omega_0, sigma_0, is_first=True)]
        for _ in range(hidden_layers):
            layers.append(RealGaborLayer(hidden_features, hidden_features, omega_0, sigma_0))
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(hidden_features, out_features)
        bound = math.sqrt(6.0 / hidden_features) / max(omega_0, 1.0)
        with torch.no_grad():
            self.head.weight.uniform_(-bound, bound)
            self.head.bias.zero_()

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(coords))
