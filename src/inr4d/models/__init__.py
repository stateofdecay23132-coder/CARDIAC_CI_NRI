"""Coordinate networks and time encodings. See docs/PROJECT_PLAN.md, section 3."""

from inr4d.models.fourier_mlp import FourierMLP, ReLUMLP
from inr4d.models.kplanes import KPlanesField
from inr4d.models.lowrank_siren import LowRankSIREN, PeriodicTemporalBasis, SplineTemporalBasis
from inr4d.models.motion_inr import DiffeomorphicMotionField
from inr4d.models.multihead import MultiHeadCardiacField, train_multihead
from inr4d.models.siren import SIREN, count_parameters
from inr4d.models.temporal import NeuralField, TimeEncoding
from inr4d.models.wire import WIRE, RealGaborLayer


def build_field(model="siren", time_mode="scaled", time_scale=0.25, num_frames=30,
                hidden_features=256, hidden_layers=3, omega_0=30.0, seed=0, z_scale=1.0,
                fourier_freqs=64, fourier_sigma=10.0, rank=8, num_harmonics=4,
                wire_sigma=10.0, temporal_smooth=1e-4, freeze_temporal=False,
                temporal_basis="fourier"):
    """Create a NeuralField or standalone 4D coordinate architecture.

    Supported models:
      - 'siren'   : SIREN (Sitzmann et al. 2020)
      - 'relu'    : Plain ReLU MLP (control)
      - 'fourier' : ReLU MLP + random Gaussian Fourier features (Tancik et al. 2020)
      - 'wire'    : Real Gabor Wavelet INR (Saragadam et al. 2023)
      - 'lowrank' : Low-Rank Factorised 3D SIREN x Periodic/Spline Temporal Basis (Continuous SVD)
      - 'kplanes' : Multi-scale 4D K-Planes / HexPlane tensor factorisation (Fridovich-Keil et al. 2023)
    """
    import torch

    torch.manual_seed(seed)
    if model == "lowrank":
        return LowRankSIREN(
            rank=rank,
            num_harmonics=num_harmonics,
            num_frames=num_frames,
            hidden_features=hidden_features,
            hidden_layers=hidden_layers,
            omega_0=omega_0,
            z_scale=z_scale,
            temporal_smooth=temporal_smooth,
            freeze_temporal=freeze_temporal,
            basis=temporal_basis,
        )
    if model == "kplanes":
        return KPlanesField()
    if model == "motion":
        return DiffeomorphicMotionField(
            num_frames=num_frames,
            time_scale=time_scale,
            z_scale=z_scale,
            hidden_features=hidden_features,
            hidden_layers=hidden_layers,
            omega_0=omega_0,
        )

    enc = TimeEncoding(time_mode, time_scale, num_frames, z_scale)
    if model == "siren":
        net = SIREN(enc.out_features, hidden_features, hidden_layers, 1, omega_0, omega_0)
    elif model == "relu":
        net = ReLUMLP(enc.out_features, hidden_features, hidden_layers, 1)
    elif model == "fourier":
        net = FourierMLP(enc.out_features, hidden_features, hidden_layers, 1, num_frequencies=fourier_freqs,
                         sigma=fourier_sigma, seed=seed)
    elif model == "wire":
        net = WIRE(enc.out_features, hidden_features, hidden_layers, 1, omega_0=omega_0, sigma_0=wire_sigma)
    else:
        raise ValueError(f"unknown model {model!r}")
    return NeuralField(enc, net)


__all__ = [
    "SIREN",
    "FourierMLP",
    "ReLUMLP",
    "WIRE",
    "RealGaborLayer",
    "LowRankSIREN",
    "PeriodicTemporalBasis",
    "SplineTemporalBasis",
    "KPlanesField",
    "DiffeomorphicMotionField",
    "MultiHeadCardiacField",
    "train_multihead",
    "TimeEncoding",
    "NeuralField",
    "build_field",
    "count_parameters",
]
