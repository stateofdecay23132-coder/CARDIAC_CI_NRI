"""Low-Rank Spatiotemporal SIREN (Continuous SVD Neural Field).

Represents the 4D cine-MRI volume as a continuous low-rank factorisation:

    I(x, y, z, t) = u_0(x, y, z) + sum_{k=1}^{R} u_k(x, y, z) * v_k(t)

where:
  * u(x, y, z): R^3 -> R^{R+1} is a 3D SIREN predicting the static mean volume u_0
    and R spatial eigen-volumes u_1..u_R (with z_scale to prevent inter-slice ringing).
  * v_k(t): R -> R is a C^inf smooth periodic Fourier basis over the cardiac cycle
    phase phi(t) = 2*pi*k/T, initialised directly from the right singular vectors V
    of the Casorati matrix of the training frames (Golub & Van Loan SVD + optional
    Gavish-Donoho noise truncation).

Why this beats plain 4D SIREN on sparse frames:
  1. Temporal interpolation happens in a low-dimensional smooth periodic subspace (rank R),
     eliminating high-frequency sine ringing between sparse frames.
  2. The 3D spatial SIREN devotes 100% of its capacity to 3D anatomy instead of duplicating
     static background across time.
  3. Rank R acts as a spectral filter rejecting incoherent frame-to-frame MRI noise.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from inr4d.models.siren import SIREN


class PeriodicTemporalBasis(nn.Module):
    """Smooth periodic temporal curves v_1(t)..v_R(t) parameterised as a truncated Fourier series.

        v_k(t) = a_{k,0} + sum_{m=1}^{H} [a_{k,m} cos(m phi) + b_{k,m} sin(m phi)]

    Includes an analytical H^2 Sobolev roughness penalty (sum m^4 (a^2 + b^2)) to prevent
    oscillation between sparse observed frames.
    """

    def __init__(self, rank: int = 8, num_harmonics: int = 4, num_frames: int = 30,
                 smooth_weight: float = 1e-4, freeze: bool = False):
        super().__init__()
        self.rank = int(rank)
        self.num_harmonics = int(num_harmonics)
        self.num_frames = int(num_frames)
        self.smooth_weight = float(smooth_weight)
        # Basis dimension: 1 (DC) + 2 * H (cos, sin)
        self.n_basis = 1 + 2 * self.num_harmonics
        # Coefficients [n_basis, rank]
        coeffs = torch.zeros(self.n_basis, self.rank)
        # Sensible orthogonal default init before SVD initialisation
        for k in range(self.rank):
            idx = 1 + (k % (self.n_basis - 1)) if self.n_basis > 1 else 0
            coeffs[idx, k] = 1.0
        self.coeffs = nn.Parameter(coeffs, requires_grad=not freeze)
        # Precompute harmonic roughness weights m^4 for Sobolev H^2 penalty
        w = [0.0]
        for m in range(1, self.num_harmonics + 1):
            w.extend([float(m ** 4), float(m ** 4)])
        self.register_buffer("harmonic_weights", torch.tensor(w, dtype=torch.float32).unsqueeze(1))

    def _design(self, t_norm: torch.Tensor) -> torch.Tensor:
        """t_norm: [B, 1] in [-1, 1] -> Fourier basis matrix [B, 1 + 2H]."""
        T = float(self.num_frames)
        k = (t_norm + 1.0) * (T - 1.0) / 2.0
        phi = 2.0 * math.pi * k / T
        cols = [torch.ones_like(phi)]
        for m in range(1, self.num_harmonics + 1):
            cols.append(torch.cos(m * phi))
            cols.append(torch.sin(m * phi))
        return torch.cat(cols, dim=-1)

    def forward(self, t_norm: torch.Tensor) -> torch.Tensor:
        """Return v(t) of shape [B, rank]."""
        return self._design(t_norm) @ self.coeffs

    def reg_loss(self) -> torch.Tensor:
        if self.smooth_weight <= 0.0:
            return self.coeffs.new_zeros(())
        return self.smooth_weight * torch.mean(self.harmonic_weights * (self.coeffs ** 2))

    @torch.no_grad()
    def init_from_svd(
        self,
        known_block: np.ndarray,
        known_frames,
        shrink: str = "none",
        dense_points: int = 128,
    ) -> dict:
        """Initialise Fourier coefficients from the right singular vectors V of known frames.

        Uses periodic cubic spline interpolation of V onto a dense uniform phase grid, then
        projects onto the truncated Fourier basis (avoiding Runge oscillation on non-uniform
        frame grids like [0, 4, 8, ..., 28, 29]).
        """
        from scipy.interpolate import CubicSpline

        from inr4d.matrix.decompositions import gavish_donoho_hard_coeff, marchenko_pastur_median

        arr = np.asarray(known_block, dtype=np.float64)
        h, w, d, nk = arr.shape
        kf = np.asarray(known_frames, dtype=np.float64)
        order = np.argsort(kf)
        kf = kf[order]
        M = arr[..., order].reshape(h * w * d, nk)
        Mc = M - M.mean(axis=1, keepdims=True)
        _, s, Vt = np.linalg.svd(Mc, full_matrices=False)

        # Optional Gavish-Donoho spectral truncation to report signal rank
        s_use = s.copy()
        gd_rank = len(s)
        if shrink in ("optimal_shrink", "hard") and nk >= 3:
            m_rows = Mc.shape[0]
            s_nz = s[:-1]
            beta = float(len(s_nz)) / float(m_rows)
            mu = marchenko_pastur_median(beta)
            sigma = float(np.median(s_nz)) / max(np.sqrt(m_rows * mu), 1e-12)
            scale = sigma * np.sqrt(m_rows)
            if scale > 1e-15:
                if shrink == "hard":
                    thr = gavish_donoho_hard_coeff(beta) * scale
                    s_use = np.where(s > thr, s, 0.0)
                else:
                    y = s / scale
                    s_use = np.zeros_like(s)
                    keep = y > (1.0 + np.sqrt(beta))
                    yk = y[keep]
                    inner = np.maximum((yk * yk - beta - 1.0) ** 2 - 4.0 * beta, 0.0)
                    s_use[keep] = scale * np.sqrt(inner) / yk
                gd_rank = max(1, int(np.sum(s_use > 0)))

        # Dense uniform grid over [0, T) for exact Fourier projection
        T = float(self.num_frames)
        grid_k = np.linspace(0.0, T, dense_points, endpoint=False)
        phi = 2.0 * np.pi * grid_k / T
        cols = [np.ones_like(phi)]
        for m in range(1, self.num_harmonics + 1):
            cols.append(np.cos(m * phi))
            cols.append(np.sin(m * phi))
        Phi = np.stack(cols, axis=1)                           # [dense_points, 1+2H]

        n_avail = min(self.rank, Vt.shape[0])
        new_coeffs = np.zeros((self.n_basis, self.rank), dtype=np.float64)
        for i in range(n_avail):
            vi = Vt[i].copy()
            # Normalise to unit RMS so spatial SIREN outputs stay O(1)
            rms = float(np.sqrt(np.mean(vi * vi)))
            if rms > 1e-12:
                vi = vi / rms
            if len(kf) >= 3 and (kf[0] + T) - kf[-1] > 1e-6:
                t_ext = np.concatenate([kf, [kf[0] + T]])
                y_ext = np.concatenate([vi, [vi[0]]])
                cs = CubicSpline(t_ext, y_ext, bc_type="periodic")
                v_dense = cs(np.mod(grid_k - kf[0], T) + kf[0])
            else:
                v_dense = np.interp(grid_k, kf, vi)
            c_i, *_ = np.linalg.lstsq(Phi, v_dense, rcond=None)
            # Attenuate modes zeroed by Gavish-Donoho if shrink != 'none'
            if shrink != "none" and i >= gd_rank:
                c_i *= 0.1
            new_coeffs[:, i] = c_i

        self.coeffs.copy_(torch.from_numpy(new_coeffs).to(self.coeffs.dtype))
        return {
            "svd_singular_values": s.tolist(),
            "gavish_donoho_rank": int(gd_rank),
            "initialised_modes": int(n_avail),
        }


class SplineTemporalBasis(nn.Module):
    """Differentiable dense 1D spline/table temporal basis v_1(t)..v_R(t), initialised from
    monotone PCHIP interpolation of SVD right singular vectors (zero Runge overshoot on
    non-uniform frame grids such as [0, 4, ..., 28, 29])."""

    def __init__(self, rank: int = 6, num_frames: int = 30, grid_size: int = 128,
                 smooth_weight: float = 1e-4, freeze: bool = False):
        super().__init__()
        self.rank = int(rank)
        self.num_frames = int(num_frames)
        self.grid_size = int(grid_size)
        self.smooth_weight = float(smooth_weight)
        t_grid = torch.linspace(-1.0, 1.0, self.grid_size)
        init = torch.zeros(1, self.rank, 1, self.grid_size)
        for k in range(self.rank):
            init[0, k, 0] = torch.cos((k + 1) * math.pi * t_grid)
        self.table = nn.Parameter(init, requires_grad=not freeze)

    def forward(self, t_norm: torch.Tensor) -> torch.Tensor:
        import torch.nn.functional as F

        B = t_norm.shape[0]
        grid = torch.stack([t_norm[:, 0], torch.zeros_like(t_norm[:, 0])], dim=-1).view(1, 1, B, 2)
        feat = F.grid_sample(self.table, grid, mode="bilinear", padding_mode="border", align_corners=True)
        return feat.squeeze(0).squeeze(1).T                    # [B, rank]

    def reg_loss(self) -> torch.Tensor:
        if self.smooth_weight <= 0.0:
            return self.table.new_zeros(())
        d2 = self.table[..., 2:] - 2.0 * self.table[..., 1:-1] + self.table[..., :-2]
        return self.smooth_weight * torch.mean(d2 * d2)

    @torch.no_grad()
    def init_from_svd(self, known_block: np.ndarray, known_frames, shrink: str = "none") -> dict:
        from scipy.interpolate import PchipInterpolator

        arr = np.asarray(known_block, dtype=np.float64)
        h, w, d, nk = arr.shape
        kf = np.asarray(known_frames, dtype=np.float64)
        order = np.argsort(kf)
        kf = kf[order]
        M = arr[..., order].reshape(h * w * d, nk)
        Mc = M - M.mean(axis=1, keepdims=True)
        _, s, Vt = np.linalg.svd(Mc, full_matrices=False)

        T = float(self.num_frames)
        k_dense = np.linspace(0.0, T - 1.0, self.grid_size)
        n_avail = min(self.rank, Vt.shape[0])
        tbl = np.zeros((1, self.rank, 1, self.grid_size), dtype=np.float64)
        for i in range(n_avail):
            vi = Vt[i].copy()
            rms = float(np.sqrt(np.mean(vi * vi)))
            if rms > 1e-12:
                vi = vi / rms
            tbl[0, i, 0] = PchipInterpolator(kf, vi)(k_dense)
        self.table.copy_(torch.from_numpy(tbl).to(self.table.dtype))
        return {"svd_singular_values": s.tolist(), "initialised_modes": int(n_avail)}


class LowRankSIREN(nn.Module):
    """Factorised 4D Neural Field: I(x,y,z,t) = u_0(x,y,z) + sum_{k=1}^R u_k(x,y,z) * v_k(t)."""

    def __init__(
        self,
        rank: int = 8,
        num_harmonics: int = 4,
        num_frames: int = 30,
        hidden_features: int = 256,
        hidden_layers: int = 3,
        omega_0: float = 30.0,
        z_scale: float = 0.5,
        temporal_smooth: float = 1e-4,
        freeze_temporal: bool = False,
        basis: str = "fourier",
    ):
        super().__init__()
        self.rank = int(rank)
        self.z_scale = float(z_scale)
        self.spatial = SIREN(
            in_features=3,
            hidden_features=hidden_features,
            hidden_layers=hidden_layers,
            out_features=self.rank + 1,
            first_omega_0=omega_0,
            hidden_omega_0=omega_0,
        )
        if basis == "spline":
            self.temporal = SplineTemporalBasis(
                rank=self.rank,
                num_frames=num_frames,
                smooth_weight=temporal_smooth,
                freeze=freeze_temporal,
            )
        elif basis == "fourier":
            self.temporal = PeriodicTemporalBasis(
                rank=self.rank,
                num_harmonics=num_harmonics,
                num_frames=num_frames,
                smooth_weight=temporal_smooth,
                freeze=freeze_temporal,
            )
        else:
            raise ValueError(f"unknown temporal basis {basis!r}; expected 'fourier' or 'spline'")

    def _scale_xyz(self, xyz: torch.Tensor) -> torch.Tensor:
        if self.z_scale != 1.0:
            return xyz * xyz.new_tensor([1.0, 1.0, self.z_scale])
        return xyz

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        xyz, t = coords[:, :3], coords[:, 3:4]
        u = self.spatial(self._scale_xyz(xyz))                 # [B, R+1]
        v = self.temporal(t)                                   # [B, R]
        out = u[:, 0:1] + torch.sum(u[:, 1:] * v, dim=-1, keepdim=True)
        return out

    def reg_loss(self) -> torch.Tensor:
        return self.temporal.reg_loss()

    def init_from_svd(self, known_block: np.ndarray, known_frames, shrink: str = "none") -> dict:
        return self.temporal.init_from_svd(known_block, known_frames, shrink=shrink)
