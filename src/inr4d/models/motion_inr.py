"""Diffeomorphic Motion-Aware Neural Field (Motion-INR) for 4D Cardiac Cine-MRI.

Models the beating heart by warping a canonical 3D anatomical template with a smooth,
near-incompressible, diffeomorphic 4D displacement field (plus a small regularised
intensity residual for blood-inflow brightness variations):

    I(x, y, z, t) = T_theta(x + Delta_psi(x, y, z, t)) + r_phi(x, y, z, t)

Physical & geometric regularisation (computed automatically in `reg_loss()`):
  1. Diffeomorphic Jacobian barrier: det(I + grad_{xyz} Delta) > 0 and near 1
     (myocardium is physically near-incompressible; prevents mesh folding).
  2. Temporal acceleration smoothness: || d^2 Delta / dt^2 ||^2 at random interior t.
  3. Residual sparsity/energy penalty: forces motion to be explained by warping rather
     than intensity fading.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from inr4d.models.siren import SIREN
from inr4d.models.temporal import TimeEncoding


class _SmoothMLP(nn.Module):
    """Smooth SiLU MLP with zero-initialised output layer (starts at identity warp)."""

    def __init__(self, in_features: int, hidden_features: int, hidden_layers: int, out_features: int):
        super().__init__()
        layers = [nn.Linear(in_features, hidden_features), nn.SiLU()]
        for _ in range(hidden_layers):
            layers += [nn.Linear(hidden_features, hidden_features), nn.SiLU()]
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(hidden_features, out_features)
        with torch.no_grad():
            self.head.weight.zero_()
            self.head.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(x))


class DiffeomorphicMotionField(nn.Module):
    """Canonical 3D SIREN template + diffeomorphic 4D displacement field + small residual."""

    def __init__(
        self,
        num_frames: int = 30,
        time_scale: float = 0.15,
        z_scale: float = 0.5,
        hidden_features: int = 256,
        hidden_layers: int = 3,
        omega_0: float = 30.0,
        motion_hidden: int = 96,
        motion_layers: int = 2,
        jac_weight: float = 1e-2,
        smooth_weight: float = 5e-3,
        residual_weight: float = 5e-2,
        max_disp: float = 0.25,
        reg_points: int = 512,
    ):
        super().__init__()
        self.z_scale = float(z_scale)
        self.jac_weight = float(jac_weight)
        self.smooth_weight = float(smooth_weight)
        self.residual_weight = float(residual_weight)
        self.max_disp = float(max_disp)
        self.reg_points = int(reg_points)

        self.template = SIREN(
            in_features=3,
            hidden_features=hidden_features,
            hidden_layers=hidden_layers,
            out_features=1,
            first_omega_0=omega_0,
            hidden_omega_0=omega_0,
        )
        self.time_enc = TimeEncoding("periodic_matched", scale=time_scale, num_frames=num_frames, z_scale=z_scale)
        # Predicts (dx, dy, dz, residual_intensity) -> 4 outputs, zero-initialised
        self.motion_net = _SmoothMLP(self.time_enc.out_features, motion_hidden, motion_layers, 4)

    def _scale_xyz(self, xyz: torch.Tensor) -> torch.Tensor:
        if self.z_scale != 1.0:
            return xyz * xyz.new_tensor([1.0, 1.0, self.z_scale])
        return xyz

    def displacement_and_residual(self, coords: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw = self.motion_net(self.time_enc(coords))           # [B, 4]
        disp = self.max_disp * torch.tanh(raw[:, :3])          # bounded smooth displacement
        res = raw[:, 3:4]
        return disp, res

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        xyz = coords[:, :3]
        disp, res = self.displacement_and_residual(coords)
        warped = xyz + disp
        return self.template(self._scale_xyz(warped)) + res

    def jacobian_determinant(self, coords: torch.Tensor, h: float = 0.02) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute det(I + dDelta/dxyz) and Frobenius norm ||dDelta/dxyz||_F^2 via central differences."""
        cols = []
        grad_sq = coords.new_zeros(())
        for axis in range(3):
            cp = coords.clone()
            cm = coords.clone()
            cp[:, axis] = coords[:, axis] + h
            cm[:, axis] = coords[:, axis] - h
            dp, _ = self.displacement_and_residual(cp)
            dm, _ = self.displacement_and_residual(cm)
            d_axis = (dp - dm) / (2.0 * h)                     # [B, 3]
            grad_sq = grad_sq + torch.mean(d_axis * d_axis)
            e = coords.new_zeros((1, 3))
            e[0, axis] = 1.0
            cols.append(d_axis + e)                            # column `axis` of J = I + grad Delta
        J = torch.stack(cols, dim=-1)                          # [B, 3, 3]
        # Exact closed-form 3x3 determinant
        det = (
            J[:, 0, 0] * (J[:, 1, 1] * J[:, 2, 2] - J[:, 1, 2] * J[:, 2, 1])
            - J[:, 0, 1] * (J[:, 1, 0] * J[:, 2, 2] - J[:, 1, 2] * J[:, 2, 0])
            + J[:, 0, 2] * (J[:, 1, 0] * J[:, 2, 1] - J[:, 1, 1] * J[:, 2, 0])
        )
        return det, grad_sq

    def reg_loss(self) -> torch.Tensor:
        """Diffeomorphic Jacobian barrier + temporal/spatial smoothness + residual penalty."""
        dev = self.motion_net.head.weight.device
        n = self.reg_points
        c = torch.empty((n, 4), device=dev).uniform_(-0.9, 0.9)

        loss = c.new_zeros(())
        if self.jac_weight > 0.0 or self.smooth_weight > 0.0:
            det, grad_sq = self.jacobian_determinant(c)
            if self.jac_weight > 0.0:
                # Barrier against folding (det <= 0.2) + near-incompressibility (log(det) ~ 0)
                fold_pen = torch.mean(torch.relu(0.25 - det) ** 2)
                incomp_pen = torch.mean(torch.log(torch.clamp(det, min=0.05)) ** 2)
                loss = loss + self.jac_weight * (10.0 * fold_pen + incomp_pen)
            if self.smooth_weight > 0.0:
                loss = loss + self.smooth_weight * grad_sq

        if self.smooth_weight > 0.0:
            dt = 0.05
            cp = c.clone()
            cm = c.clone()
            cp[:, 3] = c[:, 3] + dt
            cm[:, 3] = c[:, 3] - dt
            d0, r0 = self.displacement_and_residual(c)
            dp, _ = self.displacement_and_residual(cp)
            dm, _ = self.displacement_and_residual(cm)
            d2t = (dp - 2.0 * d0 + dm) / (dt * dt)
            loss = loss + (0.1 * self.smooth_weight) * torch.mean(d2t * d2t)
            if self.residual_weight > 0.0:
                loss = loss + self.residual_weight * torch.mean(r0 * r0)
        elif self.residual_weight > 0.0:
            _, r0 = self.displacement_and_residual(c)
            loss = loss + self.residual_weight * torch.mean(r0 * r0)

        return loss
