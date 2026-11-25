"""K-Planes / HexPlane 4D Neural Field (Fridovich-Keil et al., CVPR 2023).

Decomposes 4D spacetime (x, y, z, t) into 6 explicit 2D feature planes:
  * spatial planes:        (x, y), (x, z), (y, z)
  * spatiotemporal planes: (x, t), (y, t), (z, t)

At each scale s, plane features are queried bilinearly and fused by Hadamard product
(a multi-scale CP/K-Planes tensor factorisation), concatenated across scales, and decoded
by a compact MLP. Temporal planes are initialised near 1.0 and regularised with explicit
temporal smoothness (second-difference + TV), preventing oscillation between sparse frames
while training much faster than a monolithic SIREN.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

PLANE_PAIRS = ((0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (2, 3))
TEMPORAL_INDICES = (3, 4, 5)


class KPlanesField(nn.Module):
    """Multi-scale 4D K-Planes tensor-factorised neural field: (x, y, z, t) -> intensity."""

    def __init__(
        self,
        resolutions: tuple[tuple[int, int, int, int], ...] = ((32, 32, 10, 12), (64, 64, 16, 20)),
        feature_dim: int = 16,
        decoder_hidden: int = 64,
        decoder_layers: int = 2,
        out_features: int = 1,
        tv_spatial: float = 1e-4,
        tv_temporal: float = 1e-3,
        l1_temporal: float = 1e-4,
    ):
        super().__init__()
        self.resolutions = tuple(tuple(int(v) for v in r) for r in resolutions)
        self.feature_dim = int(feature_dim)
        self.tv_spatial = float(tv_spatial)
        self.tv_temporal = float(tv_temporal)
        self.l1_temporal = float(l1_temporal)

        self.grids = nn.ModuleList()
        for res in self.resolutions:
            scale_planes = nn.ParameterList()
            for idx, (a, b) in enumerate(PLANE_PAIRS):
                ra, rb = res[a], res[b]
                if idx in TEMPORAL_INDICES:
                    # K-Planes trick: initialise temporal planes to 1 + tiny noise (static prior)
                    p = nn.Parameter(torch.ones(1, self.feature_dim, rb, ra) + 0.01 * torch.randn(1, self.feature_dim, rb, ra))
                else:
                    p = nn.Parameter(0.1 * torch.randn(1, self.feature_dim, rb, ra))
                scale_planes.append(p)
            self.grids.append(scale_planes)

        in_dec = self.feature_dim * len(self.resolutions)
        layers = [nn.Linear(in_dec, decoder_hidden), nn.SiLU()]
        for _ in range(decoder_layers - 1):
            layers += [nn.Linear(decoder_hidden, decoder_hidden), nn.SiLU()]
        self.decoder_body = nn.Sequential(*layers)
        self.decoder_head = nn.Linear(decoder_hidden, out_features)

    def _query_features(self, coords: torch.Tensor) -> torch.Tensor:
        """coords: [B, 4] in [-1, 1] -> multiscale fused features [B, S * C]."""
        B = coords.shape[0]
        scale_feats = []
        for scale_planes in self.grids:
            prod = None
            for idx, (a, b) in enumerate(PLANE_PAIRS):
                # grid_sample expects [N, H_out, W_out, 2] with (x=col, y=row) = (coord_a, coord_b)
                grid_ab = torch.stack([coords[:, a], coords[:, b]], dim=-1).view(1, B, 1, 2)
                feat = F.grid_sample(
                    scale_planes[idx], grid_ab, mode="bilinear",
                    padding_mode="border", align_corners=True,
                )                                              # [1, C, B, 1]
                feat = feat.squeeze(0).squeeze(-1).T           # [B, C]
                prod = feat if prod is None else (prod * feat)
            scale_feats.append(prod)
        return torch.cat(scale_feats, dim=-1)

    def features_and_head(self):
        """Expose linear output head for Golub-Pereyra VarPro."""
        def feat_fn(x):
            return self.decoder_body(self._query_features(x))
        return feat_fn, self.decoder_head

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        h = self.decoder_body(self._query_features(coords))
        return self.decoder_head(h)

    def reg_loss(self) -> torch.Tensor:
        """Plane smoothness: spatial TV on (xy, xz, yz) and 2nd-order + L1-to-1 on (xt, yt, zt)."""
        loss = self.decoder_head.weight.new_zeros(())
        for scale_planes in self.grids:
            for idx, plane in enumerate(scale_planes):
                # plane shape: [1, C, R_b, R_a]
                if idx in TEMPORAL_INDICES:
                    # Axis 2 is time (R_t)
                    if self.tv_temporal > 0.0 and plane.shape[2] >= 3:
                        # Periodic 2nd derivative along time + spatial TV along space axis
                        d2t = plane[:, :, 2:, :] - 2.0 * plane[:, :, 1:-1, :] + plane[:, :, :-2, :]
                        wrap_hi = plane[:, :, 0:1, :] - 2.0 * plane[:, :, -1:, :] + plane[:, :, -2:-1, :]
                        wrap_lo = plane[:, :, 1:2, :] - 2.0 * plane[:, :, 0:1, :] + plane[:, :, -1:, :]
                        loss = loss + self.tv_temporal * (
                            torch.mean(d2t * d2t) + 0.5 * torch.mean(wrap_hi * wrap_hi) + 0.5 * torch.mean(wrap_lo * wrap_lo)
                        )
                    if self.l1_temporal > 0.0:
                        loss = loss + self.l1_temporal * torch.mean(torch.abs(plane - 1.0))
                else:
                    if self.tv_spatial > 0.0:
                        dx = plane[:, :, :, 1:] - plane[:, :, :, :-1]
                        dy = plane[:, :, 1:, :] - plane[:, :, :-1, :]
                        loss = loss + self.tv_spatial * (torch.mean(dx * dx) + torch.mean(dy * dy))
        return loss
