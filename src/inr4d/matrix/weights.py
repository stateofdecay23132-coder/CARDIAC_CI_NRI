"""SVD spectral analysis and low-rank weight compression for SIREN networks (Golub & Van Loan)."""

from __future__ import annotations

import copy
import math

import numpy as np
import torch
from torch import nn

from inr4d.models.siren import SineLayer, count_parameters


class LowRankLinear(nn.Module):
    """Factorised linear layer y = (x @ V_r^T) @ U_r^T + b with rank r << min(in, out)."""

    def __init__(self, in_features: int, out_features: int, rank: int, bias: bool = True):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(rank)
        self.v = nn.Linear(in_features, rank, bias=False)
        self.u = nn.Linear(rank, out_features, bias=bias)

    @classmethod
    def from_linear(cls, linear: nn.Linear, rank: int) -> "LowRankLinear":
        W = linear.weight.detach().to(torch.float64)           # [out, in]
        U, s, Vh = torch.linalg.svd(W, full_matrices=False)
        r = max(1, min(int(rank), len(s)))
        sq = torch.sqrt(s[:r])
        layer = cls(linear.in_features, linear.out_features, r, bias=linear.bias is not None)
        with torch.no_grad():
            layer.u.weight.copy_((U[:, :r] * sq[None, :]).to(linear.weight.dtype))
            layer.v.weight.copy_((sq[:, None] * Vh[:r, :]).to(linear.weight.dtype))
            if linear.bias is not None:
                layer.u.bias.copy_(linear.bias.detach())
        return layer

    def forward(self, x):
        return self.u(self.v(x))


def analyse_siren_weights(model: nn.Module) -> list[dict]:
    """Compute singular-value spectrum and effective ranks of every hidden Linear matrix."""
    out = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and min(mod.weight.shape) >= 8:
            W = mod.weight.detach().cpu().to(torch.float64).numpy()
            s = np.linalg.svd(W, compute_uv=False)
            p = (s * s) / max(float(np.sum(s * s)), 1e-15)
            p_nz = p[p > 1e-15]
            erank = float(np.exp(-np.sum(p_nz * np.log(p_nz))))
            cum = np.cumsum(p)
            out.append({
                "layer": name,
                "shape": list(W.shape),
                "cond": float(s[0] / max(s[-1], 1e-12)),
                "shannon_effective_rank": erank,
                "rank_90pct": int(np.searchsorted(cum, 0.90) + 1),
                "rank_95pct": int(np.searchsorted(cum, 0.95) + 1),
                "rank_99pct": int(np.searchsorted(cum, 0.99) + 1),
                "top5_sv": s[:5].tolist(),
                "bottom5_sv": s[-5:].tolist(),
            })
    return out


def compress_siren_svd(
    model: nn.Module,
    rank: int | None = None,
    energy: float = 0.99,
    min_dim: int = 32,
) -> tuple[nn.Module, dict]:
    """Return a deep-copied model whose large hidden linear layers are SVD-factorised.

    Replaces every SineLayer.linear (and standalone nn.Linear) with min(out, in) >= min_dim
    by a LowRankLinear whenever the factorised layer strictly reduces parameter count.
    """
    orig_params = count_parameters(model)
    compressed = copy.deepcopy(model)
    layer_stats = []

    def _choose_rank(W: torch.Tensor) -> int:
        s = torch.linalg.svdvals(W.detach().to(torch.float64)).cpu().numpy()
        if rank is not None:
            return max(1, min(int(rank), len(s)))
        cum = np.cumsum(s * s) / max(float(np.sum(s * s)), 1e-15)
        return max(1, min(int(np.searchsorted(cum, energy)) + 1, len(s)))

    for name, mod in compressed.named_modules():
        if isinstance(mod, SineLayer) and min(mod.linear.weight.shape) >= min_dim:
            lin = mod.linear
            r = _choose_rank(lin.weight)
            m, n = lin.out_features, lin.in_features
            if r * (m + n) < m * n:
                mod.linear = LowRankLinear.from_linear(lin, r)
                layer_stats.append({"layer": name, "shape": [m, n], "rank": r,
                                    "ratio": float(m * n) / float(r * (m + n))})

    new_params = count_parameters(compressed)
    info = {
        "orig_params": orig_params,
        "compressed_params": new_params,
        "param_compression": float(orig_params) / max(new_params, 1),
        "layers": layer_stats,
    }
    return compressed, info
