"""Supervised Unrolled 2D+t Variational Network (VarNet-2D+t) Baseline for In-Dist vs OOD Comparison.

Implements a compact, clean physics-guided unrolled complex multi-coil cine-MRI network
(following Hammernik et al. MRM 2018 / Sriram et al. E2E-VarNet MICCAI 2020 adapted to 2D+t):

    x^{(k+1)} = x^{(k)} - eta_k * A^H (A x^{(k)} - y) - R_k(x^{(k)})

where `R_k` is a complex-valued (2-channel real/imag) lightweight 2D+t spatiotemporal
residual ConvNet with circular temporal padding (respecting cardiac periodicity) and
instance normalisation (for scale invariance across scanners).

Purpose in our IEEE TMI benchmark:
  Trained STRICTLY on in-distribution high-field scans (1.5T Sola + 3.0T Prisma, R=4x VISTA),
  then evaluated BOTH in-distribution AND out-of-distribution (unseen 0.55T low-field scanner,
  unseen R=8x/12x acceleration, unseen VD-Cartesian trajectory) to contrast supervised OOD
  fragility against our training-free, parameter-free `LLR-GD-FISTA`.
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from inr4d.recon.multicoil import MultiCoilKTOperator
from inr4d.recon.vamp import kt_linear_multicoil_recon


class _SpatioTemporalBlock(nn.Module):
    """Lightweight residual 2D+t complex denoiser (2ch -> C -> C -> 2ch) with periodic time padding."""

    def __init__(self, channels: int = 24):
        super().__init__()
        self.c1 = nn.Conv3d(2, channels, kernel_size=(3, 3, 3), padding=(0, 1, 1))
        self.g1 = nn.GroupNorm(4, channels)
        self.c2 = nn.Conv3d(channels, channels, kernel_size=(3, 3, 3), padding=(0, 1, 1))
        self.g2 = nn.GroupNorm(4, channels)
        self.c3 = nn.Conv3d(channels, channels, kernel_size=(3, 3, 3), padding=(0, 1, 1))
        self.g3 = nn.GroupNorm(4, channels)
        self.out = nn.Conv3d(channels, 2, kernel_size=1)
        # Small residual init so cascade starts close to data-consistent initialisation
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def _pad_t(self, x: torch.Tensor) -> torch.Tensor:
        # Circular padding along temporal axis (dim=2: [B, C, T, H, W])
        return torch.cat([x[:, :, -1:, :, :], x, x[:, :, :1, :, :]], dim=2)

    def forward(self, x_hwt: torch.Tensor) -> torch.Tensor:
        # x_hwt: complex [H, W, T]
        H, W, T = x_hwt.shape
        # Per-scan RMS normalisation for scale robustness across 0.55T..3T
        scale = torch.sqrt((x_hwt.real ** 2 + x_hwt.imag ** 2).mean()).clamp(min=1e-6)
        xn = x_hwt / scale
        # [1, 2, T, H, W]
        inp = torch.stack([xn.real.permute(2, 0, 1), xn.imag.permute(2, 0, 1)], dim=0).unsqueeze(0)
        h = F.silu(self.g1(self.c1(self._pad_t(inp))))
        h = F.silu(self.g2(self.c2(self._pad_t(h))))
        h = F.silu(self.g3(self.c3(self._pad_t(h))))
        delta = self.out(h).squeeze(0)                         # [2, T, H, W]
        out_c = torch.complex(delta[0].permute(1, 2, 0), delta[1].permute(1, 2, 0))
        return out_c * scale


class UnrolledVarNet2Dt(nn.Module):
    """K-cascade unrolled multi-coil 2D+t Variational Network with learned DC step sizes."""

    def __init__(self, num_cascades: int = 6, channels: int = 24):
        super().__init__()
        self.cascades = nn.ModuleList([_SpatioTemporalBlock(channels) for _ in range(num_cascades)])
        self.dc_weights = nn.Parameter(torch.full((num_cascades,), 0.8, dtype=torch.float32))

    def forward(self, x0: torch.Tensor, op: MultiCoilKTOperator, Ahy: torch.Tensor) -> torch.Tensor:
        x = x0
        for blk, eta in zip(self.cascades, self.dc_weights):
            step = torch.sigmoid(eta)                          # bounded in (0, 1) for Lipschitz stability
            grad_dc = op.normal(x) - Ahy
            x = x - step * grad_dc - blk(x)
        return x


def train_varnet_2dt(
    train_items: list[dict],
    num_cascades: int = 6,
    channels: int = 24,
    epochs: int = 35,
    lr: float = 2e-3,
    device: str | torch.device = "cuda",
    seed: int = 0,
    val_items: list[dict] | None = None,
) -> tuple[UnrolledVarNet2Dt, dict]:
    """Train UnrolledVarNet2Dt strictly on complex multi-coil k-space items.

    When `val_items` is provided, evaluates `epoch 0` (random init) and every checkpoint epoch
    on `val_items` and restores the best-val-loss weights to prevent overfitting on small cohorts.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device(device)
    model = UnrolledVarNet2Dt(num_cascades=num_cascades, channels=channels).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    def _prep(items: list[dict]) -> list[dict]:
        out = []
        for it in items:
            x0 = kt_linear_multicoil_recon(it["k_under"], it["mask"], it["smaps"], device=dev)
            x0_t = torch.as_tensor(x0, dtype=torch.complex64)
            gt_t = torch.as_tensor(it["x_gt"], dtype=torch.complex64)
            g_phase = torch.angle(torch.sum(x0_t * gt_t.conj()))
            gt_t = gt_t * torch.exp(1j * g_phase)
            out.append({
                "x0": x0_t,
                "k_under": torch.as_tensor(it["k_under"], dtype=torch.complex64),
                "mask": torch.as_tensor(it["mask"], dtype=torch.bool),
                "smaps": torch.as_tensor(it["smaps"], dtype=torch.complex64),
                "x_gt": gt_t,
            })
        return out

    def _eval_loss(items_prep: list[dict]) -> float:
        model.eval()
        vals = []
        with torch.no_grad():
            for d in items_prep:
                x0 = d["x0"].to(dev)
                y = d["k_under"].to(dev)
                m = d["mask"].to(dev)
                sm = d["smaps"].to(dev)
                gt = d["x_gt"].to(dev)
                op = MultiCoilKTOperator(sm, m)
                pred = model(x0, op, op.adjoint(y))
                gt_norm = torch.sqrt((gt.real ** 2 + gt.imag ** 2).mean()).clamp(min=1e-6)
                diff = (pred - gt) / gt_norm
                lc = torch.mean(torch.sqrt(diff.real ** 2 + diff.imag ** 2 + 1e-8))
                lm = F.l1_loss(pred.abs() / gt_norm, gt.abs() / gt_norm)
                vals.append(float((0.6 * lc + 0.4 * lm).item()))
        model.train()
        return float(np.mean(vals)) if vals else float("nan")

    prepared = _prep(train_items)
    val_prep = _prep(val_items) if val_items else None

    t0 = time.time()
    hist: dict[str, list] = {"epoch": [], "loss": [], "val_loss": []}

    # Record epoch 0 (random init) baseline before any gradient updates
    ep0_tr = _eval_loss(prepared)
    ep0_va = _eval_loss(val_prep) if val_prep else float("nan")
    hist["epoch"].append(0)
    hist["loss"].append(ep0_tr)
    if val_prep:
        hist["val_loss"].append(ep0_va)
        best_val = ep0_va
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    else:
        best_val = float("inf")
        best_state = None

    model.train()
    for ep in range(1, epochs + 1):
        frac = (ep - 1) / max(epochs - 1, 1)
        cur_lr = (lr / 15.0) + 0.5 * (lr - lr / 15.0) * (1.0 + math.cos(math.pi * frac))
        for g in opt.param_groups:
            g["lr"] = cur_lr
        order = rng.permutation(len(prepared))
        ep_losses = []
        for idx in order:
            d = prepared[int(idx)]
            x0 = d["x0"].to(dev)
            y = d["k_under"].to(dev)
            m = d["mask"].to(dev)
            sm = d["smaps"].to(dev)
            gt = d["x_gt"].to(dev)
            op = MultiCoilKTOperator(sm, m)
            Ahy = op.adjoint(y)

            pred = model(x0, op, Ahy)
            gt_norm = torch.sqrt((gt.real ** 2 + gt.imag ** 2).mean()).clamp(min=1e-6)
            diff = (pred - gt) / gt_norm
            loss_c = torch.mean(torch.sqrt(diff.real ** 2 + diff.imag ** 2 + 1e-8))
            loss_m = F.l1_loss(pred.abs() / gt_norm, gt.abs() / gt_norm)
            loss = 0.6 * loss_c + 0.4 * loss_m

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_losses.append(float(loss.item()))

        if ep == 1 or ep % max(epochs // 7, 1) == 0 or ep == epochs:
            tr_m = float(np.mean(ep_losses))
            hist["epoch"].append(ep)
            hist["loss"].append(tr_m)
            if val_prep:
                va_m = _eval_loss(val_prep)
                hist["val_loss"].append(va_m)
                if va_m < best_val:
                    best_val = va_m
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                print(f"  [VarNet-2D+t] epoch {ep:2d}/{epochs}  train={tr_m:.4f}  val={va_m:.4f}  ({time.time()-t0:.1f}s)", flush=True)
            else:
                print(f"  [VarNet-2D+t] epoch {ep:2d}/{epochs}  loss={tr_m:.4f}  ({time.time()-t0:.1f}s)", flush=True)

    if best_state is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    model.eval()
    return model, {"seconds": time.time() - t0, "history": hist, "n_train": len(prepared), "n_val": len(val_prep) if val_prep else 0}


@torch.no_grad()
def varnet_2dt_recon(
    model: UnrolledVarNet2Dt,
    k_under: np.ndarray,
    mask: np.ndarray,
    smaps: np.ndarray,
    device: str | torch.device = "cuda",
) -> dict:
    """Zero-shot inference with trained UnrolledVarNet2Dt."""
    t0 = time.time()
    dev = torch.device(device)
    model.eval().to(dev)
    x0 = torch.as_tensor(kt_linear_multicoil_recon(k_under, mask, smaps, device=dev), dtype=torch.complex64, device=dev)
    y = torch.as_tensor(k_under, dtype=torch.complex64, device=dev)
    m = torch.as_tensor(mask, dtype=torch.bool, device=dev)
    sm = torch.as_tensor(smaps, dtype=torch.complex64, device=dev)
    op = MultiCoilKTOperator(sm, m)
    pred = model(x0, op, op.adjoint(y))
    return {
        "reconstructed": pred.detach().cpu().numpy().astype(np.complex64),
        "seconds": time.time() - t0,
    }


def zs_ssl_recon(
    k_under: np.ndarray,
    mask: np.ndarray,
    smaps: np.ndarray,
    num_cascades: int = 4,
    channels: int = 16,
    steps: int = 45,
    lr: float = 3e-3,
    device: str | torch.device = "cuda",
    seed: int = 0,
) -> dict:
    """Zero-Shot Self-Supervised Learning (ZS-SSL, Yaman et al. MRM 2022) scan-specific DL baseline.

    Requires ZERO external training data: partitions the observed mask M into a held-out
    k-space validation set Gamma (15% of outer lines for early stopping) and remaining Omega,
    then at each step splits Omega = Theta U Lambda (keeping ACS in Theta) and trains an
    unrolled physics-guided `UnrolledVarNet2Dt` to predict Lambda from Theta.
    """
    t0 = time.time()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device(device)

    C, H, W, T = k_under.shape
    m_np = np.asarray(mask, dtype=bool)
    # Identify acquired non-ACS (ky, t) entries (assume pe_axis=0)
    center = H // 2
    acs_half = max(2, min(6, H // 24))
    acs_mask = np.zeros_like(m_np, dtype=bool)
    acs_mask[max(0, center - acs_half) : min(H, center + acs_half), :, :] = True
    outer_obs = m_np & (~acs_mask)

    # Fixed 15% validation split Gamma from outer acquired (ky, t) lines
    outer_kt = outer_obs[:, 0, :]
    obs_coords = np.argwhere(outer_kt)
    n_val = max(1, int(round(0.15 * len(obs_coords))))
    perm = rng.permutation(len(obs_coords))
    val_coords = obs_coords[perm[:n_val]]
    trn_coords = obs_coords[perm[n_val:]]

    gamma_mask = np.zeros_like(m_np, dtype=bool)
    for ky, tt in val_coords:
        gamma_mask[ky, :, tt] = True
    omega_mask = m_np & (~gamma_mask)

    y_full = torch.as_tensor(k_under, dtype=torch.complex64, device=dev)
    sm_t = torch.as_tensor(smaps, dtype=torch.complex64, device=dev)
    m_full_t = torch.as_tensor(m_np, dtype=torch.bool, device=dev)
    m_omega_t = torch.as_tensor(omega_mask, dtype=torch.bool, device=dev)
    m_gamma_t = torch.as_tensor(gamma_mask, dtype=torch.bool, device=dev)

    op_full = MultiCoilKTOperator(sm_t, m_full_t)
    op_omega = MultiCoilKTOperator(sm_t, m_omega_t)
    op_gamma = MultiCoilKTOperator(sm_t, m_gamma_t)

    y_omega = torch.where(m_omega_t.unsqueeze(0), y_full, torch.zeros_like(y_full))
    y_gamma = torch.where(m_gamma_t.unsqueeze(0), y_full, torch.zeros_like(y_full))
    Ahy_omega = op_omega.adjoint(y_omega)
    x0_omega = torch.as_tensor(
        kt_linear_multicoil_recon(y_omega.cpu().numpy(), omega_mask, smaps, device=dev),
        dtype=torch.complex64,
        device=dev,
    )

    model = UnrolledVarNet2Dt(num_cascades=num_cascades, channels=channels).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    best_val = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    n_lam = max(1, int(round(0.30 * len(trn_coords))))

    model.train()
    for st in range(1, steps + 1):
        # Random disjoint split Omega = Theta U Lambda (ACS always stays in Theta)
        p_tr = rng.permutation(len(trn_coords))
        lam_coords = trn_coords[p_tr[:n_lam]]
        lam_mask = np.zeros_like(m_np, dtype=bool)
        for ky, tt in lam_coords:
            lam_mask[ky, :, tt] = True
        theta_mask = omega_mask & (~lam_mask)

        m_th = torch.as_tensor(theta_mask, dtype=torch.bool, device=dev)
        m_la = torch.as_tensor(lam_mask, dtype=torch.bool, device=dev)
        y_th = torch.where(m_th.unsqueeze(0), y_full, torch.zeros_like(y_full))
        y_la = torch.where(m_la.unsqueeze(0), y_full, torch.zeros_like(y_full))

        op_th = MultiCoilKTOperator(sm_t, m_th)
        op_la = MultiCoilKTOperator(sm_t, m_la)
        x0_th = op_th.adjoint(y_th) if st % 3 == 0 else x0_omega

        pred = model(x0_th, op_th, op_th.adjoint(y_th))
        pred_la = op_la.forward(pred)
        diff = pred_la - y_la
        denom = torch.sqrt((y_la.real ** 2 + y_la.imag ** 2).sum()).clamp(min=1e-6)
        loss_l2 = torch.sqrt((diff.real ** 2 + diff.imag ** 2).sum() + 1e-8) / denom
        loss_l1 = (diff.abs().sum()) / (y_la.abs().sum().clamp(min=1e-6))
        loss = 0.5 * loss_l2 + 0.5 * loss_l1

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if st == 1 or st % 5 == 0 or st == steps:
            model.eval()
            with torch.no_grad():
                val_pred = model(x0_omega, op_omega, Ahy_omega)
                vdiff = op_gamma.forward(val_pred) - y_gamma
                vloss = float(torch.sqrt((vdiff.real ** 2 + vdiff.imag ** 2).sum() + 1e-8).item())
                if vloss < best_val:
                    best_val = vloss
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            model.train()

    # Final inference on FULL observed k-space M using best early-stopped weights
    model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        x0_full = torch.as_tensor(kt_linear_multicoil_recon(k_under, m_np, smaps, device=dev), dtype=torch.complex64, device=dev)
        rec = model(x0_full, op_full, op_full.adjoint(y_full))

    return {
        "reconstructed": rec.detach().cpu().numpy().astype(np.complex64),
        "seconds": time.time() - t0,
        "best_val_kspace_l2": best_val,
    }
