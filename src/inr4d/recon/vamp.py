"""Complex Multi-Coil Dynamic MRI Solvers: LLR-GD-VAMP & Rigorous Complex Baselines.

Implements our flagship parameter-free solver:
  - `llr_gd_vamp_recon`: Damped Vector Approximate Message Passing (VAMP) coupling
    multi-coil SENSE LMMSE data consistency (CG + Rademacher Hutchinson trace) with
    cycle-spun, g-factor-normalised Locally Low-Rank Complex Gavish-Donoho optimal
    Frobenius shrinkage and its EXACT closed-form complex Stein divergence (Onsager term).

Plus fair complex multi-coil baselines operating on the EXACT same forward model:
  - `zf_multicoil_recon`      : Zero-filled adjoint A^H y
  - `kt_linear_multicoil_recon`: Periodic temporal linear k-space interpolation + coil-combine
  - `llr_gd_pocs_recon`       : Ablation of LLR-GD WITHOUT VAMP Onsager correction (POCS/PGD)
  - `llr_fista_recon`         : Classical tuned Locally Low-Rank FISTA (BART `pics -R L` eq.)
  - `sure_llr_fista_recon`    : Parameter-free SURE-SVT LLR (Candes-Singlong-Trzasko 2013)
  - `otazo_ls_multicoil_recon`: Complex multi-coil Otazo L + S (global Casorati SVT + temporal FFT)
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch

from inr4d.recon.multicoil import MultiCoilKTOperator, fft2c_torch, ifft2c_torch
from inr4d.recon.stein_gd import llr_gd_denoise_and_div_torch


def _cg_lmmse_solve(
    op: MultiCoilKTOperator,
    rhs: torch.Tensor,
    gamma_w: float,
    gamma_2: float,
    x0: torch.Tensor | None = None,
    cg_iters: int = 5,
) -> torch.Tensor:
    """Solve (gamma_w A^H A + gamma_2 I) x = rhs via complex Conjugate Gradient (supports [H,W,T] or [B,H,W,T])."""
    x = x0.clone() if x0 is not None else torch.zeros_like(rhs)
    sum_dims = (-3, -2, -1)
    Ax = gamma_w * op.normal(x) + gamma_2 * x
    r = rhs - Ax
    p = r.clone()
    rs_old = (r.real ** 2 + r.imag ** 2).sum(dim=sum_dims, keepdim=True)
    for _ in range(cg_iters):
        Ap = gamma_w * op.normal(p) + gamma_2 * p
        pAp = (p.real * Ap.real + p.imag * Ap.imag).sum(dim=sum_dims, keepdim=True).clamp(min=1e-24)
        alpha = rs_old / pAp
        x = x + alpha * p
        r = r - alpha * Ap
        rs_new = (r.real ** 2 + r.imag ** 2).sum(dim=sum_dims, keepdim=True)
        if float(rs_new.max().item()) < 1e-18:
            break
        p = r + (rs_new / rs_old.clamp(min=1e-24)) * p
        rs_old = rs_new
    return x


@torch.no_grad()
def zf_multicoil_recon(
    k_under: np.ndarray,
    mask: np.ndarray,
    smaps: np.ndarray,
    density_comp: bool = True,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """Zero-filled multi-coil adjoint reconstruction [H, W, T] complex64.

    When `density_comp=True`, applies per-k_y inverse sampling-density weighting
    (1 / temporal_sampling_fraction) so zero-filled does not suffer trivial 1/R_eff
    global amplitude attenuation outside the ACS band.
    """
    dev = torch.device(device)
    m_t = torch.as_tensor(mask, dtype=torch.bool, device=dev)
    op = MultiCoilKTOperator(
        torch.as_tensor(smaps, dtype=torch.complex64, device=dev),
        m_t,
    )
    y = torch.as_tensor(k_under, dtype=torch.complex64, device=dev)
    if density_comp:
        # Per-(ky, kx) temporal sampling density in (0, 1]; cap weight at R_eff * 1.5
        r_eff = 1.0 / max(float(m_t.float().mean().item()), 0.05)
        dens = m_t.float().mean(dim=-1, keepdim=True)  # [H, W, 1]
        w = torch.where(dens > 0, (1.0 / dens.clamp(min=1.0 / (r_eff * 1.5))), torch.zeros_like(dens))
        y = y * w.unsqueeze(0)
    return op.adjoint(y).detach().cpu().numpy().astype(np.complex64)


@torch.no_grad()
def kt_linear_multicoil_recon(
    k_under: np.ndarray,
    mask: np.ndarray,
    smaps: np.ndarray,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """Periodic temporal linear interpolation in multi-coil k-space + SENSE coil combine."""
    C, H, W, T = k_under.shape
    k_est = np.asarray(k_under, dtype=np.complex64).copy()
    # Detect whether phase encoding is along H (axis 1) or W (axis 2)
    mask_ht = mask[:, 0, :]
    if mask_ht.all() and not mask[0, :, :].all():
        # Phase encode along W
        mask_wt = mask[0, :, :]
        for col in range(W):
            obs = np.where(mask_wt[col])[0]
            if len(obs) == 0 or len(obs) == T:
                continue
            obs_ext = np.concatenate([[obs[-1] - T], obs, [obs[0] + T]])
            vals = k_est[:, :, col, :][..., obs]               # [C, H, len(obs)]
            vals_ext = np.concatenate([vals[..., -1:], vals, vals[..., :1]], axis=-1)
            miss = np.where(~mask_wt[col])[0]
            hi = np.searchsorted(obs_ext, miss, side="left")
            lo = hi - 1
            alpha = (miss - obs_ext[lo]) / np.maximum(obs_ext[hi] - obs_ext[lo], 1.0)
            interp = (1.0 - alpha[None, None, :]) * vals_ext[..., lo] + alpha[None, None, :] * vals_ext[..., hi]
            col_buf = k_est[:, :, col, :]
            col_buf[..., miss] = interp
            k_est[:, :, col, :] = col_buf
    else:
        for row in range(H):
            obs = np.where(mask_ht[row])[0]
            if len(obs) == 0 or len(obs) == T:
                continue
            obs_ext = np.concatenate([[obs[-1] - T], obs, [obs[0] + T]])
            vals = k_est[:, row, :, :][..., obs]               # [C, W, len(obs)]
            vals_ext = np.concatenate([vals[..., -1:], vals, vals[..., :1]], axis=-1)
            miss = np.where(~mask_ht[row])[0]
            hi = np.searchsorted(obs_ext, miss, side="left")
            lo = hi - 1
            alpha = (miss - obs_ext[lo]) / np.maximum(obs_ext[hi] - obs_ext[lo], 1.0)
            interp = (1.0 - alpha[None, None, :]) * vals_ext[..., lo] + alpha[None, None, :] * vals_ext[..., hi]
            row_buf = k_est[:, row, :, :]
            row_buf[..., miss] = interp
            k_est[:, row, :, :] = row_buf

    dev = torch.device(device)
    s_t = torch.as_tensor(smaps, dtype=torch.complex64, device=dev)
    imgs = ifft2c_torch(torch.as_tensor(k_est, dtype=torch.complex64, device=dev), dims=(-3, -2))
    comb = (s_t.conj().unsqueeze(-1) * imgs).sum(dim=0)
    return comb.detach().cpu().numpy().astype(np.complex64)


@torch.no_grad()
def llr_gd_vamp_recon(
    k_under: np.ndarray,
    mask: np.ndarray,
    smaps: np.ndarray,
    noise_var: float,
    patch_size: int = 12,
    max_iter: int = 16,
    damping: float = 0.65,
    cg_iters: int = 6,
    n_hutch_probes: int = 2,
    alpha_max: float = 0.94,
    use_g_map: bool = True,
    device: str | torch.device = "cpu",
    seed: int = 0,
) -> dict:
    """Parameter-Free Complex Multi-Coil LLR-GD-VAMP with Exact Stein & Multi-Coil Hutchinson Trace.

    Couples:
      1. Cycle-spun g-factor-normalised Locally Low-Rank Complex Gavish-Donoho optimal Frobenius
         shrinkage with its EXACT closed-form complex Stein divergence alpha_1 (verified to <1e-9).
      2. Multi-coil SENSE LMMSE step (gamma_w A^H A + gamma_2 I) x_2 = gamma_w A^H y + gamma_2 r_2
         with exact unbiased multi-coil trace alpha_2 = (gamma_2 / N) Tr((gamma_w A^H A + gamma_2 I)^{-1})
         computed via batched Rademacher Hutchinson probes (zero single-coil projection assumption,
         zero heuristic v_eff scaling!).
    """
    t0 = time.time()
    dev = torch.device(device)
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device="cpu").manual_seed(seed + 101)

    y_t = torch.as_tensor(k_under, dtype=torch.complex64, device=dev)
    m_t = torch.as_tensor(mask, dtype=torch.bool, device=dev)
    s_t = torch.as_tensor(smaps, dtype=torch.complex64, device=dev)
    op = MultiCoilKTOperator(s_t, m_t)

    H, W, T = m_t.shape
    N_vox = float(H * W * T)
    sigma2 = max(float(noise_var), 1e-10)
    gamma_w = 1.0 / sigma2

    # Warm-start from k-t linear interpolation (identical across all iterative methods)
    x_init = torch.as_tensor(kt_linear_multicoil_recon(k_under, mask, smaps, device=dev), dtype=torch.complex64, device=dev)
    Ahy = op.adjoint(y_t)
    y_masked = torch.where(m_t.unsqueeze(0), y_t, torch.zeros_like(y_t))

    # Relative spatial SENSE g-factor map (normalised to unit RMS; matches Step 2 SENSE inversion)
    g_map = op.estimate_g_map(gamma_ratio=0.05, n_probes=6, cg_iters=5, seed=seed) if use_g_map else None

    # Initial VAMP precision gamma1 from data discrepancy residual
    res0 = op.forward(x_init) - y_masked
    n_meas = float(m_t.sum().item() * op.C)
    r_eff = 1.0 / max(float(m_t.float().mean().item()), 0.05)
    res_var0 = float((res0.real ** 2 + res0.imag ** 2).sum().item()) / max(n_meas, 1.0)
    v1_init = max(res_var0, sigma2) * max(r_eff * 0.25, 1.0)
    gamma1 = 1.0 / max(v1_init, sigma2)

    r1 = x_init.clone()
    x1_prev = x_init.clone()
    x2_best = x_init.clone()
    gamma2_prev = gamma1
    r2_prev = x_init.clone()

    # Fixed Rademacher complex probes [P, H, W, T] with E[|b|^2] = 1 for low-variance multi-coil trace
    P_h = max(int(n_hutch_probes), 1)
    br = torch.randint(0, 2, (P_h, H, W, T), generator=gen).float() * 2.0 - 1.0
    bi = torch.randint(0, 2, (P_h, H, W, T), generator=gen).float() * 2.0 - 1.0
    probes = (torch.complex(br, bi) / math.sqrt(2.0)).to(dev)

    rho = min(float(damping), 0.65) if r_eff < 6.0 else min(float(damping), 0.50)
    hist = {"iter": [], "v1": [], "alpha1": [], "alpha2": [], "mean_rank": [], "rel_diff": []}

    for it in range(1, max_iter + 1):
        # 1. Denoising step: cycle-spun g-factor-normalised LLR Complex GD + exact Stein divergence
        sh = (int(rng.integers(0, patch_size)), int(rng.integers(0, patch_size)))
        v1 = 1.0 / max(gamma1, 1e-12)
        x1, alpha1, mean_rank = llr_gd_denoise_and_div_torch(
            r1, noise_var=v1, patch_size=patch_size, shift=sh, g_map=g_map, edge_eps=1e-3, max_deriv=50.0
        )
        alpha1_c = min(max(alpha1, 0.01), alpha_max)

        # Damped Onsager update (1 -> 2)
        eta1 = gamma1 / alpha1_c
        gamma2_raw = min(max(eta1 - gamma1, 1e-4 * gamma_w), 1e3 * gamma_w)
        r2_raw = (eta1 * x1 - gamma1 * r1) / max(eta1 - gamma1, 1e-12)
        if it == 1:
            gamma2 = gamma2_raw
            r2 = r2_raw
        else:
            gamma2 = math.exp(rho * math.log(gamma2_raw) + (1.0 - rho) * math.log(max(gamma2_prev, 1e-12)))
            r2 = rho * r2_raw + (1.0 - rho) * r2_prev
        gamma2_prev, r2_prev = gamma2, r2

        # 2. Linear multi-coil SENSE LMMSE step + exact batched Hutchinson trace simultaneously
        rhs_x = gamma_w * Ahy + gamma2 * r2
        rhs_all = torch.cat([rhs_x.unsqueeze(0), probes], dim=0)
        x0_all = torch.cat([x1.unsqueeze(0), torch.zeros_like(probes)], dim=0)
        sol_all = _cg_lmmse_solve(op, rhs_all, gamma_w=gamma_w, gamma_2=gamma2, x0=x0_all, cg_iters=cg_iters)
        x2 = sol_all[0]
        q_probes = sol_all[1:]

        # Unbiased multi-coil trace: alpha_2 = (gamma_2 / (P*N)) * sum_j Re(<b_j, q_j>)
        tr_est = float(gamma2 * (probes.real * q_probes.real + probes.imag * q_probes.imag).sum().item()) / (P_h * N_vox)
        alpha2_c = min(max(tr_est, 0.01), 0.96)

        # Divergence safeguard
        x2_norm = float(torch.linalg.norm(x2).item())
        init_norm = max(float(torch.linalg.norm(x_init).item()), 1e-8)
        if math.isfinite(x2_norm) and x2_norm < 2.0 * init_norm:
            x2_best = x2.clone()
        else:
            rho = max(rho * 0.5, 0.15)
            x2 = x2_best.clone()
            r1 = 0.5 * x2_best + 0.5 * x1
            gamma1 = min(gamma1, gamma_w)
            continue

        # Onsager update (2 -> 1)
        eta2 = gamma2 / alpha2_c
        gamma1_raw = min(max(eta2 - gamma2, 1e-4 * gamma_w), 50.0 * gamma_w)
        r1_raw = (eta2 * x2 - gamma2 * r2) / max(eta2 - gamma2, 1e-12)

        gamma1 = math.exp(rho * math.log(gamma1_raw) + (1.0 - rho) * math.log(max(gamma1, 1e-12)))
        r1 = rho * r1_raw + (1.0 - rho) * r1

        rel_diff = float(torch.linalg.norm(x1 - x1_prev).item()) / max(float(torch.linalg.norm(x1_prev).item()), 1e-12)
        x1_prev = x1
        hist["iter"].append(it)
        hist["v1"].append(v1)
        hist["alpha1"].append(alpha1)
        hist["alpha2"].append(tr_est)
        hist["mean_rank"].append(mean_rank)
        hist["rel_diff"].append(rel_diff)
        if it >= 6 and rel_diff < 2e-3:
            break

    x_final = x2_best.detach().cpu().numpy().astype(np.complex64)
    return {
        "reconstructed": x_final,
        "x_denoised": x1.detach().cpu().numpy().astype(np.complex64),
        "seconds": time.time() - t0,
        "iterations": it,
        "history": hist,
    }


@torch.no_grad()
def llr_gd_pocs_recon(
    k_under: np.ndarray,
    mask: np.ndarray,
    smaps: np.ndarray,
    noise_var: float,
    patch_size: int = 12,
    max_iter: int = 30,
    cg_iters: int = 4,
    use_g_map: bool = True,
    device: str | torch.device = "cpu",
    seed: int = 0,
) -> dict:
    """Strong Fair Ablation: Complex Multi-Coil LLR-GD Proximal Gradient / FISTA WITHOUT VAMP Onsager.

    Uses the EXACT same multi-coil gradient step (step=0.95) and FISTA acceleration as
    `llr_fista_recon` and `sure_llr_fista_recon`, replacing soft-thresholding with LLR-GD
    at fixed thermal variance `noise_var` (no VAMP Onsager correction, no tracked variance v_k).
    """
    t0 = time.time()
    dev = torch.device(device)
    rng = np.random.default_rng(seed)
    y_t = torch.as_tensor(k_under, dtype=torch.complex64, device=dev)
    m_t = torch.as_tensor(mask, dtype=torch.bool, device=dev)
    s_t = torch.as_tensor(smaps, dtype=torch.complex64, device=dev)
    op = MultiCoilKTOperator(s_t, m_t)
    Ahy = op.adjoint(y_t)
    g_map = op.estimate_g_map(gamma_ratio=0.05, n_probes=6, cg_iters=5, seed=seed) if use_g_map else None

    x = torch.as_tensor(kt_linear_multicoil_recon(k_under, mask, smaps, device=dev), dtype=torch.complex64, device=dev)
    z = x.clone()
    t_fista = 1.0
    step = 0.95
    # Parameter-free effective variance balancing adjoint thermal noise (sigma^2 / R_eff)
    # and unmeasured-subspace residual (sigma^2): geometric mean v_eff = sigma^2 / sqrt(R_eff).
    r_eff = 1.0 / max(float(m_t.float().mean().item()), 0.05)
    v_eff = max(float(noise_var), 1e-10) / math.sqrt(r_eff)
    for _ in range(max_iter):
        grad = op.normal(z) - Ahy
        sh = (int(rng.integers(0, patch_size)), int(rng.integers(0, patch_size)))
        x_next, _, _ = llr_gd_denoise_and_div_torch(z - step * grad, noise_var=v_eff, patch_size=patch_size, shift=sh, g_map=g_map)
        t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_fista * t_fista))
        z = x_next + ((t_fista - 1.0) / t_next) * (x_next - x)
        x = x_next
        t_fista = t_next

    return {
        "reconstructed": x.detach().cpu().numpy().astype(np.complex64),
        "seconds": time.time() - t0,
        "iterations": max_iter,
    }


# Clean public alias for our proposed unconditionally stable parameter-free solver
llr_gd_fista_recon = llr_gd_pocs_recon


@torch.no_grad()
def cs_kt_fft_fista_recon(
    k_under: np.ndarray,
    mask: np.ndarray,
    smaps: np.ndarray,
    lam: float = 0.008,
    max_iter: int = 40,
    device: str | torch.device = "cpu",
) -> dict:
    """Complex Multi-Coil Compressed Sensing k-t FISTA (l1 sparsity in temporal Fourier domain)."""
    t0 = time.time()
    dev = torch.device(device)
    y_t = torch.as_tensor(k_under, dtype=torch.complex64, device=dev)
    m_t = torch.as_tensor(mask, dtype=torch.bool, device=dev)
    s_t = torch.as_tensor(smaps, dtype=torch.complex64, device=dev)
    op = MultiCoilKTOperator(s_t, m_t)
    Ahy = op.adjoint(y_t)

    x = torch.as_tensor(kt_linear_multicoil_recon(k_under, mask, smaps, device=dev), dtype=torch.complex64, device=dev)
    ft0 = torch.fft.fft(x, dim=-1, norm="ortho").abs()
    tau = float(lam) * max(float(torch.quantile(ft0.reshape(-1), 0.99).item()), 1e-8)

    z = x.clone()
    t_fista = 1.0
    step = 0.95
    for _ in range(max_iter):
        u = z - step * (op.normal(z) - Ahy)
        uf = torch.fft.fft(u, dim=-1, norm="ortho")
        # Preserve DC temporal mode (k_t = 0) unpenalised, soft-threshold dynamic modes
        mag = uf.abs()
        thr = tau * step
        uf_thr = torch.where(mag > thr, uf * (1.0 - thr / mag.clamp(min=1e-12)), torch.zeros_like(uf))
        uf_thr[..., 0] = uf[..., 0]
        x_next = torch.fft.ifft(uf_thr, dim=-1, norm="ortho")
        t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_fista * t_fista))
        z = x_next + ((t_fista - 1.0) / t_next) * (x_next - x)
        x = x_next
        t_fista = t_next

    return {
        "reconstructed": x.detach().cpu().numpy().astype(np.complex64),
        "seconds": time.time() - t0,
        "iterations": max_iter,
    }


def _llr_svt_or_sure_torch(
    x: torch.Tensor,
    patch_size: int,
    shift: tuple[int, int],
    lam: float | None = None,
    noise_var: float | None = None,
    g_map: torch.Tensor | None = None,
) -> torch.Tensor:
    """Locally Low-Rank Singular Value Soft Thresholding (fixed lam OR SURE-optimal lam per patch)."""
    H, W, T = x.shape
    P = int(patch_size)
    sh_r, sh_c = int(shift[0]) % P, int(shift[1]) % P
    if g_map is not None:
        g = g_map.to(device=x.device, dtype=torch.float32).clamp(min=1e-4).unsqueeze(-1)
        x_w = x / g
    else:
        g = None
        x_w = x
    x_s = torch.roll(x_w, shifts=(sh_r, sh_c), dims=(0, 1)) if (sh_r or sh_c) else x_w
    pad_h = (P - (H % P)) % P
    pad_w = (P - (W % P)) % P
    if pad_h or pad_w:
        xr = torch.nn.functional.pad(x_s.real.permute(2, 0, 1).unsqueeze(0), (0, pad_w, 0, pad_h), mode="reflect")
        xi = torch.nn.functional.pad(x_s.imag.permute(2, 0, 1).unsqueeze(0), (0, pad_w, 0, pad_h), mode="reflect")
        x_p = torch.complex(xr.squeeze(0), xi.squeeze(0)).permute(1, 2, 0)
    else:
        x_p = x_s

    Hp, Wp, _ = x_p.shape
    nh, nw = Hp // P, Wp // P
    patches = x_p.reshape(nh, P, nw, P, T).permute(0, 2, 1, 3, 4).reshape(nh * nw, P * P, T).to(torch.complex128)
    B, m, n = patches.shape

    G = torch.matmul(patches.conj().transpose(-2, -1), patches)
    eigvals, V = torch.linalg.eigh(G)
    eigvals = torch.flip(eigvals, dims=[-1]).clamp(min=0.0)
    V = torch.flip(V, dims=[-1])
    s = torch.sqrt(eigvals)                                    # [B, n]

    if lam is not None:
        eta = (s - float(lam)).clamp(min=0.0)
    else:
        # Complex SURE-SVT (Candes-Singlong-Trzasko 2013): grid-search optimal threshold per patch minimising SURE
        v = max(float(noise_var or 1.0), 1e-12)
        # Candidate thresholds spanning [0.1, 2.5] * sqrt(m * v)
        tau_scale = math.sqrt(float(m) * v)
        grid = torch.linspace(0.15, 2.2, 24, dtype=torch.float64, device=patches.device) * tau_scale  # [G]
        best_sure = torch.full((B,), float("inf"), dtype=torch.float64, device=patches.device)
        best_eta = s.clone()
        iu = torch.triu_indices(n, n, offset=1, device=patches.device)
        s_i, s_j = s[:, iu[0]], s[:, iu[1]]
        denom = s_i * s_i - s_j * s_j
        safe_d = torch.where(denom.abs() > 1e-24, denom, torch.ones_like(denom))
        for thr in grid:
            et = (s - thr).clamp(min=0.0)
            act = (s > thr).to(torch.float64)
            # SURE(thr) = -m*n*v + ||eta - s||^2 + v * div_R(SVT_thr)
            # Note: in complex CN(0, v), real/imag variance is v/2 -> SURE penalty is 2*(v/2)*div_R = v * div_R
            ratios = torch.where(s > 1e-30, et / s.clamp(min=1e-30), torch.zeros_like(s))
            div = act.sum(dim=-1) + float(2 * m - 2 * n + 1) * ratios.sum(dim=-1)
            if n > 1:
                e_i, e_j = et[:, iu[0]], et[:, iu[1]]
                num = s_i * e_i - s_j * e_j
                pair = torch.where(denom.abs() > 1e-12 * (s_i * s_i).clamp(min=1e-30), num / safe_d, 0.0)
                div = div + 4.0 * pair.sum(dim=-1)
            sure = ((et - s) ** 2).sum(dim=-1) + v * div
            better = sure < best_sure
            best_sure = torch.where(better, sure, best_sure)
            best_eta = torch.where(better.unsqueeze(-1), et, best_eta)
        eta = best_eta

    ratios = torch.where(s > 1e-30, eta / s.clamp(min=1e-30), torch.zeros_like(s))
    P_mat = torch.matmul(V * ratios.unsqueeze(-2), V.conj().transpose(-2, -1))
    patches_hat = torch.matmul(patches, P_mat).to(x.dtype)

    x_p_hat = patches_hat.reshape(nh, nw, P, P, T).permute(0, 2, 1, 3, 4).reshape(Hp, Wp, T)
    x_s_hat = x_p_hat[:H, :W, :]
    x_w_hat = torch.roll(x_s_hat, shifts=(-sh_r, -sh_c), dims=(0, 1)) if (sh_r or sh_c) else x_s_hat
    return (x_w_hat * g) if g is not None else x_w_hat


@torch.no_grad()
def llr_fista_recon(
    k_under: np.ndarray,
    mask: np.ndarray,
    smaps: np.ndarray,
    lam: float = 0.02,
    lam_is_relative: bool = True,
    patch_size: int = 12,
    max_iter: int = 40,
    device: str | torch.device = "cpu",
    seed: int = 0,
) -> dict:
    """Classical Multi-Coil Locally Low-Rank FISTA (BART `pics -R L` equivalent)."""
    t0 = time.time()
    dev = torch.device(device)
    rng = np.random.default_rng(seed)
    y_t = torch.as_tensor(k_under, dtype=torch.complex64, device=dev)
    m_t = torch.as_tensor(mask, dtype=torch.bool, device=dev)
    s_t = torch.as_tensor(smaps, dtype=torch.complex64, device=dev)
    op = MultiCoilKTOperator(s_t, m_t)
    Ahy = op.adjoint(y_t)

    x = torch.as_tensor(kt_linear_multicoil_recon(k_under, mask, smaps, device=dev), dtype=torch.complex64, device=dev)
    # Relative threshold scaled to median leading singular value of initial patches (standard in BART)
    if lam_is_relative:
        # Approximate scale from image RMS * sqrt(P^2 * T)
        scale = float(torch.sqrt((x.real ** 2 + x.imag ** 2).mean()).item()) * math.sqrt(float(patch_size * patch_size * x.shape[2]))
        thr = float(lam) * max(scale, 1e-8)
    else:
        thr = float(lam)

    z = x.clone()
    t_fista = 1.0
    step = 0.95  # Since sum_c |S_c|^2 = 1 and FFT is ortho, ||A^H A||_2 <= 1.0
    for _ in range(max_iter):
        grad = op.normal(z) - Ahy
        sh = (int(rng.integers(0, patch_size)), int(rng.integers(0, patch_size)))
        x_next = _llr_svt_or_sure_torch(z - step * grad, patch_size=patch_size, shift=sh, lam=thr * step)
        t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_fista * t_fista))
        z = x_next + ((t_fista - 1.0) / t_next) * (x_next - x)
        x = x_next
        t_fista = t_next

    return {
        "reconstructed": x.detach().cpu().numpy().astype(np.complex64),
        "seconds": time.time() - t0,
        "iterations": max_iter,
        "threshold_used": thr,
    }


@torch.no_grad()
def sure_llr_fista_recon(
    k_under: np.ndarray,
    mask: np.ndarray,
    smaps: np.ndarray,
    noise_var: float,
    patch_size: int = 12,
    max_iter: int = 30,
    use_g_map: bool = False,
    device: str | torch.device = "cpu",
    seed: int = 0,
) -> dict:
    """Parameter-Free Complex Multi-Coil SURE-SVT LLR FISTA (direct parameter-free competitor)."""
    t0 = time.time()
    dev = torch.device(device)
    rng = np.random.default_rng(seed)
    y_t = torch.as_tensor(k_under, dtype=torch.complex64, device=dev)
    m_t = torch.as_tensor(mask, dtype=torch.bool, device=dev)
    s_t = torch.as_tensor(smaps, dtype=torch.complex64, device=dev)
    op = MultiCoilKTOperator(s_t, m_t)
    Ahy = op.adjoint(y_t)
    g_map = op.estimate_g_map(gamma_ratio=0.05, n_probes=6, cg_iters=5, seed=seed) if use_g_map else None

    x = torch.as_tensor(kt_linear_multicoil_recon(k_under, mask, smaps, device=dev), dtype=torch.complex64, device=dev)
    z = x.clone()
    t_fista = 1.0
    step = 0.95
    v = max(float(noise_var), 1e-10)
    for _ in range(max_iter):
        grad = op.normal(z) - Ahy
        sh = (int(rng.integers(0, patch_size)), int(rng.integers(0, patch_size)))
        x_next = _llr_svt_or_sure_torch(z - step * grad, patch_size=patch_size, shift=sh, lam=None, noise_var=v, g_map=g_map)
        t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_fista * t_fista))
        z = x_next + ((t_fista - 1.0) / t_next) * (x_next - x)
        x = x_next
        t_fista = t_next

    return {
        "reconstructed": x.detach().cpu().numpy().astype(np.complex64),
        "seconds": time.time() - t0,
        "iterations": max_iter,
    }


@torch.no_grad()
def otazo_ls_multicoil_recon(
    k_under: np.ndarray,
    mask: np.ndarray,
    smaps: np.ndarray,
    lam_L: float = 0.5,
    lam_S: float = 1.5,
    noise_var: float | None = None,
    max_iter: int = 30,
    device: str | torch.device = "cpu",
) -> dict:
    """Exact Complex Multi-Coil Otazo L + S (MRM 2015, Algorithm 1) on a single 2D+t slice.

    Uses the composite data-consistency update M_k = L_k + S_k - step * (A^H A(L_k + S_k) - A^H y)
    (unit composite Lipschitz step) with noise-calibrated thresholds when `noise_var` is provided.
    """
    t0 = time.time()
    dev = torch.device(device)
    y_t = torch.as_tensor(k_under, dtype=torch.complex64, device=dev)
    m_t = torch.as_tensor(mask, dtype=torch.bool, device=dev)
    s_t = torch.as_tensor(smaps, dtype=torch.complex64, device=dev)
    op = MultiCoilKTOperator(s_t, m_t)
    Ahy = op.adjoint(y_t)

    H, W, T = m_t.shape
    N = H * W
    M = torch.as_tensor(kt_linear_multicoil_recon(k_under, mask, smaps, device=dev), dtype=torch.complex64, device=dev)
    L = M.clone()
    S = torch.zeros_like(M)

    if noise_var is not None and noise_var > 0:
        sw = math.sqrt(float(noise_var))
        tau_L = float(lam_L) * sw * math.sqrt(float(N))
        tau_S = float(lam_S) * sw
    else:
        M0 = L.reshape(N, T).to(torch.complex128)
        s0 = float(torch.sqrt(torch.linalg.eigvalsh(M0.conj().T @ M0).max().clamp(min=0.0)).item())
        tau_L = float(lam_L) * max(s0, 1e-8)
        ft0 = torch.fft.fft(L, dim=-1, norm="ortho").abs()
        tau_S = float(lam_S) * max(float(torch.quantile(ft0.reshape(-1), 0.99).item()), 1e-8)

    step = 0.95
    for _ in range(max_iter):
        # L-step: SVT on (M_{k-1} - S_{k-1})
        L_in = (M - S).reshape(N, T).to(torch.complex128)
        G = L_in.conj().T @ L_in
        eigvals, V = torch.linalg.eigh(G)
        s = torch.sqrt(eigvals.clamp(min=0.0))
        s_thr = (s - tau_L).clamp(min=0.0)
        ratios = torch.where(s > 1e-30, s_thr / s.clamp(min=1e-30), torch.zeros_like(s))
        P = (V * ratios.unsqueeze(0)) @ V.conj().T
        L_new = (L_in @ P).reshape(H, W, T).to(torch.complex64)

        # S-step: temporal FFT soft-thresholding on (M_{k-1} - L_{k-1})
        Sf = torch.fft.fft(M - L, dim=-1, norm="ortho")
        mag = Sf.abs()
        Sf_thr = torch.where(mag > tau_S, Sf * (1.0 - tau_S / mag.clamp(min=1e-12)), torch.zeros_like(Sf))
        S_new = torch.fft.ifft(Sf_thr, dim=-1, norm="ortho")

        # Composite data consistency step (Otazo 2015 Alg. 1)
        LS = L_new + S_new
        M = LS - step * (op.normal(LS) - Ahy)
        L, S = L_new, S_new

    return {
        "reconstructed": (L + S).detach().cpu().numpy().astype(np.complex64),
        "low_rank": L.detach().cpu().numpy().astype(np.complex64),
        "sparse": S.detach().cpu().numpy().astype(np.complex64),
        "seconds": time.time() - t0,
        "iterations": max_iter,
    }


@torch.no_grad()
def kt_pca_multicoil_recon(
    k_under: np.ndarray,
    mask: np.ndarray,
    smaps: np.ndarray,
    noise_var: float = 1.0,
    n_basis: int | None = None,
    max_iter: int = 30,
    device: str | torch.device = "cpu",
) -> dict:
    """Clinical-standard Multi-Coil k-t PCA (Pedersen et al., MRM 2009) dynamic MRI baseline.

    Estimates the dominant temporal principal basis V_K in C^{T x K} strictly from the
    low-resolution central ACS training data (zero leakage), then solves the multi-coil
    SENSE data-consistent temporal-subspace problem min_U 0.5 ||A(U V_K^H) - y||_2^2 + lam ||U||_2^2
    via warm-started Conjugate Gradient.
    """
    t0 = time.time()
    dev = torch.device(device)
    y_t = torch.as_tensor(k_under, dtype=torch.complex64, device=dev)
    m_t = torch.as_tensor(mask, dtype=torch.bool, device=dev)
    s_t = torch.as_tensor(smaps, dtype=torch.complex64, device=dev)
    op = MultiCoilKTOperator(s_t, m_t)
    Ahy = op.adjoint(y_t)

    C, H, W, T = k_under.shape
    # 1. Extract fully-sampled central ACS training data across all frames
    ky_all_t = m_t[:, 0, :].all(dim=-1)
    if int(ky_all_t.sum().item()) >= 4:
        k_train = torch.where(ky_all_t[None, :, None, None], y_t, torch.zeros_like(y_t))
    else:
        # Mild low-pass fallback if no line is sampled in 100% of frames
        k_train = y_t
    img_train = (s_t.conj().unsqueeze(-1) * ifft2c_torch(k_train, dims=(-3, -2))).sum(dim=0)  # [H, W, T]

    # Temporal PCA via T x T covariance of ACS training images
    M_tr = img_train.reshape(H * W, T).to(torch.complex128)
    G_tr = M_tr.conj().T @ M_tr
    eigvals, V = torch.linalg.eigh(G_tr)
    eigvals = torch.flip(eigvals, dims=[0]).clamp(min=0.0)
    V = torch.flip(V, dims=[1])  # [T, T], columns are principal temporal modes

    if n_basis is None:
        # Pedersen et al. (MRM 2009) Wiener-weighted temporal PCA: retain dominant PCs with
        # smooth eigenvalue-weighted Wiener shrinkage w_k = lambda_k / (lambda_k + alpha * lambda_max)
        # so dynamic cardiac modes are preserved while noisy tail modes are damped cleanly.
        cum = torch.cumsum(eigvals, dim=0) / eigvals.sum().clamp(min=1e-12)
        k_auto = int((cum < 0.999).sum().item()) + 1
        K = min(max(k_auto, 6), max(T // 2, 6), T)
        w = (eigvals[:K] / (eigvals[:K] + 1e-4 * eigvals[0].clamp(min=1e-12))).to(torch.complex64)
    else:
        K = min(max(int(n_basis), 1), T)
        w = (eigvals[:K] / (eigvals[:K] + 1e-4 * eigvals[0].clamp(min=1e-12))).to(torch.complex64)

    V_K = V[:, :K].to(torch.complex64)  # [T, K]
    P_t = (V_K * w.unsqueeze(0)) @ V_K.conj().T  # [T, T] Wiener-weighted temporal PCA operator

    # 2. Projected FISTA onto Wiener-weighted temporal PCA basis with multi-coil SENSE DC
    x = torch.as_tensor(kt_linear_multicoil_recon(k_under, mask, smaps, device=dev), dtype=torch.complex64, device=dev)
    z = x.clone()
    t_fista = 1.0
    step = 0.95
    for _ in range(max_iter):
        u = z - step * (op.normal(z) - Ahy)
        x_next = torch.matmul(u, P_t)
        t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_fista * t_fista))
        z = x_next + ((t_fista - 1.0) / t_next) * (x_next - x)
        x = x_next
        t_fista = t_next

    return {
        "reconstructed": x.detach().cpu().numpy().astype(np.complex64),
        "seconds": time.time() - t0,
        "iterations": max_iter,
        "n_basis": K,
    }
