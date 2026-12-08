"""Exact Complex Gavish-Donoho Optimal Frobenius Shrinkage & Closed-Form Stein Divergence.

Implements the optimal Frobenius-norm singular-value shrinker for complex matrices
Y = X + Z in C^{m x n} (m >= n) with i.i.d. circular complex Gaussian noise
Z_{ij} ~ CN(0, v) (i.e. E[|Z_{ij}|^2] = v, real & imag parts independent N(0, v/2)),
together with its EXACT closed-form real-equivalent divergence (2*m*n real DOFs)
for Onsager correction inside Vector Approximate Message Passing (VAMP):

    eta*(sigma_i; tau, beta) = (tau / y_i) * sqrt((y_i^2 - 1 - beta)^2 - 4*beta)
                               for y_i = sigma_i / tau > 1 + sqrt(beta), else 0,
    where tau = sqrt(m * v), beta = n / m.

    (eta*)'(sigma_i) = (y_i^4 - (1 - beta)^2) / (y_i^2 * sqrt((y_i^2 - 1 - beta)^2 - 4*beta)).

    div_R(f)(Y) = sum_i eta'(s_i)
                + (2*m - 2*n + 1) * sum_i (eta(s_i) / s_i)
                + 4 * sum_{i < j} (s_i * eta(s_i) - s_j * eta(s_j)) / (s_i^2 - s_j^2).

Note on the square-root edge singularity:
    As y_i -> (1 + sqrt(beta))+, (eta*)'(sigma_i) -> +infinity.
    We smoothly regularise the denominator via `edge_eps` (or Huber-like edge cap)
    so the Onsager scalar alpha = div_R(f) / (2*m*n) stays strictly bounded in (0, 1).
"""

from __future__ import annotations

import math

import numpy as np
import torch


def complex_gd_shrink_and_div(
    Y: np.ndarray,
    noise_var: float,
    edge_eps: float = 1e-3,
    max_deriv: float = 50.0,
) -> tuple[np.ndarray, float, int]:
    """NumPy reference implementation of Complex GD Shrinker + Exact Stein Divergence.

    Parameters
    ----------
    Y         : complex array [m, n] (if m < n, internally transposed)
    noise_var : complex noise variance v = E[|Z_ij|^2] > 0
    edge_eps  : relative margin above MP bulk edge (1 + sqrt(beta)) to avoid 1/0 slope
    max_deriv : upper cap on individual eta'(s_i) near the square-root MP edge

    Returns
    -------
    Y_hat : denoised complex matrix [m, n]
    div   : exact real-equivalent divergence div_R(f)(Y) in [0, 2*m*n]
    rank  : number of non-zero shrunk singular values
    """
    arr = np.asarray(Y, dtype=np.complex128)
    transposed = arr.shape[0] < arr.shape[1]
    A = arr.T if transposed else arr
    m, n = A.shape
    beta = float(n) / float(m)

    if noise_var <= 1e-30:
        return arr.copy(), float(2 * m * n), n

    tau = math.sqrt(float(m) * float(noise_var))
    U, s, Vh = np.linalg.svd(A, full_matrices=False)

    edge = 1.0 + math.sqrt(beta)
    y = s / tau
    eta = np.zeros_like(s)
    deta = np.zeros_like(s)
    keep = y > edge * (1.0 + edge_eps)
    if np.any(keep):
        yk = y[keep]
        rad = np.maximum((yk * yk - 1.0 - beta) ** 2 - 4.0 * beta, 1e-30)
        sq = np.sqrt(rad)
        eta[keep] = tau * sq / yk
        raw_d = (yk ** 4 - (1.0 - beta) ** 2) / (yk * yk * sq)
        deta[keep] = np.minimum(raw_d, max_deriv) if max_deriv is not None else raw_d

    A_hat = (U * eta) @ Vh
    Y_hat = A_hat.T if transposed else A_hat

    # Exact complex real-equivalent divergence (2*m*n DOFs)
    div = float(np.sum(deta))
    div += float(2 * m - 2 * n + 1) * float(np.sum(np.where(s > 1e-30, eta / np.maximum(s, 1e-30), 0.0)))

    # Pairwise spectral interaction term (handle near-degenerate singular values cleanly)
    if n > 1:
        iu = np.triu_indices(n, k=1)
        s_i, s_j = s[iu[0]], s[iu[1]]
        e_i, e_j = eta[iu[0]], eta[iu[1]]
        denom = s_i * s_i - s_j * s_j
        num = s_i * e_i - s_j * e_j
        # L'Hopital limit as s_j -> s_i: (eta(s_i) + s_i * eta'(s_i)) / (2 * s_i)
        d_i = deta[iu[0]]
        limit = np.where(s_i > 1e-30, (e_i + s_i * d_i) / np.maximum(2.0 * s_i, 1e-30), 0.0)
        pair = np.where(np.abs(denom) > 1e-12 * np.maximum(s_i * s_i, 1e-30), num / np.where(np.abs(denom) > 1e-30, denom, 1.0), limit)
        div += 4.0 * float(np.sum(pair))

    return Y_hat, float(div), int(np.sum(keep))


def complex_gd_shrink_and_div_torch(
    Y: torch.Tensor,
    noise_var: torch.Tensor | float,
    edge_eps: float = 1e-3,
    max_deriv: float | None = 50.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched PyTorch Complex GD Shrinker + Exact Stein Divergence for [..., m, n] tensors.

    Supports both single complex matrices [m, n] and batched LLR patches [B, m, n] on CPU/CUDA.
    Runs SVD / Hermitian Gram projection in complex128/float64 for numerical stability,
    returning outputs cast back to Y.dtype.

    Returns
    -------
    Y_hat : denoised complex tensor of same shape/dtype as Y
    alpha : normalised divergence per matrix in [0, 1] (div_R / (2*m*n)), shape [...]
    rank  : kept signal rank per matrix, shape [...]
    """
    orig_dtype = Y.dtype
    orig_shape = Y.shape
    m, n = orig_shape[-2], orig_shape[-1]
    transposed = m < n
    if transposed:
        A = Y.transpose(-2, -1)
        m, n = n, m
    else:
        A = Y

    batch_shape = A.shape[:-2]
    A_flat = A.reshape(-1, m, n).to(torch.complex128)
    B = A_flat.shape[0]
    dev = A_flat.device
    beta = float(n) / float(m)

    if isinstance(noise_var, torch.Tensor):
        v = noise_var.to(device=dev, dtype=torch.float64).reshape(-1)
        if v.numel() == 1:
            v = v.expand(B)
    else:
        v = torch.full((B,), float(noise_var), dtype=torch.float64, device=dev)

    # Exact Hermitian Gram matrix G = A^H A in complex128 [B, n, n] — avoids tall U allocation
    G = torch.matmul(A_flat.conj().transpose(-2, -1), A_flat)
    eigvals, V = torch.linalg.eigh(G)                          # ascending real eigenvalues [B, n]
    eigvals = torch.flip(eigvals, dims=[-1]).clamp(min=0.0)
    V = torch.flip(V, dims=[-1])
    s = torch.sqrt(eigvals)                                    # [B, n]

    tau = torch.sqrt((float(m) * v).clamp(min=0.0)).unsqueeze(-1)  # [B, 1]
    edge = 1.0 + math.sqrt(beta)
    zero_noise = (tau <= 1e-15).squeeze(-1)

    y = s / tau.clamp(min=1e-30)
    keep = y > (edge * (1.0 + edge_eps))
    rad = ((y * y - 1.0 - beta) ** 2 - 4.0 * beta).clamp(min=1e-30)
    sq = torch.sqrt(rad)
    eta = torch.where(keep, tau * sq / y.clamp(min=1e-30), torch.zeros_like(s))
    deta = torch.where(keep, (y ** 4 - (1.0 - beta) ** 2) / (y * y * sq).clamp(min=1e-30), torch.zeros_like(s))
    if max_deriv is not None:
        deta = deta.clamp(max=float(max_deriv))

    if zero_noise.any():
        eta = torch.where(zero_noise.unsqueeze(-1), s, eta)
        deta = torch.where(zero_noise.unsqueeze(-1), torch.ones_like(s), deta)
        keep = torch.where(zero_noise.unsqueeze(-1), torch.ones_like(keep), keep)

    # Exact spectral projection: A_hat = A @ (V diag(eta / s) V^H)
    ratios = torch.where(s > 1e-30, eta / s.clamp(min=1e-30), torch.zeros_like(s))
    P = torch.matmul(V * ratios.unsqueeze(-2), V.conj().transpose(-2, -1))
    A_hat = torch.matmul(A_flat, P)

    # Exact complex Stein divergence [B]
    div = deta.sum(dim=-1) + float(2 * m - 2 * n + 1) * ratios.sum(dim=-1)
    if n > 1:
        iu = torch.triu_indices(n, n, offset=1, device=dev)
        s_i, s_j = s[:, iu[0]], s[:, iu[1]]
        e_i, e_j = eta[:, iu[0]], eta[:, iu[1]]
        d_i = deta[:, iu[0]]
        denom = s_i * s_i - s_j * s_j
        num = s_i * e_i - s_j * e_j
        safe_denom = torch.where(denom.abs() > 1e-30, denom, torch.ones_like(denom))
        limit = torch.where(s_i > 1e-30, (e_i + s_i * d_i) / (2.0 * s_i).clamp(min=1e-30), torch.zeros_like(s_i))
        pair = torch.where(denom.abs() > 1e-12 * (s_i * s_i).clamp(min=1e-30), num / safe_denom, limit)
        div = div + 4.0 * pair.sum(dim=-1)

    alpha = (div / float(2 * m * n)).clamp(min=0.0, max=1.0)
    rank = keep.sum(dim=-1)

    Y_hat = A_hat.reshape(*batch_shape, m, n).to(orig_dtype)
    if transposed:
        Y_hat = Y_hat.transpose(-2, -1)
    return Y_hat, alpha.reshape(batch_shape), rank.reshape(batch_shape)


def llr_gd_denoise_and_div_torch(
    x: torch.Tensor,
    noise_var: float | torch.Tensor,
    patch_size: int = 12,
    shift: tuple[int, int] = (0, 0),
    g_map: torch.Tensor | None = None,
    edge_eps: float = 1e-3,
    max_deriv: float | None = 50.0,
) -> tuple[torch.Tensor, float, float]:
    """Non-overlapping cycle-spun Locally Low-Rank (LLR) Complex GD denoiser + exact divergence.

    Applies optional spatial g-factor / noise-level normalisation `g_map` [H, W] before
    non-overlapping `patch_size x patch_size` LLR Gavish-Donoho shrinkage (with periodic
    cycle-spinning `shift`), then un-normalises. Because the partitioned patch transform
    with periodic shifts is an EXACT orthogonal partition of all H*W*T voxels (and scaling
    by g_map cancels identically in the Jacobian trace: d/dx [g * D(x/g)] = D'(x/g)!),
    the exact global normalised divergence is simply the voxel-weighted average of patch
    divergences!

    Parameters
    ----------
    x          : complex 2D+t slice [H, W, T]
    noise_var  : scalar complex variance v (or per-voxel variance if g_map is applied)
    patch_size : spatial patch width P (recommended 12 or 16 so P^2 >> T)
    shift      : (sh_r, sh_c) periodic cycle-spinning shift for shift-invariance
    g_map      : optional positive real [H, W] local noise-std multiplier (e.g. g-factor)
    """
    H, W, T = x.shape
    P = int(patch_size)
    sh_r, sh_c = int(shift[0]) % P, int(shift[1]) % P

    # Optional spatial noise whitening by g_map (note: J[g * f(x/g)] = g * f'(x/g) * g^{-1} -> same trace!)
    if g_map is not None:
        g = g_map.to(device=x.device, dtype=torch.float32).clamp(min=1e-4).unsqueeze(-1)
        x_w = x / g
    else:
        g = None
        x_w = x

    # Cycle-spin shift + mirror/zero pad to exact multiples of P
    if sh_r or sh_c:
        x_s = torch.roll(x_w, shifts=(sh_r, sh_c), dims=(0, 1))
    else:
        x_s = x_w

    pad_h = (P - (H % P)) % P
    pad_w = (P - (W % P)) % P
    if pad_h or pad_w:
        # Reflect-pad complex tensor via real/imag channels
        xr = torch.nn.functional.pad(x_s.real.permute(2, 0, 1).unsqueeze(0), (0, pad_w, 0, pad_h), mode="reflect")
        xi = torch.nn.functional.pad(x_s.imag.permute(2, 0, 1).unsqueeze(0), (0, pad_w, 0, pad_h), mode="reflect")
        x_p = torch.complex(xr.squeeze(0), xi.squeeze(0)).permute(1, 2, 0)
    else:
        x_p = x_s

    Hp, Wp, _ = x_p.shape
    nh, nw = Hp // P, Wp // P
    # [nh, P, nw, P, T] -> [nh*nw, P*P, T]
    patches = x_p.reshape(nh, P, nw, P, T).permute(0, 2, 1, 3, 4).reshape(nh * nw, P * P, T)

    patches_hat, alphas, ranks = complex_gd_shrink_and_div_torch(
        patches, noise_var=noise_var, edge_eps=edge_eps, max_deriv=max_deriv
    )

    x_p_hat = patches_hat.reshape(nh, nw, P, P, T).permute(0, 2, 1, 3, 4).reshape(Hp, Wp, T)
    x_s_hat = x_p_hat[:H, :W, :]
    if sh_r or sh_c:
        x_w_hat = torch.roll(x_s_hat, shifts=(-sh_r, -sh_c), dims=(0, 1))
    else:
        x_w_hat = x_s_hat

    x_hat = (x_w_hat * g) if g is not None else x_w_hat
    alpha_mean = float(alphas.mean().item())
    rank_mean = float(ranks.float().mean().item())
    return x_hat, alpha_mean, rank_mean
