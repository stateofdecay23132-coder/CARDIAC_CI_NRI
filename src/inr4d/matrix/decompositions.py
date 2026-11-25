"""Matrix & tensor decompositions for 4D cardiac cine-MRI (Golub & Van Loan, 4th ed.).

Implements mathematically principled noise/junk truncation ("отсечение мусора") and
low-rank spatiotemporal structure extraction:

  1. Casorati matrix SVD & spectral diagnostics (Ch. 2 & 8).
  2. Gavish-Donoho optimal hard thresholding and Frobenius-optimal singular value
     shrinkage using the exact Marchenko-Pastur median (IEEE TIT 2014 / 2017).
  3. Marchenko-Pastur PCA (MP-PCA, Veraart et al., NeuroImage 2016) automatic
     signal-rank and noise-variance estimation.
  4. L + S (Low-Rank + Sparse / Robust PCA via IALM/ADMM, Candes et al. 2011;
     Otazo et al., MRM 2015) separating correlated cardiac dynamics from sparse
     local contrast/edges.
  5. 4D Higher-Order SVD / Tucker decomposition (HOSVD, Golub & Van Loan Ch. 12.5)
     with mode-wise Gavish-Donoho or energy truncation.
  6. Low-Rank + Periodic Temporal Smoothness Matrix Completion via proximal SVT.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# --------------------------------------------------------------------------- Casorati & MP helpers

def to_casorati(vol4d: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Reshape 4D volume [H, W, D, T] -> Casorati matrix M [H*W*D, T] (float64)."""
    arr = np.asarray(vol4d, dtype=np.float64)
    if arr.ndim != 4:
        raise ValueError(f"expected 4D volume [H, W, D, T], got {arr.shape}")
    h, w, d, t = arr.shape
    return arr.reshape(h * w * d, t), (h, w, d)


def from_casorati(M: np.ndarray, shape_hwd: tuple[int, int, int]) -> np.ndarray:
    """Reshape Casorati matrix [H*W*D, T] -> float32 volume [H, W, D, T]."""
    h, w, d = shape_hwd
    return np.asarray(M, dtype=np.float32).reshape(h, w, d, M.shape[1])


def marchenko_pastur_median(beta: float, grid_points: int = 4096) -> float:
    """Median mu_beta of the Marchenko-Pastur distribution with aspect ratio beta in (0, 1]."""
    beta = float(np.clip(beta, 1e-6, 1.0))
    lo = (1.0 - np.sqrt(beta)) ** 2
    hi = (1.0 + np.sqrt(beta)) ** 2
    # Integrate density on interior grid (avoid 0/0 at endpoints)
    x = np.linspace(lo, hi, grid_points, dtype=np.float64)
    mid = 0.5 * (x[:-1] + x[1:])
    rad = np.maximum((hi - mid) * (mid - lo), 0.0)
    pdf = np.sqrt(rad) / (2.0 * np.pi * beta * mid)
    cdf = np.cumsum(pdf * (x[1:] - x[:-1]))
    cdf = cdf / cdf[-1]
    idx = int(np.searchsorted(cdf, 0.5))
    return float(mid[min(idx, len(mid) - 1)])


def gavish_donoho_hard_coeff(beta: float) -> float:
    """Exact optimal hard-threshold factor lambda*(beta) for Frobenius error (Gavish-Donoho 2014 Eq. 4)."""
    beta = float(np.clip(beta, 1e-6, 1.0))
    return float(np.sqrt(2.0 * (beta + 1.0) + 8.0 * beta / (beta + 1.0 + np.sqrt(beta * beta + 14.0 * beta + 1.0))))


@dataclass
class SVDTruncateResult:
    reconstructed: np.ndarray        # [H, W, D, T] float32
    singular_values: np.ndarray      # raw singular values (after optional mean-centering)
    shrunk_values: np.ndarray        # shrunk/truncated singular values
    rank: int                        # number of kept modes (excluding mean if centered)
    sigma_est: float                 # estimated noise std (in input intensity units)
    threshold: float                 # singular value cutoff
    energy_retained: float           # fraction of centered Frobenius energy kept
    method: str


def gavish_donoho_denoise(
    vol4d: np.ndarray,
    mode: str = "optimal_shrink",
    center: bool = True,
    sigma: float | None = None,
) -> SVDTruncateResult:
    """Gavish-Donoho optimal singular value hard-thresholding or Frobenius-optimal shrinkage.

    mode:
      - 'hard'           : optimal hard threshold at lambda*(beta) * sigma * sqrt(m)
      - 'optimal_shrink' : Frobenius-optimal nonlinear shrinker eta*(y) (Gavish & Donoho 2017)
      - 'soft'           : soft thresholding at (1 + sqrt(beta)) * sigma * sqrt(m)
    """
    M, shape_hwd = to_casorati(vol4d)
    if center:
        mean = M.mean(axis=1, keepdims=True)
        Mc = M - mean
    else:
        mean = None
        Mc = M

    transposed = Mc.shape[0] < Mc.shape[1]
    A = Mc.T if transposed else Mc
    m, n = A.shape                                             # m >= n
    U, s, Vt = np.linalg.svd(A, full_matrices=False)

    # Effective degrees of freedom: if row-centered, the last singular value is ~0.
    s_nz = s[:-1] if (center and n > 2) else s
    beta = float(len(s_nz)) / float(m)
    mu_beta = marchenko_pastur_median(beta)
    if sigma is None:
        s_med = float(np.median(s_nz))
        sigma_est = s_med / max(np.sqrt(m * mu_beta), 1e-12)
    else:
        sigma_est = float(sigma)

    scale = sigma_est * np.sqrt(m)
    bulk_edge = (1.0 + np.sqrt(beta)) * scale

    if scale <= 1e-15:
        s_hat = s.copy()
        thr = 0.0
    elif mode == "hard":
        thr = gavish_donoho_hard_coeff(beta) * scale
        s_hat = np.where(s > thr, s, 0.0)
    elif mode == "soft":
        thr = bulk_edge
        s_hat = np.maximum(s - thr, 0.0)
    elif mode == "optimal_shrink":
        thr = bulk_edge
        y = s / scale
        s_hat = np.zeros_like(s)
        keep = y > (1.0 + np.sqrt(beta))
        yk = y[keep]
        inner = np.maximum((yk * yk - beta - 1.0) ** 2 - 4.0 * beta, 0.0)
        s_hat[keep] = scale * np.sqrt(inner) / yk
    else:
        raise ValueError(f"unknown mode {mode!r}; expected 'hard', 'soft', or 'optimal_shrink'")

    # Always keep at least 1 mode if the signal is non-zero
    if np.all(s_hat == 0) and s[0] > 0:
        s_hat[0] = s[0]

    A_hat = (U * s_hat) @ Vt
    Mc_hat = A_hat.T if transposed else A_hat
    M_hat = Mc_hat + mean if mean is not None else Mc_hat

    total_e = float(np.sum(s * s))
    kept_e = float(np.sum(s_hat * s_hat)) / total_e if total_e > 0 else 1.0
    rank = int(np.sum(s_hat > 0))
    return SVDTruncateResult(
        reconstructed=from_casorati(M_hat, shape_hwd),
        singular_values=s,
        shrunk_values=s_hat,
        rank=rank,
        sigma_est=float(sigma_est),
        threshold=float(thr),
        energy_retained=float(kept_e),
        method=f"gavish_donoho_{mode}",
    )


def mppca_denoise(vol4d: np.ndarray, center: bool = True, shrink: bool = True) -> SVDTruncateResult:
    """Marchenko-Pastur PCA (Veraart et al., NeuroImage 2016) on the Casorati matrix.

    Finds the smallest signal rank P such that the tail eigenvalues lambda_{P+1..n}
    satisfy the Marchenko-Pastur edge-width criterion:
        lambda_{P+1} - lambda_n <= 4 * sqrt((n - P) / m) * mean(lambda_{P+1..n}).
    """
    M, shape_hwd = to_casorati(vol4d)
    mean = M.mean(axis=1, keepdims=True) if center else None
    Mc = M - mean if mean is not None else M

    transposed = Mc.shape[0] < Mc.shape[1]
    A = Mc.T if transposed else Mc
    m, n = A.shape
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    # Effective spectrum drops the exact-zero singular value induced by centering
    n_eff = n - 1 if (center and n > 2) else n
    lam = (s[:n_eff] ** 2) / float(m)

    rank = n_eff
    sigma2 = 0.0
    for p in range(n_eff - 1):
        tail = lam[p:]
        k = len(tail)
        mean_tail = float(tail.mean())
        gamma = float(k) / float(m)
        if (tail[0] - tail[-1]) <= 4.0 * np.sqrt(gamma) * mean_tail:
            rank = p
            sigma2 = mean_tail
            break
    if rank == 0 and s[0] > 0:
        rank = 1

    sigma_est = float(np.sqrt(max(sigma2, 0.0)))
    s_hat = np.zeros_like(s)
    if shrink and sigma_est > 0:
        # Optimal eigenvalue shrinkage (Gavish-Donoho / Benaych-Georges-Nadakuditi) above rank P
        beta = float(n_eff) / float(m)
        scale = sigma_est * np.sqrt(m)
        for i in range(rank):
            yi = s[i] / scale
            if yi > 1.0 + np.sqrt(beta):
                inner = max((yi * yi - beta - 1.0) ** 2 - 4.0 * beta, 0.0)
                s_hat[i] = scale * np.sqrt(inner) / yi
            else:
                s_hat[i] = s[i]
    else:
        s_hat[:rank] = s[:rank]

    A_hat = (U * s_hat) @ Vt
    Mc_hat = A_hat.T if transposed else A_hat
    M_hat = Mc_hat + mean if mean is not None else Mc_hat
    total_e = float(np.sum(s * s))
    kept_e = float(np.sum(s_hat * s_hat)) / total_e if total_e > 0 else 1.0
    thr = float(s[rank]) if rank < len(s) else 0.0
    return SVDTruncateResult(
        reconstructed=from_casorati(M_hat, shape_hwd),
        singular_values=s,
        shrunk_values=s_hat,
        rank=int(np.sum(s_hat > 0)),
        sigma_est=sigma_est,
        threshold=thr,
        energy_retained=kept_e,
        method="mppca",
    )


# --------------------------------------------------------------------------- L + S (RPCA / Otazo)

@dataclass
class LSResult:
    low_rank: np.ndarray             # [H, W, D, T] float32
    sparse: np.ndarray               # [H, W, D, T] float32
    reconstructed: np.ndarray        # low_rank + sparse
    rank_L: int
    sparsity_S: float                # fraction of near-zero entries in S
    iterations: int
    residual_rel: float


def rpcal_plus_s(
    vol4d: np.ndarray,
    lam: float | None = None,
    max_iter: int = 80,
    tol: float = 1e-5,
    mu: float | None = None,
    rho: float = 1.25,
) -> LSResult:
    """Inexact Augmented Lagrangian (IALM) solver for Low-Rank + Sparse decomposition:

        min_{L, S}  ||L||_* + lam * ||S||_1    s.t.  L + S = M

    In cardiac cine-MRI (Otazo et al., MRM 2015), L captures background + correlated
    cardiac motion and S captures localised dynamic contrast / sharp moving edges.
    Default lam = 1 / sqrt(max(m, n)) (Candes et al., JACM 2011).
    """
    M, shape_hwd = to_casorati(vol4d)
    m, n = M.shape
    norm_M = float(np.linalg.norm(M, "fro"))
    if norm_M == 0:
        z = np.zeros_like(vol4d, dtype=np.float32)
        return LSResult(z, z, z, 0, 1.0, 0, 0.0)

    if lam is None:
        lam = 1.0 / np.sqrt(max(m, n))
    # Estimate spectral norm via first singular value
    _, s0, _ = np.linalg.svd(M, full_matrices=False)
    norm_2 = float(s0[0])
    norm_inf = float(np.max(np.abs(M))) / lam
    dual_norm = max(norm_2, norm_inf, 1e-12)
    Y = M / dual_norm

    mu_cur = float(1.25 / max(norm_2, 1e-12)) if mu is None else float(mu)
    mu_max = mu_cur * 1e6
    L = np.zeros_like(M)
    S = np.zeros_like(M)

    it = 0
    rel_err = 1.0
    rank_L = 0
    for it in range(1, max_iter + 1):
        # L-step: Singular Value Thresholding (SVT)
        W = M - S + Y / mu_cur
        U, s, Vt = np.linalg.svd(W, full_matrices=False)
        s_thr = np.maximum(s - 1.0 / mu_cur, 0.0)
        rank_L = int(np.sum(s_thr > 0))
        L = (U[:, :rank_L] * s_thr[:rank_L]) @ Vt[:rank_L, :] if rank_L > 0 else np.zeros_like(M)

        # S-step: elementwise soft-thresholding
        T_mat = M - L + Y / mu_cur
        tau_s = lam / mu_cur
        S = np.sign(T_mat) * np.maximum(np.abs(T_mat) - tau_s, 0.0)

        # Dual update
        Z = M - L - S
        rel_err = float(np.linalg.norm(Z, "fro")) / norm_M
        if rel_err < tol:
            break
        Y = Y + mu_cur * Z
        mu_cur = min(mu_cur * rho, mu_max)

    sparsity = float(np.mean(np.abs(S) < 1e-4 * float(np.std(M) + 1e-12)))
    L4 = from_casorati(L, shape_hwd)
    S4 = from_casorati(S, shape_hwd)
    return LSResult(
        low_rank=L4,
        sparse=S4,
        reconstructed=(L4 + S4).astype(np.float32),
        rank_L=rank_L,
        sparsity_S=sparsity,
        iterations=it,
        residual_rel=rel_err,
    )


# --------------------------------------------------------------------------- 4D HOSVD / Tucker (Golub & Van Loan Ch. 12.5)

def unfold(tensor: np.ndarray, mode: int) -> np.ndarray:
    """Mode-n matricization (unfolding) of an N-way tensor."""
    return np.moveaxis(tensor, mode, 0).reshape(tensor.shape[mode], -1)


def fold(mat: np.ndarray, mode: int, shape: tuple[int, ...]) -> np.ndarray:
    """Inverse of mode-n matricization."""
    perm_shape = (shape[mode],) + tuple(s for i, s in enumerate(shape) if i != mode)
    return np.moveaxis(mat.reshape(perm_shape), 0, mode)


def mode_product(tensor: np.ndarray, matrix: np.ndarray, mode: int) -> np.ndarray:
    """n-mode tensor-matrix product: tensor x_mode matrix."""
    out = np.tensordot(matrix, tensor, axes=([1], [mode]))
    return np.moveaxis(out, 0, mode)


@dataclass
class HOSVDResult:
    reconstructed: np.ndarray        # [H, W, D, T] float32
    core_shape: tuple[int, ...]
    ranks: tuple[int, ...]
    compression_ratio: float
    energy_retained: float


def hosvd_denoise(
    vol4d: np.ndarray,
    ranks: tuple[int, int, int, int] | None = None,
    energy: float = 0.995,
    use_gavish_donoho: bool = False,
) -> HOSVDResult:
    """4D Higher-Order SVD / Tucker truncation (Golub & Van Loan, 4th ed., Sec. 12.5).

    If `ranks` is given, truncates each mode to `ranks[k]`.
    Otherwise chooses per-mode rank via Gavish-Donoho hard threshold (if `use_gavish_donoho`)
    or cumulative squared singular-value energy >= `energy`.
    """
    X = np.asarray(vol4d, dtype=np.float64)
    if X.ndim != 4:
        raise ValueError(f"expected 4D volume, got {X.shape}")
    factors = []
    chosen = []
    for mode in range(4):
        A = unfold(X, mode)                                    # [I_mode, prod(other)]
        U, s, _ = np.linalg.svd(A, full_matrices=False)
        if ranks is not None:
            r = max(1, min(int(ranks[mode]), len(s)))
        elif use_gavish_donoho and len(s) >= 3:
            m, n = max(A.shape), min(A.shape)
            beta = float(n) / float(m)
            mu = marchenko_pastur_median(beta)
            sigma = float(np.median(s)) / max(np.sqrt(m * mu), 1e-12)
            thr = gavish_donoho_hard_coeff(beta) * sigma * np.sqrt(m)
            r = max(1, int(np.sum(s > thr)))
        else:
            e = np.cumsum(s * s) / max(float(np.sum(s * s)), 1e-15)
            r = int(np.searchsorted(e, energy)) + 1
            r = max(1, min(r, len(s)))
        factors.append(U[:, :r])
        chosen.append(r)

    core = X
    for mode, U in enumerate(factors):
        core = mode_product(core, U.T, mode)

    rec = core
    for mode, U in enumerate(factors):
        rec = mode_product(rec, U, mode)

    stored = int(core.size + sum(u.size for u in factors))
    comp = float(X.size) / max(stored, 1)
    total_e = float(np.sum(X * X))
    kept_e = float(np.sum(core * core)) / total_e if total_e > 0 else 1.0
    return HOSVDResult(
        reconstructed=rec.astype(np.float32),
        core_shape=tuple(core.shape),
        ranks=tuple(chosen),
        compression_ratio=comp,
        energy_retained=kept_e,
    )


# --------------------------------------------------------------------------- Low-Rank + Temporal Smoothness Completion

def svt_temporal_completion(
    known_block: np.ndarray,
    known_frames,
    num_frames: int,
    lam_nuclear: float = 0.05,
    lam_smooth: float = 0.5,
    max_iter: int = 120,
    tol: float = 1e-5,
    periodic: bool = True,
) -> np.ndarray:
    """Complete missing cardiac frames on the Casorati matrix via convex Low-Rank + Periodic
    Temporal Smoothness minimisation:

        min_X  0.5 * ||P_Omega(X - Y)||_F^2 + lam_nuclear * ||X - mean||_* + 0.5 * lam_smooth * ||X D^T||_F^2

    where D is the periodic first-difference operator along time (cyclic heartbeat).
    Solved by accelerated proximal gradient (FISTA) with exact SVT proximal steps.
    """
    known = np.asarray(known_block, dtype=np.float64)
    h, w, d, nk = known.shape
    known_idx = np.asarray(known_frames, dtype=int)
    if nk != len(known_idx):
        raise ValueError("known_block last axis must match len(known_frames)")

    T = int(num_frames)
    N = h * w * d
    Y = np.zeros((N, T), dtype=np.float64)
    Y[:, known_idx] = known.reshape(N, nk)
    obs = np.zeros(T, dtype=bool)
    obs[known_idx] = True

    # Initialise missing columns by linear temporal interpolation (warm start)
    from inr4d.evaluation.baselines import interpolate_frames
    X0 = interpolate_frames(known.astype(np.float32), known_idx, np.arange(T)).astype(np.float64).reshape(N, T)
    mean = X0.mean(axis=1, keepdims=True)
    X = X0 - mean
    Y_c = Y - mean

    # Temporal Laplacian L = D^T D (periodic ring or path)
    D_mat = np.zeros((T, T), dtype=np.float64)
    for t in range(T - 1):
        D_mat[t, t] = -1.0
        D_mat[t, t + 1] = 1.0
    if periodic:
        D_mat[T - 1, T - 1] = -1.0
        D_mat[T - 1, 0] = 1.0
    L_t = D_mat.T @ D_mat                                      # [T, T], spectral norm <= 4

    # Lipschitz constant of smooth part: 1 + 4 * lam_smooth
    lip = 1.0 + 4.0 * float(lam_smooth)
    step = 1.0 / lip
    # Scale nuclear penalty relative to leading singular value of initial guess
    _, s0, _ = np.linalg.svd(X, full_matrices=False)
    tau = float(lam_nuclear) * float(s0[0] if len(s0) else 1.0) * step

    Z = X.copy()
    t_fista = 1.0
    for _ in range(max_iter):
        grad = lam_smooth * (Z @ L_t)
        grad[:, obs] += Z[:, obs] - Y_c[:, obs]
        W = Z - step * grad
        U, s, Vt = np.linalg.svd(W, full_matrices=False)
        s_thr = np.maximum(s - tau, 0.0)
        r = int(np.sum(s_thr > 0))
        X_next = (U[:, :r] * s_thr[:r]) @ Vt[:r, :] if r > 0 else np.zeros_like(W)
        # Keep observed frames tightly consistent? No — soft fidelity allows denoising!
        diff = float(np.linalg.norm(X_next - X, "fro")) / max(float(np.linalg.norm(X, "fro")), 1e-12)
        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_fista * t_fista))
        Z = X_next + ((t_fista - 1.0) / t_next) * (X_next - X)
        X = X_next
        t_fista = t_next
        if diff < tol:
            break

    return from_casorati(X + mean, (h, w, d))


def spectral_profile(vol4d: np.ndarray, center: bool = True) -> dict:
    """Return singular-value spectrum, effective rank, and Gavish-Donoho / MP-PCA diagnostics."""
    gd = gavish_donoho_denoise(vol4d, mode="optimal_shrink", center=center)
    mp = mppca_denoise(vol4d, center=center, shrink=True)
    s = gd.singular_values
    p = (s * s) / max(float(np.sum(s * s)), 1e-15)
    p_nz = p[p > 1e-15]
    shannon_erank = float(np.exp(-np.sum(p_nz * np.log(p_nz))))
    cum_e = np.cumsum(p)
    return {
        "singular_values": s.tolist(),
        "cumulative_energy": cum_e.tolist(),
        "shannon_effective_rank": shannon_erank,
        "rank_90pct": int(np.searchsorted(cum_e, 0.90) + 1),
        "rank_95pct": int(np.searchsorted(cum_e, 0.95) + 1),
        "rank_99pct": int(np.searchsorted(cum_e, 0.99) + 1),
        "gavish_donoho_rank": gd.rank,
        "gavish_donoho_sigma": gd.sigma_est,
        "mppca_rank": mp.rank,
        "mppca_sigma": mp.sigma_est,
    }
