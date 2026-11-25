"""Baselines the network has to beat.

1. Linear interpolation (`linear_along_axis`, `interpolate_slices`, `interpolate_frames`):
   fills missing positions along one axis by linear interpolation between the nearest
   known positions on both sides.
2. Matrix-theoretic k-t PCA (`svd_spline_frames`):
   thin SVD of the Casorati matrix of known frames (optionally denoised with Gavish-Donoho
   optimal singular value shrinkage), followed by periodic cubic-spline or trigonometric
   interpolation of the right singular vectors V across the cardiac cycle.
3. Low-Rank + Periodic Temporal Smoothness Matrix Completion (`svt_complete_frames`):
   convex nuclear-norm + temporal-Laplacian completion solved by FISTA-SVT.
"""

from __future__ import annotations

import numpy as np


def linear_along_axis(known: np.ndarray, known_idx, query_idx, axis: int) -> np.ndarray:
    """known: array whose `axis` has len(known_idx) entries at positions known_idx.
    Returns the array with that axis replaced by values at query_idx (can be fractional)."""
    known = np.asarray(known, np.float32)
    known_idx = np.asarray(known_idx, np.float64)
    query_idx = np.asarray(query_idx, np.float64)
    order = np.argsort(known_idx)
    known_idx = known_idx[order]
    known = np.take(known, order, axis=axis)
    hi = np.clip(np.searchsorted(known_idx, query_idx, side="left"), 0, len(known_idx) - 1)
    lo = np.clip(hi - 1, 0, len(known_idx) - 1)
    exact = known_idx[hi] == query_idx
    lo = np.where(exact, hi, lo)
    span = known_idx[hi] - known_idx[lo]
    w = np.where(span > 0, (query_idx - known_idx[lo]) / np.where(span > 0, span, 1), 0.0)
    w = np.clip(w, 0.0, 1.0).astype(np.float32)
    a = np.take(known, lo, axis=axis)
    b = np.take(known, hi, axis=axis)
    shape = [1] * known.ndim
    shape[axis] = len(query_idx)
    w = w.reshape(shape)
    return (1.0 - w) * a + w * b


def interpolate_slices(block, known_slices, query_slices):
    """block [h, w, len(known_slices), t] -> [h, w, len(query_slices), t]."""
    return linear_along_axis(block, known_slices, query_slices, axis=2)


def interpolate_frames(block, known_frames, query_frames):
    """block [h, w, d, len(known_frames)] -> [h, w, d, len(query_frames)]."""
    return linear_along_axis(block, known_frames, query_frames, axis=3)


def svd_spline_frames(
    known: np.ndarray,
    known_frames,
    query_frames,
    num_frames: int,
    rank: int | None = None,
    shrink: str = "none",
    interpolator: str = "periodic_cubic",
) -> np.ndarray:
    """Image-space k-t PCA temporal interpolation (Golub & Van Loan SVD + smooth basis V(t)).

    Parameters
    ----------
    known : [H, W, D, K] array at `known_frames`
    known_frames : 1D array-like of observed frame indices in [0, num_frames - 1]
    query_frames : 1D array-like of target frame indices (may be fractional)
    num_frames : total frames T in the cardiac cycle (for periodic wraparound)
    rank : optional fixed rank truncation (None = keep all or Gavish-Donoho rank)
    shrink : 'none' | 'optimal_shrink' | 'hard' (Gavish-Donoho noise truncation on known frames)
    interpolator : 'periodic_cubic' | 'pchip' | 'cubic' | 'fourier'
    """
    from scipy.interpolate import CubicSpline, PchipInterpolator

    from inr4d.matrix.decompositions import gavish_donoho_hard_coeff, marchenko_pastur_median

    arr = np.asarray(known, dtype=np.float64)
    h, w, d, nk = arr.shape
    kf = np.asarray(known_frames, dtype=np.float64)
    qf = np.asarray(query_frames, dtype=np.float64)
    order = np.argsort(kf)
    kf = kf[order]
    M = arr[..., order].reshape(h * w * d, nk)

    mean = M.mean(axis=1, keepdims=True)
    Mc = M - mean
    U, s, Vt = np.linalg.svd(Mc, full_matrices=False)        # U:[N,K], s:[K], Vt:[K,K]

    s_use = s.copy()
    if shrink in ("optimal_shrink", "hard") and nk >= 3:
        m = Mc.shape[0]
        s_nz = s[:-1]
        beta = float(len(s_nz)) / float(m)
        mu = marchenko_pastur_median(beta)
        sigma = float(np.median(s_nz)) / max(np.sqrt(m * mu), 1e-12)
        scale = sigma * np.sqrt(m)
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
        if np.all(s_use == 0) and s[0] > 0:
            s_use[0] = s[0]

    if rank is not None:
        r = max(1, min(int(rank), len(s_use)))
        s_use[r:] = 0.0
    active = np.where(s_use > 0)[0]
    if active.size == 0:
        active = np.array([0])

    V_known = Vt[active, :]                                    # [R, K]
    V_query = np.empty((len(active), len(qf)), dtype=np.float64)
    T = float(num_frames)

    if interpolator == "periodic_cubic" and len(kf) >= 3:
        # Close the cardiac cycle: frame kf[0] + T has the same value as kf[0].
        # If kf[-1] == kf[0] + T (unlikely), drop duplicate.
        if (kf[0] + T) - kf[-1] > 1e-6:
            t_ext = np.concatenate([kf, [kf[0] + T]])
            for i in range(len(active)):
                y_ext = np.concatenate([V_known[i], [V_known[i, 0]]])
                cs = CubicSpline(t_ext, y_ext, bc_type="periodic")
                V_query[i] = cs(np.mod(qf - kf[0], T) + kf[0])
        else:
            for i in range(len(active)):
                cs = CubicSpline(kf, V_known[i], bc_type="periodic")
                V_query[i] = cs(qf)
    elif interpolator == "pchip":
        for i in range(len(active)):
            V_query[i] = PchipInterpolator(kf, V_known[i])(qf)
    elif interpolator == "cubic" and len(kf) >= 3:
        for i in range(len(active)):
            V_query[i] = CubicSpline(kf, V_known[i], bc_type="natural")(qf)
    elif interpolator == "fourier":
        # Least-squares periodic trigonometric polynomial of order H = (K-1)//2
        H_ord = max(1, (len(kf) - 1) // 2)
        phi_k = 2.0 * np.pi * kf / T
        phi_q = 2.0 * np.pi * qf / T
        cols_k = [np.ones_like(phi_k)]
        cols_q = [np.ones_like(phi_q)]
        for h_i in range(1, H_ord + 1):
            cols_k += [np.cos(h_i * phi_k), np.sin(h_i * phi_k)]
            cols_q += [np.cos(h_i * phi_q), np.sin(h_i * phi_q)]
        Phi_k = np.stack(cols_k, axis=1)
        Phi_q = np.stack(cols_q, axis=1)
        coef, *_ = np.linalg.lstsq(Phi_k, V_known.T, rcond=None)
        V_query = (Phi_q @ coef).T
    else:
        for i in range(len(active)):
            V_query[i] = np.interp(qf, kf, V_known[i])

    M_out = mean + (U[:, active] * s_use[active]) @ V_query
    return M_out.reshape(h, w, d, len(qf)).astype(np.float32)


def svt_complete_frames(
    known: np.ndarray,
    known_frames,
    query_frames,
    num_frames: int,
    lam_nuclear: float = 0.05,
    lam_smooth: float = 0.5,
    max_iter: int = 120,
    periodic: bool = True,
) -> np.ndarray:
    """Convex Low-Rank + Periodic Temporal Smoothness matrix completion baseline."""
    from inr4d.matrix.decompositions import svt_temporal_completion

    full = svt_temporal_completion(
        known, known_frames, num_frames=num_frames,
        lam_nuclear=lam_nuclear, lam_smooth=lam_smooth,
        max_iter=max_iter, periodic=periodic,
    )
    q = np.asarray(query_frames)
    if np.allclose(q, np.round(q)):
        return full[..., np.round(q).astype(int)]
    return linear_along_axis(full, np.arange(num_frames), q, axis=3)
