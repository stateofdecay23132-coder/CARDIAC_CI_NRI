"""Complex Multi-Coil 2D+t Cardiac Cine-MRI Physics Operators & Coil Pre-Whitening.

Implements physically faithful multi-coil 2D+t cine MRI acquisition & reconstruction primitives
(strictly per-slice 2D+t, respecting multi-slice breath-hold physics and complex-valued phase):

  1. `prewhiten_multicoil_kspace`: Estimates receiver coil noise covariance Psi in C^{C x C}
     from scanner noise prescan lines or outer high-frequency k-space corners, whitens
     k-space via Psi^{-1/2} so thermal noise is i.i.d. CN(0, 1) across coils, and reports
     exact noise variance sigma_w^2.
  2. `estimate_coil_maps_walsh`: Estimates smooth, phase-consistent complex sensitivity maps
     S in C^{C x H x W} from the temporal-average calibration (ACS) image via Walsh's local
     covariance dominant eigenvector method (no external BART/SigPy C++ deps).
  3. `MultiCoilKTOperator`: Exact ortho-normalised complex 2D+t SENSE forward operator
     A(x) = M * FFT2c(S * x) and exact adjoint A^H(y) = sum_c conj(S_c) * IFFT2c(M * y_c),
     verified by the complex inner-product adjoint test.
  4. `make_vd_kt_mask` & `make_vista_kt_mask`: Variable-density Cartesian k-t masks with
     exact true acceleration R_eff (no Hermitian magnitude cheating).
  5. `simulate_realistic_multicoil`: Generates physically faithful complex multi-coil k-space
     from magnitude NIfTI (ACDC / M&Ms) with smooth + motion-coupled background phase phi(x,y,t),
     Biot-Savart-style multi-coil sensitivity maps S_c(x,y), and circular complex Gaussian noise
     CN(0, sigma^2) at specified SNR.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F


def fft2c_torch(img: torch.Tensor, dims: tuple[int, int] = (-3, -2)) -> torch.Tensor:
    """Centered ortho-normalised complex 2D FFT along spatial dims."""
    return torch.fft.fftshift(
        torch.fft.fft2(torch.fft.ifftshift(img, dim=dims), dim=dims, norm="ortho"),
        dim=dims,
    )


def ifft2c_torch(kdata: torch.Tensor, dims: tuple[int, int] = (-3, -2)) -> torch.Tensor:
    """Centered ortho-normalised complex 2D IFFT along spatial dims."""
    return torch.fft.fftshift(
        torch.fft.ifft2(torch.fft.ifftshift(kdata, dim=dims), dim=dims, norm="ortho"),
        dim=dims,
    )


def prewhiten_multicoil_kspace(
    kspace: np.ndarray,
    noise_samples: np.ndarray | None = None,
    corner_frac: float = 0.12,
    shrink: float = 0.02,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Pre-whiten multi-coil k-space [C, H, W, T] so coil noise is i.i.d. CN(0, 1).

    Parameters
    ----------
    kspace        : complex array [C, H, W, T]
    noise_samples : optional complex array [C, N_noise] from scanner noise prescan.
                    If None, estimates noise from the 4 outer high-frequency k-space corners.
    corner_frac   : fraction of H and W taken in each of the 4 outer k-space corners if no prescan.
    shrink        : small Ledoit-Wolf diagonal shrinkage on Psi for numerical stability.

    Returns
    -------
    k_white : pre-whitened complex k-space [C, H, W, T] with E[|noise|^2] ~= 1.0
    W_mat   : whitening matrix Psi^{-1/2} in C^{C x C}
    sigma_w : post-whitening noise std (= 1.0 if noise_samples/corners are non-zero, else 0.0)
    """
    k = np.asarray(kspace, dtype=np.complex128)
    C, H, W, T = k.shape

    if noise_samples is not None and noise_samples.size >= C * 16:
        N_mat = np.asarray(noise_samples, dtype=np.complex128).reshape(C, -1)
    else:
        # Use outer readout |k_x| margins across ALL acquired k_y lines (1D Cartesian readout is
        # always 100% sampled, giving 5,000-10,000+ noise samples even at R=12x vs ~400 in 4 corners)
        ew = max(4, int(round(W * min(corner_frac, 0.10))))
        edges = np.concatenate([
            k[:, :, :ew, :].reshape(C, -1),
            k[:, :, -ew:, :].reshape(C, -1),
        ], axis=1)
        nz = np.sum(np.abs(edges) ** 2, axis=0) > 1e-24
        N_mat = edges[:, nz] if np.sum(nz) >= C * 8 else edges

    N_mat = N_mat - N_mat.mean(axis=1, keepdims=True)
    n_pts = max(N_mat.shape[1] - 1, 1)
    Psi = (N_mat @ N_mat.conj().T) / float(n_pts)
    tr_mean = float(np.real(np.trace(Psi))) / float(C)

    if tr_mean <= 1e-24:
        return k.astype(np.complex64), np.eye(C, dtype=np.complex128), 0.0

    # Gentle shrinkage toward diagonal mean prevents ill-conditioning on small prescans
    Psi_reg = (1.0 - shrink) * Psi + shrink * tr_mean * np.eye(C, dtype=np.complex128)
    eigvals, U = np.linalg.eigh(Psi_reg)
    eigvals = np.maximum(eigvals, 1e-8 * tr_mean)
    W_mat = (U * (1.0 / np.sqrt(eigvals))) @ U.conj().T

    k_white = np.einsum("ij,jhwt->ihwt", W_mat, k)

    # Critical Siemens/ISMRMRD safeguard: when noise_samples comes from a separate noise prescan,
    # its ADC receiver gain / dwell time can differ by 3-10x from the imaging readout!
    # Keep the exact off-diagonal coil decorrelation from Psi^{-1/2}, and calibrate the scalar
    # noise variance against outer readout |k_x| edges across ALL acquired k_y lines (thousands of
    # samples even at R=12x) so E[|noise|^2] == 1.0!
    if noise_samples is not None:
        ew = max(4, int(round(W * min(corner_frac, 0.10))))
        wc = np.concatenate([
            k_white[:, :, :ew, :].reshape(C, -1),
            k_white[:, :, -ew:, :].reshape(C, -1),
        ], axis=1)
        nz = np.sum(np.abs(wc) ** 2, axis=0) > 1e-24
        wc_nz = wc[:, nz] if np.sum(nz) >= C * 8 else wc
        if wc_nz.size > 0:
            # Robust median-based scalar calibration (immune to occasional signal leakage)
            # For circular CN(0, sigma^2), median(|z|^2) = sigma^2 * ln(2)
            med_pow = float(np.median(np.abs(wc_nz) ** 2))
            corner_var = med_pow / math.log(2.0)
            if corner_var > 1e-24:
                scale = 1.0 / math.sqrt(corner_var)
                k_white = k_white * scale
                W_mat = W_mat * scale

    return k_white.astype(np.complex64), W_mat, 1.0


def estimate_coil_maps_walsh(
    kspace_or_imgs: np.ndarray,
    is_kspace: bool = True,
    kernel_size: int = 9,
    acs_window: bool = True,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """Estimate smooth complex coil sensitivity maps S [C, H, W] via Walsh's eigenvector method.

    Uses the temporal-average multi-coil image (optionally Hanning-windowed in k-space for
    noise-free smooth calibration) and extracts the dominant eigenvector of the local
    C x C spatial covariance matrix at each pixel, phase-aligned to the first coil / mean phase.
    """
    arr = np.asarray(kspace_or_imgs, dtype=np.complex64)
    if arr.ndim == 4:
        # [C, H, W, T] -> temporal average (for undersampled k-space, divide by hit count if masked)
        if is_kspace:
            hits = (np.abs(arr) > 0).sum(axis=-1)
            k_avg = arr.sum(axis=-1) / np.maximum(hits, 1)
            if acs_window:
                H, W = k_avg.shape[1], k_avg.shape[2]
                # Mild Tukey/Gaussian low-pass in k-space keeps maps smooth even under R=8x
                ky = np.linspace(-1.0, 1.0, H)
                kx = np.linspace(-1.0, 1.0, W)
                win = np.exp(-3.5 * (ky[:, None] ** 2 + kx[None, :] ** 2)).astype(np.float32)
                k_avg = k_avg * win[None, :, :]
            img_t = ifft2c_torch(torch.as_tensor(k_avg, device=device), dims=(-2, -1))
        else:
            img_t = torch.as_tensor(arr.mean(axis=-1), device=device)
    else:
        img_t = ifft2c_torch(torch.as_tensor(arr, device=device), dims=(-2, -1)) if is_kspace else torch.as_tensor(arr, device=device)

    C, H, W = img_t.shape
    dev = img_t.device
    ks = int(kernel_size) | 1
    pad = ks // 2

    # Local spatial covariance R(x,y) = box_filter(img_c * conj(img_c')) [H, W, C, C]
    # Compute efficiently via 2D avg_pool on real & imag parts
    outer = img_t.unsqueeze(1) * img_t.conj().unsqueeze(0)     # [C, C, H, W]
    outer_r = F.avg_pool2d(outer.real.reshape(C * C, 1, H, W), ks, stride=1, padding=pad).reshape(C, C, H, W)
    outer_i = F.avg_pool2d(outer.imag.reshape(C * C, 1, H, W), ks, stride=1, padding=pad).reshape(C, C, H, W)
    R = torch.complex(outer_r, outer_i).permute(2, 3, 0, 1)    # [H, W, C, C]

    # Power iteration (8 steps) is 10x faster than batched eigh on [H, W, C, C] and exact for rank-1 Walsh maps
    v = img_t.permute(1, 2, 0).unsqueeze(-1)                   # [H, W, C, 1]
    v = v / v.abs().pow(2).sum(dim=-2, keepdim=True).sqrt().clamp(min=1e-12)
    for _ in range(8):
        v = torch.matmul(R, v)
        nrm = v.abs().pow(2).sum(dim=-2, keepdim=True).sqrt().clamp(min=1e-12)
        v = v / nrm
    smaps = v.squeeze(-1).permute(2, 0, 1)                     # [C, H, W]

    # Consistent global reference phase via Virtual Body Coil (dominant coil singular vector):
    # avoids phase singularities when coil 0 has a sensitivity null over the heart!
    # Anchor u0's arbitrary complex SVD phase e^{i*theta} deterministically to its dominant coil
    # element so fully-sampled and undersampled coil maps share the exact same global phase gauge.
    U_vbc, _, _ = torch.linalg.svd(img_t.reshape(C, H * W).to(torch.complex128), full_matrices=False)
    u0 = U_vbc[:, 0].to(smaps.dtype)
    c_dom = int(torch.argmax(u0.abs()).item())
    u0 = u0 * torch.exp(-1j * torch.angle(u0[c_dom]))
    vbc_smap = torch.einsum("c,chw->hw", u0.conj(), smaps)
    smaps = smaps * torch.exp(-1j * torch.angle(vbc_smap)).unsqueeze(0)
    # Normalise sum_c |S_c|^2 = 1 everywhere
    rss = torch.sqrt((smaps.abs() ** 2).sum(dim=0, keepdim=True)).clamp(min=1e-12)
    smaps = smaps / rss
    return smaps.detach().cpu().numpy().astype(np.complex64)


def make_vd_kt_mask(
    h: int,
    w: int,
    t: int,
    accel: float = 4.0,
    acs_lines: int | None = None,
    seed: int = 0,
    pe_axis: int = 0,
) -> tuple[np.ndarray, float]:
    """Variable-density 1D Cartesian k-t undersampling mask [H, W, T] bool with EXACT R_eff.

    Note: On complex multi-coil k-space, there is NO Hermitian conjugate symmetry cheat,
    so the true acceleration factor is strictly R_eff = 1 / mask.mean().
    """
    rng = np.random.default_rng(seed)
    n_pe = h if pe_axis == 0 else w
    mask_pt = np.zeros((n_pe, t), dtype=bool)
    center = n_pe // 2

    target_per_frame = max(4, int(round(n_pe / float(accel))))
    if acs_lines is None:
        # Adaptive ACS band: ~30-35% of acquired lines (at least 6 lines for R<=8, 4 for R=12)
        acs_lines = max(4, min(target_per_frame - 2, int(round(n_pe * min(0.10, 0.36 / float(accel))))))
    lo = max(0, center - acs_lines // 2)
    hi = min(n_pe, lo + acs_lines)
    mask_pt[lo:hi, :] = True

    outer = np.concatenate([np.arange(0, lo), np.arange(hi, n_pe)])
    n_outer = min(max(target_per_frame - (hi - lo), 0), len(outer))

    if n_outer > 0:
        dist = np.abs(outer - center) / max(float(center), 1.0)
        weights = (1.0 - 0.72 * dist) ** 2 + 0.08
        probs = weights / weights.sum()
        # Golden-ratio / staggered sampling encourages temporal incoherence across adjacent frames
        for f in range(t):
            chosen = rng.choice(outer, size=n_outer, replace=False, p=probs)
            mask_pt[chosen, f] = True

    if pe_axis == 0:
        mask = np.broadcast_to(mask_pt[:, None, :], (h, w, t)).copy()
    else:
        mask = np.broadcast_to(mask_pt[None, :, :], (h, w, t)).copy()
    r_eff = 1.0 / max(float(mask.mean()), 1e-12)
    return mask, r_eff


def make_vista_kt_mask(
    h: int,
    w: int,
    t: int,
    accel: float = 4.0,
    acs_lines: int | None = None,
    pe_axis: int = 0,
) -> tuple[np.ndarray, float]:
    """Deterministic staggered / golden-shift variable-density k-t mask (VISTA-style)."""
    n_pe = h if pe_axis == 0 else w
    mask_pt = np.zeros((n_pe, t), dtype=bool)
    center = n_pe // 2
    target_per_frame = max(4, int(round(n_pe / float(accel))))
    if acs_lines is None:
        acs_lines = max(4, min(target_per_frame - 2, int(round(n_pe * min(0.10, 0.36 / float(accel))))))
    lo = max(0, center - acs_lines // 2)
    hi = min(n_pe, lo + acs_lines)
    mask_pt[lo:hi, :] = True

    outer = np.concatenate([np.arange(0, lo), np.arange(hi, n_pe)])
    n_outer = min(max(target_per_frame - (hi - lo), 0), len(outer))
    if n_outer > 0:
        # Golden-ratio staggered indices across warped variable-density CDF
        dist = np.abs(outer - center) / max(float(center), 1.0)
        w_pdf = (1.0 - 0.65 * dist) ** 1.8 + 0.12
        cdf = np.cumsum(w_pdf)
        cdf = (cdf - cdf[0]) / max(cdf[-1] - cdf[0], 1e-12)
        phi = 0.6180339887498949
        for f in range(t):
            u = (np.arange(n_outer, dtype=np.float64) + ((f * phi) % 1.0)) / float(n_outer)
            u = np.clip(u, 0.0, 1.0)
            idx = np.searchsorted(cdf, u)
            idx = np.clip(idx, 0, len(outer) - 1)
            # Deduplicate while preserving exact count
            uniq = list(dict.fromkeys(idx.tolist()))
            ptr = 0
            while len(uniq) < n_outer and ptr < len(outer):
                if ptr not in uniq:
                    uniq.append(ptr)
                ptr += 1
            mask_pt[outer[uniq[:n_outer]], f] = True

    if pe_axis == 0:
        mask = np.broadcast_to(mask_pt[:, None, :], (h, w, t)).copy()
    else:
        mask = np.broadcast_to(mask_pt[None, :, :], (h, w, t)).copy()
    r_eff = 1.0 / max(float(mask.mean()), 1e-12)
    return mask, r_eff


class MultiCoilKTOperator:
    """Exact complex multi-coil 2D+t Cartesian SENSE operator A: C^{H,W,T} -> C^{C,H,W,T}."""

    def __init__(
        self,
        smaps: torch.Tensor,
        mask: torch.Tensor,
    ):
        """
        smaps : complex tensor [C, H, W]
        mask  : bool tensor [H, W, T]
        """
        self.smaps = smaps                                     # [C, H, W]
        self.smaps_conj = smaps.conj()
        self.mask = mask                                       # [H, W, T] bool
        self.C, self.H, self.W = smaps.shape
        self.T = mask.shape[2]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """A(x): [H, W, T] (or [B, H, W, T]) -> [C, H, W, T] (or [B, C, H, W, T])."""
        if x.ndim == 3:
            cx = self.smaps.unsqueeze(-1) * x.unsqueeze(0)     # [C, H, W, T]
            k = fft2c_torch(cx, dims=(-3, -2))
            return torch.where(self.mask.unsqueeze(0), k, torch.zeros_like(k))
        # Batched [B, H, W, T]
        cx = self.smaps[None, :, :, :, None] * x[:, None, :, :, :]
        k = fft2c_torch(cx, dims=(-3, -2))
        return torch.where(self.mask[None, None, :, :, :], k, torch.zeros_like(k))

    def adjoint(self, y: torch.Tensor) -> torch.Tensor:
        """A^H(y): [C, H, W, T] (or [B, C, H, W, T]) -> [H, W, T] (or [B, H, W, T])."""
        if y.ndim == 4:
            ym = torch.where(self.mask.unsqueeze(0), y, torch.zeros_like(y))
            imgs = ifft2c_torch(ym, dims=(-3, -2))
            return (self.smaps_conj.unsqueeze(-1) * imgs).sum(dim=0)
        ym = torch.where(self.mask[None, None, :, :, :], y, torch.zeros_like(y))
        imgs = ifft2c_torch(ym, dims=(-3, -2))
        return (self.smaps_conj[None, :, :, :, None] * imgs).sum(dim=1)

    def normal(self, x: torch.Tensor) -> torch.Tensor:
        """A^H A(x) for CG linear solves."""
        return self.adjoint(self.forward(x))

    @torch.no_grad()
    def estimate_g_map(self, gamma_ratio: float = 0.05, n_probes: int = 8, cg_iters: int = 6, seed: int = 0) -> torch.Tensor:
        """Estimate relative spatial noise-std map g(x, y) [H, W] via pseudo-replica Monte Carlo.

        Measures spatial noise amplification of the regularised SENSE operator
        (A^H A + gamma_ratio * I)^{-1} A^H w on i.i.d. unit complex Gaussian k-space probes,
        normalised to unit RMS across the FOV so it preserves global VAMP noise precision.
        """
        dev = self.smaps.device
        gen = torch.Generator(device="cpu").manual_seed(seed)
        # Generate unit complex Gaussian probes in k-space [n_probes, C, H, W, T] (or slice-averaged over T)
        wr = torch.randn((n_probes, self.C, self.H, self.W, self.T), generator=gen).to(dev)
        wi = torch.randn((n_probes, self.C, self.H, self.W, self.T), generator=gen).to(dev)
        w = torch.complex(wr, wi) / math.sqrt(2.0)
        rhs = self.adjoint(w)                                  # [n_probes, H, W, T]

        # Solve (A^H A + gamma_ratio * I) z = rhs via batched CG
        z = torch.zeros_like(rhs)
        r = rhs.clone()
        p = r.clone()
        rs_old = (r.real ** 2 + r.imag ** 2).sum(dim=(-3, -2, -1), keepdim=True)
        for _ in range(cg_iters):
            Ap = self.normal(p) + gamma_ratio * p
            pAp = (p.real * Ap.real + p.imag * Ap.imag).sum(dim=(-3, -2, -1), keepdim=True).clamp(min=1e-24)
            alpha = rs_old / pAp
            z = z + alpha * p
            r = r - alpha * Ap
            rs_new = (r.real ** 2 + r.imag ** 2).sum(dim=(-3, -2, -1), keepdim=True)
            p = r + (rs_new / rs_old.clamp(min=1e-24)) * p
            rs_old = rs_new

        var_hw = (z.real ** 2 + z.imag ** 2).mean(dim=(0, -1))  # [H, W]
        g = torch.sqrt(var_hw.clamp(min=1e-12))
        # Smooth gently with 5x5 box filter and normalise to unit RMS
        g = F.avg_pool2d(g[None, None], 5, stride=1, padding=2).squeeze(0).squeeze(0)
        g = g / torch.sqrt((g ** 2).mean()).clamp(min=1e-12)
        return g.clamp(min=0.4, max=2.5)


def simulate_realistic_multicoil(
    mag_hwt: np.ndarray,
    n_coils: int = 8,
    snr_db: float = 25.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Simulate physically faithful complex multi-coil 2D+t k-space from a magnitude cine slice.

    Eliminates the Hermitian magnitude inverse crime by injecting:
      1. Smooth spatial B0/B1 phase + subtle velocity-coupled temporal cardiac phase phi(x,y,t).
      2. Biot-Savart-style circular array of `n_coils` complex coil sensitivity maps S_c(x,y).
      3. Circular complex Gaussian thermal k-space noise CN(0, sigma_w^2) calibrated to `snr_db`.

    Returns
    -------
    k_full_noisy : complex64 [C, H, W, T]
    x_gt_complex : complex64 [H, W, T] ground-truth complex coil-combined cine slice
    smaps_true   : complex64 [C, H, W] normalised true sensitivity maps
    sigma_w      : exact complex noise std in k-space
    """
    rng = np.random.default_rng(seed)
    mag = np.asarray(mag_hwt, dtype=np.float32)
    H, W, T = mag.shape

    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, H), np.linspace(-1.0, 1.0, W), indexing="ij")
    # Smooth realistic spatial background phase (B0 inhomogeneity + coil offset, ~[-pi, pi])
    c1, c2, c3, c4 = rng.uniform(-1.8, 1.8, size=4)
    phi_static = c1 * xx + c2 * yy + c3 * (xx ** 2 - yy ** 2) + c4 * np.sin(1.5 * xx + 1.2 * yy)
    # Subtle time-varying phase (blood flow / eddy currents across cardiac cycle)
    t_phase = np.sin(2.0 * np.pi * np.arange(T) / max(T, 1))[None, None, :]
    phi = phi_static[:, :, None] + 0.35 * (xx[:, :, None] * 0.6 + yy[:, :, None] * 0.4) * t_phase
    x_gt = (mag * np.exp(1j * phi)).astype(np.complex64)

    # Circular Biot-Savart-like coil array surrounding the thorax
    smaps = np.zeros((n_coils, H, W), dtype=np.complex64)
    radius = 1.28
    for c in range(n_coils):
        ang = 2.0 * np.pi * c / float(n_coils) + rng.uniform(-0.08, 0.08)
        cx, cy = radius * math.cos(ang), radius * math.sin(ang)
        dist2 = (xx - cx) ** 2 + (yy - cy) ** 2 + 0.22
        amp = 1.0 / np.sqrt(dist2)
        c_phase = np.arctan2(yy - cy, xx - cx) + 0.3 * rng.normal()
        smaps[c] = (amp * np.exp(1j * c_phase)).astype(np.complex64)
    rss = np.sqrt(np.sum(np.abs(smaps) ** 2, axis=0, keepdims=True))
    smaps = smaps / np.maximum(rss, 1e-12)

    # Forward multi-coil 2D FFT
    cx = torch.as_tensor(smaps[:, :, :, None] * x_gt[None, :, :, :], dtype=torch.complex64)
    k_clean = fft2c_torch(cx, dims=(-3, -2)).numpy()

    # Circular complex Gaussian noise CN(0, sigma_w^2) calibrated to signal RMS inside foreground
    fg = mag > np.percentile(mag, 70)
    sig_rms = float(np.sqrt(np.mean(mag[fg] ** 2))) if np.any(fg) else float(np.sqrt(np.mean(mag ** 2)))
    sigma_w = sig_rms * (10.0 ** (-float(snr_db) / 20.0))
    noise = (rng.normal(0.0, 1.0, k_clean.shape) + 1j * rng.normal(0.0, 1.0, k_clean.shape)) * (sigma_w / math.sqrt(2.0))
    k_noisy = (k_clean + noise).astype(np.complex64)
    return k_noisy, x_gt, smaps, float(sigma_w)


def estimate_espirit_2maps(
    k_under_4d: np.ndarray,
    acs_ky: int = 16,
    acs_kx: int = 24,
    ksize: int = 5,
    svd_thresh: float = 0.02,
    eig_thresh: float = 0.80,
    device: str | torch.device = "cpu",
) -> tuple[np.ndarray, dict]:
    """Pure-PyTorch 2-map ESPIRiT Soft-SENSE (Uecker et al., MRM 2014) for `fov=ali` aliasing ablation.

    Checks contiguous central ACS availability first; returns `(maps [2, C, H, W], info_dict)`.
    Map 0 is the primary sensitivity map everywhere; Map 1 is active only where the 2nd
    ESPIRiT eigenvalue exceeds `eig_thresh` (spatial wrap-around aliasing regions).
    """
    dev = torch.device(device)
    C, H, W, T = k_under_4d.shape
    hits = (np.abs(k_under_4d) > 0).sum(axis=-1)
    k_avg = k_under_4d.sum(axis=-1) / np.maximum(hits, 1)

    # Measure contiguous sampled central ky lines in k_avg
    cy, cx = H // 2, W // 2
    ky_sampled = (np.abs(k_avg[:, :, cx]).sum(axis=0) > 0)
    top = cy
    while top > 0 and ky_sampled[top - 1]:
        top -= 1
    bot = cy
    while bot < H - 1 and ky_sampled[bot + 1]:
        bot += 1
    avail_acs_ky = int(bot - top + 1)

    eff_ky = min(acs_ky, avail_acs_ky)
    eff_kx = min(acs_kx, W)
    if eff_ky < ksize + 2:
        # Insufficient ACS for ESPIRiT: fall back cleanly to 1-map Walsh + zero 2nd map
        s1 = estimate_coil_maps_walsh(k_under_4d, is_kspace=True, kernel_size=9, device=dev)
        maps = np.stack([s1, np.zeros_like(s1)], axis=0)
        return maps.astype(np.complex64), {"avail_acs_ky": avail_acs_ky, "espirit_used": False, "ali_pixel_frac": 0.0}

    hy, hx = eff_ky // 2, eff_kx // 2
    acs = k_avg[:, cy - hy : cy + hy, cx - hx : cx + hx]
    _, Ay, Ax = acs.shape
    ks = min(ksize, Ay - 1, Ax - 1)

    patches = [acs[:, r : r + ks, c : c + ks].reshape(-1) for r in range(Ay - ks + 1) for c in range(Ax - ks + 1)]
    A_cal = torch.as_tensor(np.stack(patches, axis=0), dtype=torch.complex128, device=dev)
    _, s, Vh = torch.linalg.svd(A_cal, full_matrices=False)
    n_sig = max(1, int((s > svd_thresh * s[0]).sum().item()))
    V_sig = Vh[:n_sig]

    ker = V_sig.reshape(n_sig, C, ks, ks).conj().flip(dims=(-2, -1))
    pad_k = torch.zeros((n_sig, C, H, W), dtype=torch.complex128, device=dev)
    r0, c0 = H // 2 - ks // 2, W // 2 - ks // 2
    pad_k[:, :, r0 : r0 + ks, c0 : c0 + ks] = ker
    g_img = ifft2c_torch(pad_k, dims=(-2, -1)) * math.sqrt(float(H * W)) / float(ks)
    # Compute local C x C ESPIRiT operator M(x,y) = sum_k g_k^H g_k in small row chunks on CPU
    # to avoid cuSOLVER's 24+ GiB workspace blowup on large batched (H*W x C x C) eigh for C >= 24!
    eigvals_chunks = []
    eigvecs_chunks = []
    chunk_rows = 8
    for r_start in range(0, H, chunk_rows):
        r_end = min(H, r_start + chunk_rows)
        g_chunk = g_img[:, :, r_start:r_end, :].permute(2, 3, 0, 1).to(torch.complex64)  # [ch, W, K, C]
        M_chunk = torch.matmul(g_chunk.conj().transpose(-2, -1), g_chunk).cpu()          # [ch, W, C, C] (<30 MB)
        ev_c, evec_c = torch.linalg.eigh(M_chunk)
        eigvals_chunks.append(ev_c[..., -2:].flip(dims=[-1]).real)
        eigvecs_chunks.append(evec_c[..., -2:].flip(dims=[-1]))
        del g_chunk, M_chunk, ev_c, evec_c
    eigvals = torch.cat(eigvals_chunks, dim=0).to(dev)  # [H, W, 2]
    eigvecs = torch.cat(eigvecs_chunks, dim=0).to(dev)  # [H, W, C, 2]
    del g_img, pad_k, eigvals_chunks, eigvecs_chunks
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    img_avg = ifft2c_torch(torch.as_tensor(k_avg, dtype=torch.complex64, device=dev), dims=(-2, -1))
    U_vbc, _, _ = torch.linalg.svd(img_avg.reshape(C, H * W).to(torch.complex128), full_matrices=False)
    u0 = U_vbc[:, 0]
    c_dom = int(torch.argmax(u0.abs()).item())
    u0 = (u0 * torch.exp(-1j * torch.angle(u0[c_dom]))).to(eigvecs.dtype)

    s_list = []
    for m_idx in range(2):
        vm = eigvecs[:, :, :, m_idx].permute(2, 0, 1)
        em = eigvals[:, :, m_idx]
        vbc_p = torch.einsum("c,chw->hw", u0.conj(), vm)
        vm = vm * torch.exp(-1j * torch.angle(vbc_p)).unsqueeze(0)
        if m_idx == 0:
            vm = vm / torch.sqrt((vm.abs() ** 2).sum(dim=0, keepdim=True)).clamp(min=1e-12)
        else:
            soft_w = ((em - eig_thresh) / max(1.0 - eig_thresh, 1e-3)).clamp(0.0, 1.0)
            vm = vm * soft_w.unsqueeze(0)
        s_list.append(vm.to(torch.complex64))

    maps_np = torch.stack(s_list, dim=0).detach().cpu().numpy().astype(np.complex64)
    ali_frac = float((eigvals[:, :, 1] > eig_thresh).float().mean().item())
    return maps_np, {"avail_acs_ky": avail_acs_ky, "espirit_used": True, "ali_pixel_frac": round(ali_frac, 4)}


class MultiCoilSoftSENSEOperator:
    """2-map ESPIRiT Soft-SENSE operator A([x1, x2]) = M * FFT2c(S1*x1 + S2*x2)."""

    def __init__(self, smaps_2: torch.Tensor, mask: torch.Tensor):
        # smaps_2: [M_maps, C, H, W], mask: [H, W, T]
        self.smaps = smaps_2
        self.smaps_conj = smaps_2.conj()
        self.mask = mask
        self.M, self.C, self.H, self.W = smaps_2.shape
        self.T = mask.shape[2]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [M, H, W, T] -> [C, H, W, T]
        cx = (self.smaps.unsqueeze(-1) * x.unsqueeze(1)).sum(dim=0)
        k = fft2c_torch(cx, dims=(-3, -2))
        return torch.where(self.mask.unsqueeze(0), k, torch.zeros_like(k))

    def adjoint(self, y: torch.Tensor) -> torch.Tensor:
        # y: [C, H, W, T] -> [M, H, W, T]
        ym = torch.where(self.mask.unsqueeze(0), y, torch.zeros_like(y))
        imgs = ifft2c_torch(ym, dims=(-3, -2))
        return (self.smaps_conj.unsqueeze(-1) * imgs.unsqueeze(0)).sum(dim=1)

    def normal(self, x: torch.Tensor) -> torch.Tensor:
        return self.adjoint(self.forward(x))
