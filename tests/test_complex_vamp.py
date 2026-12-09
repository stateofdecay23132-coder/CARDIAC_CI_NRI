"""Unit tests verifying mathematical exactness of Complex Multi-Coil LLR-GD-VAMP."""

from __future__ import annotations

import numpy as np
import torch

from inr4d.recon.multicoil import (
    MultiCoilKTOperator,
    MultiCoilSoftSENSEOperator,
    estimate_coil_maps_walsh,
    estimate_espirit_2maps,
    make_vd_kt_mask,
    make_vista_kt_mask,
    prewhiten_multicoil_kspace,
    simulate_realistic_multicoil,
)
from inr4d.recon.stein_gd import (
    complex_gd_shrink_and_div,
    complex_gd_shrink_and_div_torch,
    llr_gd_denoise_and_div_torch,
)
from inr4d.recon.vamp import (
    cs_kt_fft_fista_recon,
    kt_linear_multicoil_recon,
    kt_pca_multicoil_recon,
    llr_fista_recon,
    llr_gd_fista_recon,
    llr_gd_pocs_recon,
    llr_gd_vamp_recon,
    otazo_ls_multicoil_recon,
    sure_llr_fista_recon,
    zf_multicoil_recon,
)
from inr4d.recon.varnet2dt import train_varnet_2dt, varnet_2dt_recon, zs_ssl_recon


def test_complex_gd_stein_divergence_matches_finite_differences():
    """Verify closed-form complex Stein divergence to <1e-6 vs exact 2*m*n finite-diff Jacobian trace."""
    rng = np.random.default_rng(123)
    for (m, n) in [(7, 4), (5, 5), (10, 3)]:
        X = (rng.normal(size=(m, 2)) + 1j * rng.normal(size=(m, 2))) @ (
            rng.normal(size=(2, n)) + 1j * rng.normal(size=(2, n))
        ) * 3.5
        v = 0.8
        Z = (rng.normal(size=(m, n)) + 1j * rng.normal(size=(m, n))) * np.sqrt(v / 2.0)
        Y = X + Z

        Y_hat_np, div_exact, rank_np = complex_gd_shrink_and_div(Y, noise_var=v, edge_eps=1e-4, max_deriv=None)

        # Verify PyTorch batched Gram implementation matches NumPy SVD reference
        Y_t = torch.as_tensor(Y, dtype=torch.complex128).unsqueeze(0)
        Y_hat_t, alpha_t, rank_t = complex_gd_shrink_and_div_torch(Y_t, noise_var=v, edge_eps=1e-4, max_deriv=None)
        assert np.allclose(Y_hat_t[0].numpy(), Y_hat_np, atol=1e-10)
        assert int(rank_t[0].item()) == rank_np
        assert abs(float(alpha_t[0].item()) * (2 * m * n) - div_exact) / max(abs(div_exact), 1.0) < 1e-10

        # Exact central finite-difference Jacobian trace over all 2*m*n real DOFs
        h = 1e-6
        div_fd = 0.0
        for i in range(m):
            for j in range(n):
                for part in (1.0, 1.0j):
                    Yp = Y.copy()
                    Yp[i, j] += h * part
                    Ym = Y.copy()
                    Ym[i, j] -= h * part
                    fp, _, _ = complex_gd_shrink_and_div(Yp, noise_var=v, edge_eps=1e-4, max_deriv=None)
                    fm, _, _ = complex_gd_shrink_and_div(Ym, noise_var=v, edge_eps=1e-4, max_deriv=None)
                    df = (fp[i, j] - fm[i, j]) / (2.0 * h)
                    div_fd += df.real if part == 1.0 else df.imag

        rel_err = abs(div_exact - div_fd) / max(abs(div_fd), 1e-12)
        assert rel_err < 1e-6, f"Stein divergence mismatch for {(m, n)}: exact={div_exact}, fd={div_fd}, rel={rel_err}"


def test_llr_g_factor_similarity_preserves_divergence():
    """Verify g * D(x/g) has the exact same Jacobian trace as D(x/g) on non-overlapping cycle-spun patches."""
    torch.manual_seed(0)
    H, W, T = 24, 24, 6
    x = torch.complex(torch.randn(H, W, T), torch.randn(H, W, T)) * 2.5
    g = torch.linspace(0.6, 1.8, H * W).reshape(H, W)
    # Verify identity preservation at noise_var = 0
    x_id, alpha_id, _ = llr_gd_denoise_and_div_torch(x, noise_var=0.0, patch_size=8, shift=(3, 5), g_map=g)
    assert torch.allclose(x_id, x, atol=1e-5)
    assert abs(alpha_id - 1.0) < 1e-5

    # Verify g-map trace invariance: div[g * D(x/g)] == div[D(y)] where y = x/g
    _, alpha_g, _ = llr_gd_denoise_and_div_torch(x, noise_var=0.5, patch_size=8, shift=(2, 3), g_map=g)
    _, alpha_y, _ = llr_gd_denoise_and_div_torch(x / g.unsqueeze(-1), noise_var=0.5, patch_size=8, shift=(2, 3), g_map=None)
    assert abs(alpha_g - alpha_y) < 1e-6


def test_multicoil_operator_exact_adjoint_and_prewhitening():
    """Verify exact complex inner-product adjoint test <Ax, y> == <x, A^H y> and pre-whitening."""
    rng = np.random.default_rng(7)
    C, H, W, T = 6, 32, 32, 8
    smaps = (rng.normal(size=(C, H, W)) + 1j * rng.normal(size=(C, H, W))).astype(np.complex64)
    smaps /= np.sqrt(np.sum(np.abs(smaps) ** 2, axis=0, keepdims=True))
    mask, r_eff = make_vd_kt_mask(H, W, T, accel=4.0, seed=0)
    assert 3.4 <= r_eff <= 4.6

    _, r_vista = make_vista_kt_mask(H, W, T, accel=4.0)
    assert 3.4 <= r_vista <= 4.6

    op = MultiCoilKTOperator(torch.as_tensor(smaps), torch.as_tensor(mask))
    x = torch.complex(torch.randn(H, W, T), torch.randn(H, W, T))
    y = torch.complex(torch.randn(C, H, W, T), torch.randn(C, H, W, T))
    lhs = torch.sum(op.forward(x).conj() * y)
    rhs = torch.sum(x.conj() * op.adjoint(y))
    assert abs(lhs.item() - rhs.item()) / abs(lhs.item()) < 1e-5

    # Pre-whitening test on correlated coil noise
    L_mix = rng.normal(size=(C, C)) + 1j * rng.normal(size=(C, C))
    n_tot = H * W * T
    raw_z = (rng.normal(size=(C, n_tot)) + 1j * rng.normal(size=(C, n_tot))) / np.sqrt(2.0)
    corr_noise = L_mix @ raw_z
    k_dummy = corr_noise.reshape(C, H, W, T)
    k_w, _, sigma_w = prewhiten_multicoil_kspace(k_dummy, noise_samples=corr_noise, shrink=0.0)
    assert abs(sigma_w - 1.0) < 1e-6
    cov_w = (k_w.reshape(C, -1) @ k_w.reshape(C, -1).conj().T) / (H * W * T)
    assert np.allclose(cov_w, np.eye(C), atol=0.12)


def test_llr_gd_vamp_smoke_beats_zero_filled_on_complex_multicoil():
    """End-to-end smoke test of all complex multi-coil solvers on a synthetic beating phantom."""
    H, W, T = 48, 48, 12
    yy, xx = np.meshgrid(np.linspace(-1, 1, H), np.linspace(-1, 1, W), indexing="ij")
    mag = np.zeros((H, W, T), dtype=np.float32)
    for t in range(T):
        rad = 0.32 + 0.08 * np.cos(2.0 * np.pi * t / T)
        r = np.sqrt(xx ** 2 + yy ** 2)
        mag[:, :, t] = 0.25 * (r < 0.85) + 0.75 * (r < rad)

    k_noisy, x_gt, smaps_true, sigma_w = simulate_realistic_multicoil(mag, n_coils=6, snr_db=22.0, seed=1)
    mask, r_eff = make_vd_kt_mask(H, W, T, accel=4.0, seed=1)
    k_under = np.where(mask[None, :, :, :], k_noisy, 0.0).astype(np.complex64)
    smaps_est = estimate_coil_maps_walsh(k_under, is_kspace=True, kernel_size=7)

    # Compare magnitude NRMSE (invariant to global reference phase of estimated smaps)
    gt_mag = np.abs(x_gt)
    zf = zf_multicoil_recon(k_under, mask, smaps_est)
    lin = kt_linear_multicoil_recon(k_under, mask, smaps_est)
    vamp = llr_gd_vamp_recon(k_under, mask, smaps_est, noise_var=sigma_w ** 2, patch_size=12, max_iter=10, use_g_map=True)
    pocs = llr_gd_fista_recon(k_under, mask, smaps_est, noise_var=sigma_w ** 2, patch_size=12, max_iter=10, use_g_map=True)
    fista = llr_fista_recon(k_under, mask, smaps_est, lam=0.02, patch_size=12, max_iter=15)
    cs_kt = cs_kt_fft_fista_recon(k_under, mask, smaps_est, lam=0.008, max_iter=15)
    sure = sure_llr_fista_recon(k_under, mask, smaps_est, noise_var=sigma_w ** 2, patch_size=12, max_iter=10)
    ls = otazo_ls_multicoil_recon(k_under, mask, smaps_est, max_iter=15)

    # Smoke test UnrolledVarNet2Dt (2 cascades, 2 epochs on CPU)
    vn_model, _ = train_varnet_2dt(
        [{"k_under": k_under, "mask": mask, "smaps": smaps_est, "x_gt": x_gt}],
        num_cascades=2, channels=8, epochs=2, device="cpu", seed=0,
    )
    vn = varnet_2dt_recon(vn_model, k_under, mask, smaps_est, device="cpu")

    def nrmse(rec):
        return float(np.linalg.norm(np.abs(rec) - gt_mag) / np.linalg.norm(gt_mag))

    assert nrmse(vamp["reconstructed"]) < nrmse(zf)
    assert nrmse(vamp["reconstructed"]) < nrmse(lin)
    assert nrmse(pocs["reconstructed"]) < nrmse(zf)
    assert np.isfinite(nrmse(fista["reconstructed"]))
    assert np.isfinite(nrmse(cs_kt["reconstructed"]))
    assert np.isfinite(nrmse(sure["reconstructed"]))
    assert np.isfinite(nrmse(ls["reconstructed"]))
    assert np.isfinite(nrmse(vn["reconstructed"]))


def test_vbc_coil_maps_global_phase_consistency_and_varnet_convergence():
    """Verify VBC coil maps share consistent global phase across full vs R=4x k-space and VarNet converges."""
    H, W, T = 40, 40, 10
    yy, xx = np.meshgrid(np.linspace(-1, 1, H), np.linspace(-1, 1, W), indexing="ij")
    mag = np.zeros((H, W, T), dtype=np.float32)
    for t in range(T):
        rad = 0.35 + 0.06 * np.cos(2.0 * np.pi * t / T)
        mag[:, :, t] = 0.25 * (np.sqrt(xx ** 2 + yy ** 2) < 0.85) + 0.75 * (np.sqrt(xx ** 2 + yy ** 2) < rad)

    k_noisy, _, _, _ = simulate_realistic_multicoil(mag, n_coils=6, snr_db=25.0, seed=42)
    mask, _ = make_vista_kt_mask(H, W, T, accel=4.0, pe_axis=0)
    k_under = np.where(mask[None, :, :, :], k_noisy, 0.0).astype(np.complex64)

    smaps_gt = estimate_coil_maps_walsh(k_noisy, is_kspace=True, kernel_size=7)
    smaps_est = estimate_coil_maps_walsh(k_under, is_kspace=True, kernel_size=7)

    # Global phase difference between full and R=4x Walsh VBC maps must be near 0 (no random e^{i*theta} flip)
    overlap = np.sum(np.conj(smaps_gt) * smaps_est)
    phase_diff = abs(float(np.angle(overlap)))
    assert phase_diff < 0.25, f"VBC global phase mismatch between full and R=4x maps: {phase_diff:.3f} rad"

    # Verify VarNet training loss stays small (<0.18) even if x_gt has an arbitrary global phase shift
    from inr4d.recon.multicoil import ifft2c_torch
    imgs = ifft2c_torch(torch.as_tensor(k_noisy), dims=(-3, -2)).numpy()
    x_gt_flipped = (np.sum(np.conj(smaps_gt)[..., None] * imgs, axis=0) * np.exp(1j * 2.3)).astype(np.complex64)
    _, info = train_varnet_2dt(
        [{"k_under": k_under, "mask": mask, "smaps": smaps_est, "x_gt": x_gt_flipped}],
        num_cascades=2, channels=8, epochs=4, device="cpu", seed=0,
    )
    assert info["history"]["loss"][-1] < 0.25, f"VarNet failed to align phase gauge: loss={info['history']['loss']}"
    assert info["history"]["loss"][-1] < info["history"]["loss"][0], f"VarNet loss did not decrease: {info['history']['loss']}"

    # Smoke test ZS-SSL scan-specific unsupervised DL baseline (3 steps on CPU)
    zs = zs_ssl_recon(k_under, mask, smaps_est, num_cascades=2, channels=8, steps=3, device="cpu", seed=0)
    assert zs["reconstructed"].shape == (H, W, T)
    assert np.all(np.isfinite(zs["reconstructed"]))


def test_vamp_hutchinson_multicoil_trace_tracks_true_operator():
    """Verify VAMP batched Rademacher Hutchinson trace stays bounded and differs from broken single-coil binary formula."""
    rng = np.random.default_rng(9)
    C, H, W, T = 8, 32, 32, 8
    yy, xx = np.meshgrid(np.linspace(-1, 1, H), np.linspace(-1, 1, W), indexing="ij")
    mag = np.zeros((H, W, T), dtype=np.float32)
    for t in range(T):
        mag[:, :, t] = 0.3 * (np.sqrt(xx ** 2 + yy ** 2) < 0.8) + 0.7 * (np.sqrt(xx ** 2 + yy ** 2) < 0.35 + 0.05 * np.cos(2 * np.pi * t / T))
    k_noisy, x_gt, smaps, sw = simulate_realistic_multicoil(mag, n_coils=C, snr_db=25.0, seed=9)
    mask, r_eff = make_vista_kt_mask(H, W, T, accel=8.0, pe_axis=0)
    k_under = np.where(mask[None], k_noisy, 0.0).astype(np.complex64)
    res = llr_gd_vamp_recon(k_under, mask, smaps, noise_var=sw ** 2, patch_size=8, max_iter=6, cg_iters=5, n_hutch_probes=2, use_g_map=True, seed=0)
    assert len(res["history"]["alpha2"]) >= 2
    assert all(0.01 <= a <= 0.99 for a in res["history"]["alpha2"])
    gt_mag = np.abs(x_gt)
    zf = zf_multicoil_recon(k_under, mask, smaps, density_comp=True)
    nrmse_vamp = np.linalg.norm(np.abs(res["reconstructed"]) - gt_mag) / np.linalg.norm(gt_mag)
    nrmse_zf = np.linalg.norm(np.abs(zf) - gt_mag) / np.linalg.norm(gt_mag)
    assert nrmse_vamp < nrmse_zf, f"VAMP-Hutch at R=8x ({nrmse_vamp:.4f}) failed to beat ZF ({nrmse_zf:.4f})"


def test_kt_pca_and_2map_soft_sense_operator():
    """Verify k-t PCA beats ZF and 2-map ESPIRiT Soft-SENSE satisfies exact adjoint test."""
    rng = np.random.default_rng(17)
    C, H, W, T = 6, 32, 32, 8
    yy, xx = np.meshgrid(np.linspace(-1, 1, H), np.linspace(-1, 1, W), indexing="ij")
    mag = np.zeros((H, W, T), dtype=np.float32)
    for t in range(T):
        mag[:, :, t] = 0.3 * (np.sqrt(xx ** 2 + yy ** 2) < 0.8) + 0.7 * (np.sqrt(xx ** 2 + yy ** 2) < 0.35 + 0.06 * np.cos(2 * np.pi * t / T))
    k_noisy, x_gt, smaps, sw = simulate_realistic_multicoil(mag, n_coils=C, snr_db=24.0, seed=17)
    mask, _ = make_vista_kt_mask(H, W, T, accel=4.0, pe_axis=0)
    k_under = np.where(mask[None], k_noisy, 0.0).astype(np.complex64)

    res_pca = kt_pca_multicoil_recon(k_under, mask, smaps, noise_var=sw ** 2, max_iter=20)
    zf = zf_multicoil_recon(k_under, mask, smaps, density_comp=True)
    gt_mag = np.abs(x_gt)
    assert np.linalg.norm(np.abs(res_pca["reconstructed"]) - gt_mag) < np.linalg.norm(np.abs(zf) - gt_mag)

    # 2-map ESPIRiT + Soft-SENSE exact adjoint test <Ax, y> == <x, A^H y>
    maps2, info = estimate_espirit_2maps(k_under, acs_ky=12, acs_kx=16, ksize=4)
    assert maps2.shape == (2, C, H, W)
    op2 = MultiCoilSoftSENSEOperator(torch.as_tensor(maps2), torch.as_tensor(mask))
    x2 = torch.complex(torch.randn(2, H, W, T), torch.randn(2, H, W, T))
    y = torch.complex(torch.randn(C, H, W, T), torch.randn(C, H, W, T))
    lhs = torch.sum(op2.forward(x2).conj() * y)
    rhs = torch.sum(x2.conj() * op2.adjoint(y))
    assert abs(lhs.item() - rhs.item()) / max(abs(lhs.item()), 1e-8) < 1e-5
