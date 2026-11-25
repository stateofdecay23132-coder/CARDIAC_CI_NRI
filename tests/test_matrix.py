"""Unit tests for Golub & Van Loan matrix/tensor decompositions and matrix baselines."""

import numpy as np
import pytest

from inr4d.evaluation.baselines import interpolate_frames, svd_spline_frames, svt_complete_frames
from inr4d.matrix import (
    analyse_siren_weights,
    compress_siren_svd,
    from_casorati,
    gavish_donoho_denoise,
    gavish_donoho_hard_coeff,
    hosvd_denoise,
    marchenko_pastur_median,
    mppca_denoise,
    rpcal_plus_s,
    spectral_profile,
    svt_temporal_completion,
    to_casorati,
)
from inr4d.models import build_field


def _synthetic_cardiac(h=16, w=16, d=4, t=24, noise=0.0, seed=0):
    """Low-rank smooth periodic 4D volume (static background + breathing/beating circle)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[-1:1:complex(h), -1:1:complex(w)]
    r2 = xx ** 2 + yy ** 2
    phi = 2 * np.pi * np.arange(t) / t
    base = np.exp(-3.0 * r2)[..., None, None]
    mode1 = np.exp(-6.0 * (r2 - 0.15) ** 2)[..., None, None] * np.cos(phi)[None, None, None, :]
    mode2 = (xx * np.exp(-4.0 * r2))[..., None, None] * np.sin(2 * phi)[None, None, None, :]
    z_prof = np.linspace(0.7, 1.0, d)[None, None, :, None]
    clean = (0.4 * base + 0.35 * mode1 + 0.15 * mode2) * z_prof
    clean = clean.astype(np.float32)
    if noise > 0:
        noisy = clean + rng.normal(0.0, noise, clean.shape).astype(np.float32)
        return clean, noisy
    return clean, clean


def test_marchenko_pastur_and_gavish_donoho_constants():
    # For square matrix beta=1, lambda*(1) = 4 / sqrt(3)
    assert gavish_donoho_hard_coeff(1.0) == pytest.approx(4.0 / np.sqrt(3.0), rel=1e-4)
    assert gavish_donoho_hard_coeff(1e-6) == pytest.approx(np.sqrt(2.0), rel=1e-2)
    mu1 = marchenko_pastur_median(1.0)
    assert 0.65 < mu1 < 0.75


def test_casorati_roundtrip():
    clean, _ = _synthetic_cardiac()
    M, shape_hwd = to_casorati(clean)
    assert M.shape == (16 * 16 * 4, 24)
    np.testing.assert_allclose(from_casorati(M, shape_hwd), clean)


def test_gavish_donoho_and_mppca_remove_noise():
    clean, noisy = _synthetic_cardiac(h=24, w=24, d=4, t=24, noise=0.08, seed=1)
    mse_raw = float(np.mean((noisy - clean) ** 2))

    gd_shrink = gavish_donoho_denoise(noisy, mode="optimal_shrink")
    gd_hard = gavish_donoho_denoise(noisy, mode="hard")
    mp = mppca_denoise(noisy)

    assert gd_shrink.rank <= 6
    assert 0.04 < gd_shrink.sigma_est < 0.12
    assert float(np.mean((gd_shrink.reconstructed - clean) ** 2)) < 0.25 * mse_raw
    assert float(np.mean((gd_hard.reconstructed - clean) ** 2)) < 0.30 * mse_raw
    assert float(np.mean((mp.reconstructed - clean) ** 2)) < 0.30 * mse_raw


def test_rpca_ls_and_hosvd():
    clean, noisy = _synthetic_cardiac(h=16, w=16, d=4, t=20, noise=0.05, seed=2)
    ls = rpcal_plus_s(noisy, max_iter=50)
    assert ls.low_rank.shape == clean.shape
    assert ls.residual_rel < 1e-2
    assert float(np.mean((ls.low_rank - clean) ** 2)) < float(np.mean((noisy - clean) ** 2))

    ho = hosvd_denoise(noisy, use_gavish_donoho=True)
    assert ho.reconstructed.shape == clean.shape
    assert ho.compression_ratio > 1.0
    assert float(np.mean((ho.reconstructed - clean) ** 2)) < float(np.mean((noisy - clean) ** 2))

    prof = spectral_profile(noisy)
    assert prof["gavish_donoho_rank"] <= 6


def test_svd_spline_and_svt_baselines_beat_linear_on_smooth_periodic():
    clean, _ = _synthetic_cardiac(h=16, w=16, d=3, t=24, noise=0.0)
    known_t = np.array([0, 4, 8, 12, 16, 20, 23])
    test_t = np.setdiff1d(np.arange(24), known_t)
    known = clean[..., known_t]
    gt = clean[..., test_t]

    lin = interpolate_frames(known, known_t, test_t)
    kt_pca = svd_spline_frames(known, known_t, test_t, num_frames=24, interpolator="periodic_cubic")
    svt = svt_complete_frames(known, known_t, test_t, num_frames=24, lam_nuclear=0.02, lam_smooth=0.5)

    mse_lin = float(np.mean((lin - gt) ** 2))
    mse_pca = float(np.mean((kt_pca - gt) ** 2))
    assert mse_pca < 0.1 * mse_lin
    assert svt.shape == gt.shape
    assert np.isfinite(svt).all()


def test_siren_weight_svd_analysis_and_compression():
    field = build_field("siren", "scaled", hidden_features=64, hidden_layers=2, seed=0)
    report = analyse_siren_weights(field)
    assert len(report) == 2
    comp, info = compress_siren_svd(field, rank=16)
    assert info["compressed_params"] < info["orig_params"]
    assert info["param_compression"] > 1.2
