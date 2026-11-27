"""Unit tests for k-t undersampled k-space reconstruction and adaptive 3D segmentation."""

import numpy as np

from inr4d.data.kspace import (
    fft2c,
    ifft2c,
    kt_linear_recon,
    lowrank_gd_kspace_recon,
    ls_kspace_recon,
    make_kt_mask,
    simulate_kt_acquisition,
    train_kspace_field,
    zero_filled_recon,
)
from inr4d.data import sampling as S
from inr4d.models import KPlanesField
from inr4d.viz import heart3d as H3


class _Vol:
    def __init__(self, data, spacing=(1.5, 1.5, 10.0)):
        self.data = data
        self.spacing = spacing


def test_fft_roundtrip_and_kt_reconstructors_beat_zero_filled():
    h, w, d, t = 24, 24, 2, 16
    yy, xx = np.mgrid[-1:1:complex(h), -1:1:complex(w)]
    phi = 2 * np.pi * np.arange(t) / t
    # Sharp-edged beating cardiac ring phantom (high frequencies -> real aliasing in zero-filled)
    r_in = 0.25 + 0.08 * np.cos(phi)[None, None, None, :]
    r_out = 0.55 + 0.08 * np.cos(phi)[None, None, None, :]
    rad = np.sqrt(xx ** 2 + yy ** 2)[..., None, None]
    img = np.where(rad < r_in, 0.9, np.where(rad < r_out, -0.2, -0.8)).astype(np.float32)
    img = np.broadcast_to(img, (h, w, d, t)).copy()

    np.testing.assert_allclose(np.real(ifft2c(fft2c(img))), img, atol=1e-5)

    y, mask = simulate_kt_acquisition(img, accel=4.0, seed=0)
    assert mask.shape == (h, w, t)
    assert 0.15 < mask.mean() < 0.40

    zf = zero_filled_recon(y)
    kt_lin = kt_linear_recon(y, mask)
    lr_gd = lowrank_gd_kspace_recon(y, mask, max_iter=15, use_gavish_donoho=True)
    lr_gd_torch = lowrank_gd_kspace_recon(y, mask, max_iter=15, use_gavish_donoho=True, device="cpu")
    np.testing.assert_allclose(lr_gd_torch, lr_gd, atol=1e-4, rtol=1e-3)
    ls = ls_kspace_recon(y, mask, max_iter=20)["reconstructed"]

    mse_zf = float(np.mean((zf - img) ** 2))
    assert float(np.mean((kt_lin - img) ** 2)) < mse_zf
    assert float(np.mean((lr_gd - img) ** 2)) < mse_zf
    assert float(np.mean((ls - img) ** 2)) < mse_zf

    # Physics-informed k-space K-Planes
    norm = S.Normaliser.from_volume(_Vol(img))
    grid = norm.grid(np.arange(h), np.arange(w), np.arange(d), np.arange(t))
    kp = KPlanesField(resolutions=((12, 12, 2, 8),), feature_dim=8, decoder_hidden=32, decoder_layers=1)
    rec_kp, hist = train_kspace_field(kp, grid, y, mask, steps=100, slices_per_step=2, lr=2e-2, device="cpu")
    assert rec_kp.shape == img.shape
    assert float(np.mean((rec_kp - img) ** 2)) < mse_zf


def test_adaptive_segmentation_handles_bias_field_and_papillary_hole():
    h, w, d = 48, 48, 4
    yy, xx = np.mgrid[-1:1:complex(h), -1:1:complex(w)]
    r2 = xx ** 2 + yy ** 2
    cavity = r2 < 0.25
    roi = np.broadcast_to((r2 < 0.45)[..., None], (h, w, d)).copy()

    # Slice-varying bias field (slices get darker toward apex) + dark papillary notch inside LV
    vol = np.full((h, w, d), -0.6, dtype=np.float32)
    for z, gain in enumerate([1.0, 0.85, 0.70, 0.55]):
        sl = np.full((h, w), -0.6 * gain, dtype=np.float32)
        sl[cavity] = 0.8 * gain
        # Dark papillary muscle inside cavity
        pap = ((xx - 0.15) ** 2 + (yy - 0.10) ** 2) < 0.03
        sl[pap] = -0.5 * gain
        vol[:, :, z] = sl

    gt = np.broadcast_to(cavity[..., None], (h, w, d))
    global_thr = 0.25  # works on slice 0, misses darker slices & papillary muscle
    old = H3.segment(vol, roi, global_thr)
    new = H3.segment_adaptive(vol, roi, global_thr, chamber="LV", include_papillary=True)

    dice_old = 2 * (old & gt).sum() / (old.sum() + gt.sum())
    dice_new = 2 * (new & gt).sum() / (new.sum() + gt.sum())
    assert dice_new > dice_old
    assert dice_new > 0.90
