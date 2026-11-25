"""Unit tests for LowRankSIREN, KPlanesField, WIRE, MultiHeadCardiacField, VarPro, and trainer upgrades."""

import numpy as np
import torch

from inr4d.data import sampling as S
from inr4d.evaluation.metrics import psnr, reconstruct_volume
from inr4d.models import (
    KPlanesField,
    LowRankSIREN,
    MultiHeadCardiacField,
    TimeEncoding,
    build_field,
    count_parameters,
    train_multihead,
)
from inr4d.training.trainer import TensorSampler, TrainConfig, compute_motion_weights, train, varpro_step


class _Vol:
    def __init__(self, data, spacing=(1.5, 1.5, 10.0)):
        self.data = data
        self.spacing = spacing


def _tiny_vol():
    h, w, d, t = 8, 8, 3, 12
    yy, xx = np.mgrid[-1:1:complex(h), -1:1:complex(w)]
    phi = 2 * np.pi * np.arange(t) / t
    data = (100 + 80 * np.exp(-2 * (xx ** 2 + yy ** 2))[..., None, None]
            * (1.0 + 0.3 * np.cos(phi)[None, None, None, :]))
    data = np.broadcast_to(data, (h, w, d, t)).astype(np.float32).copy()
    return _Vol(data)


def test_periodic_matched_frequency_matches_scaled():
    c = torch.tensor([[0.0, 0.0, 0.0, -1.0], [0.0, 0.0, 0.0, 0.0]])
    s_enc = TimeEncoding("scaled", scale=0.1, num_frames=30)(c)
    p_enc = TimeEncoding("periodic_matched", scale=0.1, num_frames=30)(c)
    assert p_enc.shape == (2, 5)
    # Speed on the circle matches speed of scaled t within ~3% (2*pi/T vs 2/(T-1))
    norm_circle = torch.linalg.norm(p_enc[0, 3:]).item()
    assert abs(norm_circle - 0.1 / np.pi) < 1e-5


def test_robust_percentile_normaliser():
    vol = _tiny_vol()
    vol.data[0, 0, 0, 0] = 5000.0  # extreme outlier voxel
    norm_raw = S.Normaliser.from_volume(vol)
    norm_rob = S.Normaliser.from_volume(vol, percentiles=(0.0, 99.0))
    assert norm_rob.vmax < 500.0
    assert norm_raw.vmax == 5000.0
    vals = norm_rob.intensity(vol.data)
    assert vals.min() >= -1.0 and vals.max() <= 1.0


def test_lowrank_siren_svd_init_and_training():
    vol = _tiny_vol()
    norm = S.Normaliser.from_volume(vol)
    known_t = np.array([0, 3, 6, 9, 11])
    sub = S.select(vol, norm, frames=known_t)
    known = S.block(vol, norm, frames=known_t)

    model = build_field("lowrank", num_frames=12, hidden_features=32, hidden_layers=1, rank=4, num_harmonics=2)
    assert isinstance(model, LowRankSIREN)
    info = model.init_from_svd(known, known_t, shrink="none")
    assert info["initialised_modes"] == 4

    res = train(
        model,
        TensorSampler(sub.coords, sub.values, seed=0),
        TrainConfig(steps=120, batch_size=len(sub.coords), lr=3e-3, lr_final=5e-4),
        verbose=False,
    )
    assert res.history["train_psnr"][-1] > 20.0

    # Also test monotone PCHIP spline temporal basis
    model_sp = build_field("lowrank", num_frames=12, hidden_features=32, hidden_layers=1,
                           rank=4, temporal_basis="spline", freeze_temporal=True)
    info_sp = model_sp.init_from_svd(known, known_t)
    assert info_sp["initialised_modes"] == 4
    out_sp = model_sp(torch.from_numpy(sub.coords[:16]))
    assert out_sp.shape == (16, 1) and torch.isfinite(out_sp).all()


def test_diffeomorphic_motion_field_forward_jacobian_and_train():
    vol = _tiny_vol()
    norm = S.Normaliser.from_volume(vol)
    sub = S.select(vol, norm)
    mot = build_field("motion", time_scale=0.15, num_frames=12, hidden_features=32,
                      hidden_layers=1, omega_0=15.0, z_scale=0.5)
    c = torch.from_numpy(sub.coords[:32])
    det0, _ = mot.jacobian_determinant(c)
    # Zero-initialised displacement -> identity warp -> det(J) == 1 everywhere
    assert torch.allclose(det0, torch.ones_like(det0), atol=1e-4)

    res = train(mot, TensorSampler(sub.coords, sub.values, seed=0),
                TrainConfig(steps=60, batch_size=256, lr=2e-3, lr_final=5e-4, device="cpu"), verbose=False)
    assert np.isfinite(res.history["train_psnr"][-1])
    det1, _ = mot.jacobian_determinant(c)
    assert float(det1.min().item()) > 0.1  # diffeomorphic: no folding!


def test_kplanes_and_wire_and_varpro_and_reg():
    vol = _tiny_vol()
    norm = S.Normaliser.from_volume(vol)
    sub = S.select(vol, norm)
    blk = S.block(vol, norm)
    w = compute_motion_weights(blk)
    assert w.shape[0] == len(sub.coords)

    # K-Planes
    kp = KPlanesField(resolutions=((8, 8, 3, 6),), feature_dim=8, decoder_hidden=32, decoder_layers=1)
    assert count_parameters(kp) > 0
    sampler = TensorSampler(sub.coords, sub.values, seed=0, weights=w)
    r_kp = train(kp, sampler, TrainConfig(steps=80, batch_size=256, lr=1e-2, lr_final=1e-3,
                                          loss_type="charbonnier", varpro_every=40), verbose=False)
    assert r_kp.history["train_psnr"][-1] > 18.0

    # WIRE + interior d2/dt2 regularisation + VarPro
    wire = build_field("wire", "periodic_matched", time_scale=0.1, num_frames=12,
                       hidden_features=32, hidden_layers=1, omega_0=10.0, wire_sigma=10.0)
    r_w = train(wire, TensorSampler(sub.coords, sub.values, seed=0),
                TrainConfig(steps=60, batch_size=256, lr=2e-3, lr_final=2e-4,
                            reg_t2=1e-5, reg_z2=1e-5, reg_points=64, varpro_every=30), verbose=False)
    assert np.isfinite(r_w.history["train_psnr"][-1])
    assert varpro_step(wire, TensorSampler(sub.coords, sub.values, seed=0), n_samples=256)


def test_multihead_cardiac_field_learns_intensity_and_labels():
    vol = _tiny_vol()
    norm = S.Normaliser.from_volume(vol)
    sub = S.select(vol, norm)
    # Synthetic labels at ED (0) and ES (6)
    h, w, d, _ = vol.data.shape
    yy, xx = np.mgrid[-1:1:complex(h), -1:1:complex(w)]
    lab = np.zeros((h, w, d), dtype=np.int16)
    lab[(xx ** 2 + yy ** 2) < 0.25] = 3
    lab[((xx ** 2 + yy ** 2) >= 0.25) & ((xx ** 2 + yy ** 2) < 0.5)] = 2
    g_ed = norm.grid(np.arange(h), np.arange(w), np.arange(d), [0]).reshape(-1, 4)
    g_es = norm.grid(np.arange(h), np.arange(w), np.arange(d), [6]).reshape(-1, 4)
    seg_c = np.concatenate([g_ed, g_es], axis=0)
    seg_l = np.concatenate([lab.reshape(-1), lab.reshape(-1)], axis=0)

    mh = MultiHeadCardiacField(num_frames=12, hidden_features=32, hidden_layers=1)
    hist = train_multihead(mh, sub.coords, sub.values, seg_c, seg_l, steps=80,
                           batch_size=256, seg_batch=256, lr=3e-3, device="cpu")
    assert hist["ce"][-1] < hist["ce"][0]
    pred_ed = mh.predict_labels(g_ed).reshape(h, w, d)
    acc = float(np.mean(pred_ed == lab))
    assert acc > 0.75
