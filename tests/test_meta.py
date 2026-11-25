"""Unit tests for Reptile Meta-Learning on synthetic multi-patient cardiac crops."""

import copy

import numpy as np
import torch

from inr4d.models import build_field
from inr4d.training.meta import CanonicalCrop, ReptileConfig, reptile_train


def _make_patient_crop(patient: str, radius: float, amp: float) -> CanonicalCrop:
    h, w, d, t = 10, 10, 3, 12
    yy, xx = np.mgrid[-1:1:complex(h), -1:1:complex(w)]
    phi = 2 * np.pi * np.arange(t) / t
    r = radius + amp * np.cos(phi)[None, None, None, :]
    img = (np.exp(-((xx ** 2 + yy ** 2)[..., None, None] / (r ** 2))) * 1.6 - 0.8).astype(np.float32)
    block = np.broadcast_to(img, (h, w, d, t)).copy()
    mask = np.broadcast_to(((xx ** 2 + yy ** 2) < 0.4)[..., None], (h, w, d)).copy()
    return CanonicalCrop(patient=patient, group="SYN", block=block, heart_mask=mask,
                         spacing=(1.5, 1.5, 10.0), ed_original=0, crop=(0, h, 0, w))


def test_reptile_meta_init_adapts_faster_than_random():
    train_crops = [
        _make_patient_crop("p1", 0.42, 0.08),
        _make_patient_crop("p2", 0.48, 0.10),
        _make_patient_crop("p3", 0.45, 0.09),
    ]
    test_crop = _make_patient_crop("p_test", 0.46, 0.09)

    meta_model = build_field("siren", "periodic_matched", 0.1, 12, hidden_features=32, hidden_layers=1,
                             omega_0=15.0, seed=0, z_scale=0.5)
    rand_model = copy.deepcopy(meta_model)

    info = reptile_train(
        meta_model,
        train_crops,
        ReptileConfig(meta_iters=10, inner_steps=20, inner_batch=256, inner_lr=3e-3,
                      meta_lr_start=0.5, meta_lr_end=0.2, seed=0, device="cpu"),
        verbose=False,
    )
    assert info["n_patients"] == 3

    # Evaluate zero-shot / few-step MSE on unseen synthetic patient
    coords, vals = test_crop.select()
    x = torch.from_numpy(coords)
    y = torch.from_numpy(vals)
    with torch.no_grad():
        mse_rand = float(torch.mean((rand_model(x) - y) ** 2).item())
        mse_meta = float(torch.mean((meta_model(x) - y) ** 2).item())
    assert mse_meta < mse_rand
