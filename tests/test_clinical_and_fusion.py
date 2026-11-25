"""Unit tests for clinical biomarkers, AHA 16-segment Bull's-Eye, diagnosis classifier,
Zero-Label 2D Cardiac U-Net, and 4D Meta-INR Fusion with myocardial mass conservation."""

import os

import numpy as np
import pytest
import torch

from inr4d.clinical import (
    CardiacDiagnosisClassifier,
    biomarkers_to_vector,
    compute_aha16_mechanics,
    compute_bsa,
    compute_cycle_volumes,
    extract_clinical_biomarkers,
    leave_one_patient_out_cv,
    plot_aha_bullseye,
    plot_clinical_dashboard,
)
from inr4d.models.unet2d import (
    CardiacUNet2D,
    dice_ce_loss,
    invert_canonical_probs,
    resample_slice_to_canonical,
    segment_volume_4d,
)
from inr4d.training.fusion4d import fuse_4d_neural_field


def _synthetic_heart_labels(h=48, w=48, d=6, t=12, wall_ed=0.14, wall_es=0.22, r_ed=0.28, r_es=0.18):
    yy, xx = np.mgrid[-1:1:complex(h), -1:1:complex(w)]
    rad = np.sqrt(xx ** 2 + yy ** 2)
    phi = 2 * np.pi * np.arange(t) / t
    alpha = 0.5 * (1.0 - np.cos(phi))  # 0 at ED (t=0), 1 at ES (t=T//2)

    lab = np.zeros((h, w, d, t), dtype=np.int16)
    img = np.full((h, w, d, t), 40.0, dtype=np.float32)
    for ti in range(t):
        r_in = r_ed * (1.0 - alpha[ti]) + r_es * alpha[ti]
        w_t = wall_ed * (1.0 - alpha[ti]) + wall_es * alpha[ti]
        r_out = r_in + w_t
        for z in range(d):
            taper = 1.0 - 0.12 * z / max(d - 1, 1)
            lv = rad < (r_in * taper)
            myo = (rad >= (r_in * taper)) & (rad < (r_out * taper))
            rv = ((xx + 0.50) ** 2 + yy ** 2) < ((0.18 * taper) ** 2)
            rv = rv & ~lv & ~myo
            s = np.zeros((h, w), dtype=np.int16)
            s[rv] = 1
            s[myo] = 2
            s[lv] = 3
            lab[:, :, z, ti] = s
            sl = np.full((h, w), 40.0, dtype=np.float32)
            sl[myo] = 90.0
            sl[lv | rv] = 210.0
            img[:, :, z, ti] = sl
    return img, lab


def test_clinical_biomarkers_and_bullseye(tmp_path):
    assert compute_bsa(180, 80) == pytest.approx(2.0, abs=1e-6)
    img, lab4d = _synthetic_heart_labels()
    spacing = (1.5, 1.5, 10.0)
    bm = extract_clinical_biomarkers(lab4d[..., 0], lab4d[..., 6], spacing,
                                     info={"Height": 175, "Weight": 75}, labels_4d=lab4d)
    assert bm["ed_frame"] == 0
    assert bm["es_frame"] == 6
    assert 35.0 < bm["lv_ef_pct"] < 75.0
    assert bm["per_edv_per_cycle"] > 0.0
    assert bm["pfr_edv_per_cycle"] > 0.0
    assert len(bm["aha16"]["thickness_ed_mm"]) == 16
    assert bm["aha16"]["wall_thickening_mean_pct"] > 10.0
    vec = biomarkers_to_vector(bm)
    assert vec.shape == (18,) and np.isfinite(vec).all()

    p_bull = str(tmp_path / "bullseye.png")
    plot_aha_bullseye(p_bull, bm["aha16"])
    assert os.path.exists(p_bull)

    p_dash = str(tmp_path / "dash.png")
    plot_clinical_dashboard(p_dash, "syn01", bm, img[:, :, 2, 0], lab4d[:, :, 2, 0],
                            img[:, :, 2, 6], lab4d[:, :, 2, 6],
                            diagnosis={"predicted": "NOR", "confidence": 0.92, "true_group": "NOR"})
    assert os.path.exists(p_dash)


def test_pathology_classifier_lopo_cv():
    rng = np.random.default_rng(0)
    # 3 clearly separated synthetic clinical cohorts (DCM, HCM, MINF)
    X_dcm = rng.normal([22, 35, 240, 190, 150, 1.6, 150, 0.6, 130, 100, 80, 9, 7, 1, 11, 15, 25, 0.2], 2.0, (10, 18))
    X_hcm = rng.normal([68, 55, 130, 42, 130, 1.0, 220, 1.7, 70, 22, 120, 20, 14, 3.5, 25, 25, 45, 0.1], 2.0, (10, 18))
    X_minf = rng.normal([38, 50, 185, 115, 140, 1.3, 145, 0.8, 100, 62, 78, 10, 8, 1.5, 12, -5, 18, 0.45], 2.0, (10, 18))
    X = np.vstack([X_dcm, X_hcm, X_minf])
    y = ["DCM"] * 10 + ["HCM"] * 10 + ["MINF"] * 10
    cv = leave_one_patient_out_cv(X, y)
    assert cv["accuracy"] >= 0.95
    clf = CardiacDiagnosisClassifier().fit(X, y)
    assert clf.predict(X_hcm[:1])[0] == "HCM"


def test_unet2d_resampling_loss_and_4d_fusion():
    img, lab4d = _synthetic_heart_labels(h=32, w=32, d=3, t=6)
    can, meta = resample_slice_to_canonical(img[:, :, 0, 0], (1.5, 1.5), target_spacing=1.5, target_size=64)
    assert can.shape == (64, 64)
    probs = np.zeros((4, 64, 64), dtype=np.float32)
    probs[0] = 1.0
    inv = invert_canonical_probs(probs, meta)
    assert inv.shape == (4, 32, 32)

    unet = CardiacUNet2D(1, 4, base=8)
    x = torch.randn(2, 1, 64, 64)
    y = torch.randint(0, 4, (2, 64, 64))
    loss = dice_ce_loss(unet(x), y)
    assert torch.isfinite(loss)

    probs4d, pred4d = segment_volume_4d(unet, img, (1.5, 1.5, 10.0), target_size=64, device="cpu", postprocess=False)
    assert probs4d.shape == (4, 32, 32, 3, 6) and pred4d.shape == (32, 32, 3, 6)

    # 4D Meta-INR Fusion with myocardial mass conservation
    # Feed synthetic soft probabilities close to ground-truth labels
    soft = np.full((4, 32, 32, 3, 6), 0.02, dtype=np.float32)
    for c in range(4):
        soft[c][lab4d == c] = 0.94
    res = fuse_4d_neural_field(
        img, soft, (1.5, 1.5, 10.0), crop=(0, 32, 0, 32), steps=40,
        batch_size=512, hidden_features=32, hidden_layers=1, lam_mass=1.0, device="cpu",
    )
    assert res["labels_4d"].shape == lab4d.shape
    assert len(res["history"]["mass_var"]) > 0
