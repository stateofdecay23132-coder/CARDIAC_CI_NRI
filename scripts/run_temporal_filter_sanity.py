"""Sanity Check #2: 10-ms Periodic Temporal Fourier Filter vs 4D INR Fusion on Held-Out ACDC Scans.

Tests whether a trivial 10-ms periodic low-pass temporal filter on `probs_4d` beats or matches
the expensive 2,500-step 4D INR Fusion (on local held-out ACDC patients from `cardiac_unet2d.pt`).
"""

from __future__ import annotations

import json
import os
import time

import numpy as np
import torch

from inr4d.clinical import extract_clinical_biomarkers
from inr4d.data import patients as P, sampling as S
from inr4d.data.acdc import load_acdc_patient
from inr4d.evaluation.geometry import compare
from inr4d.models.unet2d import CardiacUNet2D, keep_largest_components_3d, segment_volume_4d


def periodic_temporal_fourier_filter(probs_4d: np.ndarray, cutoff_harmonics: int = 5) -> np.ndarray:
    """10-ms periodic temporal low-pass Fourier filter on 4D class probabilities [4, H, W, D, T]."""
    T = probs_4d.shape[-1]
    pf = np.fft.rfft(probs_4d, axis=-1)
    # Smooth cosine-tapered cutoff preserving harmonics 0..cutoff_harmonics (ED/ES curvature intact!)
    k = np.arange(pf.shape[-1], dtype=np.float32)
    kc = min(float(cutoff_harmonics), float(pf.shape[-1] - 1))
    w = np.where(k <= kc, 1.0, np.exp(-0.5 * ((k - kc) / 1.5) ** 2)).astype(np.float32)
    p_filt = np.fft.irfft(pf * w[None, None, None, None, :], n=T, axis=-1)
    p_filt = np.clip(p_filt, 0.0, 1.0)
    lab = np.argmax(p_filt, axis=0).astype(np.int16)
    for t in range(T):
        lab[..., t] = keep_largest_components_3d(lab[..., t])
    return lab


def eval_4d(pred_4d, gt_ed, gt_es, ed, es, spacing, info):
    bm = extract_clinical_biomarkers(gt_ed, gt_es, spacing, info=info, labels_4d=pred_4d)
    gt_bm = extract_clinical_biomarkers(gt_ed, gt_es, spacing, info=info)
    # Also compute high-frequency myocardial mass jitter (2nd-difference roughness, immune to +14% ED->ES shift!)
    myo_g = np.asarray(bm["curves"]["myo_g"], dtype=np.float64)
    d2_myo = (np.roll(myo_g, -1) - 2.0 * myo_g + np.roll(myo_g, 1)) / max(myo_g.mean(), 1e-6)
    myo_rough = float(np.sqrt(np.mean(d2_myo * d2_myo)))
    return {
        "lv_ed": compare(pred_4d[..., ed] == 3, gt_ed == 3, spacing)["dice"],
        "myo_ed": compare(pred_4d[..., ed] == 2, gt_ed == 2, spacing)["dice"],
        "rv_ed": compare(pred_4d[..., ed] == 1, gt_ed == 1, spacing)["dice"],
        "lv_ef_err": abs(bm["lv_ef_pct"] - gt_bm["lv_ef_pct"]),
        "rv_ef_err": abs(bm["rv_ef_pct"] - gt_bm["rv_ef_pct"]),
        "myo_cv": bm["myo_mass_cv_pct"],
        "myo_rough": myo_rough,
        "lv_rough": bm["lv_curve_roughness"],
    }


def main():
    ckpt = torch.load("models/unet/cardiac_unet2d.pt", map_location="cpu", weights_only=False)
    unet = CardiacUNet2D(in_channels=1, num_classes=4, base=int(ckpt["base_channels"]))
    unet.load_state_dict(ckpt["state_dict"])
    t_sp, t_sz = float(ckpt["target_spacing"]), int(ckpt["target_size"])

    # Load saved 4D INR Fusion metrics on exact same patients from clinical_e2e.json
    e2e = {r["patient"]: r for r in json.load(open("results/clinical/e2e_4x_100patients/clinical_e2e.json"))}
    local_dirs = {P.patient_name(d): d for d in P.find_patients("data/acdc")}
    common = sorted(set(e2e.keys()) & set(local_dirs.keys()))
    print(f"Running 10-ms periodic temporal filter sanity check on {len(common)} local held-out ACDC patients: {common}")

    rows_raw, rows_fft, rows_inr = [], [], []
    for pname in common:
        d = local_dirs[pname]
        vol = load_acdc_patient(d)
        info = S.read_info(d)
        labs = S.load_labels(d)
        ed, es = int(info.get("ED", 1)) - 1, int(info.get("ES", 1)) - 1
        probs, lab_raw = segment_volume_4d(unet, vol.data, vol.spacing, t_sp, t_sz, device="cpu")
        t0 = time.time()
        lab_fft = periodic_temporal_fourier_filter(probs, cutoff_harmonics=5)
        dt_ms = 1000.0 * (time.time() - t0)

        m_raw = eval_4d(lab_raw, labs[ed], labs[es], ed, es, vol.spacing, info)
        m_fft = eval_4d(lab_fft, labs[ed], labs[es], ed, es, vol.spacing, info)
        r_inr = e2e[pname]["full_4d_fusion"]
        m_inr = {
            "lv_ed": r_inr["overlap"]["LV"]["dice_ED"],
            "myo_ed": r_inr["overlap"]["MYO"]["dice_ED"],
            "rv_ed": r_inr["overlap"]["RV"]["dice_ED"],
            "lv_ef_err": abs(r_inr["lv_ef_err"]),
            "rv_ef_err": abs(r_inr["rv_ef_err"]),
            "myo_cv": r_inr["myo_mass_cv_pct"],
            "lv_rough": r_inr["lv_curve_roughness"],
        }
        rows_raw.append(m_raw); rows_fft.append(m_fft); rows_inr.append(m_inr)
        print(
            f"  {pname}: RAW |EF|={m_raw['lv_ef_err']:4.2f} rgh={m_raw['lv_rough']:.4f} | "
            f"FFT({dt_ms:4.0f}ms) |EF|={m_fft['lv_ef_err']:4.2f} rgh={m_fft['lv_rough']:.4f} | "
            f"4D-INR(2500 steps) |EF|={m_inr['lv_ef_err']:4.2f} rgh={m_inr['lv_rough']:.4f}"
        )

    print("\n=== MEAN COMPARISON (n =", len(common), "held-out ACDC patients, 1x full scan) ===")
    for tag, rows in (("U-Net 2D Raw", rows_raw), ("10-ms Periodic FFT Filter", rows_fft), ("4D INR Fusion (2500 steps)", rows_inr)):
        print(
            f"  {tag:28s}  LV={np.mean([r['lv_ed'] for r in rows]):.3f}  "
            f"MYO={np.mean([r['myo_ed'] for r in rows]):.3f}  RV={np.mean([r['rv_ed'] for r in rows]):.3f}  "
            f"|LV EF|={np.mean([r['lv_ef_err'] for r in rows]):4.2f}pp  "
            f"|RV EF|={np.mean([r['rv_ef_err'] for r in rows]):4.2f}pp  "
            f"MYO_CV={np.mean([r['myo_cv'] for r in rows]):4.2f}%  "
            f"LV_rough={np.mean([r['lv_rough'] for r in rows]):.4f}"
        )


if __name__ == "__main__":
    main()
