"""Retrospective k-t Undersampled Cardiac Cine-MRI Reconstruction Benchmark (R = 4x, 8x).

Compares on real ACDC cine-MRI:
  1. Zero-Filled IFFT (aliasing baseline)
  2. Linear k-t Interpolation in k-space
  3. Gavish-Donoho Optimal Shrinkage POCS (Golub & Van Loan SVD in image-space + k-space DC)
  4. L + S (Otazo et al., MRM 2015: nuclear norm SVT + temporal FFT sparsity)
  5. Physics-Informed K-Space Neural Field (K-Planes trained directly on undersampled k-space via FFT2)

Usage:
    python scripts/run_kspace_benchmark.py --patient data/acdc/patient051
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from inr4d.data import kspace as K
from inr4d.data import patients as P
from inr4d.data import sampling as S
from inr4d.data.acdc import load_acdc_patient
from inr4d.evaluation.metrics import evaluate, temporal_error
from inr4d.models import KPlanesField, count_parameters
from inr4d.training.trainer import resolve_device
from inr4d.viz import figures as F


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--patient", default="data/acdc/patient051")
    p.add_argument("--out", default=None, help="output dir (default results/<patient>/kspace_benchmark)")
    p.add_argument("--accels", nargs="+", type=float, default=[4.0, 8.0])
    p.add_argument("--nn-steps", type=int, default=350)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main():
    a = parse_args()
    a.patient = P.resolve_patient(a.patient)
    patient = P.patient_name(a.patient)
    out_dir = a.out or P.results_dir(a.patient, "kspace_benchmark")
    os.makedirs(out_dir, exist_ok=True)

    vol = load_acdc_patient(a.patient)
    H, W, D, T = vol.data.shape
    labels = S.load_labels(a.patient)
    heart3d = S.heart_mask(labels, (H, W, D))
    crop = S.heart_crop(heart3d, 12)
    r0, r1, c0, c1 = crop
    rows, cols = np.arange(r0, r1), np.arange(c0, c1)
    norm = S.Normaliser.from_volume(vol)
    gt = S.block(vol, norm, crop)
    heart = heart3d[r0:r1, c0:c1][..., None]
    grid = norm.grid(rows, cols, np.arange(D), np.arange(T))
    dev = resolve_device(a.device)

    all_res = {"patient": patient, "crop": list(crop), "accelerations": {}}
    md_lines = [f"# Retrospective k-t Undersampled Cine-MRI Benchmark: {patient}", ""]

    for accel in a.accels:
        print(f"\n=== k-t acceleration R = {accel:g}x ===", flush=True)
        y, mask = K.simulate_kt_acquisition(gt, accel=accel, acs_fraction=0.14, noise_std=0.0, seed=a.seed)
        eff_r = 1.0 / float(mask.mean())
        print(f"  sampled k-space fraction: {100*mask.mean():.1f}% (effective R = {eff_r:.2f}x)", flush=True)

        runs = {}
        recs = {}

        def _rec(name, rec, sec, extra=None):
            ev = {**evaluate(rec, gt, heart), "temporal_error_heart": temporal_error(rec, gt, heart), "seconds": float(sec)}
            if extra:
                ev.update(extra)
            runs[name] = ev
            recs[name] = rec
            print(f"  {name:28s}  heart={ev['psnr_heart']:5.2f} dB  crop={ev['psnr']:5.2f} dB  "
                  f"SSIM={ev['ssim']:.3f}  t_err={1e3*ev['temporal_error_heart']:.2f}  ({sec:.1f}s)", flush=True)

        t0 = time.time()
        _rec("zero_filled_ifft", K.zero_filled_recon(y), time.time() - t0)

        t0 = time.time()
        _rec("kt_linear_interp", K.kt_linear_recon(y, mask), time.time() - t0)

        t0 = time.time()
        _rec("gavish_donoho_pocs", K.lowrank_gd_kspace_recon(y, mask, max_iter=35, use_gavish_donoho=True), time.time() - t0)

        t0 = time.time()
        ls = K.ls_kspace_recon(y, mask, lam_L=0.025, lam_S=0.008, max_iter=50)
        _rec("otazo_L_plus_S", ls["reconstructed"], time.time() - t0, {"iterations": ls["iterations"]})

        t0 = time.time()
        kp = KPlanesField(resolutions=((32, 32, D, 12), (64, 64, D, 20)), feature_dim=16,
                          decoder_hidden=64, decoder_layers=2, tv_spatial=1e-4, tv_temporal=2e-3)
        rec_kp, _ = K.train_kspace_field(kp, grid, y, mask, steps=a.nn_steps, slices_per_step=2,
                                         lr=5e-3, data_consistency=True, seed=a.seed, device=dev)
        _rec("kspace_kplanes_inr", rec_kp, time.time() - t0, {"params": count_parameters(kp)})

        all_res["accelerations"][f"R{accel:g}x"] = {"effective_R": eff_r, "methods": runs}

        # Figure at mid-slice, end-systole-ish frame
        z_mid, t_mid = D // 2, T // 3
        panels = {k: (recs[k][:, :, z_mid, t_mid], runs[k]["psnr_heart"]) for k in runs}
        F.slice_comparison(os.path.join(out_dir, f"kspace_R{accel:g}x_slice.png"),
                           gt[:, :, z_mid, t_mid], panels,
                           f"k-t Undersampling R={eff_r:.1f}x (slice {z_mid}, frame {t_mid}, heart PSNR)")

        md_lines += [f"## Acceleration R = {accel:g}x (effective {eff_r:.2f}x)", "",
                     "| method | PSNR heart (dB) | PSNR crop (dB) | SSIM | temp. err x1e3 | gain vs zero-filled | time (s) |",
                     "|---|---|---|---|---|---|---|"]
        zf_h = runs["zero_filled_ifft"]["psnr_heart"]
        for name, m in runs.items():
            md_lines.append(f"| {name} | {m['psnr_heart']:.2f} | {m['psnr']:.2f} | {m['ssim']:.3f} | "
                            f"{1e3*m['temporal_error_heart']:.2f} | {m['psnr_heart']-zf_h:+.2f} dB | {m['seconds']:.1f} |")
        md_lines.append("")

    with open(os.path.join(out_dir, "kspace_benchmark.json"), "w", encoding="utf-8") as f:
        json.dump(all_res, f, indent=2)
    md = "\n".join(md_lines) + "\n"
    with open(os.path.join(out_dir, "kspace_benchmark.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print("\n" + md)
    print(f"Saved -> {out_dir}")


if __name__ == "__main__":
    main()
