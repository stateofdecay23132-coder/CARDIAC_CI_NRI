"""Comprehensive Golub & Van Loan Matrix Theory + Upgraded INR Benchmark.

Runs four reproducible studies on real ACDC cardiac cine-MRI data:

  A. Intensity Outlier & Normalisation Audit across all patients under data/acdc/
     (exposes how global max-pixel outliers compress heart contrast and distort PSNR).
  B. Controlled Rician/Gaussian Noise Rejection ("отсечение мусора") on the target patient:
     Raw noisy vs Gavish-Donoho Hard vs Gavish-Donoho Optimal Shrink vs MP-PCA vs
     L+S (Otazo RPCA) vs 4D HOSVD (Tucker).
  C. Hidden-Frame E2 (stride=4: 9 known frames, 21 hidden frames):
     - Matrix baselines: Linear Interp, k-t PCA (SVD + Periodic Cubic Spline),
       k-t PCA + Gavish-Donoho, SVT + Periodic Temporal Smoothness Matrix Completion.
     - Neural fields: SIREN (baseline), SIREN (periodic_matched),
       SIREN (+ VarPro + d2/dt2 reg + motion importance sampling),
       LowRankSIREN (SVD-initialised continuous low-rank field),
       K-Planes (6-plane 4D tensor factorisation), WIRE (Gabor wavelet INR).
  D. SIREN Weight-Matrix SVD Spectral Analysis & Low-Rank Compression on a trained field.

Usage:
    python scripts/run_matrix_benchmark.py --patient data/acdc/patient051
    python scripts/run_matrix_benchmark.py --patient data/acdc/patient051 --steps 5000
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from inr4d.data import patients as P
from inr4d.data import sampling as S
from inr4d.data.acdc import load_acdc_patient
from inr4d.evaluation.baselines import interpolate_frames, svd_spline_frames, svt_complete_frames
from inr4d.evaluation.metrics import evaluate, psnr, reconstruct_volume, temporal_error
from inr4d.matrix import (
    analyse_siren_weights,
    compress_siren_svd,
    gavish_donoho_denoise,
    hosvd_denoise,
    mppca_denoise,
    rpcal_plus_s,
    spectral_profile,
)
from inr4d.models import build_field, count_parameters
from inr4d.training.trainer import TensorSampler, TrainConfig, compute_motion_weights, resolve_device, train
from inr4d.viz import figures as F


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--patient", default="data/acdc/patient051")
    p.add_argument("--out", default=None, help="output directory (default results/<patient>/matrix_upgrade)")
    p.add_argument("--steps", type=int, default=4000, help="training steps for neural models in Exp C")
    p.add_argument("--kplanes-steps", type=int, default=2000, help="training steps for K-Planes")
    p.add_argument("--batch", type=int, default=8192)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--rank", type=int, default=8, help="rank R for LowRankSIREN")
    p.add_argument("--harmonics", type=int, default=4, help="Fourier harmonics for LowRankSIREN")
    p.add_argument("--frame-stride", type=int, default=4)
    p.add_argument("--robust-norm", action="store_true", help="evaluate E2 with [0, 99.5] percentile norm")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--skip-nn", action="store_true", help="only run fast matrix studies A, B, D + matrix baselines")
    return p.parse_args()


def exp_a_outlier_audit(data_root: str = "data/acdc") -> list[dict]:
    """Check how global max-pixel outliers distort min-max dynamic range across ACDC patients."""
    rows = []
    for pdir in P.find_patients(data_root):
        name = P.patient_name(pdir)
        vol = load_acdc_patient(pdir)
        labels = S.load_labels(pdir)
        arr = vol.data
        vmax = float(arr.max())
        p995 = float(np.percentile(arr, 99.5))
        p999 = float(np.percentile(arr, 99.9))
        hmask = S.heart_mask(labels, arr.shape[:3])
        heart_p99 = float(np.percentile(arr[hmask], 99.0)) if hmask.any() else p995
        rows.append({
            "patient": name,
            "shape": list(arr.shape),
            "vmax": vmax,
            "p995": p995,
            "p999": p999,
            "heart_p99": heart_p99,
            "outlier_ratio_vmax_to_p995": vmax / max(p995, 1e-6),
            "heart_range_fraction": heart_p99 / max(vmax, 1e-6),
        })
    return rows


def exp_b_noise_rejection(gt_full: np.ndarray, heart3d: np.ndarray, seed: int = 0) -> dict:
    """Controlled Rician noise rejection benchmark (comparing Golub-Van Loan methods)."""
    out = {"clean_spectral_profile": spectral_profile(gt_full, center=True), "levels": {}}
    # Shift [-1, 1] -> [0, 1] for physical Rician noise, then shift back to [-1, 1]
    clean01 = 0.5 * (gt_full + 1.0)
    heart4 = heart3d[..., None]
    rng = np.random.default_rng(seed)

    for sigma01 in (0.04, 0.08):
        n1 = rng.normal(0.0, sigma01, clean01.shape).astype(np.float32)
        n2 = rng.normal(0.0, sigma01, clean01.shape).astype(np.float32)
        noisy01 = np.sqrt((clean01 + n1) ** 2 + n2 ** 2)
        noisy = (2.0 * noisy01 - 1.0).astype(np.float32)

        methods = {}
        methods["noisy_input"] = {**evaluate(noisy, gt_full, heart4), "rank": gt_full.shape[3], "seconds": 0.0}

        t0 = time.time()
        gd_h = gavish_donoho_denoise(noisy, mode="hard", center=True)
        methods["gavish_donoho_hard"] = {
            **evaluate(gd_h.reconstructed, gt_full, heart4),
            "rank": gd_h.rank, "sigma_est": gd_h.sigma_est, "seconds": time.time() - t0,
        }

        t0 = time.time()
        gd_s = gavish_donoho_denoise(noisy, mode="optimal_shrink", center=True)
        methods["gavish_donoho_shrink"] = {
            **evaluate(gd_s.reconstructed, gt_full, heart4),
            "rank": gd_s.rank, "sigma_est": gd_s.sigma_est, "seconds": time.time() - t0,
        }

        t0 = time.time()
        mp = mppca_denoise(noisy, center=True, shrink=True)
        methods["mppca_shrink"] = {
            **evaluate(mp.reconstructed, gt_full, heart4),
            "rank": mp.rank, "sigma_est": mp.sigma_est, "seconds": time.time() - t0,
        }

        t0 = time.time()
        ls = rpcal_plus_s(noisy, max_iter=60)
        methods["rpca_L_only"] = {
            **evaluate(ls.low_rank, gt_full, heart4),
            "rank": ls.rank_L, "sparsity_S": ls.sparsity_S, "seconds": time.time() - t0,
        }

        t0 = time.time()
        ho = hosvd_denoise(noisy, use_gavish_donoho=True)
        methods["hosvd_tucker_gd"] = {
            **evaluate(ho.reconstructed, gt_full, heart4),
            "ranks": list(ho.ranks), "compression": ho.compression_ratio, "seconds": time.time() - t0,
        }
        out["levels"][f"rician_sigma_{sigma01:g}"] = methods
    return out


def exp_c_e2_benchmark(a, vol, norm, crop, heart3d, out_dir: str) -> dict:
    """E2 hidden-frame benchmark: Matrix baselines + Upgraded Neural Fields vs Vanilla SIREN."""
    H, W, D, T = vol.data.shape
    r0, r1, c0, c1 = crop
    rows, cols = np.arange(r0, r1), np.arange(c0, c1)
    train_t, test_t = S.split_stride(T, a.frame_stride)
    full_t = np.arange(T)

    train_set = S.select(vol, norm, crop, None, train_t)
    known = S.block(vol, norm, crop, None, train_t)
    gt = S.block(vol, norm, crop, None, test_t)
    gt_full = S.block(vol, norm, crop, None, full_t)
    heart = heart3d[r0:r1, c0:c1][..., None]
    device = resolve_device(a.device)

    results = {
        "train_frames": train_t.tolist(),
        "test_frames": test_t.tolist(),
        "methods": {},
        "per_frame": {},
    }
    preds = {}

    def record(name, pred_test, pred_full, params=None, seconds=0.0, extra=None):
        m = {
            **evaluate(pred_test, gt, heart),
            "temporal_error_heart": temporal_error(pred_full, gt_full, heart),
            "seconds": float(seconds),
        }
        if params is not None:
            m["params"] = int(params)
            m["compression_crop"] = float(len(rows) * len(cols) * D * T) / max(int(params), 1)
        if extra:
            m.update(extra)
        results["methods"][name] = m
        results["per_frame"][name] = [psnr(pred_test[..., i], gt[..., i], heart[..., 0]) for i in range(len(test_t))]
        preds[name] = pred_test
        print(f"  {name:32s}  heart={m['psnr_heart']:5.2f} dB  crop={m['psnr']:5.2f} dB  "
              f"SSIM={m['ssim']:.3f}  t_err={1e3*m['temporal_error_heart']:.2f}  ({seconds:.1f}s)", flush=True)

    # --- 1. Classical & Matrix-Theoretic Baselines (Golub & Van Loan) ---
    t0 = time.time()
    lin_test = interpolate_frames(known, train_t, test_t)
    lin_full = interpolate_frames(known, train_t, full_t)
    record("linear_interp", lin_test, lin_full, seconds=time.time() - t0)

    t0 = time.time()
    pca_test = svd_spline_frames(known, train_t, test_t, num_frames=T, shrink="none", interpolator="periodic_cubic")
    pca_full = svd_spline_frames(known, train_t, full_t, num_frames=T, shrink="none", interpolator="periodic_cubic")
    record("kt_pca_svd_periodic_spline", pca_test, pca_full, seconds=time.time() - t0)

    t0 = time.time()
    pcagd_test = svd_spline_frames(known, train_t, test_t, num_frames=T, shrink="optimal_shrink", interpolator="periodic_cubic")
    pcagd_full = svd_spline_frames(known, train_t, full_t, num_frames=T, shrink="optimal_shrink", interpolator="periodic_cubic")
    record("kt_pca_gavish_donoho", pcagd_test, pcagd_full, seconds=time.time() - t0)

    t0 = time.time()
    svt_full = svt_complete_frames(known, train_t, full_t, num_frames=T, lam_nuclear=0.02, lam_smooth=0.5, max_iter=100)
    record("svt_matrix_completion", svt_full[..., test_t], svt_full, seconds=time.time() - t0)

    if a.skip_nn:
        return results

    full_grid = norm.grid(rows, cols, np.arange(D), full_t)
    motion_w = compute_motion_weights(known, floor=0.25)

    def eval_field(name, field, sampler, cfg, init_info=None):
        r = train(field, sampler, cfg, verbose=False)
        full_pred = reconstruct_volume(field, full_grid, device=device)
        test_pred = full_pred[..., test_t]
        train_psnr = psnr(full_pred[..., train_t], known)
        extra = {"train_psnr": train_psnr}
        if init_info:
            extra.update(init_info)
        record(name, test_pred, full_pred, params=count_parameters(field), seconds=r.seconds, extra=extra)
        # Also record 50/50 blend with linear interpolation for reference
        blend_test = 0.5 * (test_pred + lin_test)
        blend_full = 0.5 * (full_pred + lin_full)
        record(f"blend_{name}", blend_test, blend_full, seconds=0.0)
        return field, full_pred

    # --- 2. Vanilla SIREN (scaled 0.1) ---
    f_base = build_field("siren", "scaled", 0.1, T, a.width, a.layers, 30.0, a.seed, z_scale=0.5)
    eval_field(
        "siren_baseline",
        f_base,
        TensorSampler(train_set.coords, train_set.values, a.seed),
        TrainConfig(steps=a.steps, batch_size=a.batch, lr=1e-4, lr_final=1e-5, seed=a.seed, device=device),
    )

    # --- 3. SIREN + periodic_matched + VarPro + d2/dt2 reg + motion importance sampling ---
    f_upg = build_field("siren", "periodic_matched", 0.1, T, a.width, a.layers, 30.0, a.seed, z_scale=0.5)
    eval_field(
        "siren_periodic_varpro_reg",
        f_upg,
        TensorSampler(train_set.coords, train_set.values, a.seed, weights=motion_w),
        TrainConfig(steps=a.steps, batch_size=a.batch, lr=1e-4, lr_final=1e-5, seed=a.seed, device=device,
                    reg_t2=2e-5, reg_points=1024, varpro_every=max(a.steps // 4, 1), varpro_lambda=1e-4),
    )

    # --- 4. LowRankSIREN (Continuous SVD Neural Field, monotone PCHIP spline basis) ---
    f_lr = build_field("lowrank", num_frames=T, hidden_features=a.width, hidden_layers=a.layers,
                       omega_0=30.0, seed=a.seed, z_scale=0.5, rank=min(a.rank, 6),
                       temporal_basis="spline", temporal_smooth=1e-4, freeze_temporal=False)
    svd_info = f_lr.init_from_svd(known, train_t, shrink="none")
    eval_field(
        f"lowrank_siren_spline_r{min(a.rank, 6)}",
        f_lr,
        TensorSampler(train_set.coords, train_set.values, a.seed, weights=motion_w),
        TrainConfig(steps=a.steps, batch_size=a.batch, lr=1.5e-4, lr_final=1.5e-5, seed=a.seed, device=device),
        init_info={"initialised_modes": svd_info["initialised_modes"]},
    )

    # --- 5. Diffeomorphic Motion-INR (canonical 3D template + det(J)>0 warp + residual) ---
    f_mot = build_field("motion", time_scale=0.15, num_frames=T, hidden_features=a.width,
                        hidden_layers=a.layers, omega_0=30.0, seed=a.seed, z_scale=0.5)
    eval_field(
        "motion_inr_diffeo",
        f_mot,
        TensorSampler(train_set.coords, train_set.values, a.seed, weights=motion_w),
        TrainConfig(steps=a.steps, batch_size=a.batch, lr=1.5e-4, lr_final=1.5e-5, seed=a.seed, device=device),
    )

    # --- 6. K-Planes 4D Tensor Factorisation ---
    f_kp = build_field("kplanes", seed=a.seed)
    eval_field(
        "kplanes_4d",
        f_kp,
        TensorSampler(train_set.coords, train_set.values, a.seed, weights=motion_w),
        TrainConfig(steps=a.kplanes_steps, batch_size=a.batch, lr=1e-2, lr_final=5e-4, seed=a.seed,
                    device=device, varpro_every=max(a.kplanes_steps // 4, 1)),
    )

    # --- 6. WIRE (Real Gabor Wavelet INR) ---
    f_wire = build_field("wire", "periodic_matched", 0.1, T, a.width, a.layers, 12.0, a.seed,
                         z_scale=0.5, wire_sigma=10.0)
    eval_field(
        "wire_gabor",
        f_wire,
        TensorSampler(train_set.coords, train_set.values, a.seed, weights=motion_w),
        TrainConfig(steps=a.steps, batch_size=a.batch, lr=5e-4, lr_final=5e-5, seed=a.seed, device=device,
                    reg_t2=2e-5, reg_points=1024),
    )

    # Save figures comparing the key methods on the hardest hidden frame
    key_names = [k for k in ("linear_interp", "kt_pca_svd_periodic_spline", "siren_baseline",
                             "siren_periodic_varpro_reg", f"lowrank_siren_spline_r{min(a.rank, 6)}",
                             "motion_inr_diffeo") if k in preds]
    i_hard = int(np.argmin(results["per_frame"]["linear_interp"]))
    z_mid = D // 2
    panels = {k: (preds[k][:, :, z_mid, i_hard], results["per_frame"][k][i_hard]) for k in key_names}
    F.slice_comparison(os.path.join(out_dir, "e2_matrix_vs_inr_slice.png"),
                       gt[:, :, z_mid, i_hard], panels,
                       f"Hidden frame {test_t[i_hard]}, slice {z_mid} (heart PSNR)")
    F.per_frame(os.path.join(out_dir, "e2_matrix_vs_inr_per_frame.png"), test_t,
                {k: results["per_frame"][k] for k in key_names},
                "Heart-region PSNR per hidden frame (stride=4)")
    F.bars(os.path.join(out_dir, "e2_matrix_vs_inr_bars.png"),
           {k: results["methods"][k] for k in results["methods"] if not k.startswith("blend_")},
           title="E2 (stride=4): Matrix Baselines vs Upgraded Neural Fields")
    return results


def exp_d_weight_svd(vol, norm, crop, heart3d, patient_path: str) -> dict:
    """Analyse singular-value spectrum of trained SIREN weights and benchmark SVD compression."""
    ckpt = os.path.join(P.model_dir(patient_path), "field.pt")
    meta = os.path.join(P.model_dir(patient_path), "field.json")
    if not os.path.exists(ckpt):
        return {"skipped": f"{ckpt} not found"}

    with open(meta, encoding="utf-8") as f:
        m = json.load(f)
    T = vol.data.shape[3]
    field = build_field("siren", "scaled", m["time_scale"], T, m["width"], m["layers"],
                        m["omega"], 0, z_scale=m.get("z_scale", 1.0))
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    field.load_state_dict(state["state_dict"])

    r0, r1, c0, c1 = crop
    rows, cols = np.arange(r0, r1), np.arange(c0, c1)
    D = vol.data.shape[2]
    # Evaluate on 6 evenly spaced frames for fast exact PSNR
    eval_t = np.linspace(0, T - 1, 6, dtype=int)
    grid = norm.grid(rows, cols, np.arange(D), eval_t)
    gt = S.block(vol, norm, crop, None, eval_t)
    heart = heart3d[r0:r1, c0:c1][..., None]

    base_pred = reconstruct_volume(field, grid)
    base_metrics = evaluate(base_pred, gt, heart)
    orig_params = count_parameters(field)

    sweep = []
    for label, kw in (("full (uncompressed)", None),
                      ("SVD energy 99.5%", dict(energy=0.995)),
                      ("SVD energy 99%", dict(energy=0.99)),
                      ("SVD energy 95%", dict(energy=0.95)),
                      ("SVD rank 96", dict(rank=96)),
                      ("SVD rank 64", dict(rank=64)),
                      ("SVD rank 32", dict(rank=32))):
        if kw is None:
            sweep.append({
                "setting": label, "params": orig_params, "param_compression": 1.0,
                "psnr_heart": base_metrics["psnr_heart"], "psnr_crop": base_metrics["psnr"],
                "delta_heart_dB": 0.0,
            })
        else:
            comp, info = compress_siren_svd(field, **kw)
            pred = reconstruct_volume(comp, grid)
            ev = evaluate(pred, gt, heart)
            sweep.append({
                "setting": label, "params": info["compressed_params"],
                "param_compression": info["param_compression"],
                "psnr_heart": ev["psnr_heart"], "psnr_crop": ev["psnr"],
                "delta_heart_dB": ev["psnr_heart"] - base_metrics["psnr_heart"],
            })

    return {"layer_spectra": analyse_siren_weights(field), "compression_sweep": sweep}


def write_markdown(out_dir: str, patient: str, res: dict):
    L = [f"# Matrix Theory & Upgraded INR Benchmark: {patient}", ""]

    # A
    L += ["## A. Intensity Outlier & Normalisation Audit (ACDC)", "",
          "| patient | vmax | p99.5 | heart p99 | vmax / p99.5 | heart dynamic range fraction |",
          "|---|---|---|---|---|---|"]
    for r in res["exp_a_outliers"]:
        L.append(f"| {r['patient']} | {r['vmax']:.0f} | {r['p995']:.0f} | {r['heart_p99']:.0f} | "
                 f"{r['outlier_ratio_vmax_to_p995']:.2f}x | {100*r['heart_range_fraction']:.1f}% |")

    # B
    L += ["", "## B. Controlled Rician Noise Rejection (Golub & Van Loan Methods)", ""]
    sp = res["exp_b_denoising"]["clean_spectral_profile"]
    L.append(f"Clean scan Casorati spectrum: Shannon effective rank = **{sp['shannon_effective_rank']:.2f}**, "
             f"95% energy rank = **{sp['rank_95pct']}**, 99% energy rank = **{sp['rank_99pct']}**, "
             f"Gavish-Donoho rank = **{sp['gavish_donoho_rank']}**, MP-PCA rank = **{sp['mppca_rank']}**.")
    for lvl, methods in res["exp_b_denoising"]["levels"].items():
        L += ["", f"### {lvl}", "",
              "| method | PSNR heart (dB) | PSNR crop (dB) | SSIM | rank / ranks | time (s) |",
              "|---|---|---|---|---|---|"]
        for name, m in methods.items():
            rk = str(m.get("rank", m.get("ranks", "-")))
            L.append(f"| {name} | {m['psnr_heart']:.2f} | {m['psnr']:.2f} | {m['ssim']:.3f} | {rk} | {m['seconds']:.2f} |")

    # C
    L += ["", "## C. Hidden-Frame E2 (stride=4): Matrix Baselines vs Upgraded Neural Fields", "",
          "| method | PSNR heart (dB) | PSNR crop (dB) | SSIM | temp. err x1e3 | train PSNR | params | time (s) |",
          "|---|---|---|---|---|---|---|---|"]
    for name, m in res["exp_c_e2"]["methods"].items():
        pr = f"{m['params']:,}" if "params" in m else "-"
        tr = f"{m['train_psnr']:.2f}" if "train_psnr" in m else "-"
        L.append(f"| {name} | {m['psnr_heart']:.2f} | {m['psnr']:.2f} | {m['ssim']:.3f} | "
                 f"{1e3*m['temporal_error_heart']:.2f} | {tr} | {pr} | {m['seconds']:.1f} |")

    # D
    L += ["", "## D. SIREN Weight-Matrix SVD Compression (models/patient051/field.pt)", ""]
    d_res = res["exp_d_weight_svd"]
    if "compression_sweep" in d_res:
        L += ["| setting | params | compression | PSNR heart (dB) | delta heart (dB) |",
              "|---|---|---|---|---|"]
        for row in d_res["compression_sweep"]:
            L.append(f"| {row['setting']} | {row['params']:,} | {row['param_compression']:.2f}x | "
                     f"{row['psnr_heart']:.2f} | {row['delta_heart_dB']:+.2f} |")
    else:
        L.append(str(d_res))

    md = "\n".join(L) + "\n"
    with open(os.path.join(out_dir, "matrix_benchmark.md"), "w", encoding="utf-8") as f:
        f.write(md)
    return md


def main():
    a = parse_args()
    a.patient = P.resolve_patient(a.patient)
    patient = P.patient_name(a.patient)
    out_dir = a.out or P.results_dir(a.patient, "matrix_upgrade")
    os.makedirs(out_dir, exist_ok=True)

    vol = load_acdc_patient(a.patient)
    H, W, D, T = vol.data.shape
    labels = S.load_labels(a.patient)
    heart3d = S.heart_mask(labels, (H, W, D))
    crop = S.heart_crop(heart3d, 12)
    norm = S.Normaliser.from_volume(vol, percentiles=(0.0, 99.5) if a.robust_norm else None)
    gt_full = S.block(vol, norm, crop)
    r0, r1, c0, c1 = crop

    print(f"=== Matrix Theory & INR Upgrade Benchmark on {patient} (crop={crop}) ===", flush=True)
    res = {}
    print("\n[Exp A] Intensity outlier audit across ACDC patients...", flush=True)
    res["exp_a_outliers"] = exp_a_outlier_audit()
    print(f"  audited {len(res['exp_a_outliers'])} patients", flush=True)

    print("\n[Exp B] Controlled Rician noise rejection...", flush=True)
    res["exp_b_denoising"] = exp_b_noise_rejection(gt_full, heart3d[r0:r1, c0:c1], seed=a.seed)
    for lvl, ms in res["exp_b_denoising"]["levels"].items():
        print(f"  {lvl}: noisy={ms['noisy_input']['psnr_heart']:.2f} -> "
              f"GD-shrink={ms['gavish_donoho_shrink']['psnr_heart']:.2f}, "
              f"MP-PCA={ms['mppca_shrink']['psnr_heart']:.2f}, "
              f"HOSVD={ms['hosvd_tucker_gd']['psnr_heart']:.2f} dB", flush=True)

    print("\n[Exp C] Hidden-frame E2 (stride=4)...", flush=True)
    res["exp_c_e2"] = exp_c_e2_benchmark(a, vol, norm, crop, heart3d, out_dir)

    print("\n[Exp D] Trained SIREN weight-matrix SVD compression...", flush=True)
    res["exp_d_weight_svd"] = exp_d_weight_svd(vol, norm, crop, heart3d, a.patient)

    with open(os.path.join(out_dir, "matrix_benchmark.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    md = write_markdown(out_dir, patient, res)
    print("\n" + md)
    print(f"Saved -> {out_dir}")


if __name__ == "__main__":
    main()
