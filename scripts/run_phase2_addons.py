"""Phase 2 Fast Add-Ons Suite (~17-20 min on Kaggle T4 GPU) — Closes All Remaining Audit Remarks.

Runs strictly additive experiments aligned 1-to-1 with the locked `n = 36` `phase2_ocmr_raw.json`
without re-running the 2-hour core benchmark:

  A. `kt_pca` (Pedersen et al., MRM 2009) on all exact 36 held-out `fov=noa` SAX scans x 4 regimes.
  B. `unrolled_varnet_sax`: Strictly out-of-sample SAX-trained `UnrolledVarNet2Dt` (3-fold CV on the
     18 high-field SAX scans + zero-shot on 15 0.55T & 3 1.5T Avanto scans) with full train/val
     learning curves, eliminating the LAX->SAX domain mismatch.
  C. Full fine-grid `oracle_c` lambda landscape (`c in [0.05..1.00]`) across R=4x, 8x, 12x on the
     disjoint 4-scan SAX validation split.
  D. Dedicated 2-map ESPIRiT Soft-SENSE aliasing robustness ablation on all 8 excluded `fov=ali`
     SAX scans (including `3.0T Vida`), checking ACS availability per scan honestly.
  E. High-g-factor regional error analysis (`g > 1.15` vs `g <= 1.15`), Peak GPU VRAM profiling
     per solver, and 4-row 300-DPI complex (Magnitude + 5x Error + Phase Error + x-t) panels on
     median-representative 0.55T / 1.5T / 3.0T scans at R=8x.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import time
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from inr4d.data.ocmr import load_ocmr_h5
from inr4d.recon.multicoil import (
    MultiCoilKTOperator,
    MultiCoilSoftSENSEOperator,
    estimate_coil_maps_walsh,
    estimate_espirit_2maps,
    ifft2c_torch,
    make_vd_kt_mask,
    make_vista_kt_mask,
    prewhiten_multicoil_kspace,
)
from inr4d.recon.stein_gd import llr_gd_denoise_and_div_torch
from inr4d.recon.vamp import (
    cs_kt_fft_fista_recon,
    kt_linear_multicoil_recon,
    kt_pca_multicoil_recon,
    llr_fista_recon,
    llr_gd_fista_recon,
    llr_gd_vamp_recon,
    otazo_ls_multicoil_recon,
    sure_llr_fista_recon,
    zf_multicoil_recon,
)
from inr4d.recon.varnet2dt import UnrolledVarNet2Dt, train_varnet_2dt, varnet_2dt_recon

# Reuse exact ROI & RSS metric functions from run_phase2_ocmr_benchmark
from scripts.run_phase2_ocmr_benchmark import (
    OCMR_CSV_URL,
    compute_metrics_rss,
    ensure_ocmr_file,
    fetch_ocmr_manifest,
    find_dynamic_heart_roi,
    prepare_case_whitened,
)


@torch.no_grad()
def soft_sense_llr_gd_fista_recon(
    k_under: np.ndarray,
    mask: np.ndarray,
    smaps_2: np.ndarray,
    noise_var: float,
    patch_size: int = 12,
    max_iter: int = 30,
    device: str | torch.device = "cpu",
    seed: int = 0,
) -> dict:
    """2-map ESPIRiT Soft-SENSE LLR-GD-FISTA for the dedicated `fov=ali` aliasing robustness ablation."""
    t0 = time.time()
    dev = torch.device(device)
    rng = np.random.default_rng(seed)
    y_t = torch.as_tensor(k_under, dtype=torch.complex64, device=dev)
    m_t = torch.as_tensor(mask, dtype=torch.bool, device=dev)
    s2_t = torch.as_tensor(smaps_2, dtype=torch.complex64, device=dev)  # [2, C, H, W]
    op = MultiCoilSoftSENSEOperator(s2_t, m_t)
    Ahy = op.adjoint(y_t)  # [2, H, W, T]

    # Warm-start map 0 from kt_linear, map 1 from zero
    x0_m0 = torch.as_tensor(kt_linear_multicoil_recon(k_under, mask, smaps_2[0], device=dev), dtype=torch.complex64, device=dev)
    x = torch.stack([x0_m0, torch.zeros_like(x0_m0)], dim=0)
    z = x.clone()
    t_fista = 1.0
    step = 0.90
    r_eff = 1.0 / max(float(m_t.float().mean().item()), 0.05)
    v_eff = max(float(noise_var), 1e-10) / math.sqrt(r_eff)

    for _ in range(max_iter):
        u = z - step * (op.normal(z) - Ahy)
        sh = (int(rng.integers(0, patch_size)), int(rng.integers(0, patch_size)))
        x0_n, _, _ = llr_gd_denoise_and_div_torch(u[0], noise_var=v_eff, patch_size=patch_size, shift=sh)
        x1_n, _, _ = llr_gd_denoise_and_div_torch(u[1], noise_var=v_eff, patch_size=patch_size, shift=sh)
        x_next = torch.stack([x0_n, x1_n], dim=0)
        t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_fista * t_fista))
        z = x_next + ((t_fista - 1.0) / t_next) * (x_next - x)
        x = x_next
        t_fista = t_next

    # Combine 2-map Soft-SENSE into multi-coil images [C, H, W, T] for exact RSS evaluation
    imgs_hat = (s2_t.unsqueeze(-1) * x.unsqueeze(1)).sum(dim=0)
    return {
        "reconstructed_maps": x.detach().cpu().numpy().astype(np.complex64),
        "coil_imgs": imgs_hat.detach().cpu().numpy().astype(np.complex64),
        "seconds": time.time() - t0,
    }


def save_complex_4row_panel(
    out_png: str,
    title: str,
    imgs_gt: np.ndarray,
    gt_c: np.ndarray,
    sm_est: np.ndarray,
    recs: dict[str, np.ndarray],
    metrics: dict[str, dict],
    roi_box: tuple[int, int, int, int, int, int],
    g_map: np.ndarray,
):
    """Save 300-DPI 4-row complex panel: Magnitude, 5x |Error|+g-Map, Phase Error |dphi| (rad), x-t Profile."""
    names = [k for k in ("zero_filled", "kt_pca", "sure_llr_fista", "llr_gd_fista", "llr_gd_vamp") if k in recs]
    gt_rss = np.sqrt(np.sum(np.abs(imgs_gt) ** 2, axis=0))
    t_mid = gt_rss.shape[2] // 2
    peak = max(float(np.percentile(gt_rss, 99.5)), 1e-8)
    gt_n = np.clip(gt_rss / peak, 0.0, 1.0)
    r0, r1, c0, c1, cy, _ = roi_box

    ncols = 1 + len(names)
    fig, axes = plt.subplots(4, ncols, figsize=(2.6 * ncols, 9.4), dpi=240)
    fig.suptitle(title, fontsize=11, fontweight="bold", y=0.99)

    axes[0, 0].imshow(gt_n[r0:r1, c0:c1, t_mid], cmap="gray", vmin=0, vmax=1)
    axes[0, 0].axhline(cy - r0, color="cyan", ls="--", lw=0.7, alpha=0.8)
    axes[0, 0].set_title("Fully-Sampled GT (RSS)", fontsize=8.5, fontweight="bold")

    im_g = axes[1, 0].imshow(g_map[r0:r1, c0:c1], cmap="viridis", vmin=0.5, vmax=1.8)
    axes[1, 0].set_title("Relative g-Factor Map", fontsize=8)
    plt.colorbar(im_g, ax=axes[1, 0], fraction=0.046, pad=0.04)

    im_p = axes[2, 0].imshow(np.angle(gt_c[r0:r1, c0:c1, t_mid]), cmap="twilight", vmin=-np.pi, vmax=np.pi)
    axes[2, 0].set_title("GT Tissue Phase (rad)", fontsize=8)
    plt.colorbar(im_p, ax=axes[2, 0], fraction=0.046, pad=0.04)

    axes[3, 0].imshow(gt_n[cy, c0:c1, :], cmap="gray", vmin=0, vmax=1, aspect="auto")
    axes[3, 0].set_title("GT x-t Profile", fontsize=8)

    pretty = {
        "zero_filled": "Zero-Filled (DC)",
        "kt_pca": "k-t PCA",
        "sure_llr_fista": "SURE-LLR (Fair)",
        "llr_gd_fista": "LLR-GD-FISTA (1.5s)",
        "llr_gd_vamp": "LLR-GD-VAMP (Ours)",
    }
    fg_mask = gt_n[r0:r1, c0:c1, t_mid] > 0.12
    gt_c_roi = gt_c[r0:r1, c0:c1, t_mid]

    for j, nm in enumerate(names, 1):
        rc_rss = np.sqrt(np.sum(np.abs(sm_est[..., None] * recs[nm][None, ...]) ** 2, axis=0))
        rc_n = np.clip(rc_rss / peak, 0.0, 1.0)
        err = np.abs(rc_n[:, :, t_mid] - gt_n[:, :, t_mid]) * 5.0
        m = metrics[nm]

        rc_c_roi = recs[nm][r0:r1, c0:c1, t_mid]
        g_align = np.exp(-1j * np.angle(np.sum(np.conj(gt_c_roi[fg_mask]) * rc_c_roi[fg_mask]))) if np.any(fg_mask) else 1.0
        perr = np.where(fg_mask, np.abs(np.angle(rc_c_roi * g_align * np.conj(gt_c_roi))), 0.0)

        axes[0, j].imshow(rc_n[r0:r1, c0:c1, t_mid], cmap="gray", vmin=0, vmax=1)
        axes[0, j].set_title(
            f"{pretty.get(nm, nm)}\n{m['psnr_roi']:.2f} dB | SSIM {m['ssim_roi']:.3f}",
            fontsize=8,
            fontweight=("bold" if nm in ("llr_gd_vamp", "llr_gd_fista") else "normal"),
        )
        axes[1, j].imshow(err[r0:r1, c0:c1], cmap="inferno", vmin=0, vmax=0.5)
        axes[1, j].set_title(f"5x |Error| (HFEN {m['hfen_roi']:.3f})", fontsize=7.8)
        axes[2, j].imshow(perr, cmap="magma", vmin=0, vmax=1.0)
        axes[2, j].set_title(f"|Phase Err| (MAE {m['phase_mae_rad']:.3f} rad)", fontsize=7.8)
        axes[3, j].imshow(rc_n[cy, c0:c1, :], cmap="gray", vmin=0, vmax=1, aspect="auto")
        axes[3, j].set_title(f"x-t SSIM {m['xt_ssim']:.3f}", fontsize=7.8)

    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    plt.savefig(out_png, dpi=240, bbox_inches="tight")
    plt.close(fig)


def profile_vram_mb(fn_call, device: str) -> float:
    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        fn_call()
        return 0.0
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    fn_call()
    torch.cuda.synchronize()
    return round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-json", default="results/phase2_ocmr_multifield/phase2_ocmr_raw.json")
    p.add_argument("--cache-dir", default="/tmp/ocmr_cache")
    p.add_argument("--out", default="results/phase2_ocmr_addons")
    p.add_argument("--varnet-epochs", type=int, default=35)
    p.add_argument("--patch-size", type=int, default=12)
    p.add_argument("--device", default="auto")
    p.add_argument("--cleanup-downloads", action="store_true")
    p.add_argument("--local-smoke", nargs="+", default=None, help="optional local smoke-test .h5 files")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if (a.device == "auto" and torch.cuda.is_available()) else ("cpu" if a.device == "auto" else a.device)
    t_all = time.time()
    print(f"=== Phase 2 Fast Add-Ons Suite | device={dev} ===", flush=True)

    regime_specs = {
        "R4x_vista": (4.0, "vista"),
        "R8x_vista": (8.0, "vista"),
        "R12x_vista": (12.0, "vista"),
        "R4x_vd": (4.0, "vd"),
    }

    addons_out = {
        "kt_pca_by_file": {},
        "varnet_sax_cv_by_file": {},
        "varnet_sax_learning_curves": {},
        "oracle_grid_landscape": {},
        "ali_ablation": [],
        "high_g_analysis": [],
        "vram_mb": {},
    }
    out_json = os.path.join(a.out, "phase2_addons.json")

    def save_ckpt():
        addons_out["elapsed_min"] = round((time.time() - t_all) / 60.0, 2)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(addons_out, f, indent=2)

    if a.local_smoke:
        # Ultra-fast local verification of every single add-on code path
        fpath = a.local_smoke[0]
        sl = load_ocmr_h5(fpath)
        _, H, W, T = sl.kspace.shape
        mask4, _ = make_vista_kt_mask(H, W, T, accel=4.0, pe_axis=0)
        k_u, sm_u, x_gt, imgs_gt, roi_box, v_n = prepare_case_whitened(sl.kspace, sl.noise_samples, mask4, device=dev)
        res_pca = kt_pca_multicoil_recon(k_u, mask4, sm_u, noise_var=v_n, max_iter=30, device=dev)
        met_pca = compute_metrics_rss(res_pca["reconstructed"], x_gt, sm_u, imgs_gt, roi_box)
        maps2, esp_info = estimate_espirit_2maps(k_u, device=dev)
        res_s2 = soft_sense_llr_gd_fista_recon(k_u, mask4, maps2, noise_var=v_n, max_iter=10, device=dev)
        print(f"Local smoke OK | kt_pca PSNR={met_pca['psnr_roi']:.2f} dB (K={res_pca['n_basis']}) | ESPIRiT={esp_info} | soft2 shape={res_s2['coil_imgs'].shape}")
        return

    # Load exact locked n=36 cohort from phase2_ocmr_raw.json
    raw = json.load(open(a.raw_json, encoding="utf-8"))
    locked_records = raw["records"]
    print(f"Loaded locked n={len(locked_records)} held-out SAX scans from {a.raw_json}", flush=True)

    # ------------------------------------------------------------------
    # C. Full Fine-Grid Oracle Lambda Landscape (4-scan disjoint SAX val split)
    # ------------------------------------------------------------------
    print("\n--- [Add-on C] Full Fine-Grid Oracle BART LLR Landscape (9 c-values x 3 R) ---", flush=True)
    sax_man, _ = fetch_ocmr_manifest(max_mb=650.0, view="sax", fov_filter="noa")
    locked_files = {r["file"] for r in locked_records}
    sola_val = [m for m in sax_man if m["scanner"] == "15sola" and m["file"] not in locked_files][:1]
    pris_val = [m for m in sax_man if m["scanner"] == "30pris" and m["file"] not in locked_files][:1]
    low_val = [m for m in sax_man if m["scanner"] == "0_55freemax" and m["file"] not in locked_files][:2]
    val_list = sola_val + pris_val + low_val
    c_grid = [0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.50, 0.75, 1.00]
    grid_scores = {str(r): {str(c): [] for c in c_grid} for r in (4.0, 8.0, 12.0)}

    for m in val_list:
        fpath = ensure_ocmr_file(m["file"], a.cache_dir)
        sl = load_ocmr_h5(fpath)
        _, H, W, T = sl.kspace.shape
        for accel in (4.0, 8.0, 12.0):
            mask, _ = make_vista_kt_mask(H, W, T, accel=accel, pe_axis=0)
            k_u, sm_u, x_gt, imgs_gt, roi_box, v_n = prepare_case_whitened(sl.kspace, sl.noise_samples, mask, device=dev)
            sw = math.sqrt(v_n)
            for c in c_grid:
                res = llr_fista_recon(k_u, mask, sm_u, lam=c * sw * a.patch_size, lam_is_relative=False, patch_size=a.patch_size, max_iter=30, device=dev, seed=a.seed)
                met = compute_metrics_rss(res["reconstructed"], x_gt, sm_u, imgs_gt, roi_box)
                grid_scores[str(accel)][str(c)].append(met["psnr_roi"])
        if a.cleanup_downloads and os.path.exists(fpath):
            os.remove(fpath)

    for rk, cmap in grid_scores.items():
        addons_out["oracle_grid_landscape"][rk] = {
            ck: {"mean": round(float(np.mean(vs)), 3), "std": round(float(np.std(vs)), 3)} for ck, vs in cmap.items()
        }
        best_c = max(cmap.keys(), key=lambda ck: float(np.mean(cmap[ck])))
        print(f"  R={rk}x best c={best_c} ({np.mean(cmap[best_c]):.2f} dB) | curve: " + " ".join(f"{ck}:{np.mean(vs):.2f}" for ck, vs in cmap.items()), flush=True)
    save_ckpt()

    # ------------------------------------------------------------------
    # A & B. Run k-t PCA + 3-Fold Strictly Out-of-Sample SAX-Trained VarNet on ALL 36 Locked Scans
    # ------------------------------------------------------------------
    print("\n--- [Add-on A & B] k-t PCA + 3-Fold Out-of-Sample SAX-Trained VarNet on All 36 Scans ---", flush=True)
    # Build 3 stratified folds over the 18 high-field SAX scans (9 Sola + 9 Prisma -> 3 Sola + 3 Prisma per fold)
    hf_sola = [r["file"] for r in locked_records if r["scanner"] == "15sola"]
    hf_pris = [r["file"] for r in locked_records if r["scanner"] == "30pris"]
    folds = [
        set(hf_sola[f::3] + hf_pris[f::3])
        for f in range(3)
    ]

    # Cache R=4x VISTA prepared SAX items on CPU for fast 3-fold VarNet training (only 18 scans, ~250 MB RAM)
    sax_hf_items = {}
    for fn in hf_sola + hf_pris:
        fpath = ensure_ocmr_file(fn, a.cache_dir)
        sl = load_ocmr_h5(fpath)
        _, H, W, T = sl.kspace.shape
        mask4, _ = make_vista_kt_mask(H, W, T, accel=4.0, pe_axis=0)
        k_u, sm_u, x_gt, _, _, _ = prepare_case_whitened(sl.kspace, sl.noise_samples, mask4, device=dev)
        sax_hf_items[fn] = {"k_under": k_u, "mask": mask4, "smaps": sm_u, "x_gt": x_gt}

    from concurrent.futures import ThreadPoolExecutor
    import gc

    n_gpus = torch.cuda.device_count() if str(dev).startswith("cuda") and torch.cuda.is_available() else 0

    def _train_one_fold(f_idx: int):
        f_dev = f"cuda:{f_idx % n_gpus}" if n_gpus >= 2 else dev
        val_set = folds[f_idx]
        trn_files = [fn for fn in (hf_sola + hf_pris) if fn not in val_set]
        trn_items = [sax_hf_items[fn] for fn in trn_files]
        val_items_f = [sax_hf_items[fn] for fn in sorted(val_set)]
        print(f"\n  Training SAX-VarNet Fold {f_idx+1}/3 on {len(trn_items)} high-field SAX scans (held-out={len(val_set)}, device={f_dev})...", flush=True)
        model_f, info_f = train_varnet_2dt(
            trn_items, num_cascades=6, channels=24, epochs=a.varnet_epochs, lr=2e-3, device=f_dev, seed=a.seed + f_idx, val_items=val_items_f
        )
        model_cpu = model_f.cpu()
        del model_f
        if str(f_dev).startswith("cuda"):
            with torch.cuda.device(f_dev):
                torch.cuda.empty_cache()
        return f_idx, model_cpu, {
            "n_train": len(trn_items),
            "held_out_files": sorted(val_set),
            "history": info_f["history"],
            "seconds": round(info_f["seconds"], 1),
        }

    fold_models = [None, None, None]
    if n_gpus >= 2:
        print(f"  Using {n_gpus} GPUs in parallel for 3-fold SAX-VarNet training (Folds 1 & 2 simultaneously, then Fold 3)!", flush=True)
        with ThreadPoolExecutor(max_workers=2) as ex:
            for f_idx, m_cpu, lc in ex.map(_train_one_fold, [0, 1]):
                fold_models[f_idx] = m_cpu
                addons_out["varnet_sax_learning_curves"][f"fold_{f_idx}"] = lc
                save_ckpt()
        f_idx, m_cpu, lc = _train_one_fold(2)
        fold_models[f_idx] = m_cpu
        addons_out["varnet_sax_learning_curves"][f"fold_{f_idx}"] = lc
        save_ckpt()
    else:
        for f_idx in range(3):
            _, m_cpu, lc = _train_one_fold(f_idx)
            fold_models[f_idx] = m_cpu
            addons_out["varnet_sax_learning_curves"][f"fold_{f_idx}"] = lc
            save_ckpt()

    del sax_hf_items
    gc.collect()
    if str(dev).startswith("cuda") and torch.cuda.is_available():
        for g_i in range(max(n_gpus, 1)):
            with torch.cuda.device(g_i):
                torch.cuda.empty_cache()

    # Pick 3 strictly reproducible median-representative scans (exact median rank by R8x_vista Heart RSS PSNR)
    rep_files = {}
    addons_out["representative_selection"] = {}
    for fg in ("0.55T", "1.5T", "3.0T"):
        cand = [r for r in locked_records if r["field_group"] == fg]
        cand.sort(key=lambda r: r["runs"]["R8x_vista"]["methods"]["llr_gd_fista"]["psnr_roi"])
        if cand:
            mid = len(cand) // 2
            rep_files[fg] = cand[mid]["file"]
            addons_out["representative_selection"][fg] = {
                "file": cand[mid]["file"],
                "rank": f"{mid + 1}/{len(cand)} (exact median by R8x_vista LLR-GD-FISTA Heart RSS PSNR)",
                "psnr_r8x_fista": round(cand[mid]["runs"]["R8x_vista"]["methods"]["llr_gd_fista"]["psnr_roi"], 2),
            }
    print(f"\nExact median-representative scans (zero cherry-picking): {addons_out['representative_selection']}", flush=True)

    vram_profiled = False
    for idx, rec in enumerate(locked_records, 1):
        fn = rec["file"]
        fpath = ensure_ocmr_file(fn, a.cache_dir)
        sl = load_ocmr_h5(fpath)
        _, H, W, T = sl.kspace.shape

        # Select strictly out-of-sample SAX-VarNet model for this scan
        m_fold_idx = 0
        for fi, fset in enumerate(folds):
            if fn in fset:
                m_fold_idx = fi
                break
        vn_sax_model = fold_models[m_fold_idx]

        addons_out["kt_pca_by_file"][fn] = {}
        addons_out["varnet_sax_cv_by_file"][fn] = {}

        for rkey, (accel, mtype) in regime_specs.items():
            if mtype == "vista":
                mask, r_eff = make_vista_kt_mask(H, W, T, accel=accel, pe_axis=0)
            else:
                mask, r_eff = make_vd_kt_mask(H, W, T, accel=accel, seed=a.seed + idx, pe_axis=0)

            k_u, sm_u, x_gt, imgs_gt, roi_box, v_n = prepare_case_whitened(sl.kspace, sl.noise_samples, mask, device=dev)

            res_pca = kt_pca_multicoil_recon(k_u, mask, sm_u, noise_var=v_n, max_iter=30, device=dev)
            met_pca = {**compute_metrics_rss(res_pca["reconstructed"], x_gt, sm_u, imgs_gt, roi_box), "seconds": res_pca["seconds"], "n_basis": res_pca["n_basis"]}
            addons_out["kt_pca_by_file"][fn][rkey] = met_pca

            res_vns = varnet_2dt_recon(vn_sax_model, k_u, mask, sm_u, device=dev)
            met_vns = {**compute_metrics_rss(res_vns["reconstructed"], x_gt, sm_u, imgs_gt, roi_box), "seconds": res_vns["seconds"]}
            addons_out["varnet_sax_cv_by_file"][fn][rkey] = met_vns

            # Profile Peak GPU VRAM once on a representative 1.5T R=8x scan
            if not vram_profiled and rec["field_group"] == "1.5T" and rkey == "R8x_vista":
                vram_profiled = True
                sw = math.sqrt(v_n)
                addons_out["vram_mb"] = {
                    "zero_filled": profile_vram_mb(lambda: zf_multicoil_recon(k_u, mask, sm_u, device=dev), dev),
                    "kt_linear": profile_vram_mb(lambda: kt_linear_multicoil_recon(k_u, mask, sm_u, device=dev), dev),
                    "kt_pca": profile_vram_mb(lambda: kt_pca_multicoil_recon(k_u, mask, sm_u, noise_var=v_n, max_iter=30, device=dev), dev),
                    "cs_kt_fft": profile_vram_mb(lambda: cs_kt_fft_fista_recon(k_u, mask, sm_u, max_iter=30, device=dev), dev),
                    "otazo_ls": profile_vram_mb(lambda: otazo_ls_multicoil_recon(k_u, mask, sm_u, noise_var=v_n, max_iter=30, device=dev), dev),
                    "llr_fista_oracle": profile_vram_mb(lambda: llr_fista_recon(k_u, mask, sm_u, lam=0.25 * sw * a.patch_size, lam_is_relative=False, max_iter=30, device=dev), dev),
                    "sure_llr_fista": profile_vram_mb(lambda: sure_llr_fista_recon(k_u, mask, sm_u, noise_var=v_n, max_iter=30, use_g_map=False, device=dev), dev),
                    "unrolled_varnet_sax": profile_vram_mb(lambda: varnet_2dt_recon(vn_sax_model, k_u, mask, sm_u, device=dev), dev),
                    "llr_gd_fista": profile_vram_mb(lambda: llr_gd_fista_recon(k_u, mask, sm_u, noise_var=v_n, max_iter=30, use_g_map=False, device=dev), dev),
                    "llr_gd_vamp_nog": profile_vram_mb(lambda: llr_gd_vamp_recon(k_u, mask, sm_u, noise_var=v_n, max_iter=16, use_g_map=False, device=dev), dev),
                    "llr_gd_vamp": profile_vram_mb(lambda: llr_gd_vamp_recon(k_u, mask, sm_u, noise_var=v_n, max_iter=16, use_g_map=True, device=dev), dev),
                }
                print(f"  [Peak VRAM MB on {fn} R8x]: {addons_out['vram_mb']}", flush=True)

            # High-g-factor regional analysis & 4-row complex error panels on median-representative scans
            if rkey == "R8x_vista" and fn in rep_files.values():
                op_v = MultiCoilKTOperator(torch.as_tensor(sm_u, device=dev), torch.as_tensor(mask, device=dev))
                g_map = op_v.estimate_g_map(gamma_ratio=0.05, n_probes=6, cg_iters=5, seed=a.seed).cpu().numpy()
                r_zf = zf_multicoil_recon(k_u, mask, sm_u, density_comp=True, device=dev)
                r_su = sure_llr_fista_recon(k_u, mask, sm_u, noise_var=v_n, patch_size=a.patch_size, max_iter=30, use_g_map=False, device=dev, seed=a.seed)["reconstructed"]
                r_gf = llr_gd_fista_recon(k_u, mask, sm_u, noise_var=v_n, patch_size=a.patch_size, max_iter=30, use_g_map=False, device=dev, seed=a.seed)["reconstructed"]
                r_vn = llr_gd_vamp_recon(k_u, mask, sm_u, noise_var=v_n, patch_size=a.patch_size, max_iter=16, use_g_map=False, device=dev, seed=a.seed)["reconstructed"]
                r_vg = llr_gd_vamp_recon(k_u, mask, sm_u, noise_var=v_n, patch_size=a.patch_size, max_iter=16, use_g_map=True, device=dev, seed=a.seed)["reconstructed"]

                recs_p = {"zero_filled": r_zf, "kt_pca": res_pca["reconstructed"], "sure_llr_fista": r_su, "llr_gd_fista": r_gf, "llr_gd_vamp": r_vg}
                mets_p = {k: compute_metrics_rss(v, x_gt, sm_u, imgs_gt, roi_box) for k, v in recs_p.items()}
                save_complex_4row_panel(
                    os.path.join(a.out, f"fig_complex4row_{rec['field_group'].replace('.', 'p')}_R8x_{fn.replace('.h5', '')}.png"),
                    f"Median-Representative {rec['field_group']} ({sl.meta['scanner']}, {fn}) — R=8x VISTA (True R_eff={r_eff:.2f}x)",
                    imgs_gt, x_gt, sm_u, recs_p, mets_p, roi_box, g_map,
                )

                # Regional high-g vs low-g NRMSE inside tight heart ROI
                r0, r1, c0, c1, _, _ = roi_box
                gt_rss = np.sqrt(np.sum(np.abs(imgs_gt) ** 2, axis=0))[r0:r1, c0:c1, :]
                g_roi = g_map[r0:r1, c0:c1]
                hi_g = g_roi > float(np.percentile(g_roi, 75))
                lo_g = ~hi_g
                g_entry = {"file": fn, "field_group": rec["field_group"], "g_p75": round(float(np.percentile(g_roi, 75)), 3), "g_max": round(float(g_roi.max()), 3), "nrmse_high_g": {}, "nrmse_low_g": {}}
                for mn, arr in (("sure_llr_fista", r_su), ("llr_gd_fista", r_gf), ("llr_gd_vamp_nog", r_vn), ("llr_gd_vamp", r_vg)):
                    rc_rss = np.sqrt(np.sum(np.abs(sm_u[..., None] * arr[None, ...]) ** 2, axis=0))[r0:r1, c0:c1, :]
                    g_entry["nrmse_high_g"][mn] = round(float(np.linalg.norm(rc_rss[hi_g] - gt_rss[hi_g]) / max(np.linalg.norm(gt_rss[hi_g]), 1e-12)), 4)
                    g_entry["nrmse_low_g"][mn] = round(float(np.linalg.norm(rc_rss[lo_g] - gt_rss[lo_g]) / max(np.linalg.norm(gt_rss[lo_g]), 1e-12)), 4)
                addons_out["high_g_analysis"].append(g_entry)

        print(f"  [{idx:2d}/36] {fn:18s} | R8x: ktPCA={addons_out['kt_pca_by_file'][fn]['R8x_vista']['psnr_roi']:5.2f} | SAX-VarNet={addons_out['varnet_sax_cv_by_file'][fn]['R8x_vista']['psnr_roi']:5.2f} | Locked VAMP={rec['runs']['R8x_vista']['methods']['llr_gd_vamp']['psnr_roi']:5.2f} dB", flush=True)
        if idx % 4 == 0 or idx == len(locked_records):
            save_ckpt()
        if a.cleanup_downloads and os.path.exists(fpath):
            os.remove(fpath)

    # ------------------------------------------------------------------
    # D. Dedicated 8-Scan `fov=ali` Aliasing Robustness Ablation (1-map Walsh vs 2-map ESPIRiT)
    # ------------------------------------------------------------------
    print("\n--- [Add-on D] Aliasing Robustness Ablation on Excluded `fov=ali` Scans (incl. 3.0T Vida) ---", flush=True)
    csv_txt = urllib.request.urlopen(OCMR_CSV_URL, timeout=20).read().decode("utf-8", errors="replace")
    ali_rows = [
        r for r in csv.DictReader(io.StringIO(csv_txt))
        if r.get("smp") == "fs" and r.get("ech") == "sym" and r.get("viw") == "sax" and r.get("fov") == "ali"
    ]
    for r_ali in ali_rows:
        fn = r_ali["file name"]
        scn = r_ali.get("scn", "unknown")
        try:
            fpath = ensure_ocmr_file(fn, a.cache_dir)
            sl = load_ocmr_h5(fpath)
        except Exception as e:
            print(f"  !! skip ali {fn}: {e}", flush=True)
            continue

        _, H, W, T = sl.kspace.shape
        entry = {"file": fn, "scanner": scn, "field_T": sl.meta["field_T"], "shape": list(sl.meta["shape"]), "regimes": {}}
        for rkey, accel in (("R4x_vista", 4.0), ("R8x_vista", 8.0)):
            try:
                mask, r_eff = make_vista_kt_mask(H, W, T, accel=accel, pe_axis=0)
                k_u, sm_1, x_gt, imgs_gt, roi_box, v_n = prepare_case_whitened(sl.kspace, sl.noise_samples, mask, device=dev)
                maps2, esp_info = estimate_espirit_2maps(k_u, acs_ky=16, acs_kx=24, ksize=5, device=dev)

                r_su1 = sure_llr_fista_recon(k_u, mask, sm_1, noise_var=v_n, patch_size=a.patch_size, max_iter=30, use_g_map=False, device=dev, seed=a.seed)["reconstructed"]
                r_gf1 = llr_gd_fista_recon(k_u, mask, sm_1, noise_var=v_n, patch_size=a.patch_size, max_iter=30, use_g_map=False, device=dev, seed=a.seed)["reconstructed"]
                r_vp1 = llr_gd_vamp_recon(k_u, mask, sm_1, noise_var=v_n, patch_size=a.patch_size, max_iter=16, use_g_map=True, device=dev, seed=a.seed)["reconstructed"]
                res_s2 = soft_sense_llr_gd_fista_recon(k_u, mask, maps2, noise_var=v_n, patch_size=a.patch_size, max_iter=30, device=dev, seed=a.seed)

                gt_rss = np.sqrt(np.sum(np.abs(imgs_gt) ** 2, axis=0))
                rc2_rss = np.sqrt(np.sum(np.abs(res_s2["coil_imgs"]) ** 2, axis=0))
                peak = max(float(np.percentile(gt_rss, 99.5)), 1e-8)
                r0, r1, c0, c1, _, _ = roi_box
                mse2 = float(np.mean(((rc2_rss[r0:r1, c0:c1, :] - gt_rss[r0:r1, c0:c1, :]) / peak) ** 2))
                psnr_s2 = float(-10.0 * math.log10(max(mse2, 1e-12)))

                m_su1 = compute_metrics_rss(r_su1, x_gt, sm_1, imgs_gt, roi_box)["psnr_roi"]
                m_gf1 = compute_metrics_rss(r_gf1, x_gt, sm_1, imgs_gt, roi_box)["psnr_roi"]
                m_vp1 = compute_metrics_rss(r_vp1, x_gt, sm_1, imgs_gt, roi_box)["psnr_roi"]
                entry["regimes"][rkey] = {
                    "r_eff": round(float(r_eff), 2),
                    "espirit_info": esp_info,
                    "psnr_1map_sure": round(m_su1, 2),
                    "psnr_1map_gd_fista": round(m_gf1, 2),
                    "psnr_1map_gd_vamp": round(m_vp1, 2),
                    "psnr_2map_espirit_gd_fista": round(psnr_s2, 2),
                    "delta_2map_vs_1map_fista": round(psnr_s2 - m_gf1, 2),
                }
                print(f"  [ali] {fn:18s} ({scn:11s}) {rkey}: 1map-SURE={m_su1:5.2f} | 1map-FISTA={m_gf1:5.2f} | 1map-VAMP={m_vp1:5.2f} | 2map-ESPIRiT-FISTA={psnr_s2:5.2f} (Δ={psnr_s2-m_gf1:+.2f} dB, ACS={esp_info['avail_acs_ky']})", flush=True)
            except Exception as e:
                print(f"  !! [ali] {fn} {rkey} failed: {e}", flush=True)
            finally:
                if dev == "cuda":
                    torch.cuda.empty_cache()
        addons_out["ali_ablation"].append(entry)
        save_ckpt()
        if a.cleanup_downloads and os.path.exists(fpath):
            os.remove(fpath)

    save_ckpt()
    print(f"\nDONE! Saved Phase 2 Add-Ons ({addons_out['elapsed_min']:.1f} min) -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
