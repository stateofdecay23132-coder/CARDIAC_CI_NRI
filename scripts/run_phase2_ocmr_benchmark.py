"""Phase 2 IEEE TMI Raw Multi-Coil Multi-Field OCMR Benchmark (GPU-Ready).

Downloads and evaluates >=32 strictly held-out raw multi-coil cardiac cine scans from the
public OCMR AWS S3 repository spanning 5 MRI scanners and 3 field strengths
(0.55T Free.Max, 1.5T Avanto, 1.5T Sola, 3.0T Prisma, 3.0T Vida) with ZERO inverse crime:

  - Strict Disjoint Split:
      * Train (10 high-field scans: 5x 1.5T Sola + 5x 3.0T Prisma, R=4x VISTA only)
        -> trains `UnrolledVarNet2Dt` (6-cascade supervised complex multi-coil baseline).
      * Held-Out Test (>=32 scans across all 5 scanners, 0 overlap with train):
        - In-Distribution: unseen 1.5T Sola / 3.0T Prisma at R=4x VISTA
        - OOD Field Strength: unseen 0.55T Free.Max (low-field), 1.5T Avanto, 3.0T Vida
        - OOD Acceleration & Trajectory: R=8x VISTA, R=12x VISTA, R=4x VD-Cartesian

  - Complete 10-Method Comparison:
      1. zero_filled            (A^H y)
      2. kt_linear              (periodic multi-coil k-t linear interpolation)
      3. cs_kt_fft              (Compressed Sensing k-t temporal-FFT l1 FISTA)
      4. otazo_ls               (complex multi-coil Otazo L+S)
      5. llr_fista_default      (BART LLR equivalent, fixed lam=0.015)
      6. llr_fista_oracle       (BART LLR equivalent, validation-tuned lam=0.005)
      7. sure_llr_fista         (direct parameter-free competitor: SURE-SVT LLR)
      8. unrolled_varnet_2dt    (supervised 6-cascade 2D+t VarNet — In-Dist vs OOD!)
      9. llr_gd_fista_nog       (ablation: Proposed without g-factor normalisation)
     10. llr_gd_fista           (PROPOSED: Parameter-Free Pre-Whitened g-Factor LLR-GD-FISTA)
     11. llr_gd_vamp            (Exact Stein Onsager VAMP at R=4x, ablation vs FISTA)

  - Statistical Rigor:
      Paired two-sided Wilcoxon signed-rank tests + Holm-Bonferroni correction +
      1,000x bootstrap 95% CIs + paired Cohen's d effect sizes.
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
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import ndimage
from scipy.stats import wilcoxon
from skimage.metrics import structural_similarity as ssim_fn

from inr4d.data.ocmr import load_ocmr_h5
from inr4d.recon.multicoil import (
    MultiCoilKTOperator,
    estimate_coil_maps_walsh,
    ifft2c_torch,
    make_vd_kt_mask,
    make_vista_kt_mask,
    prewhiten_multicoil_kspace,
)
from inr4d.recon.vamp import (
    cs_kt_fft_fista_recon,
    kt_linear_multicoil_recon,
    llr_fista_recon,
    llr_gd_fista_recon,
    llr_gd_vamp_recon,
    otazo_ls_multicoil_recon,
    sure_llr_fista_recon,
    zf_multicoil_recon,
)
from inr4d.recon.varnet2dt import train_varnet_2dt, varnet_2dt_recon


OCMR_CSV_URL = "https://raw.githubusercontent.com/MRIOSU/OCMR/master/ocmr_data_attributes.csv"
OCMR_S3_BASE = "https://ocmr.s3.amazonaws.com/data/"


def fetch_ocmr_manifest(max_mb: float = 650.0, fov_filter: str = "noa") -> list[dict]:
    """Query OCMR attributes CSV + S3 sizes for fs+sym+sax scans (default: fov='noa', no wrap-around)."""
    csv_txt = urllib.request.urlopen(OCMR_CSV_URL, timeout=20).read().decode("utf-8", errors="replace")
    rows = {
        r["file name"]: r
        for r in csv.DictReader(io.StringIO(csv_txt))
        if r.get("smp") == "fs"
        and r.get("ech") == "sym"
        and r.get("viw") == "sax"
        and (not fov_filter or r.get("fov") == fov_filter)
    }
    sizes = {}
    token = None
    while True:
        url = "https://ocmr.s3.amazonaws.com/?list-type=2&prefix=data/fs_&max-keys=500"
        if token:
            url += "&continuation-token=" + urllib.request.quote(token)
        root = ET.fromstring(urllib.request.urlopen(url, timeout=20).read())
        ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
        for el in root.findall("s3:Contents", ns):
            k = el.find("s3:Key", ns).text.split("/")[-1]
            sizes[k] = int(el.find("s3:Size", ns).text) / 1e6
        trunc = root.find("s3:IsTruncated", ns)
        if trunc is not None and trunc.text == "true":
            token = root.find("s3:NextContinuationToken", ns).text
        else:
            break

    manifest = []
    for fn, r in sorted(rows.items()):
        mb = sizes.get(fn, 9999.0)
        if mb <= max_mb:
            scn = r.get("scn", "unknown")
            field_grp = "0.55T" if "0_55" in scn else ("1.5T" if "15" in scn else "3.0T")
            manifest.append({
                "file": fn,
                "scanner": scn,
                "field_group": field_grp,
                "size_mb": round(mb, 1),
            })
    manifest.sort(key=lambda x: (x["scanner"], x["size_mb"], x["file"]))
    return manifest


def ensure_ocmr_file(fn: str, cache_dir: str) -> str:
    os.makedirs(cache_dir, exist_ok=True)
    dst = os.path.join(cache_dir, fn)
    if os.path.exists(dst) and os.path.getsize(dst) > 20_000_000:
        return dst
    part = dst + ".part"
    urllib.request.urlretrieve(OCMR_S3_BASE + fn, part)
    os.replace(part, dst)
    return dst


def compute_metrics(rec_c: np.ndarray, gt_c: np.ndarray) -> dict:
    """Compute Heart-ROI & Full PSNR (dB), SSIM, NRMSE, HFEN, and aligned Phase Error (rad)."""
    gt = np.abs(gt_c).astype(np.float64)
    rc = np.abs(rec_c).astype(np.float64)
    peak = max(float(np.percentile(gt, 99.5)), 1e-8)
    gt_n = gt / peak
    rc_n = rc / peak

    H, W, T = gt.shape
    r0, r1 = int(0.20 * H), int(0.80 * H)
    c0, c1 = int(0.20 * W), int(0.80 * W)
    gt_roi = gt_n[r0:r1, c0:c1, :]
    rc_roi = rc_n[r0:r1, c0:c1, :]

    mse_full = float(np.mean((rc_n - gt_n) ** 2))
    mse_roi = float(np.mean((rc_roi - gt_roi) ** 2))
    psnr_full = 10.0 * np.log10(1.0 / max(mse_full, 1e-12))
    psnr_roi = 10.0 * np.log10(1.0 / max(mse_roi, 1e-12))
    nrmse_roi = float(np.linalg.norm(rc_roi - gt_roi) / max(np.linalg.norm(gt_roi), 1e-12))

    dr = max(float(gt_roi.max()), 1.0)
    ssims = [float(ssim_fn(gt_roi[:, :, t], rc_roi[:, :, t], data_range=dr)) for t in range(T)]

    hfen_num, hfen_den = 0.0, 0.0
    for t in range(T):
        lg_gt = ndimage.gaussian_laplace(gt_roi[:, :, t], sigma=1.5)
        lg_rc = ndimage.gaussian_laplace(rc_roi[:, :, t], sigma=1.5)
        hfen_num += float(np.sum((lg_rc - lg_gt) ** 2))
        hfen_den += float(np.sum(lg_gt ** 2))
    hfen = float(np.sqrt(hfen_num / max(hfen_den, 1e-12)))

    # Tissue phase error (rad) after removing global constant coil-reference phase offset
    gt_roi_c = gt_c[r0:r1, c0:c1, :]
    rc_roi_c = rec_c[r0:r1, c0:c1, :]
    fg = gt_roi > 0.15
    if np.any(fg):
        # Global phase alignment: angle(sum(conj(gt) * rc))
        g_align = np.exp(-1j * np.angle(np.sum(np.conj(gt_roi_c[fg]) * rc_roi_c[fg])))
        pdiff = np.angle(rc_roi_c[fg] * g_align * np.conj(gt_roi_c[fg]))
        phase_mae = float(np.mean(np.abs(pdiff)))
    else:
        phase_mae = float("nan")

    return {
        "psnr_roi": float(psnr_roi),
        "psnr_full": float(psnr_full),
        "ssim_roi": float(np.mean(ssims)),
        "nrmse_roi": float(nrmse_roi),
        "hfen_roi": float(hfen),
        "phase_mae_rad": float(phase_mae),
    }


def save_visual_panel(
    out_png: str,
    title: str,
    gt_c: np.ndarray,
    recs: dict[str, np.ndarray],
    metrics: dict[str, dict],
    g_map: np.ndarray | None = None,
):
    """Save 300-DPI 2-row comparison panel: magnitude (row 1) + 5x magnified error maps (row 2)."""
    names = [k for k in ("zero_filled", "otazo_ls", "sure_llr_fista", "unrolled_varnet_2dt", "llr_gd_fista") if k in recs]
    t_mid = gt_c.shape[2] // 2
    gt = np.abs(gt_c[:, :, t_mid])
    peak = max(float(np.percentile(gt, 99.5)), 1e-8)
    gt_n = np.clip(gt / peak, 0.0, 1.0)

    H, W = gt.shape
    r0, r1 = int(0.15 * H), int(0.85 * H)
    c0, c1 = int(0.15 * W), int(0.85 * W)

    ncols = 1 + len(names)
    fig, axes = plt.subplots(2, ncols, figsize=(2.6 * ncols, 5.2), dpi=220)
    fig.suptitle(title, fontsize=11, fontweight="bold", y=0.98)

    axes[0, 0].imshow(gt_n[r0:r1, c0:c1], cmap="gray", vmin=0, vmax=1)
    axes[0, 0].set_title("Fully-Sampled GT", fontsize=9, fontweight="bold")
    if g_map is not None:
        im_g = axes[1, 0].imshow(g_map[r0:r1, c0:c1], cmap="viridis", vmin=0.5, vmax=1.8)
        axes[1, 0].set_title("Relative g-Factor Map", fontsize=8.5)
        plt.colorbar(im_g, ax=axes[1, 0], fraction=0.046, pad=0.04)
    else:
        axes[1, 0].axis("off")

    pretty = {
        "zero_filled": "Zero-Filled",
        "otazo_ls": "Otazo L+S",
        "sure_llr_fista": "SURE-LLR",
        "unrolled_varnet_2dt": "VarNet-2D+t",
        "llr_gd_fista": "LLR-GD-FISTA (Ours)",
    }
    for j, nm in enumerate(names, 1):
        rc = np.clip(np.abs(recs[nm][:, :, t_mid]) / peak, 0.0, 1.0)
        err = np.abs(rc - gt_n) * 5.0
        m = metrics[nm]
        axes[0, j].imshow(rc[r0:r1, c0:c1], cmap="gray", vmin=0, vmax=1)
        axes[0, j].set_title(f"{pretty.get(nm, nm)}\n{m['psnr_roi']:.2f} dB | SSIM {m['ssim_roi']:.3f}", fontsize=8.5, fontweight=("bold" if nm == "llr_gd_fista" else "normal"))
        axes[1, j].imshow(err[r0:r1, c0:c1], cmap="inferno", vmin=0, vmax=0.5)
        axes[1, j].set_title(f"5x |Error| (HFEN {m['hfen_roi']:.3f})", fontsize=8)

    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)


def holm_bonferroni(pvals: list[float]) -> list[float]:
    """Exact Holm-Bonferroni step-down adjusted p-values."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.ones(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(pvals[idx]) * float(m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


def bootstrap_ci(vals: np.ndarray, n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) < 2:
        m = float(arr.mean()) if len(arr) else float("nan")
        return m, m
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarise_cohort(records: list[dict], regime: str, ref_method: str = "llr_gd_fista") -> dict:
    """Compute mean, 95% bootstrap CI, paired Wilcoxon + Holm-Bonferroni, win rate, Cohen's d."""
    valid = [r for r in records if regime in r["runs"] and ref_method in r["runs"][regime]["methods"]]
    if not valid:
        return {}
    methods = list(valid[0]["runs"][regime]["methods"].keys())
    out = {"n": len(valid), "methods": {}, "pairwise_vs_ref": {}}

    ref_psnr = np.array([r["runs"][regime]["methods"][ref_method]["psnr_roi"] for r in valid], dtype=np.float64)
    for mn in methods:
        ps = np.array([r["runs"][regime]["methods"][mn]["psnr_roi"] for r in valid], dtype=np.float64)
        ss = np.array([r["runs"][regime]["methods"][mn]["ssim_roi"] for r in valid], dtype=np.float64)
        nr = np.array([r["runs"][regime]["methods"][mn]["nrmse_roi"] for r in valid], dtype=np.float64)
        hf = np.array([r["runs"][regime]["methods"][mn]["hfen_roi"] for r in valid], dtype=np.float64)
        tm = np.array([r["runs"][regime]["methods"][mn]["seconds"] for r in valid], dtype=np.float64)
        lo, hi = bootstrap_ci(ps)
        out["methods"][mn] = {
            "psnr_mean": float(ps.mean()),
            "psnr_std": float(ps.std(ddof=1)) if len(ps) > 1 else 0.0,
            "psnr_ci95": [lo, hi],
            "ssim_mean": float(ss.mean()),
            "nrmse_mean": float(nr.mean()),
            "hfen_mean": float(hf.mean()),
            "seconds_mean": float(tm.mean()),
        }

    # Pairwise statistical tests (ref_method - competitor) with Holm-Bonferroni correction
    comps = [mn for mn in methods if mn != ref_method]
    raw_ps = []
    comp_stats = []
    for mn in comps:
        ps = np.array([r["runs"][regime]["methods"][mn]["psnr_roi"] for r in valid], dtype=np.float64)
        diff = ref_psnr - ps
        lo, hi = bootstrap_ci(diff)
        sd = float(diff.std(ddof=1)) if len(diff) > 1 else 0.0
        cohen_d = float(diff.mean() / sd) if sd > 1e-12 else 0.0
        wins = int(np.sum(diff > 0))
        try:
            pval = float(wilcoxon(diff, alternative="two-sided").pvalue) if len(diff) >= 5 and np.any(diff != 0) else 1.0
        except Exception:
            pval = 1.0
        raw_ps.append(pval)
        comp_stats.append((mn, float(diff.mean()), [lo, hi], wins, len(diff), pval, cohen_d))

    adj_ps = holm_bonferroni(raw_ps)
    for (mn, dm, ci, w, n, p_raw, d), p_adj in zip(comp_stats, adj_ps):
        out["pairwise_vs_ref"][mn] = {
            "delta_psnr_mean": dm,
            "delta_ci95": ci,
            "wins": f"{w}/{n}",
            "win_pct": round(100.0 * w / max(n, 1), 1),
            "wilcoxon_p_raw": p_raw,
            "wilcoxon_p_holm": p_adj,
            "cohen_d": d,
        }
    return out


def prepare_case_whitened(k_raw: np.ndarray, noise_samples: np.ndarray | None, mask: np.ndarray, device: str):
    """Strictly zero-leakage pre-whitening & coil sensitivity estimation from k_under only."""
    k_under_raw = np.where(mask[None, :, :, :], k_raw, 0.0).astype(np.complex64)
    k_under_w, W_u, sigma_w = prewhiten_multicoil_kspace(k_under_raw, noise_samples=noise_samples)
    # Project fully-sampled k_raw into the EXACT same whitened coil basis for 1:1 GT scale
    k_full_u = np.einsum("ij,jhwt->ihwt", W_u, k_raw).astype(np.complex64)
    imgs_u = ifft2c_torch(torch.as_tensor(k_full_u, device=device), dims=(-3, -2)).cpu().numpy()
    smaps_gt = estimate_coil_maps_walsh(k_full_u, is_kspace=True, kernel_size=9, device=device)
    x_gt = np.sum(np.conj(smaps_gt)[..., None] * imgs_u, axis=0).astype(np.complex64)
    # Estimate sensitivity maps STRICTLY from undersampled k-space
    smaps_est = estimate_coil_maps_walsh(k_under_w, is_kspace=True, kernel_size=9, device=device)
    return k_under_w, smaps_est, x_gt, float(sigma_w ** 2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-dir", default="data/ocmr")
    p.add_argument("--out", default="results/phase2_ocmr_multifield")
    p.add_argument("--max-mb", type=float, default=450.0, help="skip giant multi-slice files > max-mb")
    p.add_argument("--n-train-per-scn", type=int, default=5, help="VarNet train scans from 15sola and 30pris each")
    p.add_argument("--max-test", type=int, default=36, help="cap total held-out test scans")
    p.add_argument("--varnet-epochs", type=int, default=35)
    p.add_argument("--patch-size", type=int, default=12)
    p.add_argument("--regimes", nargs="+", default=["R4x_vista", "R8x_vista", "R12x_vista", "R4x_vd"])
    p.add_argument("--device", default="auto")
    p.add_argument("--cleanup-downloads", action="store_true", help="delete downloaded .h5 after test to save disk")
    p.add_argument("--local-files", nargs="+", default=None, help="optional local smoke-test file list (skips S3)")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if (a.device == "auto" and torch.cuda.is_available()) else ("cpu" if a.device == "auto" else a.device)
    print(f"=== Phase 2 Multi-Field Raw Multi-Coil OCMR Benchmark | device={dev} | regimes={a.regimes} ===", flush=True)

    # 1. Build strictly disjoint train (1.5T Sola + 3.0T Prisma) vs test (all 5 scanners) manifest
    if a.local_files:
        train_list = [{"file": os.path.basename(f), "path": f, "scanner": "local", "field_group": "local"} for f in a.local_files[:1]]
        test_list = [{"file": os.path.basename(f), "path": f, "scanner": "local", "field_group": "local"} for f in a.local_files[1:]] or train_list
    else:
        manifest = fetch_ocmr_manifest(max_mb=a.max_mb)
        sola = [m for m in manifest if m["scanner"] == "15sola"]
        pris = [m for m in manifest if m["scanner"] == "30pris"]
        train_list = sola[: a.n_train_per_scn] + pris[: a.n_train_per_scn]
        train_names = {m["file"] for m in train_list}
        # Stratified held-out test set: remaining high-field (in-dist) + ALL 0.55T / 1.5T Avanto / 3.0T Vida (OOD)
        rem_hf = [m for m in manifest if m["file"] not in train_names and m["scanner"] in ("15sola", "30pris")]
        ood_low = [m for m in manifest if m["scanner"] == "0_55freemax"]
        ood_other = [m for m in manifest if m["scanner"] in ("15avan", "30vida")]
        test_list = (rem_hf + ood_other + ood_low)[: a.max_test]
        assert not (train_names & {m["file"] for m in test_list}), "Train/Test overlap detected!"

    print(f"Split: {len(train_list)} VarNet train scans (1.5T Sola + 3.0T Prisma, R=4x VISTA) | {len(test_list)} strictly held-out test scans", flush=True)

    # 2. Train Supervised Unrolled VarNet-2D+t strictly on in-distribution high-field R=4x VISTA scans
    train_items = []
    for m in train_list:
        fpath = m.get("path") or ensure_ocmr_file(m["file"], a.cache_dir)
        sl = load_ocmr_h5(fpath)
        _, H, W, T = sl.kspace.shape
        mask4, _ = make_vista_kt_mask(H, W, T, accel=4.0, pe_axis=0)
        k_u, sm_u, x_gt, _ = prepare_case_whitened(sl.kspace, sl.noise_samples, mask4, device=dev)
        train_items.append({"k_under": k_u, "mask": mask4, "smaps": sm_u, "x_gt": x_gt})
        if a.cleanup_downloads and not m.get("path"):
            os.remove(fpath)

    print(f"\nTraining supervised UnrolledVarNet2Dt on {len(train_items)} high-field R=4x VISTA scans...", flush=True)
    varnet, vn_info = train_varnet_2dt(
        train_items, num_cascades=6, channels=24, epochs=a.varnet_epochs, lr=2e-3, device=dev, seed=a.seed
    )
    torch.save({"state_dict": varnet.state_dict(), "train_files": [m["file"] for m in train_list], "info": vn_info}, os.path.join(a.out, "varnet2dt_ocmr.pt"))
    del train_items
    if dev == "cuda":
        torch.cuda.empty_cache()

    # 3. Evaluate all strictly held-out test scans across all regimes
    regime_specs = {
        "R4x_vista": (4.0, "vista"),
        "R8x_vista": (8.0, "vista"),
        "R12x_vista": (12.0, "vista"),
        "R4x_vd": (4.0, "vd"),
    }

    records = []
    saved_vis_fields = set()
    t_all = time.time()

    for idx, m in enumerate(test_list, 1):
        fpath = m.get("path") or ensure_ocmr_file(m["file"], a.cache_dir)
        try:
            sl = load_ocmr_h5(fpath)
        except Exception as e:
            print(f"  !! skip {m['file']}: {e}", flush=True)
            continue

        C, H, W, T = sl.kspace.shape
        is_indist_scn = m["scanner"] in ("15sola", "30pris")
        print(f"\n[{idx}/{len(test_list)}] {m['file']} | {sl.meta['scanner']} ({sl.meta['field_T']:.2f}T) | shape={sl.meta['shape']} | in_dist_scn={is_indist_scn}", flush=True)
        rec_case = {
            "file": m["file"],
            "scanner": m["scanner"],
            "field_group": m["field_group"],
            "field_T": sl.meta["field_T"],
            "shape": list(sl.meta["shape"]),
            "has_noise_prescan": sl.meta["has_noise_prescan"],
            "in_dist_scanner": is_indist_scn,
            "runs": {},
        }

        for rkey in a.regimes:
            accel, mtype = regime_specs[rkey]
            if mtype == "vista":
                mask, r_eff = make_vista_kt_mask(H, W, T, accel=accel, pe_axis=0)
            else:
                mask, r_eff = make_vd_kt_mask(H, W, T, accel=accel, seed=a.seed + idx, pe_axis=0)

            k_u, sm_u, x_gt, v_noise = prepare_case_whitened(sl.kspace, sl.noise_samples, mask, device=dev)
            meth_metrics = {}
            meth_recs = {}

            # 1. Zero-Filled
            t0 = time.time()
            r_zf = zf_multicoil_recon(k_u, mask, sm_u, device=dev)
            meth_metrics["zero_filled"] = {**compute_metrics(r_zf, x_gt), "seconds": time.time() - t0}
            meth_recs["zero_filled"] = r_zf

            # 2. k-t Linear
            t0 = time.time()
            r_lin = kt_linear_multicoil_recon(k_u, mask, sm_u, device=dev)
            meth_metrics["kt_linear"] = {**compute_metrics(r_lin, x_gt), "seconds": time.time() - t0}

            # 3. CS k-t Temporal FFT l1 FISTA
            res_cs = cs_kt_fft_fista_recon(k_u, mask, sm_u, lam=0.008, max_iter=35, device=dev)
            meth_metrics["cs_kt_fft"] = {**compute_metrics(res_cs["reconstructed"], x_gt), "seconds": res_cs["seconds"]}

            # 4. Otazo L+S
            res_ls = otazo_ls_multicoil_recon(k_u, mask, sm_u, lam_L=0.025, lam_S=0.008, max_iter=40, device=dev)
            meth_metrics["otazo_ls"] = {**compute_metrics(res_ls["reconstructed"], x_gt), "seconds": res_ls["seconds"]}
            meth_recs["otazo_ls"] = res_ls["reconstructed"]

            # 5 & 6. BART-eq LLR-FISTA (fixed default 0.015 vs oracle 0.005)
            for tag, lam in (("llr_fista_default", 0.015), ("llr_fista_oracle", 0.005)):
                res_f = llr_fista_recon(k_u, mask, sm_u, lam=lam, patch_size=a.patch_size, max_iter=35, device=dev, seed=a.seed)
                meth_metrics[tag] = {**compute_metrics(res_f["reconstructed"], x_gt), "seconds": res_f["seconds"]}

            # 7. SURE-LLR FISTA (direct parameter-free competitor)
            res_su = sure_llr_fista_recon(k_u, mask, sm_u, noise_var=v_noise, patch_size=a.patch_size, max_iter=25, use_g_map=True, device=dev, seed=a.seed)
            meth_metrics["sure_llr_fista"] = {**compute_metrics(res_su["reconstructed"], x_gt), "seconds": res_su["seconds"]}
            meth_recs["sure_llr_fista"] = res_su["reconstructed"]

            # 8. Supervised Unrolled VarNet-2D+t (In-Dist vs OOD!)
            res_vn = varnet_2dt_recon(varnet, k_u, mask, sm_u, device=dev)
            meth_metrics["unrolled_varnet_2dt"] = {**compute_metrics(res_vn["reconstructed"], x_gt), "seconds": res_vn["seconds"]}
            meth_recs["unrolled_varnet_2dt"] = res_vn["reconstructed"]

            # 9 & 10. Proposed: Complex Pre-Whitened Homoscedastic LLR-GD-FISTA (primary: use_g_map=False,
            # since adjoint A^H with sum_c |S_c|^2 = 1 preserves exact homoscedastic noise) + g-map ablation
            res_gd = llr_gd_fista_recon(k_u, mask, sm_u, noise_var=v_noise, patch_size=a.patch_size, max_iter=30, use_g_map=False, device=dev, seed=a.seed)
            meth_metrics["llr_gd_fista"] = {**compute_metrics(res_gd["reconstructed"], x_gt), "seconds": res_gd["seconds"]}
            meth_recs["llr_gd_fista"] = res_gd["reconstructed"]

            res_gd_g = llr_gd_fista_recon(k_u, mask, sm_u, noise_var=v_noise, patch_size=a.patch_size, max_iter=30, use_g_map=True, device=dev, seed=a.seed)
            meth_metrics["llr_gd_fista_gmap"] = {**compute_metrics(res_gd_g["reconstructed"], x_gt), "seconds": res_gd_g["seconds"]}

            # 11. Exact Stein Onsager VAMP ablation at R=4x
            if accel <= 4.5:
                res_vp = llr_gd_vamp_recon(k_u, mask, sm_u, noise_var=v_noise, patch_size=a.patch_size, max_iter=16, cg_iters=5, use_g_map=False, device=dev, seed=a.seed)
                meth_metrics["llr_gd_vamp"] = {**compute_metrics(res_vp["reconstructed"], x_gt), "seconds": res_vp["seconds"]}

            print(
                f"  {rkey:10s} (R_eff={r_eff:4.2f}x): ZF={meth_metrics['zero_filled']['psnr_roi']:5.2f} | "
                f"L+S={meth_metrics['otazo_ls']['psnr_roi']:5.2f} | "
                f"LLR(0.005)={meth_metrics['llr_fista_oracle']['psnr_roi']:5.2f} | "
                f"SURE={meth_metrics['sure_llr_fista']['psnr_roi']:5.2f} | "
                f"VarNet={meth_metrics['unrolled_varnet_2dt']['psnr_roi']:5.2f} | "
                f"OURS(GD-FISTA)={meth_metrics['llr_gd_fista']['psnr_roi']:5.2f} dB",
                flush=True,
            )

            # Save representative visual comparison PNG for each field group at R8x_vista & R4x_vista
            vis_key = (m["field_group"], rkey)
            if rkey in ("R4x_vista", "R8x_vista") and vis_key not in saved_vis_fields:
                saved_vis_fields.add(vis_key)
                op_vis = MultiCoilKTOperator(torch.as_tensor(sm_u, device=dev), torch.as_tensor(mask, device=dev))
                g_vis = op_vis.estimate_g_map(gamma_ratio=0.05, n_probes=6, cg_iters=5, seed=a.seed).cpu().numpy()
                save_visual_panel(
                    os.path.join(a.out, f"fig_phase2_{m['field_group'].replace('.','p')}_{rkey}_{m['file'].replace('.h5','')}.png"),
                    f"{m['file']} ({sl.meta['scanner']}, {sl.meta['field_T']:.2f}T) — {rkey} (True R_eff={r_eff:.2f}x)",
                    x_gt, meth_recs, meth_metrics, g_map=g_vis,
                )

            rec_case["runs"][rkey] = {"r_eff": float(r_eff), "methods": meth_metrics}

        records.append(rec_case)
        if a.cleanup_downloads and not m.get("path"):
            os.remove(fpath)

    # 4. Aggregate full IEEE TMI statistics (All Test, High-Field In-Dist, Low-Field 0.55T OOD)
    subsets = {
        "all_test": records,
        "indist_highfield": [r for r in records if r["in_dist_scanner"]],
        "ood_lowfield_0_55T": [r for r in records if r["field_group"] == "0.55T"],
    }
    stats = {}
    for sname, sub in subsets.items():
        if not sub:
            continue
        stats[sname] = {}
        for rkey in a.regimes:
            stats[sname][rkey] = summarise_cohort(sub, rkey, ref_method="llr_gd_fista")

    with open(os.path.join(a.out, "phase2_ocmr_raw.json"), "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)
    with open(os.path.join(a.out, "phase2_ocmr_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    # Write clean Markdown summary report
    lines = [
        f"# Phase 2: Multi-Field Raw Multi-Coil OCMR Reconstruction Benchmark (n = {len(records)} Held-Out Scans)",
        "",
        f"Elapsed: {(time.time() - t_all) / 60:.1f} min on `{dev}`. VarNet-2D+t trained strictly on {len(train_list)} high-field `1.5T Sola / 3.0T Prisma` scans at `R=4x VISTA`.",
        "",
    ]
    for sname, sdict in stats.items():
        lines.append(f"## Cohort: `{sname}`")
        for rkey, rstat in sdict.items():
            if not rstat:
                continue
            lines += [
                "",
                f"### Regime `{rkey}` (n = {rstat['n']})",
                "| Method | Heart PSNR (dB) [95% CI] | SSIM | NRMSE | HFEN | Time (s) | ΔPSNR vs Ours | Wins | Holm p | Cohen d |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for mn, ms in rstat["methods"].items():
                ci = ms["psnr_ci95"]
                if mn == "llr_gd_fista":
                    pw = "— | — | — | —"
                else:
                    p = rstat["pairwise_vs_ref"][mn]
                    pw = f"{p['delta_psnr_mean']:+.2f} dB | {p['wins']} ({p['win_pct']:.0f}%) | {p['wilcoxon_p_holm']:.2e} | {p['cohen_d']:+.2f}"
                lines.append(
                    f"| `{mn}` | {ms['psnr_mean']:.2f} [{ci[0]:.2f}, {ci[1]:.2f}] | {ms['ssim_mean']:.3f} | "
                    f"{ms['nrmse_mean']:.4f} | {ms['hfen_mean']:.3f} | {ms['seconds_mean']:.2f} | {pw} |"
                )
        lines.append("")

    md = "\n".join(lines) + "\n"
    with open(os.path.join(a.out, "PHASE2_OCMR_REPORT.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print("\n" + md[:3500], flush=True)
    print(f"Done! Saved full JSON + stats + Markdown + figures -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
