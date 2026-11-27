"""External Zero-Shot Cross-Vendor Validation on M&Ms / M&Ms-2 (Philips, GE, Canon, Siemens).

Tests our ACDC-trained pipeline (trained ONLY on Siemens scans from Dijon, France)
STRICTLY ZERO-SHOT (no retraining, no fine-tuning, zero manual labels at inference!)
on unseen hospitals and MRI vendors from M&Ms / M&Ms-2 at both 1x full scan and 4x k-t
undersampling:

  1. `full_unet2d`              (1x full scan, zero-shot ACDC U-Net)
  2. `full_4d_fusion`           (1x full scan + 4D Meta-INR Fusion with mass conservation)
  3. `kt4x_zerofilled_unet2d`   (naive 4x k-t scan -> shows clinical breakdown)
  4. `kt4x_gd_pocs_unet2d`      (4x k-t + Golub-Van Loan Gavish-Donoho POCS)
  5. `kt4x_gd_pocs_4d_fusion`   (FULL 4x SYSTEM: GD-POCS + Zero-Shot U-Net + 4D Meta-INR Fusion)

Reports overall AND per-vendor tables (Siemens, Philips, GE, Canon) + 1-page clinical
cardiology dashboards for each unseen vendor.

Usage:
    python scripts/run_cross_vendor_mnms.py --mnms-root /kaggle/input/mnms-dataset --device cuda
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from inr4d.clinical import extract_clinical_biomarkers, plot_clinical_dashboard
from inr4d.data import kspace as K
from inr4d.data import sampling as S
from inr4d.data.mnms import find_mnms_cases, load_mnms_case, select_stratified_cases
from inr4d.evaluation.geometry import compare
from inr4d.models.unet2d import CardiacUNet2D, segment_volume_4d
from inr4d.training.fusion4d import fuse_4d_neural_field
from inr4d.training.trainer import resolve_device


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mnms-root", required=True, help="root folder of M&Ms or M&Ms-2 dataset")
    p.add_argument("--dataset", choices=("all", "mnms1", "mnms2"), default="all",
                   help="filter discovered cases to M&Ms (mnms1), M&Ms-2 (mnms2), or all")
    p.add_argument("--unet", default="models/unet/cardiac_unet2d.pt", help="ACDC-trained U-Net checkpoint")
    p.add_argument("--meta-ckpt", default="models/meta/reptile_siren.pt", help="ACDC Reptile Meta-Prior")
    p.add_argument("--out", default="results/clinical/cross_vendor_mnms")
    p.add_argument("--per-vendor", type=int, default=5, help="max cases per scanner vendor")
    p.add_argument("--accel", type=float, default=4.0)
    p.add_argument("--fusion-steps", type=int, default=2000)
    p.add_argument("--no-remap", action="store_true", help="skip M&Ms (1=LV,3=RV) -> ACDC (1=RV,3=LV) remap")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def norm_vendor(v: str) -> str:
    vl = (v or "Unknown").lower()
    if "siemens" in vl or vl == "a":
        return "Siemens"
    if "philips" in vl or vl == "b":
        return "Philips"
    if "ge" in vl or "general electric" in vl or vl == "c":
        return "GE"
    if "canon" in vl or "toshiba" in vl or vl == "d":
        return "Canon"
    return v or "Unknown"


def eval_pred(pred_4d: np.ndarray, gt_ed: np.ndarray, gt_es: np.ndarray, ed: int, es: int, spacing) -> dict:
    bm = extract_clinical_biomarkers(gt_ed, gt_es, spacing, labels_4d=pred_4d)
    gt_bm = extract_clinical_biomarkers(gt_ed, gt_es, spacing)
    ov = {}
    for name, code in (("RV", 1), ("MYO", 2), ("LV", 3)):
        c_ed = compare(pred_4d[..., ed] == code, gt_ed == code, spacing)
        c_es = compare(pred_4d[..., es] == code, gt_es == code, spacing)
        ov[name] = {
            "dice_ED": c_ed["dice"], "dice_ES": c_es["dice"],
            "hd95_ED": c_ed["hd95"], "hd95_ES": c_es["hd95"],
        }
    return {
        "overlap": ov,
        "lv_ef_pred": bm["lv_ef_pct"],
        "lv_ef_gt": gt_bm["lv_ef_pct"],
        "lv_ef_err": bm["lv_ef_pct"] - gt_bm["lv_ef_pct"],
        "rv_ef_err": bm["rv_ef_pct"] - gt_bm["rv_ef_pct"],
        "myo_mass_cv_pct": bm["myo_mass_cv_pct"],
        "lv_curve_roughness": bm["lv_curve_roughness"],
        "biomarkers": bm,
    }


def main():
    a = parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = resolve_device(a.device)

    all_cases = find_mnms_cases(a.mnms_root, require_gt=True)
    if a.dataset != "all":
        all_cases = [c for c in all_cases if c.dataset == a.dataset]
    if not all_cases:
        raise SystemExit(f"No M&Ms / M&Ms-2 cases (dataset={a.dataset}) with ground truth found under {a.mnms_root}")
    cases = select_stratified_cases(all_cases, per_vendor=a.per_vendor, seed=a.seed)
    print(f"Found {len(all_cases)} GT cases under {a.mnms_root}; running zero-shot cross-vendor eval on {len(cases)} cases (device={dev})", flush=True)

    ckpt = torch.load(a.unet, map_location="cpu", weights_only=False)
    unet = CardiacUNet2D(in_channels=1, num_classes=4, base=int(ckpt["base_channels"]))
    unet.load_state_dict(ckpt["state_dict"])
    t_size = int(ckpt["target_size"])
    t_sp = float(ckpt["target_spacing"])
    meta_ckpt = a.meta_ckpt if os.path.exists(a.meta_ckpt) else None

    rows = []
    saved_vendor_dash = set()
    t_start = time.time()

    for idx, case in enumerate(cases, 1):
        vname = norm_vendor(case.vendor)
        try:
            vol, gt_ed, gt_es, ed, es = load_mnms_case(case, remap_to_acdc=not a.no_remap)
        except Exception as e:
            print(f"  !! skip {case.case_id} ({vname}): {e}", flush=True)
            continue
        print(f"\n[{idx}/{len(cases)}] {case.case_id} | {case.dataset} | Vendor={vname} | "
              f"Pathology={case.pathology} | shape={vol.data.shape} | ED={ed}, ES={es}", flush=True)

        # 1. Full scan -> Zero-shot ACDC U-Net
        probs_full, lab_full_unet = segment_volume_4d(unet, vol.data, vol.spacing, t_sp, t_size, device=dev)
        ev_full_unet = eval_pred(lab_full_unet, gt_ed, gt_es, ed, es, vol.spacing)

        # 2. Full scan -> 4D Meta-INR Fusion
        f_full = fuse_4d_neural_field(vol.data, probs_full, vol.spacing, steps=a.fusion_steps,
                                      meta_ckpt=meta_ckpt, device=dev, seed=a.seed)
        ev_full_4d = eval_pred(f_full["labels_4d"], gt_ed, gt_es, ed, es, vol.spacing)

        # 3. 4x k-t Undersampling: Zero-Filled vs Gavish-Donoho POCS
        norm = S.Normaliser.from_volume(vol)
        v_norm = norm.intensity(vol.data)
        y_k, mask_k = K.simulate_kt_acquisition(v_norm, accel=a.accel, acs_fraction=0.14, seed=a.seed)
        zf_vol = K.zero_filled_recon(y_k)
        gd_vol = K.lowrank_gd_kspace_recon(y_k, mask_k, max_iter=30, use_gavish_donoho=True, device=dev)

        _, lab_zf_unet = segment_volume_4d(unet, zf_vol, vol.spacing, t_sp, t_size, device=dev)
        ev_zf_unet = eval_pred(lab_zf_unet, gt_ed, gt_es, ed, es, vol.spacing)

        probs_gd, lab_gd_unet = segment_volume_4d(unet, gd_vol, vol.spacing, t_sp, t_size, device=dev)
        ev_gd_unet = eval_pred(lab_gd_unet, gt_ed, gt_es, ed, es, vol.spacing)

        # 4. Full 4x System -> GD-POCS -> Zero-shot U-Net -> 4D Meta-INR Fusion
        f_gd = fuse_4d_neural_field(gd_vol, probs_gd, vol.spacing, steps=a.fusion_steps,
                                    meta_ckpt=meta_ckpt, device=dev, seed=a.seed)
        ev_gd_4d = eval_pred(f_gd["labels_4d"], gt_ed, gt_es, ed, es, vol.spacing)

        if vname not in saved_vendor_dash:
            saved_vendor_dash.add(vname)
            z_mid = vol.data.shape[2] // 2
            r0, r1, c0, c1 = f_gd["crop"]
            plot_clinical_dashboard(
                os.path.join(a.out, f"dashboard_4x_{vname}_{case.case_id}.png"),
                patient=f"{case.case_id} ({vname}, {case.pathology}, 4x Zero-Shot)",
                biomarkers=ev_gd_4d["biomarkers"],
                mid_img_ed=gd_vol[r0:r1, c0:c1, z_mid, ed],
                mid_lab_ed=f_gd["labels_4d"][r0:r1, c0:c1, z_mid, ed],
                mid_img_es=gd_vol[r0:r1, c0:c1, z_mid, es],
                mid_lab_es=f_gd["labels_4d"][r0:r1, c0:c1, z_mid, es],
            )

        rec = {
            "case_id": case.case_id, "dataset": case.dataset, "vendor": vname,
            "centre": case.centre, "pathology": case.pathology,
        }
        for tag, ev in (
            ("full_unet2d", ev_full_unet),
            ("full_4d_fusion", ev_full_4d),
            ("kt4x_zerofilled_unet2d", ev_zf_unet),
            ("kt4x_gd_pocs_unet2d", ev_gd_unet),
            ("kt4x_gd_pocs_4d_fusion", ev_gd_4d),
        ):
            rec[tag] = {k: v for k, v in ev.items() if k != "biomarkers"}
            print(f"  {tag:24s}  LV={ev['overlap']['LV']['dice_ED']:.3f}  MYO={ev['overlap']['MYO']['dice_ED']:.3f}  "
                  f"RV={ev['overlap']['RV']['dice_ED']:.3f}  |EF err|={abs(ev['lv_ef_err']):4.1f}pp  "
                  f"MYO_CV={ev['myo_mass_cv_pct']:4.1f}%  rough={ev['lv_curve_roughness']:.4f}", flush=True)
        rows.append(rec)

    if not rows:
        raise SystemExit("No cases succeeded")

    modes = ("full_unet2d", "full_4d_fusion", "kt4x_zerofilled_unet2d", "kt4x_gd_pocs_unet2d", "kt4x_gd_pocs_4d_fusion")

    def _agg_row(label, subset, m):
        lv = np.mean([r[m]["overlap"]["LV"]["dice_ED"] for r in subset])
        myo = np.mean([r[m]["overlap"]["MYO"]["dice_ED"] for r in subset])
        rv = np.mean([r[m]["overlap"]["RV"]["dice_ED"] for r in subset])
        ef = np.mean([abs(r[m]["lv_ef_err"]) for r in subset])
        cv = np.mean([r[m]["myo_mass_cv_pct"] for r in subset])
        rg = np.mean([r[m]["lv_curve_roughness"] for r in subset])
        return f"| {label} | {len(subset)} | {lv:.3f} | {myo:.3f} | {rv:.3f} | {ef:.2f} | {cv:.2f}% | {rg:.4f} |"

    L = [f"# External Zero-Shot Cross-Vendor Validation on M&Ms ({len(rows)} Patients, R={a.accel:g}x)", "",
         "**Model trained ONLY on ACDC (Siemens, Dijon) -> tested ZERO-SHOT (no fine-tuning, zero manual labels)** "
         "on unseen hospitals and MRI vendors.", "",
         "## 1. Overall External Cohort (All Unseen Vendors Combined)", "",
         r"| pipeline | n | LV Dice ED | MYO Dice ED | RV Dice ED | LV \|EF err\| (pp) | MYO Mass CV (%) ↓ | LV Roughness ↓ |",
         "|---|---|---|---|---|---|---|---|"]
    for m in modes:
        L.append(_agg_row(f"`{m}`", rows, m))

    L += ["", "## 2. Per-Vendor Generalisation Breakdown (Full 1x vs Naive 4x vs Full 4x System)", "",
          r"| vendor | pipeline | n | LV Dice ED | MYO Dice ED | RV Dice ED | LV \|EF err\| (pp) | MYO Mass CV (%) ↓ | LV Roughness ↓ |",
          "|---|---|---|---|---|---|---|---|---|"]
    vendors = sorted({r["vendor"] for r in rows})
    for v in vendors:
        sub = [r for r in rows if r["vendor"] == v]
        for m in ("full_unet2d", "kt4x_zerofilled_unet2d", "kt4x_gd_pocs_4d_fusion"):
            row_s = _agg_row(f"`{m}`", sub, m)
            L.append(f"| **{v}** " + row_s)

    md = "\n".join(L) + "\n"
    with open(os.path.join(a.out, "CROSS_VENDOR_MNMS.md"), "w", encoding="utf-8") as f:
        f.write(md)
    with open(os.path.join(a.out, "cross_vendor_mnms.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    print("\n" + md)
    print(f"Done in {(time.time() - t_start) / 60:.1f} min -> {a.out}")


if __name__ == "__main__":
    main()
