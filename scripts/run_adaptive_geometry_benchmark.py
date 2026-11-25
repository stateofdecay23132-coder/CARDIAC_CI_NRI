"""Benchmark Old Global Threshold vs Upgraded Adaptive GMM + Papillary-Inclusion Segmentation
across ALL available ACDC patients, plus Multi-Head Continuous Neural Field Segmentation on patient051.

Usage:
    python scripts/run_adaptive_geometry_benchmark.py
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from inr4d.data import patients as P
from inr4d.data import sampling as S
from inr4d.data.acdc import load_acdc_patient
from inr4d.evaluation.geometry import compare
from inr4d.models import MultiHeadCardiacField, train_multihead
from inr4d.training.trainer import resolve_device
from inr4d.viz import heart3d as H3


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default="data/acdc")
    p.add_argument("--out", default="results/multi_patient/adaptive_geometry")
    p.add_argument("--multihead-patient", default="data/acdc/patient051")
    p.add_argument("--multihead-steps", type=int, default=2500)
    p.add_argument("--device", default="auto")
    return p.parse_args()


def eval_patient(pdir: str) -> dict | None:
    vol = load_acdc_patient(pdir)
    info = S.read_info(pdir)
    labels = S.load_labels(pdir)
    if not labels:
        return None
    ed, es = int(info.get("ED", 1)) - 1, int(info.get("ES", 1)) - 1
    if ed not in labels or es not in labels:
        return None

    H, W, D, T = vol.data.shape
    sx, sy, sz = (float(s) for s in vol.spacing)
    vox_ml = sx * sy * sz / 1000.0
    norm = S.Normaliser.from_volume(vol)
    crop = S.heart_crop(S.heart_mask(labels, (H, W, D)), 12)
    r0, r1, c0, c1 = crop
    block = S.block(vol, norm, crop)
    lab_c = {k: v[r0:r1, c0:c1] for k, v in labels.items()}
    thr = H3.blood_threshold(block[..., ed], lab_c[ed])
    rois = H3.chamber_rois(labels, crop)

    out = {"patient": P.patient_name(pdir), "group": info.get("Group", "-")}
    for mode in ("old_global", "new_adaptive"):
        res_m = {}
        for k, code in H3.CHAMBERS.items():
            gt_ed, gt_es = lab_c[ed] == code, lab_c[es] == code
            gt_edv, gt_esv = float(gt_ed.sum() * vox_ml), float(gt_es.sum() * vox_ml)
            gt_ef = 100.0 * (gt_edv - gt_esv) / max(gt_edv, 1e-6)

            if mode == "old_global":
                m_ed = H3.segment(block[..., ed], rois[k], thr)
                m_es = H3.segment(block[..., es], rois[k], thr)
            else:
                m_ed = H3.segment_adaptive(block[..., ed], rois[k], thr, chamber=k, include_papillary=True)
                m_es = H3.segment_adaptive(block[..., es], rois[k], thr, chamber=k, include_papillary=True)

            edv, esv = float(m_ed.sum() * vox_ml), float(m_es.sum() * vox_ml)
            ef = 100.0 * (edv - esv) / max(edv, 1e-6)
            c_ed = compare(m_ed, gt_ed, (sx, sy, sz))
            c_es = compare(m_es, gt_es, (sx, sy, sz))
            res_m[k] = {
                "dice_ED": c_ed["dice"], "dice_ES": c_es["dice"],
                "hd95_ED": c_ed["hd95"], "hd95_ES": c_es["hd95"],
                "EDV": edv, "ESV": esv, "EF": ef,
                "gt_EDV": gt_edv, "gt_ESV": gt_esv, "gt_EF": gt_ef,
                "EF_err": ef - gt_ef, "abs_EF_err": abs(ef - gt_ef),
                "EDV_rel_err_%": 100.0 * (edv - gt_edv) / max(gt_edv, 1e-6),
            }
        out[mode] = res_m
    return out


def eval_multihead(pdir: str, steps: int, device: str) -> dict:
    """Train MultiHeadCardiacField (intensity on all frames + 4-class seg on ED/ES) on one patient."""
    vol = load_acdc_patient(pdir)
    info = S.read_info(pdir)
    labels = S.load_labels(pdir)
    ed, es = int(info.get("ED", 1)) - 1, int(info.get("ES", 1)) - 1
    H, W, D, T = vol.data.shape
    sx, sy, sz = (float(s) for s in vol.spacing)
    vox_ml = sx * sy * sz / 1000.0
    norm = S.Normaliser.from_volume(vol)
    crop = S.heart_crop(S.heart_mask(labels, (H, W, D)), 12)
    r0, r1, c0, c1 = crop
    rows, cols = np.arange(r0, r1), np.arange(c0, c1)

    sub_all = S.select(vol, norm, crop)
    lab_c = {f: labels[f][r0:r1, c0:c1] for f in (ed, es)}
    g_ed = norm.grid(rows, cols, np.arange(D), [ed]).reshape(-1, 4)
    g_es = norm.grid(rows, cols, np.arange(D), [es]).reshape(-1, 4)
    seg_c = np.concatenate([g_ed, g_es], axis=0)
    seg_l = np.concatenate([lab_c[ed].reshape(-1), lab_c[es].reshape(-1)], axis=0)

    t0 = time.time()
    mh = MultiHeadCardiacField(time_mode="periodic_matched", time_scale=0.1, num_frames=T,
                               z_scale=0.5, hidden_features=192, hidden_layers=3, omega_0=30.0)
    train_multihead(mh, sub_all.coords, sub_all.values, seg_c, seg_l,
                    steps=steps, batch_size=8192, seg_batch=4096, lr=2e-4, device=device)
    sec = time.time() - t0

    pred_ed = mh.predict_labels(g_ed).reshape(len(rows), len(cols), D)
    pred_es = mh.predict_labels(g_es).reshape(len(rows), len(cols), D)
    out = {"patient": P.patient_name(pdir), "seconds": sec, "chambers": {}}
    for k, code in (("RV", 1), ("MYO", 2), ("LV", 3)):
        c_ed = compare(pred_ed == code, lab_c[ed] == code, (sx, sy, sz))
        c_es = compare(pred_es == code, lab_c[es] == code, (sx, sy, sz))
        edv = float((pred_ed == code).sum() * vox_ml)
        esv = float((pred_es == code).sum() * vox_ml)
        gedv = float((lab_c[ed] == code).sum() * vox_ml)
        gesv = float((lab_c[es] == code).sum() * vox_ml)
        ef = 100.0 * (edv - esv) / max(edv, 1e-6)
        gef = 100.0 * (gedv - gesv) / max(gedv, 1e-6)
        out["chambers"][k] = {
            "dice_ED": c_ed["dice"], "dice_ES": c_es["dice"],
            "hd95_ED": c_ed["hd95"], "hd95_ES": c_es["hd95"],
            "EF": ef, "gt_EF": gef, "EF_err": ef - gef,
        }
    return out


def main():
    a = parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for pdir in P.find_patients(a.data_root):
        r = eval_patient(pdir)
        if r is not None:
            rows.append(r)
            print(f"  {r['patient']} ({r['group']}): "
                  f"LV Dice ED {r['old_global']['LV']['dice_ED']:.3f}->{r['new_adaptive']['LV']['dice_ED']:.3f}, "
                  f"LV |EF err| {r['old_global']['LV']['abs_EF_err']:.1f}->{r['new_adaptive']['LV']['abs_EF_err']:.1f}, "
                  f"RV |EF err| {r['old_global']['RV']['abs_EF_err']:.1f}->{r['new_adaptive']['RV']['abs_EF_err']:.1f}",
                  flush=True)

    summary = {}
    for mode in ("old_global", "new_adaptive"):
        summary[mode] = {}
        for k in ("LV", "RV"):
            summary[mode][k] = {
                metric: float(np.mean([r[mode][k][metric] for r in rows]))
                for metric in ("dice_ED", "dice_ES", "hd95_ED", "hd95_ES", "abs_EF_err", "EF_err", "EDV_rel_err_%")
            }

    mh_res = None
    if os.path.exists(a.multihead_patient):
        print(f"\nTraining MultiHeadCardiacField on {a.multihead_patient} ({a.multihead_steps} steps)...", flush=True)
        mh_res = eval_multihead(a.multihead_patient, a.multihead_steps, resolve_device(a.device))

    payload = {"n_patients": len(rows), "summary": summary, "per_patient": rows, "multihead": mh_res}
    with open(os.path.join(a.out, "adaptive_geometry.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    L = [f"# Adaptive 3D Heart Segmentation Benchmark ({len(rows)} ACDC Patients)", "",
         "## Summary: Old Global Threshold vs New Slice-Adaptive GMM + Papillary Inclusion", "",
         "| chamber | metric | old global threshold | new adaptive GMM | change |",
         "|---|---|---|---|---|"]
    for k in ("LV", "RV"):
        for metric, fmt in (("dice_ED", "{:.3f}"), ("dice_ES", "{:.3f}"), ("hd95_ED", "{:.2f} mm"),
                            ("abs_EF_err", "{:.2f} pp"), ("EDV_rel_err_%", "{:+.1f}%")):
            o = summary["old_global"][k][metric]
            n = summary["new_adaptive"][k][metric]
            L.append(f"| {k} | {metric} | {fmt.format(o)} | {fmt.format(n)} | {n - o:+.3f} |")

    L += ["", "## Per-Patient Breakdown", "",
          "| patient | group | LV Dice ED (old -> new) | LV |EF err| (old -> new) | RV Dice ES (old -> new) | RV |EF err| (old -> new) |",
          "|---|---|---|---|---|---|"]
    for r in rows:
        o, n = r["old_global"], r["new_adaptive"]
        L.append(f"| {r['patient']} | {r['group']} | {o['LV']['dice_ED']:.3f} -> {n['LV']['dice_ED']:.3f} | "
                 f"{o['LV']['abs_EF_err']:.1f} -> {n['LV']['abs_EF_err']:.1f} | "
                 f"{o['RV']['dice_ES']:.3f} -> {n['RV']['dice_ES']:.3f} | "
                 f"{o['RV']['abs_EF_err']:.1f} -> {n['RV']['abs_EF_err']:.1f} |")

    if mh_res:
        L += ["", f"## Multi-Head Continuous Neural Field Segmentation ({mh_res['patient']}, {mh_res['seconds']:.0f}s, NO GT ROI at inference)", "",
              "| structure | Dice ED | Dice ES | HD95 ED (mm) | EF (pred vs expert) | EF err |",
              "|---|---|---|---|---|---|"]
        for k, m in mh_res["chambers"].items():
            L.append(f"| {k} | {m['dice_ED']:.3f} | {m['dice_ES']:.3f} | {m['hd95_ED']:.2f} | "
                     f"{m['EF']:.1f}% vs {m['gt_EF']:.1f}% | {m['EF_err']:+.1f} pp |")

    md = "\n".join(L) + "\n"
    with open(os.path.join(a.out, "ADAPTIVE_GEOMETRY.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print("\n" + md)
    print(f"Saved -> {a.out}")


if __name__ == "__main__":
    main()
