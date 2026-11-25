"""Train the Zero-Label Cross-Patient 2D Cardiac U-Net on ACDC (strict patient-level split).

Supports both the 37-patient local subset and the full 100-patient ACDC dataset (e.g. on Kaggle).
Includes intensity, flip/rot90, and synthetic Rician noise augmentations so the model stays
robust on both full-sampled and 4x k-t accelerated MRI scans.

Usage:
    python scripts/train_unet.py --device cuda --epochs 60
    python scripts/train_unet.py --quick --device cpu
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch

from inr4d.data import patients as P
from inr4d.data import sampling as S
from inr4d.data.acdc import load_acdc_patient
from inr4d.evaluation.geometry import compare
from inr4d.models.unet2d import (
    CardiacUNet2D,
    _normalise_slice,
    dice_ce_loss,
    resample_slice_to_canonical,
    segment_volume_4d,
)
from inr4d.training.trainer import resolve_device


DEFAULT_TEST_PATIENTS = ("patient051", "patient016", "patient022", "patient041", "patient030", "patient045")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default="data/acdc")
    p.add_argument("--out", default="models/unet/cardiac_unet2d.pt")
    p.add_argument("--report-dir", default="results/clinical/unet_eval")
    p.add_argument("--test-patients", nargs="+", default=list(DEFAULT_TEST_PATIENTS))
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--base-channels", type=int, default=24)
    p.add_argument("--target-size", type=int, default=192)
    p.add_argument("--target-spacing", type=float, default=1.5)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--quick", action="store_true")
    a = p.parse_args()
    if a.quick:
        a.epochs, a.base_channels, a.batch_size = 4, 12, 8
    return a


def collect_slices(patient_dirs: list[str], target_spacing: float, target_size: int) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for pdir in patient_dirs:
        vol = load_acdc_patient(pdir)
        labels = S.load_labels(pdir)
        sx, sy = float(vol.spacing[0]), float(vol.spacing[1])
        for f_idx, lab3d in labels.items():
            if f_idx >= vol.data.shape[3]:
                continue
            img3d = vol.data[..., f_idx]
            for z in range(img3d.shape[2]):
                img_c, _ = resample_slice_to_canonical(img3d[:, :, z], (sx, sy), target_spacing, target_size, order=1)
                lab_c, _ = resample_slice_to_canonical(lab3d[:, :, z], (sx, sy), target_spacing, target_size, order=0)
                xs.append(_normalise_slice(img_c))
                ys.append(np.clip(np.round(lab_c), 0, 3).astype(np.int64))
    return np.stack(xs, axis=0), np.stack(ys, axis=0)


def augment_batch(xb: np.ndarray, yb: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    xo, yo = xb.copy(), yb.copy()
    for i in range(len(xo)):
        k = int(rng.integers(0, 4))
        if k:
            xo[i] = np.rot90(xo[i], k)
            yo[i] = np.rot90(yo[i], k)
        if rng.random() < 0.5:
            xo[i] = np.flip(xo[i], axis=0)
            yo[i] = np.flip(yo[i], axis=0)
        if rng.random() < 0.5:
            xo[i] = np.flip(xo[i], axis=1)
            yo[i] = np.flip(yo[i], axis=1)
        # Intensity gain/shift + slight noise (simulates MRI bias & k-t residual noise)
        gain = float(rng.uniform(0.85, 1.15))
        shift = float(rng.uniform(-0.15, 0.15))
        xo[i] = xo[i] * gain + shift
        if rng.random() < 0.35:
            xo[i] = xo[i] + rng.normal(0.0, float(rng.uniform(0.03, 0.12)), xo[i].shape).astype(np.float32)
    return np.ascontiguousarray(xo), np.ascontiguousarray(yo)


def main():
    a = parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = torch.device(resolve_device(a.device))

    all_dirs = P.find_patients(a.data_root)
    test_set = set(a.test_patients)
    train_dirs = [d for d in all_dirs if P.patient_name(d) not in test_set]
    test_dirs = [d for d in all_dirs if P.patient_name(d) in test_set]
    if a.quick:
        train_dirs = train_dirs[:6]
        test_dirs = test_dirs[:1]

    print(f"Training CardiacUNet2D on {len(train_dirs)} patients, testing zero-label on {len(test_dirs)} patients (device={dev})", flush=True)
    X_tr, Y_tr = collect_slices(train_dirs, a.target_spacing, a.target_size)
    print(f"  collected {len(X_tr)} training slices of {a.target_size}x{a.target_size} ({a.target_spacing} mm)", flush=True)

    model = CardiacUNet2D(in_channels=1, num_classes=4, base=a.base_channels).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    t0 = time.time()

    for ep in range(1, a.epochs + 1):
        frac = (ep - 1) / max(a.epochs - 1, 1)
        cur_lr = (a.lr / 20.0) + 0.5 * (a.lr - a.lr / 20.0) * (1.0 + math.cos(math.pi * frac))
        for g in opt.param_groups:
            g["lr"] = cur_lr
        perm = rng.permutation(len(X_tr))
        model.train()
        losses = []
        for i in range(0, len(X_tr), a.batch_size):
            idx = perm[i : i + a.batch_size]
            xb, yb = augment_batch(X_tr[idx], Y_tr[idx], rng)
            xt = torch.from_numpy(xb[:, None]).to(dev)
            yt = torch.from_numpy(yb).to(dev)
            loss = dice_ce_loss(model(xt), yt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        if ep == 1 or ep % max(a.epochs // 10, 1) == 0 or ep == a.epochs:
            print(f"  epoch {ep:3d}/{a.epochs}  loss={np.mean(losses):.4f}  ({time.time() - t0:.0f}s)", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save({
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "base_channels": a.base_channels,
        "target_size": a.target_size,
        "target_spacing": a.target_spacing,
        "train_patients": [P.patient_name(d) for d in train_dirs],
        "test_patients": [P.patient_name(d) for d in test_dirs],
        "epochs": a.epochs,
        "seconds": time.time() - t0,
    }, a.out)
    print(f"Saved U-Net checkpoint -> {a.out}", flush=True)

    # Zero-label evaluation on strictly held-out test patients
    os.makedirs(a.report_dir, exist_ok=True)
    rows = []
    for d in test_dirs:
        pname = P.patient_name(d)
        vol = load_acdc_patient(d)
        info = S.read_info(d)
        labels = S.load_labels(d)
        ed, es = int(info.get("ED", 1)) - 1, int(info.get("ES", 1)) - 1
        # Evaluate only on ED and ES frames for fast U-Net report
        sub4d = vol.data[..., [ed, es]]
        _, pred_2 = segment_volume_4d(model, sub4d, vol.spacing, a.target_spacing, a.target_size, device=str(dev))
        row = {"patient": pname, "group": info.get("Group", "-")}
        for name, code in (("RV", 1), ("MYO", 2), ("LV", 3)):
            c_ed = compare(pred_2[..., 0] == code, labels[ed] == code, vol.spacing)
            c_es = compare(pred_2[..., 1] == code, labels[es] == code, vol.spacing)
            row[name] = {"dice_ED": c_ed["dice"], "dice_ES": c_es["dice"], "hd95_ED": c_ed["hd95"]}
        rows.append(row)
        print(f"  [ZERO-LABEL TEST {pname}] LV={row['LV']['dice_ED']:.3f}/{row['LV']['dice_ES']:.3f}  "
              f"MYO={row['MYO']['dice_ED']:.3f}/{row['MYO']['dice_ES']:.3f}  "
              f"RV={row['RV']['dice_ED']:.3f}/{row['RV']['dice_ES']:.3f}", flush=True)

    with open(os.path.join(a.report_dir, "unet_eval.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    L = ["# Zero-Label 2D Cardiac U-Net Evaluation (Strictly Held-Out Patients)", "",
         "| patient | group | LV Dice ED/ES | MYO Dice ED/ES | RV Dice ED/ES | LV HD95 ED (mm) |",
         "|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['patient']} | {r['group']} | {r['LV']['dice_ED']:.3f} / {r['LV']['dice_ES']:.3f} | "
                 f"{r['MYO']['dice_ED']:.3f} / {r['MYO']['dice_ES']:.3f} | "
                 f"{r['RV']['dice_ED']:.3f} / {r['RV']['dice_ES']:.3f} | {r['LV']['hd95_ED']:.2f} |")
    with open(os.path.join(a.report_dir, "UNET_EVAL.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
