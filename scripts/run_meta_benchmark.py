"""Reptile Meta-Learning Benchmark for 4D Cardiac Neural Fields.

Trains a transferable cardiac meta-initialisation across ACDC patients (strictly excluding
held-out test patients), then evaluates Random Init vs Reptile Meta-Init on held-out patients:

  1. Convergence Speed Curve on E2 (hidden frames, stride=4) at 100 / 250 / 500 / 1000 / 2000 / 5000 / 10000 steps.
  2. Final E2 quality (Random SIREN vs Meta-SIREN vs Meta-SIREN + VarPro + d2/dt2 reg vs Linear Interp).
  3. E1 hidden slices (20 mm gap): does the cross-patient anatomical prior improve unseen slices?

Usage:
    python scripts/run_meta_benchmark.py --device cuda
    python scripts/run_meta_benchmark.py --quick --device cpu
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import time

import numpy as np
import torch

from inr4d.data import patients as P
from inr4d.data import sampling as S
from inr4d.evaluation.baselines import interpolate_frames, interpolate_slices
from inr4d.evaluation.metrics import evaluate, reconstruct_volume, temporal_error
from inr4d.models import build_field
from inr4d.training.meta import ReptileConfig, load_canonical_crop, reptile_train
from inr4d.training.trainer import TensorSampler, TrainConfig, compute_motion_weights, resolve_device, train


DEFAULT_HELDOUT = ("patient051", "patient016", "patient022", "patient041")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default="data/acdc")
    p.add_argument("--out", default="results/meta_learning")
    p.add_argument("--meta-ckpt", default="models/meta/reptile_siren.pt")
    p.add_argument("--retrain-meta", action="store_true", help="ignore existing meta checkpoint and retrain")
    p.add_argument("--heldout", nargs="+", default=list(DEFAULT_HELDOUT))
    p.add_argument("--meta-iters", type=int, default=180)
    p.add_argument("--inner-steps", type=int, default=200)
    p.add_argument("--adapt-steps", type=int, default=10000)
    p.add_argument("--e1-steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=16384)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--quick", action="store_true", help="tiny fast smoke run on CPU")
    a = p.parse_args()
    if a.quick:
        a.meta_iters, a.inner_steps, a.adapt_steps, a.e1_steps = 12, 30, 300, 150
        a.batch, a.width, a.heldout = 2048, 64, ["patient051"]
    return a


def plot_convergence(path: str, curves: dict, interp_psnr: float, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for label, pts in curves.items():
        steps = [p["step"] for p in pts]
        vals = [p["psnr_heart"] for p in pts]
        ax.plot(steps, vals, marker="o", lw=2, label=label)
    ax.axhline(interp_psnr, ls="--", color="#555", lw=1.4, label=f"linear interpolation ({interp_psnr:.2f} dB)")
    ax.set_xscale("log")
    ax.set_xlabel("adaptation steps (log scale)")
    ax.set_ylabel("hidden-frame heart PSNR, dB")
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def eval_e2_patient(crop, meta_state, a, device: str) -> dict:
    h, w, D, T = crop.block.shape
    train_t, test_t = S.split_stride(T, 4)
    full_t = np.arange(T)
    tr_coords, tr_vals = crop.select(frames=train_t)
    known = crop.block[..., train_t]
    gt = crop.block[..., test_t]
    gt_full = crop.block
    heart = crop.heart_mask[..., None]
    full_grid = crop.grid()

    interp_test = interpolate_frames(known, train_t, test_t)
    interp_full = interpolate_frames(known, train_t, full_t)
    res = {
        "patient": crop.patient,
        "group": crop.group,
        "linear_interp": {
            **evaluate(interp_test, gt, heart),
            "temporal_error_heart": temporal_error(interp_full, gt_full, heart),
        },
        "methods": {},
        "curves": {},
    }

    checkpoints = sorted({s for s in (100, 250, 500, 1000, 2000, 5000, a.adapt_steps) if s <= a.adapt_steps})
    motion_w = compute_motion_weights(known, floor=0.25)

    for tag, use_meta, use_upg in (
        ("random_init_siren", False, False),
        ("reptile_meta_siren", True, False),
        ("reptile_meta_varpro_reg", True, True),
    ):
        field = build_field("siren", "periodic_matched", 0.1, T, a.width, a.layers, 30.0, a.seed, z_scale=0.5)
        if use_meta:
            field.load_state_dict(meta_state)

        curve = []

        def _eval_cb(model):
            p = reconstruct_volume(model, crop.grid(frames=test_t), device=device)
            ev = evaluate(p, gt, heart)
            return {"psnr_heart": ev["psnr_heart"], "psnr": ev["psnr"], "ssim": ev["ssim"]}

        # Step through checkpoint milestones cleanly using a single continuous optimiser
        field.to(device)
        sampler = TensorSampler(tr_coords, tr_vals, seed=a.seed,
                                weights=motion_w if use_upg else None, device=device)
        opt = torch.optim.Adam(field.parameters(), lr=1e-4)
        t0 = time.time()
        field.train()
        from inr4d.training.trainer import _interior_smoothness_loss, varpro_step

        cfg_reg = TrainConfig(steps=a.adapt_steps, batch_size=a.batch, reg_t2=2e-5 if use_upg else 0.0, reg_points=1024)
        vp_every = max(a.adapt_steps // 4, 1) if use_upg else 0

        for step in range(1, a.adapt_steps + 1):
            frac = (step - 1) / max(a.adapt_steps - 1, 1)
            lr = 1e-5 + 0.5 * (1e-4 - 1e-5) * (1.0 + np.cos(np.pi * frac))
            for g in opt.param_groups:
                g["lr"] = float(lr)
            x, y = sampler.sample(min(a.batch, len(sampler)))
            loss = torch.mean((field(x) - y) ** 2)
            if use_upg:
                loss = loss + _interior_smoothness_loss(field, x, cfg_reg)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if vp_every and (step % vp_every == 0 or step == a.adapt_steps):
                varpro_step(field, sampler, n_samples=min(32768, len(sampler)), ridge=1e-4, device=device)
            if step in checkpoints:
                m = _eval_cb(field)
                curve.append({"step": step, **m})

        sec = time.time() - t0
        full_pred = reconstruct_volume(field, full_grid, device=device)
        ev_final = evaluate(full_pred[..., test_t], gt, heart)
        ev_blend = evaluate(0.5 * (full_pred[..., test_t] + interp_test), gt, heart)
        res["methods"][tag] = {
            **ev_final,
            "temporal_error_heart": temporal_error(full_pred, gt_full, heart),
            "blend_psnr_heart": ev_blend["psnr_heart"],
            "seconds": sec,
        }
        res["curves"][tag] = curve
        print(f"  [{crop.patient}] {tag:26s} @500={next((c['psnr_heart'] for c in curve if c['step']==500), float('nan')):5.2f}  "
              f"final={ev_final['psnr_heart']:5.2f} dB  blend={ev_blend['psnr_heart']:5.2f} dB  ({sec:.0f}s)", flush=True)
    return res


def eval_e1_patient(crop, meta_state, a, device: str) -> dict:
    """E1: hide every second slice (20 mm gap) at ED (frame 0 in aligned crop)."""
    h, w, D, T = crop.block.shape
    train_z, test_z = S.split_alternate(D)
    tr_coords, tr_vals = crop.select(slices=train_z, frames=[0])
    known = crop.block[:, :, train_z, 0:1]
    gt = crop.block[:, :, test_z, 0:1]
    heart = crop.heart_mask[:, :, test_z][..., None]
    interp = interpolate_slices(known, train_z, test_z)
    out = {"patient": crop.patient, "linear_interp": evaluate(interp, gt, heart), "methods": {}}

    for tag, use_meta in (("random_init_siren", False), ("reptile_meta_siren", True)):
        field = build_field("siren", "periodic_matched", 0.1, T, a.width, a.layers, 30.0, a.seed, z_scale=0.5)
        if use_meta:
            field.load_state_dict(meta_state)
        r = train(
            field,
            TensorSampler(tr_coords, tr_vals, seed=a.seed, device=device),
            TrainConfig(steps=a.e1_steps, batch_size=min(a.batch, len(tr_coords)),
                        lr=1e-4, lr_final=1e-5, seed=a.seed, device=device),
            verbose=False,
        )
        pred = reconstruct_volume(field, crop.grid(slices=test_z, frames=[0]), device=device)
        out["methods"][tag] = {**evaluate(pred, gt, heart), "seconds": r.seconds}
        print(f"  [E1 {crop.patient}] {tag:22s} heart={out['methods'][tag]['psnr_heart']:.2f} dB "
              f"(interp={out['linear_interp']['psnr_heart']:.2f} dB)", flush=True)
    return out


def main():
    a = parse_args()
    os.makedirs(a.out, exist_ok=True)
    device = resolve_device(a.device)
    all_dirs = P.find_patients(a.data_root)
    heldout_set = set(a.heldout)

    train_dirs = [d for d in all_dirs if P.patient_name(d) not in heldout_set]
    test_dirs = [d for d in all_dirs if P.patient_name(d) in heldout_set]
    if not test_dirs:
        raise SystemExit(f"none of heldout {a.heldout} found under {a.data_root}")

    print(f"Reptile Meta-INR benchmark | device={device} | meta-train={len(train_dirs)} patients | "
          f"held-out={[P.patient_name(d) for d in test_dirs]}", flush=True)

    # 1. Meta-train or load meta checkpoint
    meta_model = build_field("siren", "periodic_matched", 0.1, 30, a.width, a.layers, 30.0, a.seed, z_scale=0.5)
    meta_info = {}
    if os.path.exists(a.meta_ckpt) and not a.retrain_meta and not a.quick:
        ckpt = torch.load(a.meta_ckpt, map_location="cpu", weights_only=False)
        meta_model.load_state_dict(ckpt["state_dict"])
        meta_info = {"loaded_from": a.meta_ckpt, "n_patients": len(ckpt.get("patients", []))}
        print(f"Loaded meta-checkpoint from {a.meta_ckpt}", flush=True)
    else:
        print(f"Loading {len(train_dirs)} meta-train patients (canonical heart crops)...", flush=True)
        train_crops = [load_canonical_crop(d) for d in (train_dirs[:4] if a.quick else train_dirs)]
        cfg = ReptileConfig(meta_iters=a.meta_iters, inner_steps=a.inner_steps, inner_batch=a.batch,
                            inner_lr=2e-4, seed=a.seed, device=device, log_every=max(a.meta_iters // 10, 1))
        save_path = None if a.quick else a.meta_ckpt
        meta_info = reptile_train(meta_model, train_crops, cfg, checkpoint_path=save_path, verbose=True)

    meta_state = {k: v.detach().cpu().clone() for k, v in meta_model.state_dict().items()}

    # 2. Evaluate on held-out patients
    e2_results, e1_results = [], []
    for d in test_dirs:
        crop = load_canonical_crop(d)
        print(f"\n=== Held-out {crop.patient} ({crop.group}) ===", flush=True)
        e2_r = eval_e2_patient(crop, meta_state, a, device)
        e1_r = eval_e1_patient(crop, meta_state, a, device)
        e2_results.append(e2_r)
        e1_results.append(e1_r)
        plot_convergence(
            os.path.join(a.out, f"meta_convergence_{crop.patient}.png"),
            e2_r["curves"],
            e2_r["linear_interp"]["psnr_heart"],
            f"Adaptation Speed on Held-Out {crop.patient} ({crop.group}): Random vs Reptile Meta-Init",
        )

    payload = {"meta": meta_info, "e2": e2_results, "e1": e1_results}
    with open(os.path.join(a.out, "meta_benchmark.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    L = ["# Reptile Meta-Learning Benchmark (4D Cardiac Neural Fields)", "",
         f"Meta-trained on **{meta_info.get('n_patients', '?')}** ACDC patients (heart-centred canonical coordinates, "
         f"ED phase-aligned, `[0, 99.5]` percentile normalisation). Strictly held-out test patients: "
         f"{', '.join(r['patient'] for r in e2_results)}.", "",
         "## E2: Hidden Frames (stride=4) — Final Quality & Convergence Speed", "",
         "| patient | group | interp. | random @500 | meta @500 | random final | meta final | meta+VarPro+reg | meta+VarPro blend |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in e2_results:
        def at500(k):
            return next((c["psnr_heart"] for c in r["curves"][k] if c["step"] == 500),
                        r["curves"][k][0]["psnr_heart"])
        L.append(
            f"| {r['patient']} | {r['group']} | {r['linear_interp']['psnr_heart']:.2f} | "
            f"{at500('random_init_siren'):.2f} | {at500('reptile_meta_siren'):.2f} | "
            f"{r['methods']['random_init_siren']['psnr_heart']:.2f} | "
            f"{r['methods']['reptile_meta_siren']['psnr_heart']:.2f} | "
            f"{r['methods']['reptile_meta_varpro_reg']['psnr_heart']:.2f} | "
            f"{r['methods']['reptile_meta_varpro_reg']['blend_psnr_heart']:.2f} |"
        )

    L += ["", "## E1: Hidden Slices (20 mm gap, ED frame)", "",
          "| patient | interp. | random SIREN | Reptile Meta-SIREN | gain (Meta - Random) |",
          "|---|---|---|---|---|"]
    for r in e1_results:
        rn = r["methods"]["random_init_siren"]["psnr_heart"]
        mt = r["methods"]["reptile_meta_siren"]["psnr_heart"]
        L.append(f"| {r['patient']} | {r['linear_interp']['psnr_heart']:.2f} | {rn:.2f} | {mt:.2f} | {mt - rn:+.2f} dB |")

    md = "\n".join(L) + "\n"
    with open(os.path.join(a.out, "META_BENCHMARK.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print("\n" + md)
    print(f"Saved -> {a.out}")


if __name__ == "__main__":
    main()
