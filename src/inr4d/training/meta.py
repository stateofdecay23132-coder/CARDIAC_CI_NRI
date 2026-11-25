"""Reptile Meta-Learning for 4D Cardiac Neural Fields (Nichol et al., 2018; Tancik et al., CVPR 2021).

Learns a transferable cardiac prior (meta-initialisation theta_0) across a cohort of ACDC
patients so that adapting to a brand-new held-out patient:
  1. Converges 5-20x faster than random initialisation;
  2. Improves generalisation inside unseen spatial (E1) and temporal (E2) gaps without
     restricting the patient-specific fine-tuning capacity (all weights remain free).

Key alignment choices required for cardiac MRI meta-learning:
  * Heart-centred canonical coordinates: the heart crop (r0:r1, c0:c1, 0:D) is mapped to
    [-1, 1]^3 centred on the heart, not on the full thorax field-of-view.
  * Cardiac phase alignment: frame index is cyclically shifted so ED (from Info.cfg)
    always sits at phase phi = 0.
  * Robust [0, 99.5] percentile intensity normalisation: removes up to 7.6x single-voxel
    outliers that otherwise corrupt gradients across patients.
"""

from __future__ import annotations

import copy
import math
import os
import time
from dataclasses import dataclass

import numpy as np
import torch

from inr4d.data import patients as P
from inr4d.data import sampling as S
from inr4d.data.acdc import load_acdc_patient
from inr4d.training.trainer import TensorSampler, resolve_device


@dataclass
class CanonicalCrop:
    """Heart-centred, ED-phase-aligned, percentile-normalised 4D cardiac crop for one patient."""
    patient: str
    group: str
    block: np.ndarray            # [h, w, D, T] float32 in [-1, 1], phase-shifted so index 0 == ED
    heart_mask: np.ndarray       # [h, w, D] bool
    spacing: tuple[float, float, float]
    ed_original: int
    crop: tuple[int, int, int, int]

    def grid(self, slices=None, frames=None) -> np.ndarray:
        """Canonical [-1, 1]^4 coordinate grid [h, w, len(slices), len(frames), 4]."""
        h, w, d, t = self.block.shape
        sl = np.arange(d, dtype=np.float64) if slices is None else np.asarray(slices, dtype=np.float64)
        fr = np.arange(t, dtype=np.float64) if frames is None else np.asarray(frames, dtype=np.float64)
        ax_r = np.linspace(-1.0, 1.0, h, dtype=np.float32) if h > 1 else np.zeros(1, np.float32)
        ax_c = np.linspace(-1.0, 1.0, w, dtype=np.float32) if w > 1 else np.zeros(1, np.float32)
        ax_z = (2.0 * sl / max(d - 1, 1) - 1.0).astype(np.float32) if d > 1 else np.zeros_like(sl, np.float32)
        ax_t = (2.0 * fr / max(t - 1, 1) - 1.0).astype(np.float32) if t > 1 else np.zeros_like(fr, np.float32)
        g = np.meshgrid(ax_r, ax_c, ax_z, ax_t, indexing="ij")
        return np.stack(g, axis=-1).astype(np.float32)

    def select(self, slices=None, frames=None) -> tuple[np.ndarray, np.ndarray]:
        d, t = self.block.shape[2], self.block.shape[3]
        sl = np.arange(d, dtype=int) if slices is None else np.asarray(slices, dtype=int)
        fr = np.arange(t, dtype=int) if frames is None else np.asarray(frames, dtype=int)
        coords = self.grid(sl, fr).reshape(-1, 4)
        vals = self.block[:, :, sl][:, :, :, fr].reshape(-1, 1).astype(np.float32)
        return coords, vals


def load_canonical_crop(patient_path: str, pad: int = 12, percentiles=(0.0, 99.5)) -> CanonicalCrop:
    """Load an ACDC patient into heart-centred, ED-aligned, robustly normalised form."""
    vol = load_acdc_patient(patient_path)
    info = S.read_info(patient_path)
    labels = S.load_labels(patient_path)
    H, W, D, T = vol.data.shape
    heart3d = S.heart_mask(labels, (H, W, D))
    crop = S.heart_crop(heart3d, pad=pad, square=True)
    r0, r1, c0, c1 = crop

    norm = S.Normaliser.from_volume(vol, percentiles=percentiles)
    blk = S.block(vol, norm, crop)                             # [h, w, D, T]
    ed = int(info.get("ED", 1)) - 1
    if 0 < ed < T:
        blk = np.roll(blk, -ed, axis=3)                        # align ED -> index 0
    return CanonicalCrop(
        patient=P.patient_name(patient_path),
        group=str(info.get("Group", "-")),
        block=blk.astype(np.float32),
        heart_mask=heart3d[r0:r1, c0:c1].copy(),
        spacing=tuple(float(s) for s in vol.spacing),
        ed_original=ed,
        crop=crop,
    )


@dataclass
class ReptileConfig:
    meta_iters: int = 150
    inner_steps: int = 200
    inner_batch: int = 8192
    inner_lr: float = 2e-4
    meta_lr_start: float = 0.5
    meta_lr_end: float = 0.05
    seed: int = 0
    device: str = "auto"
    log_every: int = 15


def reptile_train(
    meta_model: torch.nn.Module,
    crops: list[CanonicalCrop],
    cfg: ReptileConfig,
    checkpoint_path: str | None = None,
    verbose: bool = True,
) -> dict:
    """Run Reptile meta-training across `crops`, updating `meta_model` in-place.

    Note: `meta_model` should use a phase-consistent time encoding (`periodic_matched` or
    `scaled`) with `num_frames` nominal (periodic phase on [-1, 1] is independent of T!).
    """
    if not crops:
        raise ValueError("crops must be non-empty")
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    device = resolve_device(cfg.device)
    meta_model.to(device)

    # Pre-build lightweight CPU tensors for each training patient
    cached = []
    for c in crops:
        coords, vals = c.select()
        cached.append((c.patient, coords, vals))

    t0 = time.time()
    history = {"iter": [], "inner_mse_start": [], "inner_mse_end": [], "meta_lr": []}

    for it in range(1, cfg.meta_iters + 1):
        frac = (it - 1) / max(cfg.meta_iters - 1, 1)
        meta_lr = cfg.meta_lr_start + frac * (cfg.meta_lr_end - cfg.meta_lr_start)

        p_idx = int(rng.integers(0, len(cached)))
        pname, coords, vals = cached[p_idx]

        # Clone meta-parameters into an inner task model
        task_model = copy.deepcopy(meta_model).to(device)
        task_model.train()
        opt = torch.optim.Adam(task_model.parameters(), lr=cfg.inner_lr)
        sampler = TensorSampler(coords, vals, seed=cfg.seed + it, device=device)

        mse_start = None
        mse_end = 0.0
        for step in range(1, cfg.inner_steps + 1):
            x, y = sampler.sample(min(cfg.inner_batch, len(sampler)))
            pred = task_model(x)
            loss = torch.mean((pred - y) ** 2)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            val = float(loss.item())
            if mse_start is None:
                mse_start = val
            mse_end = val

        # Reptile outer update: theta <- theta + meta_lr * (theta_task - theta)
        with torch.no_grad():
            for p_meta, p_task in zip(meta_model.parameters(), task_model.parameters()):
                p_meta.data.add_(p_task.data - p_meta.data, alpha=meta_lr)

        if it % cfg.log_every == 0 or it == 1 or it == cfg.meta_iters:
            psnr_s = 10.0 * math.log10(4.0 / max(mse_start or 1e-12, 1e-12))
            psnr_e = 10.0 * math.log10(4.0 / max(mse_end, 1e-12))
            history["iter"].append(it)
            history["inner_mse_start"].append(mse_start)
            history["inner_mse_end"].append(mse_end)
            history["meta_lr"].append(meta_lr)
            if verbose:
                el = time.time() - t0
                eta = el / it * (cfg.meta_iters - it)
                print(f"  meta {it:4d}/{cfg.meta_iters} ({pname})  "
                      f"PSNR {psnr_s:5.2f} -> {psnr_e:5.2f} dB  "
                      f"meta_lr={meta_lr:.2f}  {el:5.0f}s elapsed (~{eta:4.0f}s left)", flush=True)

    seconds = time.time() - t0
    if checkpoint_path:
        os.makedirs(os.path.dirname(os.path.abspath(checkpoint_path)), exist_ok=True)
        state = {k: v.detach().cpu() for k, v in meta_model.state_dict().items()}
        torch.save({
            "state_dict": state,
            "history": history,
            "patients": [c.patient for c in crops],
            "seconds": seconds,
        }, checkpoint_path)
    return {"history": history, "seconds": seconds, "n_patients": len(crops)}
