"""Zero-Label Cross-Patient 2D Cardiac U-Net (nnU-Net-style physical-spacing resampling).

Resamples any incoming cardiac MRI slice to a canonical in-plane spacing (1.5 mm) and
192x192 field-of-view, applies robust per-slice [p1, p99] normalisation, and predicts
4-class anatomical probabilities (0=BG, 1=RV, 2=MYO, 3=LV) on brand-new UNLABELLED
patients without requiring any manual crop, ROI, or threshold at test time.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from torch import nn


class _ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        g = min(8, c_out)
        while c_out % g != 0:
            g -= 1
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
            nn.GroupNorm(g, c_out),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
            nn.GroupNorm(g, c_out),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CardiacUNet2D(nn.Module):
    """Compact 4-level 2D U-Net (~1.1M params at base=24) for 4-class cardiac MRI segmentation."""

    def __init__(self, in_channels: int = 1, num_classes: int = 4, base: int = 24):
        super().__init__()
        self.enc1 = _ConvBlock(in_channels, base)
        self.enc2 = _ConvBlock(base, base * 2)
        self.enc3 = _ConvBlock(base * 2, base * 4)
        self.enc4 = _ConvBlock(base * 4, base * 8)
        self.bot = _ConvBlock(base * 8, base * 16)

        self.up4 = nn.ConvTranspose2d(base * 16, base * 8, 2, stride=2)
        self.dec4 = _ConvBlock(base * 16, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.dec3 = _ConvBlock(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = _ConvBlock(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = _ConvBlock(base * 2, base)
        self.head = nn.Conv2d(base, num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        e4 = self.enc4(F.max_pool2d(e3, 2))
        b = self.bot(F.max_pool2d(e4, 2))

        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


def dice_ce_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Combined multi-class soft Dice (foreground classes 1..3) + foreground-weighted Cross-Entropy."""
    w = logits.new_tensor([0.25, 1.5, 1.5, 1.5]) if logits.shape[1] == 4 else None
    ce = F.cross_entropy(logits, targets, weight=w)
    probs = F.softmax(logits, dim=1)
    onehot = F.one_hot(targets, num_classes=logits.shape[1]).permute(0, 3, 1, 2).float()
    # Soft Dice over cardiac structures (RV=1, MYO=2, LV=3)
    p_fg = probs[:, 1:]
    t_fg = onehot[:, 1:]
    inter = torch.sum(p_fg * t_fg, dim=(0, 2, 3))
    denom = torch.sum(p_fg + t_fg, dim=(0, 2, 3))
    dice_loss = 1.0 - torch.mean((2.0 * inter + eps) / (denom + eps))
    return 0.5 * ce + 0.5 * dice_loss


# --------------------------------------------------------------------------- Physical resampling helpers

def _normalise_slice(img2d: np.ndarray) -> np.ndarray:
    x = np.asarray(img2d, dtype=np.float32)
    lo, hi = np.percentile(x, [1.0, 99.0])
    x = np.clip(x, float(lo), float(hi)).astype(np.float32)
    std = float(x.std())
    return ((x - float(x.mean())) / max(std, 1e-5)).astype(np.float32)


def resample_slice_to_canonical(
    img2d: np.ndarray,
    spacing_xy: tuple[float, float],
    target_spacing: float = 1.5,
    target_size: int = 192,
    order: int = 1,
) -> tuple[np.ndarray, dict]:
    """Resample 2D slice to fixed physical spacing (`target_spacing` mm) and centre-crop/pad to `target_size`."""
    arr = np.asarray(img2d, dtype=np.float32)
    h, w = arr.shape
    zx = float(spacing_xy[0]) / float(target_spacing)
    zy = float(spacing_xy[1]) / float(target_spacing)
    res = ndimage.zoom(arr, (zx, zy), order=order)
    rh, rw = res.shape

    out = np.zeros((target_size, target_size), dtype=np.float32)
    # Source crop window & destination paste window (exact centre alignment)
    sr0 = max(0, (rh - target_size) // 2)
    sc0 = max(0, (rw - target_size) // 2)
    dr0 = max(0, (target_size - rh) // 2)
    dc0 = max(0, (target_size - rw) // 2)
    ch = min(rh, target_size)
    cw = min(rw, target_size)
    out[dr0 : dr0 + ch, dc0 : dc0 + cw] = res[sr0 : sr0 + ch, sc0 : sc0 + cw]

    meta = {
        "orig_shape": (h, w),
        "res_shape": (rh, rw),
        "sr0": sr0, "sc0": sc0, "dr0": dr0, "dc0": dc0, "ch": ch, "cw": cw,
    }
    return out, meta


def invert_canonical_probs(probs_c_hw: np.ndarray, meta: dict) -> np.ndarray:
    """Map canonical [C, S, S] probability maps back to original [C, H, W] slice grid."""
    C = probs_c_hw.shape[0]
    rh, rw = meta["res_shape"]
    h, w = meta["orig_shape"]
    sr0, sc0, dr0, dc0, ch, cw = meta["sr0"], meta["sc0"], meta["dr0"], meta["dc0"], meta["ch"], meta["cw"]

    out = np.zeros((C, h, w), dtype=np.float32)
    for c in range(C):
        canvas = np.zeros((rh, rw), dtype=np.float32)
        if c == 0:
            canvas[:] = 1.0  # background outside canonical FOV
        canvas[sr0 : sr0 + ch, sc0 : sc0 + cw] = probs_c_hw[c, dr0 : dr0 + ch, dc0 : dc0 + cw]
        out[c] = ndimage.zoom(canvas, (h / float(rh), w / float(rw)), order=1)
    denom = np.maximum(out.sum(axis=0, keepdims=True), 1e-6)
    return out / denom


def keep_largest_components_3d(labels_3d: np.ndarray) -> np.ndarray:
    """Post-process 3D predicted labels [H, W, D] by keeping the largest 3D component per chamber."""
    out = np.zeros_like(labels_3d, dtype=np.int16)
    for code in (1, 2, 3):
        m = labels_3d == code
        if not m.any():
            continue
        lab, n = ndimage.label(m)
        if n == 1:
            out[m] = code
        else:
            sizes = ndimage.sum(m, lab, index=np.arange(1, n + 1))
            out[lab == (1 + int(np.argmax(sizes)))] = code
    return out


@torch.no_grad()
def segment_volume_4d(
    model: CardiacUNet2D,
    vol4d: np.ndarray,
    spacing: tuple[float, float, float],
    target_spacing: float = 1.5,
    target_size: int = 192,
    batch_size: int = 32,
    device: str = "cpu",
    postprocess: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Zero-label 4D inference: [H, W, D, T] raw MRI -> (probs [4, H, W, D, T], labels [H, W, D, T])."""
    arr = np.asarray(vol4d, dtype=np.float32)
    H, W, D, T = arr.shape
    sx, sy = float(spacing[0]), float(spacing[1])
    model.eval()
    dev = torch.device(device)
    model.to(dev)

    # Prepare all D*T slices in canonical 192x192 space
    slices_in = []
    meta = None
    for t in range(T):
        for z in range(D):
            can, m = resample_slice_to_canonical(arr[:, :, z, t], (sx, sy), target_spacing, target_size, order=1)
            meta = m
            slices_in.append(_normalise_slice(can))
    X = np.stack(slices_in, axis=0)[:, None, :, :].astype(np.float32)  # [D*T, 1, S, S]

    probs_can = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i : i + batch_size]).to(dev)
        pb = F.softmax(model(xb), dim=1).cpu().numpy()
        probs_can.append(pb)
    probs_can = np.concatenate(probs_can, axis=0)              # [D*T, 4, S, S]

    probs_4d = np.empty((4, H, W, D, T), dtype=np.float32)
    idx = 0
    for t in range(T):
        for z in range(D):
            probs_4d[:, :, :, z, t] = invert_canonical_probs(probs_can[idx], meta)
            idx += 1

    labels_4d = np.argmax(probs_4d, axis=0).astype(np.int16)   # [H, W, D, T]
    if postprocess:
        for t in range(T):
            labels_4d[..., t] = keep_largest_components_3d(labels_4d[..., t])
    return probs_4d, labels_4d
