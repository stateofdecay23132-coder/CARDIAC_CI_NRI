"""Multi-head 4D Cardiac Neural Field: joint continuous intensity + anatomical segmentation.

Learns a shared spatiotemporal representation from ALL MRI frames (intensity head) together
with the sparse expert labels at ED and ES (4-class segmentation head: BG, RV, MYO, LV),
plus temporal smoothness regularisation on the segmentation probabilities at unseen frames.

This eliminates reliance on brittle scalar blood thresholds and dilated GT ROIs during
3D/4D heart reconstruction.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from inr4d.models.siren import SIREN
from inr4d.models.temporal import TimeEncoding


class MultiHeadCardiacField(nn.Module):
    """Shared SIREN trunk with two linear heads: intensity [B, 1] and class logits [B, 4]."""

    def __init__(
        self,
        time_mode: str = "periodic_matched",
        time_scale: float = 0.1,
        num_frames: int = 30,
        z_scale: float = 0.5,
        hidden_features: int = 256,
        hidden_layers: int = 3,
        omega_0: float = 30.0,
        num_classes: int = 4,
    ):
        super().__init__()
        self.encoding = TimeEncoding(time_mode, time_scale, num_frames, z_scale)
        self.backbone = SIREN(
            in_features=self.encoding.out_features,
            hidden_features=hidden_features,
            hidden_layers=hidden_layers,
            out_features=1,
            first_omega_0=omega_0,
            hidden_omega_0=omega_0,
        )
        self.seg_head = nn.Linear(hidden_features, num_classes)
        bound = math.sqrt(6.0 / hidden_features) / omega_0
        with torch.no_grad():
            self.seg_head.weight.uniform_(-bound, bound)
            self.seg_head.bias.zero_()

    def forward_both(self, coords: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.backbone.body(self.encoding(coords))
        intensity = self.backbone.head(feat)
        logits = self.seg_head(feat)
        return intensity, logits

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        """Default forward returns intensity [B, 1] (drop-in compatible with reconstruct_volume)."""
        return self.forward_both(coords)[0]

    @torch.no_grad()
    def predict_labels(self, coords: np.ndarray, chunk: int = 65536, device=None) -> np.ndarray:
        """Predict continuous class labels {0, 1, 2, 3} on arbitrary (x,y,z,t) coordinates."""
        if device is None:
            device = next(self.parameters()).device
        was_train = self.training
        self.eval()
        out = []
        for i in range(0, len(coords), chunk):
            c = torch.as_tensor(coords[i:i + chunk], dtype=torch.float32, device=device)
            _, logits = self.forward_both(c)
            out.append(torch.argmax(logits, dim=-1).cpu().numpy().astype(np.int16))
        if was_train:
            self.train()
        return np.concatenate(out) if out else np.zeros(0, np.int16)


def train_multihead(
    model: MultiHeadCardiacField,
    int_coords: np.ndarray,
    int_values: np.ndarray,
    seg_coords: np.ndarray,
    seg_labels: np.ndarray,
    steps: int = 4000,
    batch_size: int = 8192,
    seg_batch: int = 4096,
    lr: float = 1e-4,
    seg_weight: float = 0.25,
    smooth_seg_weight: float = 0.05,
    seed: int = 0,
    device: str = "auto",
) -> dict:
    """Jointly train intensity (all frames) and continuous 4D segmentation (ED + ES + temporal smoothness)."""
    from inr4d.training.trainer import resolve_device

    torch.manual_seed(seed)
    dev = torch.device(resolve_device(device))
    model.to(dev)
    ic = torch.as_tensor(int_coords, dtype=torch.float32, device=dev)
    iv = torch.as_tensor(int_values, dtype=torch.float32, device=dev).reshape(-1, 1)
    sc = torch.as_tensor(seg_coords, dtype=torch.float32, device=dev)
    sl = torch.as_tensor(seg_labels, dtype=torch.long, device=dev).reshape(-1)

    # Inverse-frequency class weights so small chambers (RV/MYO/LV) are not drowned by background
    counts = torch.bincount(sl, minlength=4).float().clamp_min(1.0)
    cls_w = (counts.sum() / (4.0 * counts)).clamp(0.5, 8.0)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    model.train()
    hist = {"mse": [], "ce": []}

    for step in range(1, steps + 1):
        frac = (step - 1) / max(steps - 1, 1)
        cur_lr = (lr / 10.0) + 0.5 * (lr - lr / 10.0) * (1.0 + math.cos(math.pi * frac))
        for g in opt.param_groups:
            g["lr"] = cur_lr

        idx_i = torch.randint(len(ic), (min(batch_size, len(ic)),), generator=gen).to(dev)
        idx_s = torch.randint(len(sc), (min(seg_batch, len(sc)),), generator=gen).to(dev)

        pred_i, _ = model.forward_both(ic[idx_i])
        mse = F.mse_loss(pred_i, iv[idx_i])

        _, logits_s = model.forward_both(sc[idx_s])
        ce = F.cross_entropy(logits_s, sl[idx_s], weight=cls_w)
        loss = mse + seg_weight * ce

        if smooth_seg_weight > 0.0:
            # Temporal smoothness of class probabilities at random intermediate times
            n_sm = min(1024, len(idx_s))
            c0 = sc[idx_s[:n_sm]].clone()
            dt = 0.05
            c0[:, 3] = torch.empty(n_sm, device=dev).uniform_(-1.0 + dt, 1.0 - dt)
            cp = c0.clone()
            cp[:, 3] = c0[:, 3] + dt
            _, l0 = model.forward_both(c0)
            _, lp = model.forward_both(cp)
            p0 = F.softmax(l0, dim=-1)
            pp = F.softmax(lp, dim=-1)
            loss = loss + smooth_seg_weight * F.mse_loss(pp, p0)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        if step % max(steps // 10, 1) == 0 or step == steps:
            hist["mse"].append(float(mse.item()))
            hist["ce"].append(float(ce.item()))

    return hist
