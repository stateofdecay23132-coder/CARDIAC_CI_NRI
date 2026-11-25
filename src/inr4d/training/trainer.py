"""Training loop: Adam with cosine LR, optional GPU-resident importance sampling,
robust losses (MSE / L1 / Charbonnier), interior derivative regularisation (d2/dt2, d2/dz2),
model-native regularisation (e.g. K-Planes TV), and Golub-Pereyra Variable Projection (VarPro).

train(model, data, cfg) works with anything that has .sample(n) -> (coords, values)
(CoordinateDataset or TensorSampler below).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch


@dataclass
class TrainConfig:
    steps: int = 3000
    batch_size: int = 16384
    lr: float = 1e-4
    lr_final: float = 1e-5        # cosine decay from lr to lr_final
    log_every: int = 100
    seed: int = 0
    threads: int | None = None    # torch CPU threads; None = torch default
    device: str = "cpu"           # "cpu", "cuda", "xpu" or "auto" (see resolve_device)
    # --- Upgraded loss, regularisation, and solver options (backward-compatible defaults) ---
    loss_type: str = "mse"        # "mse" | "l1" | "charbonnier"
    charbonnier_eps: float = 1e-3
    weight_decay: float = 0.0
    reg_t2: float = 0.0           # weight on E[(d^2 f / dt^2)^2] at random interior t
    reg_z2: float = 0.0           # weight on E[(d^2 f / dz^2)^2] at random interior z
    reg_points: int = 2048
    reg_dt: float = 0.04
    reg_dz: float = 0.08
    varpro_every: int = 0         # Golub-Pereyra Variable Projection interval (0 = off)
    varpro_lambda: float = 1e-4   # ridge regularisation for linear head solve
    varpro_samples: int = 32768   # points used for exact least-squares head solve


@dataclass
class TrainResult:
    checkpoint_path: str | None
    history: dict = field(default_factory=dict)
    seconds: float = 0.0


def resolve_device(name="auto") -> str:
    """'auto' -> 'cuda' (NVIDIA, e.g. Colab T4) if available, else 'xpu' (Intel GPU) if available,
    else 'cpu'. Any other value is returned unchanged."""
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    return "cpu"


def compute_motion_weights(block_hwdt: np.ndarray, floor: float = 0.25) -> np.ndarray:
    """Importance weights per voxel proportional to temporal std across frames (+ floor).

    block_hwdt: [H, W, D, T] -> flat float32 weights [H*W*D*T] with mean 1.0.
    Highlights the beating heart walls instead of static lung/chest background.
    """
    arr = np.asarray(block_hwdt, dtype=np.float32)
    if arr.ndim != 4:
        raise ValueError(f"expected [H, W, D, T], got {arr.shape}")
    t_std = arr.std(axis=3)                                    # [H, W, D]
    scale = float(np.percentile(t_std, 95)) + 1e-6
    w3d = floor + (t_std / scale)
    w4d = np.broadcast_to(w3d[..., None], arr.shape).reshape(-1).astype(np.float32)
    return w4d / float(w4d.mean())


class TensorSampler:
    """Random mini-batches from in-memory arrays, with optional device residency and
    motion-weighted importance sampling (using CDF + searchsorted, safe for >2^24 points)."""

    def __init__(self, coords, values, seed=0, weights=None, device=None):
        self.coords = torch.as_tensor(np.asarray(coords), dtype=torch.float32)
        self.values = torch.as_tensor(np.asarray(values), dtype=torch.float32).reshape(-1, 1)
        self.seed = int(seed)
        self._device = torch.device("cpu")
        self.gen = torch.Generator(device="cpu").manual_seed(self.seed)
        self.cdf: torch.Tensor | None = None
        if weights is not None:
            w = np.asarray(weights, dtype=np.float64).reshape(-1)
            if w.shape[0] != len(self.coords):
                raise ValueError("weights length must match coords")
            w = np.clip(w, 0.0, None)
            total = float(w.sum())
            if total > 0:
                cdf = np.cumsum(w) / total
                cdf[-1] = 1.0
                self.cdf = torch.from_numpy(cdf.astype(np.float32))
        if device is not None:
            self.to(device)

    def to(self, device):
        dev = torch.device(device)
        if dev != self._device:
            self.coords = self.coords.to(dev)
            self.values = self.values.to(dev)
            if self.cdf is not None:
                self.cdf = self.cdf.to(dev)
            self._device = dev
            # Generator on non-CPU devices works on CUDA/XPU; fall back safely if unsupported.
            try:
                self.gen = torch.Generator(device=dev).manual_seed(self.seed)
            except Exception:
                self.gen = torch.Generator(device="cpu").manual_seed(self.seed)
        return self

    def __len__(self):
        return len(self.coords)

    def sample(self, n):
        if self.cdf is None:
            if self.gen.device == self._device:
                idx = torch.randint(len(self.coords), (n,), generator=self.gen, device=self._device)
            else:
                idx = torch.randint(len(self.coords), (n,), generator=self.gen).to(self._device)
        else:
            if self.gen.device == self._device:
                u = torch.rand((n,), generator=self.gen, device=self._device)
            else:
                u = torch.rand((n,), generator=self.gen).to(self._device)
            idx = torch.searchsorted(self.cdf, u).clamp_(0, len(self.coords) - 1)
        return self.coords[idx], self.values[idx]


def _data_loss(pred: torch.Tensor, target: torch.Tensor, cfg: TrainConfig) -> torch.Tensor:
    diff = pred - target
    if cfg.loss_type == "mse":
        return torch.mean(diff * diff)
    if cfg.loss_type == "l1":
        return torch.mean(torch.abs(diff))
    if cfg.loss_type == "charbonnier":
        return torch.mean(torch.sqrt(diff * diff + cfg.charbonnier_eps ** 2))
    raise ValueError(f"unknown loss_type {cfg.loss_type!r}")


def _extract_features_and_head(model):
    """Return (feature_fn, linear_head) if the model has a linear output layer suitable for VarPro."""
    if hasattr(model, "features_and_head"):
        return model.features_and_head()
    net = getattr(model, "network", model)
    enc = getattr(model, "encoding", None)
    if hasattr(net, "body") and hasattr(net, "head") and isinstance(net.head, torch.nn.Linear):
        def feat_fn(x):
            h = enc(x) if enc is not None else x
            return net.body(h)
        return feat_fn, net.head
    return None, None


@torch.no_grad()
def varpro_step(model, data, n_samples=32768, ridge=1e-4, device="cpu") -> bool:
    """Golub-Pereyra Variable Projection step for a model with a linear final layer.

    Fixes nonlinear basis features Phi(X) and solves the exact ridge least-squares problem
        min_{w, b} || [Phi(X), 1] [w; b] - y ||_2^2 + ridge * ||w||_2^2
    in float64 via normal-equation Cholesky / QR (torch.linalg.lstsq / solve),
    following Golub & Van Loan Ch. 5-6.
    """
    feat_fn, head = _extract_features_and_head(model)
    if feat_fn is None or head is None:
        return False
    was_training = model.training
    model.eval()
    n = min(int(n_samples), len(data)) if hasattr(data, "__len__") else int(n_samples)
    x, y = data.sample(n)
    x = x.to(device, non_blocking=True)
    y = y.to(device, non_blocking=True)

    # Evaluate basis features in chunks to cap peak memory.
    feats = []
    chunk = 16384
    for i in range(0, len(x), chunk):
        feats.append(feat_fn(x[i:i + chunk]).detach())
    phi = torch.cat(feats, dim=0)                              # [N, F]
    ones = torch.ones((phi.shape[0], 1), dtype=phi.dtype, device=phi.device)
    A = torch.cat([phi, ones], dim=1).to(torch.float64)        # [N, F+1]
    b = y.to(torch.float64)                                    # [N, O]

    # Solve (A^T A + diag(ridge, ..., ridge, 0)) theta = A^T b in float64.
    ata = A.T @ A
    reg = torch.full((ata.shape[0],), float(ridge) * float(A.shape[0]), dtype=torch.float64, device=A.device)
    reg[-1] = 1e-12                                            # do not penalise bias
    ata = ata + torch.diag(reg)
    atb = A.T @ b
    try:
        theta = torch.linalg.solve(ata, atb)                   # [F+1, O]
    except RuntimeError:
        theta = torch.linalg.lstsq(ata, atb).solution

    head.weight.copy_(theta[:-1].T.to(head.weight.dtype))
    if head.bias is not None:
        head.bias.copy_(theta[-1].to(head.bias.dtype))
    if was_training:
        model.train()
    return True


def _interior_smoothness_loss(model, x_batch: torch.Tensor, cfg: TrainConfig) -> torch.Tensor:
    """Second-derivative smoothness penalty along t and/or z at random continuous interior points.

    Uses central finite differences (f(u+h) - 2 f(u) + f(u-h)) / h^2 so it works for every
    architecture (SIREN, K-Planes, WIRE, LowRankSIREN) without costly double autograd.
    """
    loss = x_batch.new_zeros(())
    n = min(int(cfg.reg_points), x_batch.shape[0])
    base = x_batch[:n].detach()
    if cfg.reg_t2 > 0.0 and base.shape[1] >= 4:
        c = base.clone()
        h = float(cfg.reg_dt)
        c[:, 3] = torch.empty(n, device=base.device).uniform_(-1.0 + h, 1.0 - h)
        cp = c.clone()
        cm = c.clone()
        cp[:, 3] = c[:, 3] + h
        cm[:, 3] = c[:, 3] - h
        d2t = (model(cp) - 2.0 * model(c) + model(cm)) / (h * h)
        loss = loss + float(cfg.reg_t2) * torch.mean(d2t * d2t)
    if cfg.reg_z2 > 0.0 and base.shape[1] >= 3:
        c = base.clone()
        h = float(cfg.reg_dz)
        z_lo = float(base[:, 2].min().item())
        z_hi = float(base[:, 2].max().item())
        if z_hi - z_lo > 2.5 * h:
            c[:, 2] = torch.empty(n, device=base.device).uniform_(z_lo + h, z_hi - h)
            cp = c.clone()
            cm = c.clone()
            cp[:, 2] = c[:, 2] + h
            cm[:, 2] = c[:, 2] - h
            d2z = (model(cp) - 2.0 * model(c) + model(cm)) / (h * h)
            loss = loss + float(cfg.reg_z2) * torch.mean(d2z * d2z)
    return loss


def train(model, data, cfg: TrainConfig, checkpoint_path=None, eval_fn=None,
          eval_every=None, verbose=True) -> TrainResult:
    """Fit model to data. eval_fn(model) -> dict is called every eval_every steps."""
    if cfg.threads:
        torch.set_num_threads(int(cfg.threads))
    torch.manual_seed(cfg.seed)
    device = resolve_device(cfg.device)
    model.to(device)
    if isinstance(data, TensorSampler):
        data.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    hist = {"step": [], "loss": [], "train_psnr": [], "eval": []}
    t0 = time.time()
    run = 0.0
    model.train()
    for step in range(1, cfg.steps + 1):
        frac = (step - 1) / max(cfg.steps - 1, 1)
        lr = cfg.lr_final + 0.5 * (cfg.lr - cfg.lr_final) * (1 + math.cos(math.pi * frac))
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = data.sample(cfg.batch_size)
        if x.device.type != torch.device(device).type:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        pred = model(x)
        mse_val = torch.mean((pred - y) ** 2)
        loss = mse_val if cfg.loss_type == "mse" else _data_loss(pred, y, cfg)
        if cfg.reg_t2 > 0.0 or cfg.reg_z2 > 0.0:
            loss = loss + _interior_smoothness_loss(model, x, cfg)
        if hasattr(model, "reg_loss"):
            loss = loss + model.reg_loss()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        if cfg.varpro_every and (step % cfg.varpro_every == 0 or step == cfg.steps):
            varpro_step(model, data, n_samples=cfg.varpro_samples,
                        ridge=cfg.varpro_lambda, device=device)

        val_for_psnr = float(mse_val.item())
        run = 0.9 * run + 0.1 * val_for_psnr if step > 1 else val_for_psnr
        if step % cfg.log_every == 0 or step == cfg.steps:
            hist["step"].append(step)
            hist["loss"].append(run)
            hist["train_psnr"].append(10 * math.log10(4.0 / max(run, 1e-12)))
            if verbose:
                el = time.time() - t0
                eta = el / step * (cfg.steps - step)
                print(f"  step {step:5d}/{cfg.steps}  mse {run:.2e}  "
                      f"~train PSNR {hist['train_psnr'][-1]:5.2f} dB  "
                      f"{el:6.0f}s elapsed, ~{eta:5.0f}s left", flush=True)
        if eval_fn is not None and eval_every and (step % eval_every == 0 or step == cfg.steps):
            hist["eval"].append({"step": step, **eval_fn(model)})
    seconds = time.time() - t0
    if checkpoint_path:
        state = {k: v.detach().cpu() for k, v in model.state_dict().items()}   # loads anywhere
        torch.save({"state_dict": state, "history": hist, "device": device}, checkpoint_path)
    return TrainResult(checkpoint_path, hist, seconds)
