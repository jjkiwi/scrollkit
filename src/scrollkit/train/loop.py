"""Fine-tune on labelled patches: masked Dice + smoothed BCE, AdamW, a wall-clock budget."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from .patches import PatchIndex, normalize, targets

SMOOTH = 0.25
MAX_SHIFT = 2


@dataclass
class TrainReport:
    epochs_done: int
    stopped_by_budget: bool
    val_f1: float | None
    val_loss: float | None
    one_class: bool
    history: list[dict] = field(default_factory=list)


def masked_loss(logits: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    wsum = weight.sum()
    if wsum <= 0:
        return logits.sum() * 0.0
    p = torch.sigmoid(logits)
    inter = (weight * p * target).sum()
    dice = 1 - (2 * inter + 1.0) / ((weight * p).sum() + (weight * target).sum() + 1.0)
    ts = target * (1 - SMOOTH) + 0.5 * SMOOTH
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, ts, reduction="none")
    return 0.5 * dice + 0.5 * (bce * weight).sum() / wsum


def _sample(reader, y, x, rng: np.random.Generator | None):
    """One patch -> (layers float (26,64,64), target (4,4), weight (4,4)); rng=None means no augmentation."""
    shift = int(rng.integers(-MAX_SHIFT, MAX_SHIFT + 1)) if rng is not None else 0
    try:
        layers, ink, notink = reader(y, x, shift)
    except (ValueError, IndexError):           # shifted window falls off the volume: no shift
        layers, ink, notink = reader(y, x, 0)
    img = normalize(layers)
    ink, notink = np.asarray(ink), np.asarray(notink)
    if rng is not None:
        k = int(rng.integers(4))
        img, ink, notink = (np.rot90(a, k, axes=(-2, -1)) for a in (img, ink, notink))
        if rng.random() < 0.5:
            img, ink, notink = (a[..., ::-1] for a in (img, ink, notink))
        img = img * rng.uniform(0.8, 1.2) + rng.uniform(-0.1, 0.1)
    t, w = targets(ink, notink)
    return np.ascontiguousarray(img, np.float32), t, w


def _batch(items):
    x = torch.from_numpy(np.stack([i[0] for i in items]))
    t = torch.from_numpy(np.stack([i[1] for i in items]))[:, None]
    w = torch.from_numpy(np.stack([i[2] for i in items]))[:, None]
    return x, t, w


def _balanced_order(pts: np.ndarray, has_ink: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One epoch's patch order, drawing patches with ink and ink-free patches equally often when both exist."""
    a, b = pts[has_ink], pts[~has_ink]
    if not len(a) or not len(b):
        return pts[rng.permutation(len(pts))]
    n = len(pts)
    pick = np.concatenate([a[rng.integers(len(a), size=n // 2)], b[rng.integers(len(b), size=n - n // 2)]])
    return pick[rng.permutation(n)]


@torch.no_grad()
def _validate(model, reader, pts, batch, device):
    if not len(pts):
        return None, None
    model.eval()
    tp = fp = fn = 0.0
    losses = []
    for i in range(0, len(pts), batch):
        x, t, w = _batch([_sample(reader, int(y), int(xx), None) for y, xx in pts[i:i + batch]])
        x, t, w = x.to(device), t.to(device), w.to(device)
        logits = model(x)
        losses.append(float(masked_loss(logits, t, w)))
        pred = (torch.sigmoid(logits) >= 0.5).float()
        pos = (t >= 0.5).float()
        tp += float((pred * pos * w).sum()); fp += float((pred * (1 - pos) * w).sum()); fn += float(((1 - pred) * pos * w).sum())
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else None
    return f1, float(np.mean(losses))


def fine_tune(model, reader, index: PatchIndex, budget_s: float, lr: float, epochs: int, batch: int,
              device, seed: int = 0) -> TrainReport:
    device = torch.device(device)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    rng = np.random.default_rng(seed)
    one_class = index.classes.get("ink", 0) == 0 or index.classes.get("notink", 0) == 0
    start = time.monotonic()
    history: list[dict] = []
    stopped = False
    done = 0
    f1 = vloss = None
    has_ink = np.array([np.asarray(reader(int(y), int(x), 0)[1]).any() for y, x in index.train], bool)
    for ep in range(epochs):
        model.train()
        order = _balanced_order(index.train, has_ink, rng)
        steps = math.ceil(len(order) / batch)
        losses = []
        for s in range(steps):
            if time.monotonic() - start > budget_s:
                stopped = True
                break
            x, t, w = _batch([_sample(reader, int(y), int(xx), rng) for y, xx in order[s * batch:(s + 1) * batch]])
            loss = masked_loss(model(x.to(device)), t.to(device), w.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        if stopped:
            break
        done = ep + 1
        f1, vloss = _validate(model, reader, index.val, batch, device)
        history.append({"epoch": done, "loss": float(np.mean(losses)) if losses else None, "val_loss": vloss,
                        "val_f1": f1, "seconds": round(time.monotonic() - start, 1)})
    return TrainReport(done, stopped, f1, vloss, one_class, history)
