"""Sliding-window ink map from a fine-tuned model (Hann-weighted blending, valid surface only)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import tifffile
import torch

from .patches import SIZE, normalize


def _hann2d(n: int = SIZE) -> np.ndarray:
    h = np.hanning(n + 2)[1:-1].astype(np.float32)   # never exactly 0, so border pixels still count
    return np.outer(h, h)


def _positions(n: int, stride: int) -> list[int]:
    if n <= SIZE:
        return [0]
    return sorted(set(list(range(0, n - SIZE + 1, stride)) + [n - SIZE]))


def _full_valid(valid: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    v = np.asarray(valid).astype(bool)
    if v.shape == tuple(shape):
        return v
    fy, fx = -(-shape[0] // v.shape[0]), -(-shape[1] // v.shape[1])
    return np.repeat(np.repeat(v, fy, 0), fx, 1)[: shape[0], : shape[1]]


@torch.no_grad()
def predict_map(model, read_window, shape: tuple[int, int], valid: np.ndarray, stride: int = 32, batch: int = 256,
                device="cpu", progress=None) -> np.ndarray:
    """uint8 ink probability (0..255) for every pixel; 0 outside `valid` (full or 1/8 resolution)."""
    h, w = int(shape[0]), int(shape[1])
    vfull = _full_valid(valid, (h, w))
    acc = np.zeros((h, w), np.float32)
    wsum = np.zeros((h, w), np.float32)
    win = _hann2d()
    jobs = [(y, x) for y in _positions(h, stride) for x in _positions(w, stride) if vfull[y:y + SIZE, x:x + SIZE].any()]
    model.eval()
    dev = torch.device(device)
    model.to(dev)
    for i in range(0, len(jobs), batch):
        part = jobs[i:i + batch]
        xb = torch.from_numpy(np.stack([normalize(read_window(y, x)) for y, x in part])).to(dev)
        prob = torch.sigmoid(model(xb))
        prob = torch.nn.functional.interpolate(prob, size=(SIZE, SIZE), mode="bilinear", align_corners=False)
        prob = prob[:, 0].float().cpu().numpy()
        for (y, x), p in zip(part, prob):
            ph, pw = min(SIZE, h - y), min(SIZE, w - x)
            acc[y:y + ph, x:x + pw] += p[:ph, :pw] * win[:ph, :pw]
            wsum[y:y + ph, x:x + pw] += win[:ph, :pw]
        if progress:
            progress(min(i + batch, len(jobs)), len(jobs))
    out = np.zeros((h, w), np.uint8)
    m = (wsum > 0) & vfull
    out[m] = np.clip(np.rint(acc[m] / wsum[m] * 255), 0, 255).astype(np.uint8)
    if progress and not jobs:
        progress(0, 0)
    return out


def write_prediction_tif(path: Path, pred: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(path, np.asarray(pred, np.uint8), tile=(256, 256), compression="zlib")
