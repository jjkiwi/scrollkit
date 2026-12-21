"""Where a label would teach the model most: places where it is unsure, inside text lines."""
from __future__ import annotations

import numpy as np

from ..textlines import band_masks, find_lines
from .patches import _components

SCALE = 8
LO, HI = round(0.35 * 255), round(0.65 * 255)
LABELLED_MAX = 0.5   # skip places whose cell is already at least half labelled


def _down(a: np.ndarray, f: int = SCALE) -> np.ndarray:
    h, w = a.shape
    H, W = -(-h // f), -(-w // f)
    pad = np.zeros((H * f, W * f), np.float32)
    pad[:h, :w] = a
    return pad.reshape(H, f, W, f).mean(axis=(1, 3))


def _bands(p8: np.ndarray, valid8: np.ndarray, voxel_um: float) -> np.ndarray | None:
    try:
        model = find_lines(np.clip(p8, 0, 255).astype(np.uint8), valid8, scale=SCALE, voxel_um=voxel_um)
        band, _ = band_masks(model, p8.shape, SCALE, valid8)
    except Exception:
        return None
    return band if band.any() else None


def uncertain_places(pred: np.ndarray, ink: np.ndarray, notink: np.ndarray, voxel_um: float, mid_layer: int,
                     n: int = 20, spacing_mm: float = 2.0, band: np.ndarray | None = None) -> list[dict]:
    """Top `n` unsure places (p in 0.35..0.65) inside text-line bands, at least `spacing_mm` apart.
    `band` (1/8 resolution) may be given; otherwise it is found from the map itself, and when no lines
    can be found the whole surface is used."""
    p8 = _down(pred.astype(np.float32))
    valid8 = _down((pred > 0).astype(np.float32)) > 0
    lab8 = _down(((ink > 0) | (notink > 0)).astype(np.float32))
    why = "unsure inside a text line"
    if band is None:
        band = _bands(p8, valid8, voxel_um)
    if band is None:
        band, why = valid8, "unsure (no text lines found)"
    # most pixels of the cell must be unsure: a cell straddling the edge of a sure stroke only averages to 0.5
    mid8 = _down(((pred >= LO) & (pred <= HI)).astype(np.float32))
    cand = band & valid8 & (mid8 >= 0.5) & (lab8 < LABELLED_MAX)
    comp = _components(cand)
    blobs = []
    for i in range(1, comp.max() + 1):
        ys, xs = np.nonzero(comp == i)
        pm = float(p8[ys, xs].mean())
        score = len(ys) * (1 - abs(pm - 127.5) / 127.5)
        blobs.append((score, float(xs.mean()) * SCALE + SCALE / 2, float(ys.mean()) * SCALE + SCALE / 2, pm / 255))
    blobs.sort(reverse=True)
    min_px = spacing_mm * 1000 / voxel_um
    out: list[dict] = []
    for _, x, y, p in blobs:
        if all(np.hypot(x - o["x"], y - o["y"]) >= min_px for o in out):
            out.append({"x": round(x, 1), "y": round(y, 1), "layer": int(mid_layer), "p": round(p, 3), "why": why})
            if len(out) >= n:
                break
    return out
