"""Turn label masks into training patches for the 64 px TimeSformer (numpy only)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SIZE = 64          # model input, px
CELL = 16          # one output logit covers 16x16 px (4x4 grid)
CLIP = 200         # same clip and scale as the official inference
SCALE = 255.0


def layer_window(depth: int, n: int = 26) -> tuple[int, int]:
    """`n` layers centred on the surface (the middle slice): (start, end exclusive)."""
    if depth < n:
        raise ValueError(f"surface volume has {depth} layers, the model needs {n}")
    start = (depth - n) // 2
    return start, start + n


def normalize(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x)
    if a.dtype == np.uint16:
        a = a >> 8
    return np.clip(a, 0, CLIP).astype(np.float32) / SCALE


def targets(ink: np.ndarray, notink: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """4x4 target (ink share of labelled px per 16x16 cell) and weight (1 where >= half the cell is labelled)."""
    g = SIZE // CELL
    i = ink.astype(bool).reshape(g, CELL, g, CELL).sum(axis=(1, 3)).astype(np.float32)
    n = notink.astype(bool).reshape(g, CELL, g, CELL).sum(axis=(1, 3)).astype(np.float32)
    lab = i + n
    w = (lab >= CELL * CELL / 2).astype(np.float32)
    t = np.where(lab > 0, i / np.maximum(lab, 1), 0).astype(np.float32)
    return t, w


def _components(mask: np.ndarray) -> np.ndarray:
    """4-connected component labels of a small boolean grid (0 = background)."""
    lab = np.zeros(mask.shape, np.int32)
    n = 0
    for y0, x0 in zip(*np.nonzero(mask)):
        if lab[y0, x0]:
            continue
        n += 1
        stack = [(y0, x0)]
        lab[y0, x0] = n
        while stack:
            y, x = stack.pop()
            for yy, xx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= yy < mask.shape[0] and 0 <= xx < mask.shape[1] and mask[yy, xx] and not lab[yy, xx]:
                    lab[yy, xx] = n
                    stack.append((yy, xx))
    return lab


@dataclass
class PatchIndex:
    train: np.ndarray            # (N, 2) int top-left (y, x)
    val: np.ndarray
    classes: dict

    @classmethod
    def build(cls, ink: np.ndarray, notink: np.ndarray, valid: np.ndarray, size: int = SIZE,
              val_fraction: float = 0.1, seed: int = 0, stride: int = 32) -> "PatchIndex":
        h, w = ink.shape
        lab = ink.astype(bool) | notink.astype(bool)
        classes = {"ink": int(ink.astype(bool).sum()), "notink": int(notink.astype(bool).sum())}
        empty = np.zeros((0, 2), np.int64)
        if not lab.any() or h < size or w < size:
            return cls(empty, empty, classes)
        # whole strokes (components on a coarse grid) go to validation, never split pixel by pixel
        gh, gw = -(-h // CELL), -(-w // CELL)
        pad = np.zeros((gh * CELL, gw * CELL), bool)
        pad[:h, :w] = lab
        coarse = pad.reshape(gh, CELL, gw, CELL).any(axis=(1, 3))
        comp = _components(coarse)
        ids = np.arange(1, comp.max() + 1)
        val_ids: set[int] = set()
        if len(ids) > 1 and val_fraction > 0:
            sizes = {i: int((comp == i).sum()) for i in ids}
            total = sum(sizes.values())
            rng = np.random.default_rng(seed)
            got = 0
            for i in rng.permutation(ids):
                if got >= val_fraction * total or len(val_ids) == len(ids) - 1:
                    break
                val_ids.add(int(i))
                got += sizes[int(i)]
        comp_px = np.repeat(np.repeat(comp, CELL, 0), CELL, 1)[:h, :w] * lab
        val_px = np.isin(comp_px, list(val_ids)) if val_ids else np.zeros_like(lab)
        train_px = lab & ~val_px
        ys = sorted(set(list(range(0, h - size + 1, stride)) + [h - size]))
        xs = sorted(set(list(range(0, w - size + 1, stride)) + [w - size]))
        tr, va = [], []
        for y in ys:
            for x in xs:
                if not valid[y:y + size, x:x + size].any():
                    continue
                t_any = train_px[y:y + size, x:x + size].any()
                v_any = val_px[y:y + size, x:x + size].any()
                if t_any and not v_any:
                    tr.append((y, x))
                elif v_any and not t_any:
                    va.append((y, x))
        as_arr = lambda a: np.array(a, np.int64).reshape(-1, 2)
        return cls(as_arr(tr), as_arr(va), classes)
