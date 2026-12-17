"""Read surface volumes (zarr v2 or v3, multiscale) and render 2D tiles."""
from __future__ import annotations

from typing import Literal

import numpy as np
import zarr

TILE = 256
Mode = Literal["single", "max", "mean"]


class SurfaceVolume:
    def __init__(self, arrays: list):
        self._arrays = arrays
        self.levels: list[tuple[int, int, int]] = [tuple(int(s) for s in a.shape) for a in arrays]
        self.depth: int = self.levels[0][0]

    @classmethod
    def open(cls, store) -> "SurfaceVolume":
        g = zarr.open_group(store, mode="r")
        arrays = []
        lvl = 0
        while True:
            try:
                arrays.append(g[str(lvl)])
            except KeyError:
                break
            lvl += 1
        if not arrays:
            raise ValueError("surface volume has no multiscale level '0'")
        return cls(arrays)

    def read(self, level: int, z: slice, y: slice, x: slice) -> np.ndarray:
        """Read a box; parts outside the volume are returned as 0."""
        if not 0 <= level < len(self._arrays):
            raise ValueError(f"level {level} out of range 0..{len(self._arrays) - 1}")
        shape = self.levels[level]
        req = [(s.start, s.stop) for s in (z, y, x)]
        out = np.zeros(tuple(b - a for a, b in req), dtype=np.uint8)
        src, dst = [], []
        for (a, b), n in zip(req, shape):
            a2, b2 = max(a, 0), min(b, n)
            if a2 >= b2:
                return out
            src.append(slice(a2, b2))
            dst.append(slice(a2 - a, b2 - a))
        out[tuple(dst)] = self._arrays[level][tuple(src)]
        return out


def apply_window(v: np.ndarray, lo: int, hi: int) -> np.ndarray:
    f = (v.astype(np.float32) - lo) / float(hi - lo)
    return np.round(np.clip(f, 0.0, 1.0) * 255.0).astype(np.uint8)


def render_tile(
    vol: SurfaceVolume,
    level: int,
    ty: int,
    tx: int,
    layer: int,
    mode: Mode = "single",
    radius: int = 0,
    lo: int = 0,
    hi: int = 255,
) -> np.ndarray:
    if not 0 <= level < len(vol.levels):
        raise ValueError(f"level {level} out of range 0..{len(vol.levels) - 1}")
    if not 0 <= layer < vol.depth:
        raise ValueError(f"layer {layer} out of range 0..{vol.depth - 1}")
    if lo >= hi:
        raise ValueError("contrast window needs lo < hi")
    if mode not in ("single", "max", "mean"):
        raise ValueError(f"unknown mode {mode!r}")
    if mode == "single":
        radius = 0
    z0, z1 = max(layer - radius, 0), min(layer + radius, vol.depth - 1) + 1
    y0, x0 = ty * TILE, tx * TILE
    box = vol.read(level, slice(z0, z1), slice(y0, y0 + TILE), slice(x0, x0 + TILE))
    if mode == "max":
        img = box.max(axis=0)
    elif mode == "mean":
        img = np.round(box.mean(axis=0)).astype(np.uint8)
    else:
        img = box[0]
    if lo == 0 and hi == 255:
        return img
    return apply_window(img, lo, hi)
