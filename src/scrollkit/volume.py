"""Read surface volumes (zarr v2 or v3, multiscale) and render 2D tiles."""
from __future__ import annotations

from typing import Literal

import numpy as np
import zarr

TILE = 256
Mode = Literal["single", "max", "mean"]


class SurfaceVolume:
    def __init__(self, arrays: list, white: bool = False):
        self._arrays = arrays
        self.white = white   # a cleaned scan: 255 means "cut out", not "bright"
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
        return cls(arrays, bool(dict(g.attrs.get("scrollkit") or {}).get("white")))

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


def project(vol: SurfaceVolume, level: int, y0: int, x0: int, h: int, w: int,
            layer: int, mode: Mode = "single", radius: int = 0) -> np.ndarray:
    """2D image of a box: one layer, or the max / mean of layer ± radius."""
    if mode == "single":
        radius = 0
    z0, z1 = max(layer - radius, 0), min(layer + radius, vol.depth - 1) + 1
    box = vol.read(level, slice(z0, z1), slice(y0, y0 + h), slice(x0, x0 + w))
    if vol.white and mode in ("max", "mean"):   # look through what was cut out; a hole in every layer is white
        mark = (box > 0) & (box < 255)
        n = mark.sum(axis=0)
        kept = np.where(mark, box, 0)
        img = kept.max(axis=0) if mode == "max" else np.round(kept.sum(axis=0) / np.maximum(n, 1))
        return np.where(n > 0, img, box.max(axis=0)).astype(np.uint8)
    if mode == "max":
        return box.max(axis=0)
    if mode == "mean":
        return np.round(box.mean(axis=0)).astype(np.uint8)
    return box[0]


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
    fiber: int = 0,
    gain_fn=None,
) -> np.ndarray:
    """One tile. `fiber` > 0 runs the fibre filter on the tile plus a margin; `gain_fn(window)` may
    supply a learned gain for that window instead of the axis notch."""
    if not 0 <= level < len(vol.levels):
        raise ValueError(f"level {level} out of range 0..{len(vol.levels) - 1}")
    if not 0 <= layer < vol.depth:
        raise ValueError(f"layer {layer} out of range 0..{vol.depth - 1}")
    if lo >= hi:
        raise ValueError("contrast window needs lo < hi")
    if mode not in ("single", "max", "mean"):
        raise ValueError(f"unknown mode {mode!r}")
    if not 0 <= fiber <= 100:
        raise ValueError("fiber strength must be 0..100")
    y0, x0 = ty * TILE, tx * TILE
    if fiber > 0:
        from .fibers import MARGIN, axes_filter, filter_window
        m = MARGIN
        win = project(vol, level, y0 - m, x0 - m, TILE + 2 * m, TILE + 2 * m, layer, mode, radius)
        inside = win > 0
        fill = win[inside].mean() if inside.any() else 0
        src = np.where(inside, win, np.uint8(round(fill)))   # outside the segment: flat, so no false edges
        out = filter_window(src, gain_fn(src), m) if gain_fn is not None else axes_filter(src, fiber)
        img = np.where(inside, out, 0)[m:-m, m:-m]
    else:
        img = project(vol, level, y0, x0, TILE, TILE, layer, mode, radius)
    if lo == 0 and hi == 255:
        return img
    return np.where(vol.white & (img == 255), 255, apply_window(img, lo, hi)).astype(np.uint8)


def layer_stats(vol: SurfaceVolume, layer: int) -> tuple[float, float]:
    """Mean and std of the non-zero voxels of one layer, from the coarsest level still >= 64 px."""
    level = 0
    for i, (_, h, w) in enumerate(vol.levels):
        if min(h, w) >= 64:
            level = i
    _, h, w = vol.levels[level]
    a = vol.read(level, slice(layer, layer + 1), slice(0, h), slice(0, w))[0]
    v = a[a > 0].astype(np.float64)
    if v.size < 16:
        return 128.0, 1.0
    return float(v.mean()), float(max(v.std(), 1e-3))


def diff_tile(a: SurfaceVolume, b: SurfaceVolume, level: int, ty: int, tx: int, layer: int,
              stats_a: tuple[float, float], stats_b: tuple[float, float], gain: float = 40.0) -> np.ndarray:
    """128 + gain * (z_a - z_b): both scans normalised by their whole-layer statistics (no tile seams).
    0 where either scan has no data."""
    if a.levels != b.levels:
        raise ValueError("scans to compare must have the same shape")
    if not 0 <= layer < a.depth:
        raise ValueError(f"layer {layer} out of range 0..{a.depth - 1}")
    y0, x0 = ty * TILE, tx * TILE
    ia = project(a, level, y0, x0, TILE, TILE, layer).astype(np.float32)
    ib = project(b, level, y0, x0, TILE, TILE, layer).astype(np.float32)
    za = (ia - stats_a[0]) / stats_a[1]
    zb = (ib - stats_b[0]) / stats_b[1]
    out = np.clip(np.round(128 + gain * (za - zb)), 1, 255).astype(np.uint8)
    out[(ia == 0) | (ib == 0)] = 0
    return out


def probe_layers(vol: SurfaceVolume, x: float, y: float, r: int = 2) -> list[float | None]:
    """Mean brightness of a (2r+1)^2 patch around level-0 pixel (x, y) in every layer; None where no data."""
    xi, yi = int(np.floor(x)), int(np.floor(y))     # pixel i covers [i, i+1), as labels do
    box = vol.read(0, slice(0, vol.depth), slice(yi - r, yi + r + 1), slice(xi - r, xi + r + 1))
    out: list[float | None] = []
    for layer in box:
        v = layer[layer > 0]
        out.append(round(float(v.mean()), 2) if v.size else None)
    return out
