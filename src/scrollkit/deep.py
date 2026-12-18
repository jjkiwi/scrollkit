"""Read the scroll's 3D volume along a segment surface, at any distance from it ("deep view").

A segment's mesh (tifxyz) gives, on a grid `scale` times coarser than the surface volume, the scroll-volume
voxel (x, y, z) of each surface pixel. A pixel at `offset` is that point moved along the surface normal.
"""
from __future__ import annotations

import numpy as np

from .catalog import Tifxyz
from .volume import TILE

# Checked on PHerc0172 (online test): with normal = cross(d/dcol, d/drow), surface layer 16 + k of the
# published surface volume lies at -k along the normal. Offset k here means "like layer 16 + k".
SIGN = -1.0
MAX_BOX = 96 * 1024 * 1024   # voxels one tile may read


class SurfaceMesh:
    def __init__(self, t: Tifxyz, out_shape: tuple[int, int]):
        self.h, self.w = int(out_shape[0]), int(out_shape[1])
        sc = t.meta.get("scale", [0.05, 0.05])
        self.sy, self.sx = float(sc[0]), float(sc[1])
        xyz = np.stack([t.x, t.y, t.z], -1).astype(np.float32)
        ok = np.isfinite(xyz).all(-1) & (xyz != -1).all(-1)
        self.xyz = np.where(ok[..., None], xyz, 0)
        self.ok = ok
        d_row = np.gradient(self.xyz, axis=0)
        d_col = np.gradient(self.xyz, axis=1)
        n = np.cross(d_col, d_row)
        ln = np.linalg.norm(n, axis=-1, keepdims=True)
        # a normal is only trusted where the point and its 4 neighbours are valid
        nb = ok.copy()
        nb[1:] &= ok[:-1]
        nb[:-1] &= ok[1:]
        nb[:, 1:] &= ok[:, :-1]
        nb[:, :-1] &= ok[:, 1:]
        self.nok = nb & (ln[..., 0] > 1e-6)
        self.n = np.where(self.nok[..., None], n / np.maximum(ln, 1e-6), 0).astype(np.float32)

    def points(self, level: int, ty: int, tx: int, offset: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """Scroll-volume (x, y, z) at level-0 voxels for each pixel of a tile, and which pixels are valid."""
        f = 2**level
        rows = (ty * TILE + np.arange(TILE)) * f
        cols = (tx * TILE + np.arange(TILE)) * f
        gy, gx = rows * self.sy, cols * self.sx
        gh, gw = self.ok.shape
        y0 = np.clip(np.floor(gy).astype(int), 0, gh - 2)
        x0 = np.clip(np.floor(gx).astype(int), 0, gw - 2)
        fy = (gy - y0).astype(np.float32)[:, None, None]
        fx = (gx - x0).astype(np.float32)[None, :, None]
        inside = ((rows < self.h) & (gy <= gh - 1))[:, None] & ((cols < self.w) & (gx <= gw - 1))[None, :]

        def bil(a):
            return (a[np.ix_(y0, x0)] * (1 - fy) * (1 - fx) + a[np.ix_(y0, x0 + 1)] * (1 - fy) * fx
                    + a[np.ix_(y0 + 1, x0)] * fy * (1 - fx) + a[np.ix_(y0 + 1, x0 + 1)] * fy * fx)

        def all4(m):
            return m[np.ix_(y0, x0)] & m[np.ix_(y0, x0 + 1)] & m[np.ix_(y0 + 1, x0)] & m[np.ix_(y0 + 1, x0 + 1)]

        p = bil(self.xyz)
        valid = inside & all4(self.ok)
        if offset:
            n = bil(self.n)
            n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
            p = p + (SIGN * offset) * n
            valid &= all4(self.nok)
        return p.astype(np.float32), valid


def sample(levels, xyz: np.ndarray, valid: np.ndarray, level: int) -> np.ndarray:
    """Nearest voxel of scroll level `level` at level-0 points (x, y, z); invalid or outside -> 0."""
    arr = levels[level]
    f = 2**level
    out = np.zeros(xyz.shape[:2], np.uint8)
    if not valid.any():
        return out
    idx = np.round(xyz[valid] / f).astype(np.int64)[:, ::-1]          # -> (z, y, x)
    shape = np.array(arr.shape)
    inside = (idx >= 0).all(1) & (idx < shape).all(1)
    if not inside.any():
        return out
    sel = idx[inside]
    lo, hi = sel.min(0), sel.max(0) + 1
    if int(np.prod(hi - lo)) > MAX_BOX:
        raise ValueError("this view crosses too much of the scroll; zoom in or use a smaller offset")
    box = np.asarray(arr[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]])
    if box.dtype == np.uint16:
        box = (box >> 8).astype(np.uint8)   # 16-bit scans: keep the top byte instead of wrapping around
    vals = np.zeros(len(idx), np.uint8)
    rel = sel - lo
    vals[inside] = box[rel[:, 0], rel[:, 1], rel[:, 2]]
    out[valid] = vals
    return out
