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

    def at(self, x: float, y: float) -> tuple[np.ndarray, np.ndarray, bool]:
        """Scroll-volume point (x, y, z) and unit normal at one level-0 surface pixel, and whether both are valid."""
        gy, gx = y * self.sy, x * self.sx
        gh, gw = self.ok.shape
        if not (0 <= gy <= gh - 1 and 0 <= gx <= gw - 1 and 0 <= x < self.w and 0 <= y < self.h):
            return np.zeros(3, np.float32), np.zeros(3, np.float32), False
        y0, x0 = min(int(gy), gh - 2), min(int(gx), gw - 2)
        fy, fx = gy - y0, gx - x0
        cells = (slice(y0, y0 + 2), slice(x0, x0 + 2))
        if not (self.ok[cells].all() and self.nok[cells].all()):
            return np.zeros(3, np.float32), np.zeros(3, np.float32), False
        w = np.array([[(1 - fy) * (1 - fx), (1 - fy) * fx], [fy * (1 - fx), fy * fx]], np.float32)[..., None]
        p = (self.xyz[cells] * w).sum((0, 1))
        n = (self.n[cells] * w).sum((0, 1))
        return p, n / max(float(np.linalg.norm(n)), 1e-6), True

    def grid(self, rows: np.ndarray, cols: np.ndarray, normals: bool = True):
        """Scroll-volume points (x, y, z), unit normals and validity where these level-0 pixel rows and columns cross."""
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
        if not normals:
            return p, None, inside & all4(self.ok)
        n = bil(self.n)
        n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
        return p, n, inside & all4(self.ok) & all4(self.nok)

    def points(self, level: int, ty: int, tx: int, offset: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """Scroll-volume (x, y, z) at level-0 voxels for each pixel of a tile, and which pixels are valid."""
        f = 2**level
        rows = (ty * TILE + np.arange(TILE)) * f
        cols = (tx * TILE + np.arange(TILE)) * f
        p, n, valid = self.grid(rows, cols, normals=bool(offset))
        if offset:
            p = p + (SIGN * offset) * n
        return p.astype(np.float32), valid


def probe(mesh: "SurfaceMesh", levels, x: float, y: float, offsets, r: int = 2):
    """Brightness along the surface normal at level-0 pixel (x, y). Each value is the mean over the
    (2r+1)^2 neighbouring surface pixels, all moved by the same offset along their own normal: the
    patch lies in the sheet, never across it. None where nothing valid is inside the volume."""
    offs = [float(o) for o in offsets]
    xi, yi = int(np.floor(x)), int(np.floor(y))
    pts, nrm = [], []
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            p, n, ok = mesh.at(xi + dx, yi + dy)
            if ok:
                pts.append(p)
                nrm.append(n)
    if not pts:
        return offs, [None] * len(offs)
    P, N = np.array(pts), np.array(nrm)
    Q = np.round(P[None] + SIGN * np.array(offs)[:, None, None] * N[None]).astype(np.int64)   # (k, m, xyz)
    arr = levels[0]
    shape = np.array(arr.shape)[::-1]                                  # (x, y, z) extent
    inside = ((Q >= 0) & (Q < shape)).all(-1)
    if not inside.any():
        return offs, [None] * len(offs)
    lo, hi = Q[inside].min(0), Q[inside].max(0) + 1
    box = np.asarray(arr[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]])
    if box.dtype == np.uint16:
        box = (box >> 8).astype(np.uint8)
    vals: list[float | None] = []
    for k in range(len(offs)):
        q = Q[k][inside[k]] - lo
        v = box[q[:, 2], q[:, 1], q[:, 0]] if len(q) else box[:0, 0, 0]
        v = v[v > 0]
        vals.append(round(float(v.mean()), 2) if v.size else None)
    return offs, vals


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
