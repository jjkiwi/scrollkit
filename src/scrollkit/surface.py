"""Make a surface volume from a mesh and the scroll's 3D scan: the 31 layers around the surface that ink models read.

The result has the layout of the published surface volumes that the models' runner expects: zarr v2, level 0 at full
resolution and level 3 (8 x smaller in height and width, all layers), which the runner uses to skip empty places.
Layer 15 + k is offset k of `deep.py`, and values are interpolated between voxels and truncated, so the layers equal the
published ones. Everything is made in small pieces, so memory use does not grow with the surface,
and an interrupted rendering continues where it stopped.
"""
from __future__ import annotations

import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import zarr
from zarr.storage import LocalStore

from .catalog import Tifxyz
from .deep import SIGN, SurfaceMesh

RENDERER = 2                  # raise it when the same mesh would give other voxels; 1 = nearest voxel, pixel corner
LAYERS = 31
MIDDLE = LAYERS // 2
CHUNK = 128
SMALL = 8                     # level 3 is this many times smaller
PIECE = 2 * CHUNK             # rendered and saved at a time; whole chunks, so pieces never share a file
TILE = 1024                   # turned at a time when straightening
CACHE_BYTES = 512 * 2**20     # scan chunks kept, because neighbouring pieces need the same ones
READERS = 16
TRIES, RETRY_WAIT_S = 4, 2
CLEAR_FIBRES = 0.04           # real papyrus gives 0.06-0.17, noise about 0.01


def size_of(t: Tifxyz) -> tuple[int, int]:
    """Height and width in pixels of the full-resolution surface of a mesh."""
    return tuple(int(round(n / s)) for n, s in zip(t.x.shape, t.meta.get("scale", (0.05, 0.05))))


# ----- the file -----
def create(path: Path, size: tuple[int, int], info: dict):
    """An empty surface volume in the runner's layout; `info` goes to its `scrollkit` attribute. Replaces a volume made
    here before, but nothing else."""
    path = Path(path)
    if path.exists() and _info(path) is None and (path.is_file() or any(path.iterdir())):
        raise ValueError(f"{path} was not made by scrollkit, so it is left alone; choose another output folder")
    g = zarr.open_group(LocalStore(path), mode="w", zarr_format=2, attributes={"scrollkit": info})
    h, w = size
    for name, shape in (("0", (LAYERS, h, w)), ("3", (LAYERS, h // SMALL, w // SMALL))):
        g.create_array(name, shape=shape, chunks=(LAYERS, CHUNK, CHUNK), dtype="u1", fill_value=0, compressors=None,
                       chunk_key_encoding={"name": "v2", "separator": "/"})
    return g


def put(g, y: int, x: int, box: np.ndarray) -> None:
    """Write a (layers, h, w) box at (y, x), both multiples of 8, to both levels."""
    _, h, w = box.shape
    g["0"][:, y:y + h, x:x + w] = box
    h, w = h // SMALL, w // SMALL
    if h and w:
        blocks = box[:, :h * SMALL, :w * SMALL].reshape(LAYERS, h, SMALL, w, SMALL)
        y, x = y // SMALL, x // SMALL
        g["3"][:, y:y + h, x:x + w] = blocks.mean((2, 4), dtype=np.float32).round().astype(np.uint8)


def _info(path: Path) -> dict | None:
    if not (Path(path) / ".zgroup").is_file():
        return None
    return zarr.open_group(LocalStore(path), mode="r").attrs.get("scrollkit")


def origin(path: Path) -> dict:
    """What a surface volume was made from and by which rule: equal origins mean equal voxels."""
    info = _info(path) or {}
    return {k: info[k] for k in ("source", "renderer", "angle") if k in info}


def pieces_done(path: Path) -> int:
    info = _info(path) or {}
    return info.get("pieces", 0) if info.get("renderer") == RENDERER else 0


def _corners(h: int, w: int, step: int) -> list[tuple[int, int]]:
    return [(y, x) for y in range(0, h, step) for x in range(0, w, step)]


def piece_count(h: int, w: int) -> int:
    return len(_corners(h, w, PIECE))


# ----- rendering -----
class _Chunks:
    """Chunks of the scan, read in parallel; the last used ones are kept, up to CACHE_BYTES."""

    def __init__(self, scan, pool):
        if np.dtype(scan.dtype) not in (np.uint8, np.uint16):
            raise ValueError(f"only 8-bit and 16-bit scans are supported, got {np.dtype(scan.dtype)}")
        self.scan, self.pool = scan, pool
        self.kept: OrderedDict[tuple, np.ndarray] = OrderedDict()
        self.bytes = 0

    def _read(self, key):
        box = tuple(slice(k * s, (k + 1) * s) for k, s in zip(key, self.scan.chunks))
        for attempt in range(TRIES):
            try:
                return np.asarray(self.scan[box])
            except Exception as e:   # noqa: BLE001 - every network library has its own errors
                if attempt == TRIES - 1:
                    raise RuntimeError(f"reading the scan failed {TRIES} times ({e}); "
                                       "run the same command again to continue") from e
                time.sleep(RETRY_WAIT_S)

    def each(self, keys):
        """Yield (key, chunk), holding only a few chunks more than the cache limit."""
        missing = []
        for k in keys:
            if k in self.kept:
                self.kept.move_to_end(k)
                yield k, self.kept[k]
            else:
                missing.append(k)
        for i in range(0, len(missing), READERS):
            part = missing[i:i + READERS]
            for k, a in zip(part, self.pool.map(self._read, part)):
                self.kept[k] = a
                self.bytes += a.nbytes
                while self.bytes > CACHE_BYTES:
                    self.bytes -= self.kept.popitem(last=False)[1].nbytes
                yield k, a


def _corners8(chunks: _Chunks, q: np.ndarray) -> np.ndarray:
    """The 8 voxels around each (z, y, x) position, as (8, n); 0 outside the scan. `q` holds their lowest corners."""
    size, shape = np.array(chunks.scan.chunks), np.array(chunks.scan.shape)
    steps = np.array(list(np.ndindex(2, 2, 2)))
    count = tuple(-(-shape // size))
    out = np.zeros((8, len(q)), chunks.scan.dtype)

    def by_chunk(voxels):
        number = np.ravel_multi_index(tuple((voxels // size).T), count)
        order = np.argsort(number, kind="stable")
        number = number[order]
        start = np.flatnonzero(np.r_[True, number[1:] != number[:-1]])
        return dict(zip(number[start].tolist(), np.split(order, start[1:]))) if len(voxels) else {}

    # nearly all positions have their 8 voxels in one chunk; the others are looked up voxel by voxel
    split = ((q % size == size - 1) | (q + 1 >= shape)).any(1)
    whole = np.flatnonzero(~split)
    rest = np.flatnonzero(split)
    voxels = (q[rest] + steps[:, None]).reshape(-1, 3)
    slots = (np.arange(8)[:, None] * len(q) + rest).ravel()
    exists = (voxels < shape).all(1)
    voxels, slots = voxels[exists], slots[exists]
    inner, outer = by_chunk(q[whole]), by_chunk(voxels)
    keys = {n: tuple(int(v) for v in np.unravel_index(n, count)) for n in sorted({*inner, *outer})}
    number = {k: n for n, k in keys.items()}
    for key, a in chunks.each(keys.values()):
        n, origin = number[key], np.array(key) * size
        if n in inner:
            g = whole[inner[n]]
            z, y, x = (q[g] - origin).T
            at = (z * a.shape[1] + y) * a.shape[2] + x
            flat = a.ravel()
            for k, (dz, dy, dx) in enumerate(steps):
                out[k, g] = flat[at + (dz * a.shape[1] + dy) * a.shape[2] + dx]
        if n in outer:
            g = outer[n]
            z, y, x = (voxels[g] - origin).T
            out.reshape(-1)[slots[g]] = a[z, y, x]
    return out


def _piece(mesh: SurfaceMesh, chunks: _Chunks, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """All layers of one piece: trilinear and truncated; 0 where the mesh is invalid or outside the scan."""
    out = np.zeros((LAYERS, len(rows), len(cols)), np.uint8)
    p, n, ok = mesh.grid(rows, cols)
    if not ok.any():
        return out
    shift = SIGN * np.arange(-MIDDLE, MIDDLE + 1, dtype=np.float32)[:, None, None]
    q = (p[ok] + shift * n[ok]).astype(np.float32).reshape(-1, 3)[:, ::-1]      # (z, y, x)
    inside = np.flatnonzero(((q >= 0) & (q < np.array(chunks.scan.shape))).all(1))
    if not inside.size:
        return out
    q = q[inside]
    low = q.astype(np.int32)
    f = q - low
    v = _corners8(chunks, low)
    for axis in (2, 1, 0):       # along x, y and z in turn; written so that equal voxels give exactly their value
        a, b = v[0::2].astype(np.float32), v[1::2].astype(np.float32)
        v = a + f[:, axis] * (b - a)
    v = v[0].astype(chunks.scan.dtype)
    vals = np.zeros(LAYERS * int(ok.sum()), np.uint8)
    vals[inside] = v if v.dtype == np.uint8 else v >> 8          # 16-bit scans: the top byte, as in deep.sample
    out[:, ok] = vals.reshape(LAYERS, -1)
    return out


def render(mesh: SurfaceMesh, scan, out: Path, source: dict, window: tuple[int, int, int, int] | None = None,
           progress=None):
    """Write the layers around the surface to `out`. `window` is (y, x, height, width) in surface pixels. `source` says
    what the surface is made from: a folder that holds another surface is refused, the same one is continued."""
    y0, x0, h, w = window or (0, 0, mesh.h, mesh.w)
    source = {**source, "window": [y0, x0, h, w]}
    info = _info(out)
    if info is not None and info.get("source") != source:
        raise ValueError(f"{out} holds another surface; choose another output folder")
    done = pieces_done(out)
    if info is not None and info.get("renderer") != RENDERER:
        print(f"{out} was rendered by an older version; rendering it again", flush=True)
    label = {"source": source, "renderer": RENDERER}
    g = zarr.open_group(LocalStore(out), mode="a") if done else create(out, (h, w), {**label, "pieces": 0})
    todo = _corners(h, w, PIECE)
    with ThreadPoolExecutor(READERS) as pool:
        chunks = _Chunks(scan, pool)
        for i, (y, x) in enumerate(todo[done:], done + 1):
            rows, cols = np.arange(y, min(y + PIECE, h)) + y0, np.arange(x, min(x + PIECE, w)) + x0
            put(g, y, x, _piece(mesh, chunks, rows, cols))
            g.attrs["scrollkit"] = {**label, "pieces": i}
            if progress:
                progress(i, len(todo))
    return g


# ----- straightening -----
def _read(a, y0: int, y1: int, x0: int, x1: int, layers=slice(None)) -> np.ndarray:
    """A box that may reach outside the array; there it is 0."""
    _, h, w = a.shape
    cy0, cy1, cx0, cx1 = max(y0, 0), min(y1, h), max(x0, 0), min(x1, w)
    if cy0 >= cy1 or cx0 >= cx1:
        return np.zeros((len(range(LAYERS)[layers]), y1 - y0, x1 - x0), np.uint8)
    return np.pad(np.asarray(a[layers, cy0:cy1, cx0:cx1]), ((0, 0), (cy0 - y0, y1 - cy1), (cx0 - x0, x1 - cx1)))


def fibre_angle(g) -> tuple[float, float]:
    """Degrees to turn the surface by so that its fibres run along the image axes (-45..45), and how clear that is
    (0..1, see CLEAR_FIBRES). Fibres run in two directions at right angles, so brightness changes mostly along those
    two: this is the mean direction of the brightness slopes, counting directions 90 degrees apart as the same."""
    import cv2
    a, margin = g["0"], 32
    _, h, w = a.shape
    total, weight = 0j, 0.0
    for y, x in _corners(h, w, TILE):
        box = _read(a, y - margin, min(y + TILE, h) + margin, x - margin, min(x + TILE, w) + margin,
                    slice(MIDDLE - 2, MIDDLE + 3))
        # only where papyrus is all around: the edge of the sheet is a strong line of its own
        ok = cv2.erode((box > 0).all(0).astype(np.uint8), np.ones((41, 41), np.uint8), borderValue=0)
        ok = ok[margin:-margin, margin:-margin] > 0
        if not ok.any():
            continue
        im = cv2.GaussianBlur(box.mean(0, dtype=np.float32), (0, 0), 1.5)
        gx, gy = (cv2.Sobel(im, cv2.CV_32F, *d)[margin:-margin, margin:-margin][ok] for d in ((1, 0), (0, 1)))
        slope = np.hypot(gx, gy)
        total += complex((slope * np.exp(4j * np.arctan2(gy, gx))).sum())
        weight += float(slope.sum())
    if not weight:
        return 0.0, 0.0
    return float(np.degrees(np.angle(total)) / 4), abs(total) / weight


def _turn(g, angle: float) -> tuple[np.ndarray, tuple[int, int]]:
    """Source pixel -> turned pixel (2 x 3 matrix), and the size of the turned image around the papyrus."""
    import cv2
    m = cv2.getRotationMatrix2D((0, 0), angle, 1)
    ys, xs = np.nonzero(np.asarray(g["3"][:]).any(0))
    if not ys.size:
        raise ValueError("the surface is empty, there is nothing to straighten")
    corners = np.concatenate([np.stack([xs + dx, ys + dy]) for dx in (0, 1) for dy in (0, 1)], 1) * SMALL
    at = m[:, :2] @ corners
    lo, hi = np.floor(at.min(1)) - SMALL, np.ceil(at.max(1)) + SMALL
    m[:, 2] = -lo
    w, h = (int(v) for v in hi - lo)
    return m, (max(h, PIECE), max(w, PIECE))


def straighten(g, out: Path, angle: float):
    """A copy of a surface volume turned by `angle` degrees. Empty places stay 0 and papyrus never becomes 0.
    An unfinished copy is made again from the start: it takes seconds, not minutes."""
    import cv2
    of = g.attrs["scrollkit"]
    label = {**{k: of[k] for k in ("source", "renderer") if k in of}, "angle": angle}
    if origin(out) == label and _info(out).get("complete"):
        return zarr.open_group(LocalStore(out), mode="r")
    m, (h, w) = _turn(g, angle)
    info = {**label, "matrix": m.tolist(), "complete": False}
    to = create(out, (h, w), info)
    back = cv2.invertAffineTransform(m)
    for y, x in _corners(h, w, TILE):
        th, tw = min(TILE, h - y), min(TILE, w - x)
        at = back @ np.array([[x, x + tw, x, x + tw], [y, y, y + th, y + th], [1, 1, 1, 1]])
        (x0, y0), (x1, y1) = np.floor(at.min(1)).astype(int) - 3, np.ceil(at.max(1)).astype(int) + 4
        box = _read(g["0"], y0, y1, x0, x1)
        if not box.any():
            continue
        t = m.copy()
        t[:, 2] += m[:, :2] @ (x0, y0) - (x, y)
        turned = np.empty((LAYERS, th, tw), np.uint8)
        for k, layer in enumerate(box):
            on = cv2.warpAffine((layer > 0).astype(np.uint8), t, (tw, th), flags=cv2.INTER_NEAREST)
            v = cv2.warpAffine(layer, t, (tw, th), flags=cv2.INTER_CUBIC)
            turned[k] = np.where(on > 0, np.maximum(v, 1), 0)
        put(to, y, x, turned)
    to.attrs["scrollkit"] = {**info, "complete": True}
    return to
