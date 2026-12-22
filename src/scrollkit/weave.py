"""Cut the clean papyrus weave out of a scan and keep only the places that look cracked, on white.

Papyrus fibres run along the two image axes. Cracked ink ("crackle") is made of thin dark lines that also
run across the fibres. In every layer the score of a pixel is the local density of thin dark lines
(Hessian ridges) weighted by how far their direction is from both axes, averaged over the neighbouring
layers. Pixels scoring under a segment-wide threshold, and air, turn white (255); the others keep their
original scan value; 0 stays "outside the segment".

This finds suspicious texture, not ink: on PHerc0172 it agrees only moderately with the published ink maps.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import zarr
from zarr.storage import LocalStore

from .catalog import VolumeInfo

LINE_SIGMA = 1.4    # px, half-width of the lines looked for
AREA_SIGMA = 8.0    # px, neighbourhood in which line density is measured
SOLID_SIGMA = 4.0   # px: air gaps wider than this are not papyrus, thin cracks still are
STRIP = 1024        # rows computed (and saved) at a time; a multiple of every pyramid step and output chunk
MARGIN = 96         # px of context around a strip, more than the filters reach
CHUNK = 256


@dataclass
class Calibration:
    fill: float     # value put outside the segment before filtering
    solid: float    # smoothed brightness above which a pixel is papyrus, not air
    clip: float     # mineral grains are brighter than this; painted over so their rims do not count as cracks
    score: float    # keep a pixel at or above this score


def _kernels():
    r = int(4 * LINE_SIGMA + 0.5)
    x = np.arange(-r, r + 1, dtype=np.float32)
    g = np.exp(-x * x / (2 * LINE_SIGMA**2))
    g /= g.sum()
    return g, x / LINE_SIGMA**2 * g, (x * x / LINE_SIGMA**4 - 1 / LINE_SIGMA**2) * g


def _blur(a: np.ndarray, sigma: float) -> np.ndarray:
    import cv2
    k = 2 * int(3.5 * sigma + 0.5) + 1
    return cv2.GaussianBlur(a, (k, k), sigma, borderType=cv2.BORDER_REPLICATE)


def _layer_score(layer: np.ndarray, cal: Calibration) -> np.ndarray:
    import cv2
    a = np.where(layer > 0, layer, cal.fill).astype(np.float32)
    grain = cv2.dilate((a > cal.clip).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
    if grain.any():     # replace grains and their rims by the papyrus around them
        ok = 1 - grain
        a = np.where(grain > 0, _blur(a * ok, 3) / np.maximum(_blur(ok, 3), 1e-3), a)
        a = np.where((grain > 0) & (_blur(ok, 3) < 0.05), cal.fill, a).astype(np.float32)
    g, d1, d2 = _kernels()
    f = lambda kx, ky: cv2.sepFilter2D(a, cv2.CV_32F, kx, ky, borderType=cv2.BORDER_REPLICATE)  # noqa: E731
    xx, yy, xy = f(d2, g), f(g, d2), f(d1, d1)
    half = (xx - yy) / 2
    m2 = half * half + xy * xy
    off_axis = np.maximum(xx + yy, 0) / 2 * (xy * xy) / np.maximum(m2, 1e-6)    # 0 along the fibres, 1 at 45 deg
    solid = (_blur(a, SOLID_SIGMA) > cal.solid) & (layer > 0)
    s = solid.astype(np.float32)
    density = _blur(off_axis * s, AREA_SIGMA) / (_blur(s, AREA_SIGMA) + 0.05)
    density[~solid] = 0
    return density


def score(box: np.ndarray, cal: Calibration) -> np.ndarray:
    """Score of every voxel of a (layers, h, w) box: mean of its layer and the two neighbours."""
    s = np.stack([_layer_score(layer, cal) for layer in box])
    p = np.concatenate([s[:1], s, s[-1:]])
    out = (p[:-2] + p[1:-1] + p[2:]) / 3
    out[s == 0] = 0      # air and outside never come back through a neighbour
    return out


def clean(box: np.ndarray, cal: Calibration) -> np.ndarray:
    import cv2
    disc = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))  # noqa: E731
    keep = []
    for s in score(box, cal):
        m = (s >= cal.score).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, disc(15))              # show wide cracks inside a kept place too
        keep.append(cv2.morphologyEx(m, cv2.MORPH_OPEN, disc(9)) > 0)   # drop specks too small to read
    keep = np.stack(keep)
    return np.where(box == 0, 0, np.where(keep, np.minimum(box, 254), 255)).astype(np.uint8)


def _otsu(v: np.ndarray) -> float:
    h = np.bincount(v.astype(np.uint8), minlength=256).astype(np.float64)
    w = np.cumsum(h)
    m = np.cumsum(h * np.arange(256))
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (m[-1] * w / w[-1] - m) ** 2 / (w * (w[-1] - w))
    return float(np.nanargmax(np.where(np.isfinite(between), between, np.nan)))


def calibrate(src, keep: float, windows: int = 12, size: int = 384) -> Calibration:
    """One set of limits for the whole segment, from windows spread over it, so layers and places compare."""
    d, h, w = src.shape
    n = int(np.ceil(np.sqrt(windows)))
    at = lambda full: sorted({int(max(0, min(full - size, full * (i + 0.5) / n - size / 2))) for i in range(n)})  # noqa: E731
    boxes = [np.asarray(src[:, y:y + size, x:x + size]) for y in at(h) for x in at(w)]
    boxes = [b for b in boxes if (b > 0).mean() > 0.3]
    if not boxes:
        raise ValueError("no papyrus found in the sampled windows")
    vals = np.concatenate([_blur(b[z].astype(np.float32), SOLID_SIGMA)[b[z] > 0] for b in boxes for z in range(0, d, 4)])
    solid = _otsu(vals)
    raw = np.concatenate([b[b > 0][::7] for b in boxes])
    cal = Calibration(fill=float(np.median(raw[raw <= solid])) if (raw <= solid).any() else solid,
                      solid=solid, clip=float(np.percentile(raw, 99.5)), score=0.0)
    s = np.concatenate([v[v > 0][::11] for v in (score(b, cal) for b in boxes)])
    cal.score = float(np.quantile(s, 1 - keep))
    return cal


def _halve(a: np.ndarray) -> np.ndarray:
    """Half resolution where a mark survives if at least 2 of its 4 pixels do; white and 'outside' stay pure."""
    a = np.pad(a, ((0, 0), (0, a.shape[1] % 2), (0, a.shape[2] % 2)), mode="edge")
    q = a.reshape(a.shape[0], a.shape[1] // 2, 2, a.shape[2] // 2, 2)
    mark = (q > 0) & (q < 255)
    n = mark.sum(axis=(2, 4))
    mean = (q * mark).sum(axis=(2, 4), dtype=np.uint32) // np.maximum(n, 1)
    white = (q == 255).sum(axis=(2, 4)) >= (q == 0).sum(axis=(2, 4))
    return np.where(n >= 2, mean, np.where(white, 255, 0)).astype(np.uint8)


def _read_rows(src, y0: int, y1: int, pool) -> np.ndarray:
    w = src.shape[2]
    out = np.empty((src.shape[0], y1 - y0, w), np.uint8)

    def part(x):
        out[:, :, x:x + 1024] = src[:, y0:y1, x:x + 1024]

    list(pool.map(part, range(0, w, 1024)))
    return out


def build(src, out: Path, n_levels: int, source: str, voxel_um: float | None, keep: float = 0.25,
          progress=None) -> Path:
    """Write the cleaned copy of `src` (layers, h, w; uint8) as a multiscale zarr. Saved strip by strip:
    calling it again after an interruption continues where it stopped."""
    if src.dtype != np.uint8:
        raise ValueError(f"only 8-bit scans are supported, got {src.dtype}")
    out = Path(out)
    d, h, w = src.shape
    g = zarr.open_group(LocalStore(out), mode="a")
    info = dict(g.attrs.get("scrollkit", {}))
    want = {"source": source, "keep": keep, "shape": [d, h, w]}
    if any(info.get(k) != v for k, v in want.items()):
        if info and info.get("complete"):
            raise ValueError(f"{out} already holds a scan made with other settings; choose another name")
        g = zarr.open_group(LocalStore(out), mode="w")
        hh, ww = h, w
        for i in range(n_levels):
            g.create_array(str(i), shape=(d, hh, ww), dtype="uint8", chunks=(d, CHUNK, CHUNK), fill_value=0)
            hh, ww = (hh + 1) // 2, (ww + 1) // 2
        info = {**want, "white": True, "voxel_um": voxel_um, "complete": False, "strips": [],
                "calibration": asdict(calibrate(src, keep))}
        g.attrs["scrollkit"] = info
    cal = Calibration(**info["calibration"])
    total = -(-h // STRIP)
    with ThreadPoolExecutor(8) as pool:
        for i in range(total):
            if i in info["strips"]:
                continue
            y0, y1 = i * STRIP, min((i + 1) * STRIP, h)
            a0, a1 = max(0, y0 - MARGIN), min(h, y1 + MARGIN)
            rows = _read_rows(src, a0, a1, pool)
            img = np.empty((d, y1 - y0, w), np.uint8)
            for x0 in range(0, w, STRIP):      # in pieces, to keep memory low
                x1, b0, b1 = min(x0 + STRIP, w), max(0, x0 - MARGIN), min(w, x0 + STRIP + MARGIN)
                img[:, :, x0:x1] = clean(rows[:, :, b0:b1], cal)[:, y0 - a0:y1 - a0, x0 - b0:x1 - b0]
            del rows
            y = y0
            for lvl in range(n_levels):
                g[str(lvl)][:, y:y + img.shape[1]] = img
                img, y = _halve(img), y // 2
            info["strips"] = [*info["strips"], i]
            g.attrs["scrollkit"] = info
            if progress:
                progress(i + 1, total)
    info["complete"] = True
    g.attrs["scrollkit"] = info
    return out


def local_volumes(root: Path | None, scroll: str, segment: str) -> list[VolumeInfo]:
    """Finished cleaned scans of a segment, stored under <root>/<scroll>/<segment>/<name>.zarr."""
    if root is None or not (Path(root) / scroll / segment).is_dir():
        return []
    found = []
    for p in sorted((Path(root) / scroll / segment).glob("*.zarr")):
        try:
            info = json.loads((p / "zarr.json").read_text(encoding="utf-8"))["attributes"]["scrollkit"]
        except (OSError, ValueError, KeyError):
            continue
        if info.get("complete"):
            found.append(VolumeInfo(p.stem, str(p), local=p, source=info.get("source"), voxel_um=info.get("voxel_um")))
    return found
