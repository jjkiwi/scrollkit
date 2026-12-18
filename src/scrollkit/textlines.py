"""Text lines from ink-prediction density: period, continuous line tracking, band / background masks.

Works on a reduced copy of a segment (pyramid level 3, 1/8) so a whole segment fits in a few MB.
Coordinates in a LineModel are level-0 pixels (x, y); `scale` is level-0 px per analysed px.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

MIN_MM, MAX_MM = 2.0, 10.0
HALF = 0.30          # band half-height / period
INTER = 0.38         # interline pixels are at least this far (in periods) from every line
LINK = 0.35          # max jump between strips when linking peaks (periods)
MIN_VALID = 0.3      # fraction of valid pixels a strip column/row needs
MAX_SLOPE = 0.15     # text lines are close to horizontal
MAX_MISS = 3         # strips a line may skip and still be continued


@dataclass
class LineModel:
    period: float                                   # level-0 px
    half: float                                     # level-0 px
    lines: list[list[tuple[float, float]]] = field(default_factory=list)
    scale: int = 8


def _smooth(a: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return a
    r = int(3 * sigma) + 1
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    return np.convolve(np.pad(a, r, mode="edge"), k, "valid")


def _px_per_mm(scale: int, voxel_um: float) -> float:
    return 1000.0 / (voxel_um * scale)


def _strips(w: int, width: int):
    step = max(1, width // 2)
    for x0 in range(0, max(1, w - width + 1), step):
        yield x0, min(w, x0 + width)


def _profile(img: np.ndarray, valid: np.ndarray, x0: int, x1: int) -> np.ndarray | None:
    v = valid[:, x0:x1]
    n = v.sum(axis=1)
    if n.sum() < MIN_VALID * v.size:
        return None
    ok = n >= MIN_VALID * (x1 - x0)
    prof = np.where(ok, (img[:, x0:x1] * v).sum(axis=1) / np.maximum(n, 1), np.nan)
    if not ok.any():
        return None
    prof[~ok] = np.nanmedian(prof)
    return prof


def line_period(img: np.ndarray, valid: np.ndarray, scale: int = 8, voxel_um: float = 7.91) -> float:
    """Text-line spacing in px of `img`: autocorrelation peak of row profiles, averaged over strips."""
    ppm = _px_per_mm(scale, voxel_um)
    lo, hi = int(MIN_MM * ppm), int(np.ceil(MAX_MM * ppm))
    h, w = img.shape
    acc = np.zeros(h)
    for x0, x1 in _strips(w, max(32, int(4 * ppm))):
        prof = _profile(img.astype(np.float32), valid, x0, x1)
        if prof is None:
            continue
        p = prof - prof.mean()
        f = np.fft.rfft(p, 2 * h)
        acc += np.fft.irfft(f * np.conj(f))[:h]
    hi = min(hi, h - 1)
    if hi <= lo or not acc.any():
        raise ValueError("not enough data to estimate the text line period")
    seg = acc[lo : hi + 1]
    i = int(np.argmax(seg))
    # parabolic refinement around the peak
    if 0 < i < len(seg) - 1:
        a, b, c = seg[i - 1], seg[i], seg[i + 1]
        d = a - 2 * b + c
        off = 0.5 * (a - c) / d if d else 0.0
    else:
        off = 0.0
    return float(lo + i + off)


def _peaks(prof: np.ndarray, distance: float) -> list[float]:
    med, sd = np.median(prof), prof.std()
    cand = [i for i in range(1, len(prof) - 1)
            if prof[i] >= prof[i - 1] and prof[i] > prof[i + 1] and prof[i] - med > 0.3 * sd]
    cand.sort(key=lambda i: -prof[i])
    keep: list[int] = []
    for i in cand:
        if all(abs(i - j) >= distance for j in keep):
            keep.append(i)
    return sorted(float(i) for i in keep)


def _slope(pts) -> float:
    """Median slope of the last few points, clamped: noise must not steer a line off the row."""
    if len(pts) < 2:
        return 0.0
    tail = pts[-4:]
    s = [(y1 - y0) / (x1 - x0) for (x0, y0), (x1, y1) in zip(tail, tail[1:])]
    return float(np.clip(np.median(s), -MAX_SLOPE, MAX_SLOPE))


def find_lines(img: np.ndarray, valid: np.ndarray, scale: int = 8, voxel_um: float = 7.91) -> LineModel:
    period = line_period(img, valid, scale, voxel_um)
    width = max(16, int(round(1.6 * period)))
    img_f = img.astype(np.float32)
    chains: list[dict] = []          # {"pts": [(x, y)], "miss": int}
    for x0, x1 in _strips(img.shape[1], width):
        prof = _profile(img_f, valid, x0, x1)
        cx = (x0 + x1) / 2.0
        peaks = [] if prof is None else _peaks(_smooth(prof, 0.12 * period), 0.7 * period)
        active = [c for c in chains if c["miss"] <= MAX_MISS]
        pairs = []
        for ci, c in enumerate(active):
            pts = c["pts"]
            xb, yb = pts[-1]
            pred = yb + _slope(pts) * (cx - xb)
            for pi, y in enumerate(peaks):
                d = abs(y - pred)
                if d <= LINK * period and abs(y - yb) <= MAX_SLOPE * (cx - xb) + 0.15 * period:
                    pairs.append((d, ci, pi))
        used_c, used_p = set(), set()
        for d, ci, pi in sorted(pairs):
            if ci in used_c or pi in used_p:
                continue
            used_c.add(ci)
            used_p.add(pi)
            active[ci]["pts"].append((cx, peaks[pi]))
            active[ci]["miss"] = 0
        for ci, c in enumerate(active):
            if ci not in used_c:
                c["miss"] += 1
        for pi, y in enumerate(peaks):
            if pi not in used_p:
                chains.append({"pts": [(cx, y)], "miss": 0})
    lines = [[(x * scale, y * scale) for x, y in c["pts"]] for c in chains if len(c["pts"]) >= 3]
    lines.sort(key=lambda l: l[0][1])
    return LineModel(period=period * scale, half=HALF * period * scale, lines=lines, scale=scale)


def _distance_to_lines(model: LineModel, shape: tuple[int, int], scale: int) -> np.ndarray:
    h, w = shape
    rows = np.arange(h, dtype=np.float32)[:, None]
    cols = np.arange(w, dtype=np.float32)
    d = np.full((h, w), np.inf, np.float32)
    ext = model.period / scale * 0.8   # lines reach a little past their first/last strip centre
    for line in model.lines:
        xs = np.array([p[0] for p in line], np.float32) / scale
        ys = np.array([p[1] for p in line], np.float32) / scale
        cover = (cols >= xs[0] - ext) & (cols <= xs[-1] + ext)
        if not cover.any():
            continue
        y = np.interp(cols, xs, ys)
        dl = np.abs(rows - y[None, :])
        dl[:, ~cover] = np.inf
        np.minimum(d, dl, out=d)
    return d


def band_masks(model: LineModel, shape: tuple[int, int], scale: int,
               valid: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(band, interline) masks at analysed resolution `shape` (level-0 / scale)."""
    d = _distance_to_lines(model, shape, scale)
    p = model.period / scale
    band = d <= model.half / scale
    inter = (d >= INTER * p) & (d <= 1.5 * p)
    if valid is not None:
        band &= valid
        inter &= valid
    return band, inter


def background_threshold(img: np.ndarray, inter: np.ndarray, q: float = 0.98, cell: int = 150) -> np.ndarray:
    """Per-pixel threshold: q-quantile of interline values in each cell's 3x3 neighbourhood, taken at the cell
    centres and interpolated bilinearly between them (no rectangular steps). 255 where too few samples."""
    h, w = img.shape
    ny, nx = -(-h // cell), -(-w // cell)
    grid = np.full((ny, nx), 255.0, np.float32)
    for j in range(ny):
        for i in range(nx):
            y0, x0 = j * cell, i * cell
            ys = slice(max(0, y0 - cell), y0 + 2 * cell)
            xs = slice(max(0, x0 - cell), x0 + 2 * cell)
            bg = img[ys, xs][inter[ys, xs]]
            if bg.size >= 500:
                grid[j, i] = np.quantile(bg, q)
    cy = np.clip((np.arange(h) + 0.5) / cell - 0.5, 0, ny - 1)
    cx = np.clip((np.arange(w) + 0.5) / cell - 0.5, 0, nx - 1)
    y0 = np.minimum(np.floor(cy).astype(int), max(ny - 2, 0))
    x0 = np.minimum(np.floor(cx).astype(int), max(nx - 2, 0))
    y1, x1 = np.minimum(y0 + 1, ny - 1), np.minimum(x0 + 1, nx - 1)
    fy, fx = (cy - y0)[:, None], (cx - x0)[None, :]
    g = grid
    return (g[np.ix_(y0, x0)] * (1 - fy) * (1 - fx) + g[np.ix_(y0, x1)] * (1 - fy) * fx
            + g[np.ix_(y1, x0)] * fy * (1 - fx) + g[np.ix_(y1, x1)] * fy * fx).astype(np.float32)


def match_level(tile: np.ndarray, factor: int) -> np.ndarray:
    """Box-average a tile over `factor` px so a zoomed-in view is judged at the analysed resolution (its noise
    is what the background threshold was measured on). factor 1 returns the tile unchanged."""
    if factor <= 1:
        return tile
    a = tile.astype(np.float64)
    for axis in (0, 1):
        r = factor // 2
        pad = [(0, 0), (0, 0)]
        pad[axis] = (r + 1, factor - r - 1)
        c = np.cumsum(np.pad(a, pad, mode="edge"), axis=axis)
        n = a.shape[axis]
        a = (np.take(c, np.arange(factor, factor + n), axis=axis) - np.take(c, np.arange(0, n), axis=axis)) / factor
    return np.round(a).astype(np.uint8)


def to_json(m: LineModel) -> dict:
    return {"period": m.period, "half": m.half, "scale": m.scale,
            "lines": [[[float(x), float(y)] for x, y in l] for l in m.lines]}


def from_json(d: dict) -> LineModel:
    return LineModel(period=float(d["period"]), half=float(d["half"]), scale=int(d["scale"]),
                     lines=[[(float(x), float(y)) for x, y in l] for l in d["lines"]])
