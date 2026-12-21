"""Ink / not-ink label masks for one (scroll, segment, surface volume), stored as local zarr."""
from __future__ import annotations

import datetime as _dt
import itertools
import json
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import zarr
from zarr.storage import LocalStore

from . import __version__
from .volume import TILE

UNDO_DEPTH = 50
MAX_STROKE_PIXELS = 64_000_000  # bounding box limit: keeps one stroke + undo copy well under 1 GB RAM
CHUNK = 512
INK_RGBA = (255, 0, 60, 160)
NOTINK_RGBA = (0, 120, 255, 120)
StrokeClass = Literal["ink", "notink", "erase"]
BBox = tuple[int, int, int, int]  # y0, x0, y1, x1 (end exclusive)


@dataclass
class StrokeResult:
    stroke_id: int
    bbox: BBox | None


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


class LabelStore:
    def __init__(self, labels_dir: Path, scroll: str, segment: str, volume: str, shape: tuple[int, int]):
        self.dir = Path(labels_dir) / scroll / segment / volume
        self.scroll, self.segment, self.volume = scroll, segment, volume
        self.shape = (int(shape[0]), int(shape[1]))
        self.dir.mkdir(parents=True, exist_ok=True)
        self._meta_path = self.dir / "meta.json"
        self._lock = threading.Lock()
        self._undo: deque = deque(maxlen=UNDO_DEPTH)
        self._ids = itertools.count(1)
        zpath = self.dir / "labels.zarr"
        if self._meta_path.exists():
            self.meta = json.loads(self._meta_path.read_text())
            if tuple(self.meta["shape"]) != self.shape:
                raise ValueError(f"labels in {self.dir} have shape {self.meta['shape']}, not {list(self.shape)}")
            g = zarr.open_group(LocalStore(zpath), mode="r+")
            self._ink, self._notink = g["ink"], g["notink"]
        else:
            g = zarr.open_group(LocalStore(zpath), mode="w")
            kw = dict(shape=self.shape, dtype="uint8", chunks=(CHUNK, CHUNK), fill_value=0)
            self._ink = g.create_array("ink", **kw)
            self._notink = g.create_array("notink", **kw)
            self.meta = {
                "scroll": scroll, "segment": segment, "volume": volume, "shape": list(self.shape),
                "created": _now(), "updated": _now(), "tool_version": __version__, "layers_viewed": [],
            }
            self._save_meta()

    # ----- public API -----
    def ink_array(self):
        return self._ink

    def notink_array(self):
        return self._notink

    def note_layer(self, layer: int) -> None:
        with self._lock:
            if layer not in self.meta["layers_viewed"]:
                self.meta["layers_viewed"] = sorted(self.meta["layers_viewed"] + [int(layer)])
                self._save_meta()

    def apply_stroke(self, cls: StrokeClass, points, radius: float) -> StrokeResult:
        if cls not in ("ink", "notink", "erase"):
            raise ValueError(f"unknown label class {cls!r}")
        if not points:
            raise ValueError("a stroke needs at least one point")
        if radius <= 0:
            raise ValueError("brush radius must be > 0")
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)  # (x, y)
        h, w = self.shape
        r = float(radius)
        y0 = max(int(np.floor(pts[:, 1].min() - r)), 0)
        x0 = max(int(np.floor(pts[:, 0].min() - r)), 0)
        y1 = min(int(np.floor(pts[:, 1].max() + r)) + 1, h)
        x1 = min(int(np.floor(pts[:, 0].max() + r)) + 1, w)
        sid = next(self._ids)
        if y0 >= y1 or x0 >= x1:
            return StrokeResult(sid, None)
        area = (y1 - y0) * (x1 - x0)
        if area > MAX_STROKE_PIXELS:
            raise ValueError(
                f"Stroke covers {area / 1e6:.0f} MP (limit {MAX_STROKE_PIXELS / 1e6:.0f} MP); zoom in to paint"
            )
        mask = _brush_mask(pts, r, y0, x0, y1, x1)
        if not mask.any():
            return StrokeResult(sid, None)
        with self._lock:
            ink = np.asarray(self._ink[y0:y1, x0:x1])
            notink = np.asarray(self._notink[y0:y1, x0:x1])
            self._undo.append(((y0, x0, y1, x1), ink.copy(), notink.copy()))
            if cls == "ink":
                ink[mask], notink[mask] = 255, 0
            elif cls == "notink":
                ink[mask], notink[mask] = 0, 255
            else:
                ink[mask], notink[mask] = 0, 0
            self._ink[y0:y1, x0:x1] = ink
            self._notink[y0:y1, x0:x1] = notink
            self.meta["updated"] = _now()
            self._save_meta()
        return StrokeResult(sid, (y0, x0, y1, x1))

    def undo(self) -> BBox | None:
        with self._lock:
            if not self._undo:
                return None
            (y0, x0, y1, x1), ink, notink = self._undo.pop()
            self._ink[y0:y1, x0:x1] = ink
            self._notink[y0:y1, x0:x1] = notink
            self.meta["updated"] = _now()
            self._save_meta()
            return (y0, x0, y1, x1)

    def tile(self, level: int, ty: int, tx: int) -> np.ndarray:
        f = 2**level
        h, w = self.shape
        y0, x0 = ty * TILE * f, tx * TILE * f
        y1, x1 = min(y0 + TILE * f, h), min(x0 + TILE * f, w)
        out = np.zeros((TILE, TILE, 4), np.uint8)
        if y0 >= y1 or x0 >= x1 or not self._any_chunk(y0, x0, y1, x1):
            return out
        ink = _maxpool(np.asarray(self._ink[y0:y1, x0:x1]), f)
        notink = _maxpool(np.asarray(self._notink[y0:y1, x0:x1]), f)
        hh, ww = ink.shape
        out[:hh, :ww][notink > 0] = NOTINK_RGBA
        out[:hh, :ww][ink > 0] = INK_RGBA
        return out

    # ----- internals -----
    def _any_chunk(self, y0: int, x0: int, y1: int, x1: int) -> bool:
        """Cheap test whether any label chunk was ever written in the region."""
        base = self.dir / "labels.zarr"
        for cy in range(y0 // CHUNK, (y1 - 1) // CHUNK + 1):
            for cx in range(x0 // CHUNK, (x1 - 1) // CHUNK + 1):
                for name in ("ink", "notink"):
                    if (base / name / "c" / str(cy) / str(cx)).exists():
                        return True
        return False

    def _save_meta(self) -> None:
        tmp = self._meta_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.meta, indent=1))
        for attempt in range(20):   # Windows refuses the replace while another process (Drive mirror) reads the file
            try:
                tmp.replace(self._meta_path)
                return
            except PermissionError:
                if attempt == 19:
                    raise
                time.sleep(0.05)


def _brush_mask(pts: np.ndarray, r: float, y0: int, x0: int, y1: int, x1: int) -> np.ndarray:
    """Union of discs of radius r along the polyline through pts (x, y), on grid [y0:y1, x0:x1]."""
    samples = [pts[0]]
    for a, b in zip(pts[:-1], pts[1:]):
        n = max(int(np.ceil(np.hypot(*(b - a)) / max(r / 2, 0.5))), 1)
        samples.extend(a + (b - a) * (i / n) for i in range(1, n + 1))
    mask = np.zeros((y1 - y0, x1 - x0), bool)
    ri = int(np.ceil(r))
    for px, py in samples:
        cy0, cy1 = max(int(py) - ri, y0), min(int(py) + ri + 1, y1)
        cx0, cx1 = max(int(px) - ri, x0), min(int(px) + ri + 1, x1)
        if cy0 >= cy1 or cx0 >= cx1:
            continue
        yy, xx = np.mgrid[cy0:cy1, cx0:cx1]
        mask[cy0 - y0 : cy1 - y0, cx0 - x0 : cx1 - x0] |= (yy - py) ** 2 + (xx - px) ** 2 <= r * r
    return mask


def _maxpool(a: np.ndarray, f: int) -> np.ndarray:
    if f == 1:
        return a
    h, w = a.shape
    hh, ww = -(-h // f), -(-w // f)
    pad = np.zeros((hh * f, ww * f), a.dtype)
    pad[:h, :w] = a
    return pad.reshape(hh, f, ww, f).max(axis=(1, 3))
