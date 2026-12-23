"""Overlay published ink-detection predictions (2D TIFFs) on a surface volume."""
from __future__ import annotations

import hashlib
import shutil
import threading
import time
from pathlib import Path

import numpy as np
import tifffile
import zarr
from zarr.storage import LocalStore

from .cache import get_cache
from .catalog import PredictionInfo
from .config import Settings
from .volume import TILE

STRIP = 4096
MAX_LEVEL = 5
TOUCH_INTERVAL_S = 30  # how often viewing an overlay refreshes its place in the LRU cache
READ_ATTEMPTS = 5
INK_RGB = (255, 200, 0)
_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


def _lock_for(key: str) -> threading.Lock:
    """One lock per converted map, shared by every overlay that shows it: a map is read or rebuilt, never both."""
    with _locks_guard:
        return _locks.setdefault(key, threading.Lock())


def _dir_size(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def _downsample2(a: np.ndarray) -> np.ndarray:
    h, w = a.shape
    a = a[: h - h % 2 or None, : w - w % 2 or None] if (h > 1 and w > 1) else a
    h2, w2 = a.shape[0] // 2, a.shape[1] // 2
    if h2 == 0 or w2 == 0:
        return a[:1, :1].copy()
    return a[: h2 * 2, : w2 * 2].reshape(h2, 2, w2, 2).mean(axis=(1, 3)).round().astype(np.uint8)


def _convert(tif_path: Path, out: Path) -> None:
    """TIFF -> local zarr pyramid (levels 0..MAX_LEVEL), streamed in row strips."""
    with tifffile.TiffFile(tif_path) as tf, tf.aszarr(level=0) as store:
        _convert_from(zarr.open_array(store, mode="r"), out)


def _convert_from(src, out: Path) -> None:
    if src.ndim != 2:
        raise ValueError(f"expected a 2D prediction image, got shape {src.shape}")
    g = zarr.open_group(LocalStore(out), mode="w")
    h, w = src.shape
    prev = src
    for lvl in range(MAX_LEVEL + 1):
        if lvl > 0:
            h, w = (h + 1) // 2, (w + 1) // 2
        dst = g.create_array(str(lvl), shape=(h, w), dtype="uint8", chunks=(512, 512), fill_value=0)
        step = STRIP if lvl == 0 else STRIP * 2
        for r0 in range(0, prev.shape[0], step):
            block = np.asarray(prev[r0 : r0 + step], dtype=np.uint8)
            if lvl > 0:
                # pad odd edges by replication so (h+1)//2 rows/cols come out
                if block.shape[0] % 2:
                    block = np.concatenate([block, block[-1:]], axis=0)
                if block.shape[1] % 2:
                    block = np.concatenate([block, block[:, -1:]], axis=1)
                block = _downsample2(block)
                dst[r0 // 2 : r0 // 2 + block.shape[0]] = block
            else:
                dst[r0 : r0 + block.shape[0]] = block
        prev = dst
    (out / "DONE").write_text("ok")


def _file_version(path: Path) -> str:
    st = Path(path).stat()
    return hashlib.sha1(f"{Path(path).resolve()}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:16]


class PredictionOverlay:
    def __init__(self, fs, settings: Settings, pred: PredictionInfo, target_shape: tuple[int, int]):
        self._fs, self._settings, self._pred = fs, settings, pred
        self.target_shape = (int(target_shape[0]), int(target_shape[1]))
        if pred.local:   # run maps share names across segments/volumes: key the cache by the file itself
            self.version = _file_version(pred.local)
            self.key = f"pred/local-{self.version}"
            self.dir = Path(settings.cache_dir) / "predictions" / f"local-{self.version}.zarr"
        else:
            self.version = None   # published maps never change
            self.key = f"pred/{pred.name}"
            self.dir = Path(settings.cache_dir) / "predictions" / f"{pred.name}.zarr"
        self._levels: list = []
        self._last_touch = 0.0

    def is_current(self) -> bool:
        """False when the file on this computer was replaced or removed since it was opened."""
        if self.version is None:
            return True
        try:
            return _file_version(self._pred.local) == self.version
        except OSError:
            return False

    @classmethod
    def load(cls, fs, settings: Settings, pred: PredictionInfo, target_shape) -> "PredictionOverlay":
        ov = cls(fs, settings, pred, target_shape)
        with _lock_for(ov.key):
            ov._ensure()
        return ov

    def _ensure(self) -> None:
        """Convert the map unless it is in the cache. The caller holds the map's lock."""
        cache = get_cache(self._settings)
        # touch first: it waits for an eviction that is still deleting files
        if cache.touch(self.key) and (self.dir / "DONE").exists():
            if not self._levels:
                self._open()
            return
        self._levels = []
        cache.remove(self.key)   # an unlisted map cannot be evicted while it is being rebuilt
        shutil.rmtree(self.dir, ignore_errors=True)
        self.dir.parent.mkdir(parents=True, exist_ok=True)
        if self._pred.local:
            local = Path(self._pred.local)
            if local.stat().st_size > cache.limit_bytes:
                raise ValueError(f"prediction {self._pred.name} is larger than the cache limit")
            tif = self.dir.parent / f"{self.dir.stem}.download"
            try:
                shutil.copyfile(local, tif)   # one read through Drive, then convert from local disk
                _convert(tif, self.dir)
            finally:
                tif.unlink(missing_ok=True)
        else:
            remote = f"{self._settings.bucket}/{self._pred.path}"
            if self._fs.size(remote) > cache.limit_bytes:
                raise ValueError(f"prediction {self._pred.name} is larger than the cache limit")
            tif = self.dir.parent / f"{self._pred.name}.download"
            try:
                self._fs.get(remote, str(tif))
                _convert(tif, self.dir)
            finally:
                tif.unlink(missing_ok=True)
        size = _dir_size(self.dir)
        if not cache.register_external(self.key, self.dir, size):
            shutil.rmtree(self.dir, ignore_errors=True)
            raise ValueError(f"prediction {self._pred.name} ({size} B) does not fit in the cache limit")
        self._open()

    def _open(self) -> None:
        g = zarr.open_group(LocalStore(self.dir, read_only=True), mode="r")
        self._levels = [g[str(i)] for i in range(MAX_LEVEL + 1)]

    def _read(self, sample):
        """`sample(levels)`, repeated when the cache evicted the map meanwhile (missing chunks read as zeros)."""
        done = self.dir / "DONE"
        with _lock_for(self.key):
            for _ in range(READ_ATTEMPTS):
                if not self._levels or not done.exists():
                    self._ensure()
                try:
                    out = sample(self._levels)
                except Exception:
                    if done.exists():
                        raise
                    continue
                if done.exists():
                    return out
        raise RuntimeError(f"prediction {self._pred.name} keeps being evicted: the cache limit is too small")

    def tile(self, level: int, ty: int, tx: int) -> np.ndarray:
        now = time.monotonic()
        if now - self._last_touch >= TOUCH_INTERVAL_S:
            self._last_touch = now
            get_cache(self._settings).touch(self.key)
        th, tw = self.target_shape
        f = 2**level
        lh, lw = -(-th // f), -(-tw // f)  # target size at this level
        ys = np.arange(ty * TILE, ty * TILE + TILE)
        xs = np.arange(tx * TILE, tx * TILE + TILE)
        out = np.zeros((TILE, TILE), np.uint8)
        vy, vx = ys < lh, xs < lw
        if not vy.any() or not vx.any():
            return out
        out[np.ix_(vy, vx)] = self._read(lambda levels: self._sample(levels, f, ys[vy], xs[vx]))
        return out

    def _sample(self, levels, f: int, ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
        th, tw = self.target_shape
        ph, pw = levels[0].shape
        sy, sx = ph / th, pw / tw  # prediction px per target level-0 px
        step = f * min(sy, sx)
        p = 0
        while p < MAX_LEVEL and 2 ** (p + 1) <= step:
            p += 1
        src = levels[p]
        py = np.minimum((ys * f * sy / 2**p).astype(np.int64), src.shape[0] - 1)
        px = np.minimum((xs * f * sx / 2**p).astype(np.int64), src.shape[1] - 1)
        win = np.asarray(src[py.min() : py.max() + 1, px.min() : px.max() + 1])
        return win[np.ix_(py - py.min(), px - px.min())]


def colorize(p: np.ndarray, threshold: int = 128) -> np.ndarray:
    rgba = np.zeros(p.shape + (4,), np.uint8)
    on = p >= threshold
    rgba[on, 0], rgba[on, 1], rgba[on, 2] = INK_RGB
    rgba[on, 3] = p[on]
    return rgba
