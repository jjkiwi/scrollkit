"""Keeps opened volumes, overlays and label stores so tiles do not reopen them."""
from __future__ import annotations

import json
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
from zarr.storage import LocalStore

from ..cache import open_remote_store
from ..catalog import Catalog, PredictionInfo, SegmentInfo
from ..config import Settings
from ..labels import LabelStore
from ..mirror import LabelMirror
from ..maps import local_maps
from ..runs import RunInfo, list_runs, run_prediction
from ..predictions import PredictionOverlay
from ..weave import local_volumes
from .. import consensus as cs
from ..textlines import LineModel, background_threshold, band_masks, find_lines, from_json, to_json
from ..volume import TILE, SurfaceVolume

MAX_OPEN = 8
RUNS_TTL_S = 60
LINE_LEVEL = 3   # pyramid level the text-line model is computed on (1/8)


class NotFound(LookupError):
    pass


class Conflict(Exception):
    """The request is valid but the data needed for it is missing (-> 409)."""


@dataclass
class LineState:
    model: LineModel
    scale: int                       # level-0 px per analysed px
    mean: np.ndarray                 # consensus mean at the analysed level
    band: np.ndarray
    inter: np.ndarray
    thresholds: dict = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def threshold(self, q: float) -> np.ndarray:
        q = round(float(q), 4)
        with self.lock:
            if q not in self.thresholds:
                cell = max(32, int(round(150 * 8 / self.scale)))
                if len(self.thresholds) >= 2:            # a few MB each at level 3: keep the last two
                    self.thresholds.pop(next(iter(self.thresholds)))
                t = background_threshold(self.mean, self.inter, q, cell)
                self.thresholds[q] = np.clip(np.round(t), 0, 255).astype(np.uint8)
            return self.thresholds[q]

    def rows(self, ys: np.ndarray, xs: np.ndarray, a: np.ndarray) -> np.ndarray:
        """Sample an analysed-resolution array at level-0 pixel rows/cols."""
        ay = np.minimum(ys // self.scale, a.shape[0] - 1)
        ax = np.minimum(xs // self.scale, a.shape[1] - 1)
        return a[np.ix_(ay, ax)]


LINES_VERSION = 2   # bump when find_lines changes, so line models cached on disk are rebuilt


def pick_prediction(preds, name: str, volume: str):
    """The map called `name`; a run's own map (mine-*) exists once per scan, so prefer the one for `volume`."""
    named = [p for p in preds if p.name == name]
    return next((p for p in named if p.volume_hint == volume), named[0] if named else None)


def published_only(preds):
    """The organizers' maps: consensus, text lines and auto not-ink never mix in the user's own runs."""
    return [p for p in preds if not p.name.startswith("mine-")]


def line_cache_path(cache_dir, scroll: str, segment: str, volume: str, prediction_names) -> Path:
    """On-disk line model, keyed by the algorithm version and the set of predictions it was computed from."""
    import hashlib
    h = hashlib.sha1(("v%d|" % LINES_VERSION + "|".join(sorted(prediction_names))).encode()).hexdigest()[:12]
    return Path(cache_dir) / "textlines" / scroll / segment / f"{volume}.{h}.json"


class NotReady(Exception):
    """The thing exists but is still being computed in the background; retry later (HTTP 503)."""


class _LRU:
    def __init__(self, n: int):
        self.n, self.d, self.lock = n, OrderedDict(), threading.Lock()
        self._making: dict = {}

    def get_or_create(self, key, make: Callable):
        with self.lock:
            if key in self.d:
                self.d.move_to_end(key)
                return self.d[key]
            klock = self._making.setdefault(key, threading.Lock())
        with klock:   # one build per key; other keys are not held up
            with self.lock:
                if key in self.d:
                    self.d.move_to_end(key)
                    return self.d[key]
            try:
                obj = make()
            except BaseException:
                with self.lock:
                    self._making.pop(key, None)
                raise
            with self.lock:   # store and give up the key in one step, or a waiting thread would build it again
                self._making.pop(key, None)
                self.d[key] = obj
                while len(self.d) > self.n:
                    self.d.popitem(last=False)
                return obj

    def discard(self, key, obj) -> None:
        """Forget `obj`, unless another thread has already put a newer one in its place."""
        with self.lock:
            if self.d.get(key) is obj:
                del self.d[key]


class AppState:
    def __init__(self, settings: Settings, catalog: Catalog | None = None, store_opener=None):
        self.settings = settings
        self.catalog = catalog or Catalog(settings)
        self.store_opener = store_opener or open_remote_store
        self.mirror = LabelMirror(settings.labels_dir, settings.drive_dir) if settings.drive_dir else None
        self._volumes = _LRU(MAX_OPEN)
        self._preds = _LRU(MAX_OPEN)
        self._labels = _LRU(MAX_OPEN)
        self._lines = _LRU(MAX_OPEN)
        self._make_lock = threading.Lock()
        self._lines_lock = threading.Lock()
        self._line_locks: dict = {}
        self._line_threads: dict = {}
        self._line_failed: dict = {}
        self._gains: dict = {}
        self._stats: dict = {}
        self._deep = _LRU(2)
        self._runs: list[RunInfo] | None = None
        self._runs_at = 0.0
        self._runs_lock = threading.Lock()

    def segment(self, scroll: str, segment: str) -> SegmentInfo:
        info = self.catalog.describe(scroll, segment)
        if not info.volumes:
            raise NotFound(f"segment {scroll}/{segment} has no surface volumes")
        names = {v.name for v in info.volumes}
        info.volumes += [v for v in local_volumes(self.settings.volumes_dir, scroll, segment)
                         if v.source in names and v.name not in names]
        if self.settings.drive_dir:   # maps from the user's own Colab runs, listed next to the published ones
            for r in self.runs():
                for v in [v for v in info.volumes if not v.local]:
                    tif = run_prediction(self.settings.drive_dir, r.id, scroll, segment, v.name)
                    if tif:
                        info.predictions.append(PredictionInfo(f"mine-{r.id}", str(tif), v.name, local=tif))
        info.predictions += [m for m in local_maps(self.settings.maps_dir, scroll, segment) if m.volume_hint in names]
        return info

    def source(self, scroll: str, segment: str, volume: str) -> str:
        """The published scan behind a volume: labels, notes, meshes and ink maps belong to that one."""
        local = local_volumes(self.settings.volumes_dir, scroll, segment)
        return next((v.source for v in local if v.name == volume and v.source), volume)

    def runs(self) -> list[RunInfo]:
        """Finished runs on the Drive folder, re-read at most every RUNS_TTL_S seconds."""
        if not self.settings.drive_dir:
            return []
        now = time.monotonic()
        with self._runs_lock:
            if self._runs is None or now - self._runs_at >= RUNS_TTL_S:
                self._runs, self._runs_at = list_runs(self.settings.drive_dir), now
            return self._runs

    def volume(self, scroll: str, segment: str, volume: str) -> SurfaceVolume:
        def make():
            info = self.segment(scroll, segment)
            v = next((v for v in info.volumes if v.name == volume), None)
            if v is None:
                raise NotFound(f"volume {volume} not found in {scroll}/{segment}")
            return SurfaceVolume.open(LocalStore(v.local, read_only=True) if v.local
                                      else self.store_opener(self.settings, v.path))

        return self._volumes.get_or_create((scroll, segment, volume), make)

    def prediction(self, scroll: str, segment: str, volume: str, pred: str) -> PredictionOverlay:
        volume = self.source(scroll, segment, volume)

        def make():
            info = self.segment(scroll, segment)
            p = pick_prediction(info.predictions, pred, volume)
            if p is None:
                raise NotFound(f"prediction {pred} not found in {scroll}/{segment}")
            shape = self.volume(scroll, segment, volume).levels[0][1:]
            return PredictionOverlay.load(self.catalog.fs, self.settings, p, shape)

        key = (scroll, segment, volume, pred)
        ov = self._preds.get_or_create(key, make)
        if not ov.is_current():
            self._preds.discard(key, ov)
            ov = self._preds.get_or_create(key, make)
        return ov

    def all_predictions(self, scroll: str, segment: str, volume: str) -> list[PredictionOverlay]:
        preds = published_only(self.segment(scroll, segment).predictions)
        if not preds:
            raise Conflict(f"segment {scroll}/{segment} has no ink predictions")
        with self._preds.lock:   # combined overlays touch every prediction on every tile: keep them all open
            self._preds.n = max(self._preds.n, len(preds) + MAX_OPEN)
        return [self.prediction(scroll, segment, volume, p.name) for p in preds]

    def deep_reason(self, scroll: str, segment: str, volume: str) -> str | None:
        """Why the deep view is unavailable for this volume, or None if it is available."""
        from ..catalog import mesh_for, scroll_volume_for
        volume = self.source(scroll, segment, volume)
        info = self.segment(scroll, segment)
        if not mesh_for(info, volume):
            return "this scan has no segment mesh"
        lister = getattr(self.catalog, "list_volumes", None)
        try:
            volumes = lister(scroll) if lister is not None else []
        except OSError as e:
            return f"could not list the scroll's 3D volumes ({e})"
        if not scroll_volume_for(volumes, volume):
            return "the scroll's 3D volume for this scan is not in the bucket"
        return None

    def deep(self, scroll: str, segment: str, volume: str):
        """(SurfaceMesh, scroll-volume levels) for reading along the segment surface."""
        volume = self.source(scroll, segment, volume)

        def make():
            from ..catalog import load_tifxyz, mesh_for, scroll_volume_for
            from ..deep import SurfaceMesh
            from ..dicom import open_scroll_volume
            reason = self.deep_reason(scroll, segment, volume)
            if reason:
                raise Conflict(f"deep view unavailable: {reason}")
            info = self.segment(scroll, segment)
            root = f"{self.settings.bucket}/{scroll}/segments/{segment}/mesh/{mesh_for(info, volume)}"
            shape = self.volume(scroll, segment, volume).levels[0][1:]
            mesh = SurfaceMesh(load_tifxyz(self.catalog.fs, root), shape)
            sv = scroll_volume_for(self.catalog.list_volumes(scroll), volume)
            return mesh, open_scroll_volume(self.store_opener(self.settings, sv.path))

        return self._deep.get_or_create((scroll, segment, volume), make)

    def layer_stats(self, scroll: str, segment: str, volume: str, layer: int) -> tuple[float, float]:
        from ..volume import layer_stats
        key = (scroll, segment, volume, layer)
        if key not in self._stats:
            self._stats[key] = layer_stats(self.volume(scroll, segment, volume), layer)
        return self._stats[key]

    def line_state(self, scroll: str, segment: str, volume: str, wait: bool = True) -> LineState:
        """Text-line model of a segment from the mean of all its predictions (computed once, cached).

        The first build downloads every prediction and can take minutes. With wait=False (tile requests) an
        unbuilt model is started in the background and NotReady is raised at once, so tiles never queue on it.
        Builds of different segments never wait on each other."""
        volume = self.source(scroll, segment, volume)
        key = (scroll, segment, volume)
        with self._lines.lock:
            hit = self._lines.d.get(key)
        if hit is not None:
            return hit
        if not wait:
            if key in self._line_failed:
                raise self._line_failed[key]
            self._start_line_build(key)
            raise NotReady("the text-line model of this segment is still being computed (Detect text lines)")
        with self._lines_lock:
            lock = self._line_locks.setdefault(key, threading.Lock())
        with lock:
            try:
                st = self._lines.get_or_create(key, lambda: self._make_line_state(scroll, segment, volume))
            except (Conflict, ValueError) as e:
                self._line_failed[key] = e
                raise
            self._line_failed.pop(key, None)
            return st

    def _start_line_build(self, key) -> None:
        with self._lines_lock:
            t = self._line_threads.get(key)
            if t is not None and t.is_alive():
                return
            t = threading.Thread(target=self._build_quietly, args=key, daemon=True)
            self._line_threads[key] = t
            t.start()

    def _build_quietly(self, *key) -> None:
        try:
            self.line_state(*key)
        except Exception:  # noqa: BLE001 - recorded in _line_failed or retried on the next request
            pass

    def fiber_gain(self, scroll: str, segment: str, volume: str, level: int, layer: int, mode: str,
                   radius: int, strength: int, n: int = 12):
        """One learned fibre gain per (layer, projection, strength): background between text lines vs the
        whole segment, from windows spread over the segment. Same for every tile, so no seams and no
        dependence on which tile asked first. None when there is no line model (yet) -> axes filter."""
        from .. import fibers as fb
        from ..volume import project
        try:
            ls = self.line_state(scroll, segment, volume, wait=False)
        except (NotReady, Conflict, ValueError):
            return None
        key = (scroll, segment, volume, level, layer, mode, radius, strength)
        with self._lines_lock:
            if key in self._gains:
                return self._gains[key]
        vol = self.volume(scroll, segment, volume)
        size = TILE + 2 * fb.MARGIN
        k = ls.scale / 2**level

        def mean_power(mask):
            pts = np.argwhere(mask)
            acc, got = None, 0
            for i in np.linspace(0, len(pts) - 1, min(4 * n, len(pts))).astype(int) if len(pts) else []:
                cy, cx = pts[i] * k
                win = project(vol, level, int(cy) - size // 2, int(cx) - size // 2, size, size, layer, mode, radius)
                inside = win > 0
                if inside.mean() < 0.6:
                    continue
                p = fb.power(np.where(inside, win, np.uint8(round(win[inside].mean()))))   # same fill as tiles
                acc = p if acc is None else acc + p
                got += 1
                if got == n:
                    break
            return acc / got if got else None

        bg = mean_power(ls.inter)
        allp = mean_power(ls.band | ls.inter)
        gain = None if bg is None or allp is None else fb.learned_gain(allp, bg, strength)
        with self._lines_lock:
            if len(self._gains) > 64:
                self._gains.clear()
            self._gains[key] = gain
        return gain

    def _make_line_state(self, scroll: str, segment: str, volume: str) -> LineState:
        from ..export import voxel_um
        preds = self.all_predictions(scroll, segment, volume)
        vol = self.volume(scroll, segment, volume)
        level = min(LINE_LEVEL, len(vol.levels) - 1)
        _, h, w = vol.levels[level]
        mean = np.zeros((h, w), np.uint8)
        for ty in range(-(-h // TILE)):
            for tx in range(-(-w // TILE)):
                t = cs.mean_map(cs.stack(preds, level, ty, tx))
                y0, x0 = ty * TILE, tx * TILE
                mean[y0 : y0 + TILE, x0 : x0 + TILE] = t[: h - y0, : w - x0]
        mid = vol.depth // 2
        valid = vol.read(level, slice(mid, mid + 1), slice(0, h), slice(0, w))[0] > 0
        scale = 2**level
        path = line_cache_path(self.settings.cache_dir, scroll, segment, volume,
                               [p.name for p in published_only(self.segment(scroll, segment).predictions)])
        if path.exists():
            model = from_json(json.loads(path.read_text()))
        else:
            try:
                um = voxel_um(volume)
            except ValueError:
                um = 7.91
            model = find_lines(mean, valid, scale=scale, voxel_um=um)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(to_json(model)))
        band, inter = band_masks(model, mean.shape, scale, valid)
        return LineState(model, scale, mean, band, inter)

    def labels(self, scroll: str, segment: str, volume: str) -> LabelStore:
        volume = self.source(scroll, segment, volume)

        def make():
            shape = self.volume(scroll, segment, volume).levels[0][1:]
            return LabelStore(self.settings.labels_dir, scroll, segment, volume, shape)

        # one LabelStore per key ever (undo history lives in it), so creation is serialized
        with self._make_lock:
            return self._labels.get_or_create((scroll, segment, volume), make)
