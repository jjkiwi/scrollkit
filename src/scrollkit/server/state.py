"""Keeps opened volumes, overlays and label stores so tiles do not reopen them."""
from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Callable

from ..cache import open_remote_store
from ..catalog import Catalog, SegmentInfo
from ..config import Settings
from ..labels import LabelStore
from ..predictions import PredictionOverlay
from ..volume import SurfaceVolume

MAX_OPEN = 8


class NotFound(LookupError):
    pass


class _LRU:
    def __init__(self, n: int):
        self.n, self.d, self.lock = n, OrderedDict(), threading.Lock()

    def get_or_create(self, key, make: Callable):
        with self.lock:
            if key in self.d:
                self.d.move_to_end(key)
                return self.d[key]
        obj = make()
        with self.lock:
            obj = self.d.setdefault(key, obj)
            self.d.move_to_end(key)
            while len(self.d) > self.n:
                self.d.popitem(last=False)
            return obj


class AppState:
    def __init__(self, settings: Settings, catalog: Catalog | None = None, store_opener=None):
        self.settings = settings
        self.catalog = catalog or Catalog(settings)
        self.store_opener = store_opener or open_remote_store
        self._volumes = _LRU(MAX_OPEN)
        self._preds = _LRU(MAX_OPEN)
        self._labels = _LRU(MAX_OPEN)
        self._make_lock = threading.Lock()

    def segment(self, scroll: str, segment: str) -> SegmentInfo:
        info = self.catalog.describe(scroll, segment)
        if not info.volumes:
            raise NotFound(f"segment {scroll}/{segment} has no surface volumes")
        return info

    def volume(self, scroll: str, segment: str, volume: str) -> SurfaceVolume:
        def make():
            info = self.segment(scroll, segment)
            v = next((v for v in info.volumes if v.name == volume), None)
            if v is None:
                raise NotFound(f"volume {volume} not found in {scroll}/{segment}")
            return SurfaceVolume.open(self.store_opener(self.settings, v.path))

        return self._volumes.get_or_create((scroll, segment, volume), make)

    def prediction(self, scroll: str, segment: str, volume: str, pred: str) -> PredictionOverlay:
        def make():
            info = self.segment(scroll, segment)
            p = next((p for p in info.predictions if p.name == pred), None)
            if p is None:
                raise NotFound(f"prediction {pred} not found in {scroll}/{segment}")
            shape = self.volume(scroll, segment, volume).levels[0][1:]
            return PredictionOverlay.load(self.catalog.fs, self.settings, p, shape)

        return self._preds.get_or_create((scroll, segment, volume, pred), make)

    def all_predictions(self, scroll: str, segment: str, volume: str) -> list[PredictionOverlay]:
        info = self.segment(scroll, segment)
        if not info.predictions:
            raise NotFound(f"segment {scroll}/{segment} has no ink predictions")
        return [self.prediction(scroll, segment, volume, p.name) for p in info.predictions]

    def labels(self, scroll: str, segment: str, volume: str) -> LabelStore:
        def make():
            shape = self.volume(scroll, segment, volume).levels[0][1:]
            return LabelStore(self.settings.labels_dir, scroll, segment, volume, shape)

        # one LabelStore per key ever (undo history lives in it), so creation is serialized
        with self._make_lock:
            return self._labels.get_or_create((scroll, segment, volume), make)
