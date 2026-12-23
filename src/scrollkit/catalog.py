"""Discover scrolls, segments, surface volumes and published predictions in the open-data bucket."""
from __future__ import annotations

import io
import json
import threading
import time
from pathlib import Path
from dataclasses import dataclass, field

import numpy as np
import tifffile

from .config import Settings

SKIP_SCROLLS = {"metadata", "cass94snumero"}
LISTING_TTL_S = 600


@dataclass
class VolumeInfo:
    name: str
    path: str
    local: Path | None = None       # a scan made on this computer (see weave.py) instead of one in the bucket
    source: str | None = None       # the published scan it was made from: same pixel grid, shares its labels
    voxel_um: float | None = None


@dataclass
class PredictionInfo:
    name: str
    path: str
    volume_hint: str | None
    local: Path | None = None   # a run's prediction.tif on the Drive folder (no S3 download)


@dataclass
class SegmentInfo:
    scroll: str
    segment: str
    volumes: list[VolumeInfo] = field(default_factory=list)
    predictions: list[PredictionInfo] = field(default_factory=list)
    meshes: list[str] = field(default_factory=list)


@dataclass
class Tifxyz:
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    meta: dict


def _base(name: str) -> str:
    return name.rstrip("/").rsplit("/", 1)[-1]


class Catalog:
    def __init__(self, settings: Settings, fs=None):
        if fs is None:
            import s3fs

            fs = s3fs.S3FileSystem(anon=True)
        self.fs = fs
        self.bucket = settings.bucket
        self._memo: dict[str, tuple[float, list[dict]]] = {}
        self._lock = threading.Lock()

    def _ls(self, rel: str) -> list[dict]:
        path = f"{self.bucket}/{rel}".rstrip("/")
        with self._lock:
            hit = self._memo.get(path)
            if hit and time.time() - hit[0] < LISTING_TTL_S:
                return hit[1]
        try:
            entries = self.fs.ls(path, detail=True)
        except FileNotFoundError:
            entries = []
        with self._lock:
            self._memo[path] = (time.time(), entries)
        return entries

    def _dirs(self, rel: str) -> list[str]:
        return sorted(_base(e["name"]) for e in self._ls(rel) if e.get("type") == "directory")

    def _files(self, rel: str) -> list[str]:
        return sorted(_base(e["name"]) for e in self._ls(rel) if e.get("type") != "directory")

    def list_scrolls(self) -> list[str]:
        return [d for d in self._dirs("") if not d.startswith("_") and d not in SKIP_SCROLLS]

    def list_segments(self, scroll: str) -> list[str]:
        return self._dirs(f"{scroll}/segments")

    def list_volumes(self, scroll: str) -> list[VolumeInfo]:
        """Whole-scroll 3D CT volumes (OME-Zarr). `.vcd3d` variants use a codec zarr cannot read."""
        names = [d[: -len(".zarr")] for d in self._dirs(f"{scroll}/volumes") if d.endswith(".zarr")]
        return [VolumeInfo(n, f"{scroll}/volumes/{n}.zarr") for n in names if not n.endswith(".vcd3d")]

    def describe(self, scroll: str, segment: str) -> SegmentInfo:
        root = f"{scroll}/segments/{segment}"
        vol_names = [d[: -len(".zarr")] for d in self._dirs(f"{root}/surface-volumes") if d.endswith(".zarr")]
        volumes = [VolumeInfo(n, f"{root}/surface-volumes/{n}.zarr") for n in vol_names]
        preds = []
        for f in self._files(f"{root}/ink-detection"):
            if not f.lower().endswith((".tif", ".tiff")):
                continue
            matches = [v for v in vol_names if f"-{v}-" in f]
            hint = max(matches, key=len) if matches else None
            preds.append(PredictionInfo(f, f"{root}/ink-detection/{f}", hint))
        meshes = [d for d in self._dirs(f"{root}/mesh") if d.endswith(".tifxyz")]
        return SegmentInfo(scroll, segment, volumes, preds, meshes)


def load_tifxyz(fs, path: str) -> Tifxyz:
    path = path.rstrip("/")
    meta = json.loads(fs.cat_file(f"{path}/meta.json"))
    arrs = [tifffile.imread(io.BytesIO(fs.cat_file(f"{path}/{c}.tif"))) for c in "xyz"]
    return Tifxyz(*arrs, meta=meta)


def volume_id(volume_name: str) -> str | None:
    """The 14-digit id of a scan, from the name of a whole-scroll volume or of a surface volume."""
    import re
    m = re.search(r"volume-(\d{14})", volume_name) or re.match(r"(\d{14})-", volume_name)
    return m.group(1) if m else None


def mesh_for(info: SegmentInfo, volume_name: str) -> str | None:
    """The segment mesh made on the same scan as this surface volume (matched on the 14-digit scan id). A scan may
    have two meshes, the second one marked -t2 like the surface volumes that belong to it."""
    vid = volume_id(volume_name)
    if not vid:
        return None
    second = volume_name.endswith("-t2")
    return next((m for m in info.meshes if f"-on-{vid}-" in m and m.endswith("-t2.tifxyz") == second), None)


def scroll_volume_for(volumes: list[VolumeInfo], volume_name: str) -> VolumeInfo | None:
    """The whole-scroll volume of the same scan (skipping `.vcd3d` encodings)."""
    vid = volume_id(volume_name)
    if not vid:
        return None
    return next((v for v in volumes if v.name.startswith(f"{vid}-") and not v.name.endswith(".vcd3d")), None)
