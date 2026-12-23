"""Project hand labels painted on a flattened segment into the scroll's 3D volume.

Every labelled surface pixel becomes a short run of voxels along the surface normal, from `below` to `above`
voxels (offset k looks like surface layer 16 + k). The result is a sparse OME-Zarr 0.5 volume on the
scroll-volume grid of the same scan: 0 unlabelled, 1 not ink, 2 ink (ink wins where both land).
"""
from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path

import numpy as np
import zarr
from zarr.codecs import BloscCodec
from zarr.storage import LocalStore

from . import __version__
from .deep import SurfaceMesh
from .labels import LabelStore
from .volume import TILE

CLASS_NOTINK, CLASS_INK = 1, 2
CHUNK3 = 128
MAX_VOXELS = 50_000_000


def project_labels(store: LabelStore, mesh: SurfaceMesh, vol_shape: tuple[int, int, int], out_dir: Path,
                   below: int = 2, above: int = 2, max_voxels: int = MAX_VOXELS,
                   voxel_um: float | None = None, extra_attrs: dict | None = None) -> Path:
    if below < 0 or above < 0 or below + above > 120:
        raise ValueError("thickness must be 0..120 voxels in total (below, above >= 0)")
    h, w = store.shape
    ink_a, not_a = store.ink_array(), store.notink_array()
    # voxels are bucketed per 128^3 chunk as compact (int32 index inside the chunk, uint8 class) pairs
    buckets: dict[tuple[int, int, int], list[tuple[np.ndarray, np.ndarray]]] = {}
    total = 0
    zmax, ymax, xmax = vol_shape
    for ty in range(-(-h // TILE)):
        for tx in range(-(-w // TILE)):
            y0, x0 = ty * TILE, tx * TILE
            y1, x1 = min(y0 + TILE, h), min(x0 + TILE, w)
            if not store._any_chunk(y0, x0, y1, x1):
                continue
            lab = np.zeros((TILE, TILE), np.uint8)
            lab[: y1 - y0, : x1 - x0][np.asarray(not_a[y0:y1, x0:x1]) > 0] = CLASS_NOTINK
            lab[: y1 - y0, : x1 - x0][np.asarray(ink_a[y0:y1, x0:x1]) > 0] = CLASS_INK
            if not lab.any():
                continue
            for k in range(-below, above + 1):
                xyz, ok = mesh.points(0, ty, tx, offset=float(k))
                sel = ok & (lab > 0)
                if not sel.any():
                    continue
                idx = np.floor(xyz[sel] + 0.5).astype(np.int32)        # nearest voxel (n, xyz)
                inside = ((idx >= 0) & (idx < np.array([xmax, ymax, zmax], np.int32))).all(1)
                idx, cls = idx[inside], lab[sel][inside]
                total += len(idx)
                if total > max_voxels:
                    raise ValueError(f"more than {max_voxels:,} labelled voxels: use a smaller thickness "
                                     "(below/above) or export fewer labels")
                cz, cy, cx = idx[:, 2] // CHUNK3, idx[:, 1] // CHUNK3, idx[:, 0] // CHUNK3
                local = ((idx[:, 2] % CHUNK3) * CHUNK3 + idx[:, 1] % CHUNK3) * CHUNK3 + idx[:, 0] % CHUNK3
                cid = (cz * 4096 + cy) * 4096 + cx
                for c in np.unique(cid):
                    m = cid == c
                    key = (int(c // (4096 * 4096)), int(c // 4096 % 4096), int(c % 4096))
                    buckets.setdefault(key, []).append((local[m].astype(np.int32), cls[m]))

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    um = voxel_um or 1.0          # OME scale must be positive; unknown size -> 1 voxel unit
    attrs = {
        "ome": {"version": "0.5", "multiscales": [{
            "name": "labels3d",
            "axes": [dict({"name": a, "type": "space"}, **({"unit": "micrometer"} if voxel_um else {}))
                     for a in ("z", "y", "x")],
            "datasets": [{"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [um] * 3}]}],
        }]},
        "scrollkit": dict({"values": {"unlabelled": 0, "notink": CLASS_NOTINK, "ink": CLASS_INK},
                           "below": below, "above": above, "offset_meaning": "offset k ~ surface layer 16 + k",
                           # exports without this entry are half a surface pixel off (less than a voxel)
                           "position": "middle of the surface pixel, normal of the nearest mesh point",
                           "segment": store.segment, "volume": store.volume, "tool_version": __version__,
                           "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")},
                          **(extra_attrs or {})),
    }
    g = zarr.open_group(LocalStore(out / "labels3d.zarr"), mode="w", zarr_format=3, attributes=attrs)
    arr = g.create_array("0", shape=vol_shape, dtype="uint8", chunks=(CHUNK3,) * 3, fill_value=0,
                         compressors=BloscCodec(cname="zstd", clevel=3, shuffle="bitshuffle", typesize=1),
                         dimension_names=("z", "y", "x"), config={"write_empty_chunks": False})
    n_ink = n_not = 0
    bmin, bmax = np.full(3, np.iinfo(np.int64).max), np.full(3, -1)
    for (cz, cy, cx), parts in sorted(buckets.items()):
        z0, y0, x0 = cz * CHUNK3, cy * CHUNK3, cx * CHUNK3
        ez, ey, ex = min(z0 + CHUNK3, zmax), min(y0 + CHUNK3, ymax), min(x0 + CHUNK3, xmax)
        full = np.zeros(CHUNK3 ** 3, np.uint8)
        for loc, c in parts:
            np.maximum.at(full, loc, c)                               # ink (2) wins over not ink (1)
        buckets[(cz, cy, cx)] = []                                     # free as we go
        full = full.reshape(CHUNK3, CHUNK3, CHUNK3)
        n_ink += int((full == CLASS_INK).sum())
        n_not += int((full == CLASS_NOTINK).sum())
        nz = np.argwhere(full)
        bmin = np.minimum(bmin, nz.min(0) + (z0, y0, x0))
        bmax = np.maximum(bmax, nz.max(0) + (z0, y0, x0))
        arr[z0:ez, y0:ey, x0:ex] = full[: ez - z0, : ey - y0, : ex - x0]
    bbox = None if bmax[0] < 0 else {a: [int(bmin[i]), int(bmax[i])] for i, a in enumerate("zyx")}
    info = {"voxels": {"ink": n_ink, "notink": n_not},
            "bbox": bbox, "shape": list(vol_shape), **attrs["scrollkit"]}
    (out / "labels3d.json").write_text(json.dumps(info, indent=1))
    return out


_running: set = set()
_running_lock = __import__("threading").Lock()


@__import__("contextlib").contextmanager
def busy(key):
    """At most one 3D export per (scroll, segment, volume) at a time; a second one is refused."""
    with _running_lock:
        if key in _running:
            raise RuntimeError("a 3D export of these labels is already running: wait for it to finish")
        _running.add(key)
    try:
        yield
    finally:
        with _running_lock:
            _running.discard(key)


def export_dir(root: Path, below: int, above: int, now: _dt.datetime | None = None) -> Path:
    """A new folder per export (date-time and thickness in its name), so exports never overwrite each other."""
    now = now or _dt.datetime.now()
    base = f"{now:%Y%m%d-%H%M%S}-pm{below}" + ("" if above == below else f"-{above}")
    out, n = Path(root) / base, 1
    while out.exists():
        n += 1
        out = Path(root) / f"{base}-{n}"
    return out
