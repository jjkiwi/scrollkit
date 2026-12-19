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
    keys, classes, total = [], [], 0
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
                idx = np.round(xyz[sel]).astype(np.int64)            # (n, xyz)
                inside = ((idx >= 0) & (idx < np.array([xmax, ymax, zmax]))).all(1)
                idx = idx[inside]
                total += len(idx)
                if total > max_voxels:
                    raise ValueError(f"more than {max_voxels:,} labelled voxels: use a smaller thickness "
                                     "(below/above) or export fewer labels")
                keys.append((idx[:, 2] * ymax + idx[:, 1]) * xmax + idx[:, 0])
                classes.append(lab[sel][inside])
    key = np.concatenate(keys) if keys else np.zeros(0, np.int64)
    cls = np.concatenate(classes) if classes else np.zeros(0, np.uint8)
    if len(key):
        order = np.lexsort((cls, key))                                 # per voxel, highest class last
        key, cls = key[order], cls[order]
        last = np.r_[key[1:] != key[:-1], True]
        key, cls = key[last], cls[last]
    z, rem = np.divmod(key, ymax * xmax)
    y, x = np.divmod(rem, xmax)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    um = voxel_um or 0.0
    attrs = {
        "ome": {"version": "0.5", "multiscales": [{
            "name": "labels3d",
            "axes": [{"name": a, "type": "space", "unit": "micrometer"} for a in ("z", "y", "x")],
            "datasets": [{"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [um] * 3}]}],
        }]},
        "scrollkit": dict({"values": {"unlabelled": 0, "notink": CLASS_NOTINK, "ink": CLASS_INK},
                           "below": below, "above": above, "offset_meaning": "offset k ~ surface layer 16 + k",
                           "segment": store.segment, "volume": store.volume, "tool_version": __version__,
                           "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")},
                          **(extra_attrs or {})),
    }
    g = zarr.open_group(LocalStore(out / "labels3d.zarr"), mode="w", zarr_format=3, attributes=attrs)
    arr = g.create_array("0", shape=vol_shape, dtype="uint8", chunks=(CHUNK3,) * 3, fill_value=0,
                         compressors=BloscCodec(cname="zstd", clevel=3, shuffle="bitshuffle", typesize=1),
                         dimension_names=("z", "y", "x"), config={"write_empty_chunks": False})
    if len(key):
        cid = (z // CHUNK3 * 10**6 + y // CHUNK3) * 10**6 + x // CHUNK3
        order = np.argsort(cid, kind="stable")
        z, y, x, cls, cid = z[order], y[order], x[order], cls[order], cid[order]
        starts = np.r_[0, np.nonzero(np.diff(cid))[0] + 1, len(cid)]
        for a, b in zip(starts[:-1], starts[1:]):
            cz, cy, cx = z[a] // CHUNK3 * CHUNK3, y[a] // CHUNK3 * CHUNK3, x[a] // CHUNK3 * CHUNK3
            ez, ey, ex = min(cz + CHUNK3, zmax), min(cy + CHUNK3, ymax), min(cx + CHUNK3, xmax)
            block = np.zeros((ez - cz, ey - cy, ex - cx), np.uint8)
            block[z[a:b] - cz, y[a:b] - cy, x[a:b] - cx] = cls[a:b]
            arr[cz:ez, cy:ey, cx:ex] = block
    bbox = None if not len(key) else {"z": [int(z.min()), int(z.max())], "y": [int(y.min()), int(y.max())],
                                      "x": [int(x.min()), int(x.max())]}
    info = {"voxels": {"ink": int((cls == CLASS_INK).sum()), "notink": int((cls == CLASS_NOTINK).sum())},
            "bbox": bbox, "shape": list(vol_shape), **attrs["scrollkit"]}
    (out / "labels3d.json").write_text(json.dumps(info, indent=1))
    return out
