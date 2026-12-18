"""Export labels in the official Vesuvius Challenge ink-labels layout, or as Grand Prize style PNGs."""
from __future__ import annotations

import datetime as _dt
import json
import re
from pathlib import Path
from typing import Callable

import numpy as np
import zarr
from PIL import Image
from zarr.codecs import BloscCodec
from zarr.storage import LocalStore

from .labels import LabelStore

# rows [r0, r1) of level 0 -> bool mask of automatic not-ink (never applied over hand ink)
ExtraNotInk = Callable[[int, int], np.ndarray]

LEVELS = 6
STRIP = 4096
SHARD = (4096, 4096)
INNER_CHUNK = (512, 512)
PNG_MAX_PIXELS = 400_000_000
_RES_RE = re.compile(r"^([0-9.]+)um\b")
_ID_RE = re.compile(r"volume-(\d+)")


def voxel_um(volume_name: str) -> float:
    m = _RES_RE.match(volume_name)
    if not m:
        raise ValueError(f"cannot read voxel size from volume name {volume_name!r}")
    return float(m.group(1))


def res_tag(volume_name: str) -> str:
    m, i = _RES_RE.match(volume_name), _ID_RE.search(volume_name)
    if not m or not i:
        raise ValueError(f"cannot derive '<res>um-volume-<id>' from volume name {volume_name!r}")
    return f"{m.group(1)}um-volume-{i.group(1)}"


def _ome_attrs(name: str, um: float, shape: tuple[int, int]) -> dict:
    datasets = [
        {"path": str(l), "coordinateTransformations": [{"type": "scale", "scale": [round(um * 2**l, 6)] * 2}]}
        for l in range(LEVELS)
    ]
    axes = [{"name": a, "type": "space", "unit": "micrometer"} for a in ("y", "x")]
    return {
        "ome": {"version": "0.5", "multiscales": [{"name": name, "axes": axes, "datasets": datasets}]},
        "canvas_size": [int(shape[0]), int(shape[1])],
    }


def _maxpool2(a: np.ndarray) -> np.ndarray:
    h, w = a.shape
    hh, ww = -(-h // 2), -(-w // 2)
    pad = np.zeros((hh * 2, ww * 2), a.dtype)
    pad[:h, :w] = a
    return pad.reshape(hh, 2, ww, 2).max(axis=(1, 3))


def _write_pyramid(out: Path, name: str, um: float, shape, strip_fn) -> None:
    """strip_fn(r0, r1) -> uint8 rows [r0:r1) of level 0. Every level written in shard-aligned strips."""
    g = zarr.open_group(LocalStore(out), mode="w", zarr_format=3, attributes=_ome_attrs(name, um, shape))
    compressor = BloscCodec(cname="zstd", clevel=3, shuffle="bitshuffle", typesize=1)
    h, w = shape
    arrays = []
    for l in range(LEVELS):
        lh, lw = -(-h // 2**l), -(-w // 2**l)
        arrays.append(
            g.create_array(
                str(l), shape=(lh, lw), dtype="uint8", chunks=INNER_CHUNK, shards=SHARD,
                compressors=compressor, fill_value=0, dimension_names=("y", "x"),
            )
        )
    for r0 in range(0, h, STRIP):
        arrays[0][r0 : r0 + STRIP] = strip_fn(r0, min(r0 + STRIP, h))
    for l in range(1, LEVELS):
        src, dst = arrays[l - 1], arrays[l]
        for r0 in range(0, src.shape[0], STRIP * 2):
            block = np.asarray(src[r0 : r0 + STRIP * 2])
            dst[r0 // 2 : r0 // 2 + -(-block.shape[0] // 2)] = _maxpool2(block)


def export_official(store: LabelStore, out_root: Path, date: str | None = None,
                    volume_res_tag: str | None = None, extra_notink: ExtraNotInk | None = None) -> Path:
    date = date or _dt.date.today().strftime("%Y%m%d")
    tag = volume_res_tag or res_tag(store.volume)
    um = voxel_um(store.volume)
    out = Path(out_root) / store.segment / "ink-labels" / tag / date
    out.mkdir(parents=True, exist_ok=True)
    ink, notink = store.ink_array(), store.notink_array()

    def ink_strip(r0, r1):
        return np.asarray(ink[r0:r1], dtype=np.uint8)

    def sup_strip(r0, r1):
        a, b = np.asarray(ink[r0:r1]), np.asarray(notink[r0:r1])
        sup = (a > 0) | (b > 0)
        if extra_notink is not None:
            sup |= extra_notink(r0, r1)  # ink pixels are supervised already, so hand ink always wins
        return (sup * 255).astype(np.uint8)

    _write_pyramid(out / "inklabels.zarr", "inklabels", um, store.shape, ink_strip)
    _write_pyramid(out / "supervision.zarr", "supervision", um, store.shape, sup_strip)
    meta = dict(store.meta, exported=_dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
                format="vesuvius ink-labels (OME-Zarr 0.5)", values={"ink": 255, "supervised": 255})
    (out / "scrollkit.json").write_text(json.dumps(meta, indent=1))
    return out


def export_png(store: LabelStore, out_dir: Path, extra_notink: ExtraNotInk | None = None) -> Path:
    h, w = store.shape
    if h * w > PNG_MAX_PIXELS:
        raise ValueError(
            f"Segment too large for PNG export ({h * w} px > {PNG_MAX_PIXELS}); use the official export"
        )
    out = Path(out_dir) / store.segment
    out.mkdir(parents=True, exist_ok=True)
    ink = np.asarray(store.ink_array()[:], dtype=np.uint8)
    notink = np.asarray(store.notink_array()[:], dtype=np.uint8)
    if extra_notink is not None:
        notink = np.where(extra_notink(0, h) & (ink == 0), 255, notink).astype(np.uint8)
    Image.fromarray(ink).save(out / "inklabels.png")
    Image.fromarray(notink).save(out / "notink.png")
    Image.fromarray((((ink > 0) | (notink > 0)) * 255).astype(np.uint8)).save(out / "mask.png")
    return out
