"""From a surface mesh and the scroll's 3D scan to ink maps on an ordinary computer (`scrollkit ink`).

Renders the layers around the surface (surface.py), runs the community models on them in both reading directions
(reader.py) and saves the maps, small previews and, for published segments, copies that the viewer lists.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
import time
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import tifffile

from . import reader, surface
from .catalog import Catalog, Tifxyz, load_tifxyz, mesh_for, volume_id
from .config import GB, Settings
from .deep import SurfaceMesh
from .files import replace_file
from .maps import map_filename

HOME = Path.home() / ".scrollkit"
MIN_SIDE = 256                 # smaller than 31 * 8 and the runner takes a side of level 3 for the layers
MODEL_UM = (7.0, 11.0)         # voxel sizes near those the models were trained on (7.9-9.4 um)
STRAIGHT_DEG = 2.0             # fibres closer to the axes than this are left alone
ENV_BYTES = 4 * GB             # the models' own Python environment, on first use
CUDA_ENV_BYTES = 12 * GB       # the same on Linux with an NVIDIA card


# ----- input -----
def open_scan(bucket: str, path: str):
    """Full-resolution level of a scroll volume, read straight from S3 (it streams through once, so no viewer cache)."""
    import zarr
    from zarr.storage import FsspecStore
    store = FsspecStore.from_url(f"s3://{bucket}/{path}", storage_options={"anon": True}, read_only=True)
    return zarr.open_group(store, mode="r")["0"]


def _mesh_name(mesh: str) -> str:
    return Path(mesh).name.removesuffix(".tifxyz")


def _load_mesh(mesh: str, bucket: str, fs) -> Tifxyz:
    try:
        if Path(mesh).is_dir():
            import fsspec
            return load_tifxyz(fsspec.filesystem("file"), Path(mesh).resolve().as_posix())
        return load_tifxyz(fs, f"{bucket}/{mesh.strip('/')}")
    except FileNotFoundError:
        raise ValueError(f"no mesh at {mesh}: it is neither a tifxyz folder (x.tif, y.tif, z.tif, meta.json) on this "
                         f"computer nor one in the bucket {bucket}") from None


def _find_volume(catalog: Catalog, scroll: str, volume: str):
    vols = catalog.list_volumes(scroll)
    found = next((v for v in vols if v.name == volume.strip("/").removesuffix(".zarr")), None)
    if found is None:
        raise ValueError(f"no volume {volume!r} for scroll {scroll!r}; available: "
                         + (", ".join(v.name for v in vols) or "none"))
    return found


def _check_scan_ids(mesh: str, volume: str) -> None:
    m = re.search(r"-on-(\d{14})", _mesh_name(mesh))
    if m and volume_id(volume) not in (None, m.group(1)):
        raise ValueError(f"this mesh was made on scan {m.group(1)}, not on {volume}; choose the volume of that scan")


def _check_window(size: tuple[int, int], window) -> tuple[int, int, int, int]:
    y, x, h, w = window or (0, 0, *size)
    if y + h > size[0] or x + w > size[1]:
        raise ValueError(f"the window y,x,height,width = {y},{x},{h},{w} reaches outside the surface, "
                         f"which is {size[0]} x {size[1]} pixels")
    if min(h, w) < MIN_SIDE:
        raise ValueError(f"the surface to read is {h} x {w} pixels; the models need at least {MIN_SIDE} x {MIN_SIDE}")
    return y, x, h, w


def _check_place(mesh: SurfaceMesh, window, shape: tuple[int, int, int]) -> None:
    y, x, h, w = window
    cells = (slice(int(y * mesh.sy), int((y + h) * mesh.sy) + 1), slice(int(x * mesh.sx), int((x + w) * mesh.sx) + 1))
    points = mesh.xyz[cells][mesh.nok[cells]]
    if not len(points):
        raise ValueError("there are no valid mesh points in this window")
    inside = ((points >= 0) & (points < np.array(shape)[::-1])).all(1).mean()
    if inside == 0:
        lo, hi = points.min(0).round().astype(int), points.max(0).round().astype(int)
        raise ValueError(f"the mesh lies outside this volume: it spans x,y,z {lo.tolist()} to {hi.tolist()}, the volume "
                         f"ends at {list(shape)[::-1]}. Was the mesh made on another scan?")
    if inside < 0.9:
        print(f"warning: only {inside:.0%} of the mesh lies inside this volume; the rest stays empty")


def _check_disk(folder: Path, need: float) -> None:
    while not folder.exists():
        folder = folder.parent
    free = shutil.disk_usage(folder).free
    if free < need:
        raise ValueError(f"not enough disk space at {folder}: about {need / GB:.1f} GB needed, {free / GB:.1f} GB free")


def _check_tools() -> None:
    if not shutil.which("git"):
        raise ValueError("git is needed to fetch the models' code; install it from https://git-scm.com")
    if not shutil.which("uv") and not find_spec("uv"):
        raise ValueError("uv is needed to build the models' own Python environment; install it with: pip install uv")


def _need_bytes(out: Path, h: int, w: int, straighten: bool) -> float:
    volume = h * w * surface.LAYERS * (1 + 1 / surface.SMALL**2)
    left = 1 - surface.pieces_done(out / "surface.zarr") / surface.piece_count(h, w)
    # the straightened copy has at most twice the area; 24 bytes a pixel for 8 maps, their copies and the runner's temporary files
    return volume * (left + 2 * straighten) + h * w * 24 * (1 + straighten) + 0.2 * GB


def _fingerprint(t: Tifxyz) -> str:
    h = hashlib.sha256(repr(t.meta.get("scale")).encode())
    for a in (t.x, t.y, t.z):
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:16]


# ----- output -----
def default_out(root: Path, scroll: str, mesh: str, window) -> Path:
    return Path(root) / scroll / "-".join([_mesh_name(mesh), *(str(v) for v in window or ())])


def _progress(what: str):
    start, first = time.time(), []

    def show(i, n):
        first.append(i)      # an earlier, interrupted run may have done the pieces before the first one
        t = time.time() - start
        left = t / (i - first[0] + 1) * (n - i)
        print(f"{what} {i}/{n}  {t:.0f} s, about {left / 60:.0f} min left", flush=True)
    return show


def _published_surface(catalog: Catalog, scroll: str, mesh: str, volume: str) -> tuple[str, str] | None:
    """(segment, surface volume) that has the pixel grid of this mesh, if the mesh belongs to a published segment."""
    m = re.fullmatch(rf"{re.escape(scroll)}/segments/([^/]+)/mesh/([^/]+)", mesh.strip("/"))
    if not m or Path(mesh).is_dir():
        return None
    info = catalog.describe(scroll, m.group(1))
    return next(((info.segment, v.name) for v in info.volumes
                 if volume_id(v.name) == volume_id(volume) and mesh_for(info, v.name) == m.group(2)), None)


def _show_in_viewer(maps: list[Path], folder: Path, scroll: str, target: tuple[str, str], size, window) -> None:
    """Copies the size of the whole segment, under names of their own, so no other map is replaced."""
    folder.mkdir(parents=True, exist_ok=True)
    y, x, h, w = window
    part = "" if (h, w) == tuple(size) else "-" + "-".join(str(v) for v in window)
    for p in maps:
        whole = np.zeros(size, np.uint8)
        whole[y:y + h, x:x + w] = tifffile.imread(p)
        to = folder / map_filename(f"ink-{p.stem}{part}", scroll, *target)
        tifffile.imwrite(to.with_suffix(".part"), whole, tile=(256, 256), compression="zlib")
        replace_file(to.with_suffix(".part"), to)      # a running viewer may be reading the old one


def _make_maps(scan: Path, work: Path, out: Path, models: list[str]) -> list[Path]:
    from PIL import Image
    origin = surface.origin(scan)
    pairs = []
    for m in models:
        t = time.time()
        pairs.append(reader.infer(scan, work, m, (out / f"{m}.tif", out / f"{m}-reverse.tif"), batch=2, workers=1,
                                  origin=origin))
        print(f"\n{m}: {time.time() - t:.0f} s", flush=True)
    maps = [p for pair in pairs for p in pair]
    if len(models) > 1:
        for k, name in enumerate(("mean.tif", "mean-reverse.tif")):
            reader.average([pair[k] for pair in pairs], out / name)
            maps.append(out / name)
        (out / "mean.json").write_text(json.dumps({"surface": origin, "models": models}, indent=1), encoding="utf-8")
    for p in maps:
        Image.fromarray(reader.preview(p)).save(p.with_suffix(".png"))
    names = [f"{n}.tif" for n in (*reader.MODELS, "mean")]
    if old := [n for n in names if (out / n).is_file() and out / n not in maps
               and (reader.made_from((out / n).with_suffix(".json")) or {}).get("surface") != origin]:
        print(f"older maps of another surface are still in this folder: {', '.join(old)}")
    return maps


# ----- all of it -----
def run(scroll: str, mesh: str, volume: str, window: tuple[int, int, int, int] | None = None, straighten: bool = False,
        models: list[str] | None = None, out: Path | None = None, work: Path | None = None,
        settings: Settings | None = None, fs=None) -> list[Path]:
    """Ink maps of a surface. Everything finished is kept, so the same call continues after an interruption."""
    from .dicom import scroll_voxel_um
    settings = settings or Settings.default()
    models = list(dict.fromkeys(models or reader.MODELS))
    if unknown := [m for m in models if m not in reader.MODELS]:
        raise ValueError(f"unknown model {', '.join(unknown)}; available: {', '.join(reader.MODELS)}")
    if straighten:
        try:
            import cv2  # noqa: F401
        except ImportError:
            raise ValueError('--straighten needs OpenCV: pip install "opencv-python-headless>=4.9"') from None
    _check_tools()
    out = Path(out or default_out(HOME / "ink", scroll, mesh, window)).resolve()
    work = Path(work or HOME / "work").resolve()

    catalog = Catalog(settings, fs)
    t = _load_mesh(mesh, settings.bucket, catalog.fs)
    vol = _find_volume(catalog, scroll, volume)
    _check_scan_ids(mesh, vol.name)
    sheet = SurfaceMesh(t, surface.size_of(t))
    size = (sheet.h, sheet.w)
    window = _check_window(size, window)
    scan = open_scan(settings.bucket, vol.path)
    _check_place(sheet, window, scan.shape)
    _check_disk(out, _need_bytes(out, *window[2:], straighten))
    cpu = reader.needs_cpu_torch()
    if not reader.env_python(work).is_file():
        _check_disk(work, CUDA_ENV_BYTES if sys.platform == "linux" and not cpu else ENV_BYTES)
    try:
        um = scroll_voxel_um(vol.name)
    except ValueError:
        um = None
    if um and not MODEL_UM[0] <= um <= MODEL_UM[1]:
        print(f"warning: the models know scans of about 8-9 um; this one has {um} um, so expect poor maps")

    print(f"surface: {window[2]} x {window[3]} pixels; models: {', '.join(models)}; results: {out}", flush=True)
    reader.setup(work, models, cpu=cpu)
    g = surface.render(sheet, scan, out / "surface.zarr", {"mesh": _fingerprint(t), "volume": vol.name}, window,
                       _progress("rendering, piece"))
    folder = out
    if straighten:
        angle, clear = surface.fibre_angle(g)
        if clear < surface.CLEAR_FIBRES:
            print("no clear fibre direction found; the surface is left as it is")
        elif abs(angle) < STRAIGHT_DEG:
            print(f"the fibres already run along the image axes ({angle:.1f} degrees); the surface is left as it is")
        else:
            folder = out / "straightened"
            surface.straighten(g, folder / "surface.zarr", angle)
            print(f"turned by {angle:.1f} degrees so that the fibres run along the image axes")
    maps = _make_maps(folder / "surface.zarr", work, folder, models)

    target = _published_surface(catalog, scroll, mesh, vol.name)
    if folder != out:
        note = "the viewer does not list them, because turned maps do not fit the segment's pixels"
    elif target is None:
        note = "the viewer does not list them, because it has no surface scan with this mesh"
    else:
        _show_in_viewer(maps, Path(settings.maps_dir), scroll, target, size, window)
        note = f"in the viewer: {scroll} / {target[0]} / {target[1]}, predictions named mine-ink-..."
    print(f"\nmaps (.tif) and previews (.png, dark = suspected ink): {folder}\n{note}\n"
          "A map shows where a model suspects ink; it is not a reading.", flush=True)
    return maps
