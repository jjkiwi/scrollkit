"""Command line entry point: `scrollkit serve`."""
from __future__ import annotations

import argparse
import threading
import webbrowser
from pathlib import Path

from .config import GB, Settings


def _triple(text: str) -> tuple[int, int, int]:
    parts = [int(v) for v in text.split(",")]
    if len(parts) == 1:
        parts *= 3
    if len(parts) != 3 or min(parts) < 0:
        raise argparse.ArgumentTypeError("expected N or z,y,x")
    return tuple(parts)


def _window(text: str) -> tuple[int, int, int, int]:
    parts = [int(v) for v in text.split(",")]
    if len(parts) != 4 or min(parts) < 0 or min(parts[2:]) == 0:
        raise argparse.ArgumentTypeError("expected y,x,height,width in surface pixels")
    return tuple(parts)


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="scrollkit")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="start the viewer")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--cache-dir", type=Path)
    s.add_argument("--cache-gb", type=float)
    s.add_argument("--labels-dir", type=Path)
    s.add_argument("--drive-dir", type=Path, help="shared Google Drive folder for Colab training")
    s.add_argument("--open-browser", action=argparse.BooleanOptionalAction, default=True)
    v = sub.add_parser("volumes", help="list a scroll's 3D CT volumes")
    v.add_argument("scroll")
    d = sub.add_parser("export-dicom", help="export a box of a scroll's CT volume as a DICOM series")
    d.add_argument("scroll")
    d.add_argument("--volume", help="volume name (default: first one from `scrollkit volumes`)")
    d.add_argument("--center", type=_triple, help="z,y,x in full-resolution voxels (default: volume centre)")
    d.add_argument("--size", type=_triple, default=(512, 512, 512), help="N or z,y,x voxels at --level")
    d.add_argument("--level", type=int, default=0, help="0 = full resolution, each level halves it")
    d.add_argument("--out", type=Path, required=True, help="empty folder for the .dcm files")
    c = sub.add_parser("clean-weave", help="make a copy of a segment scan with the clean papyrus weave cut out")
    c.add_argument("scroll")
    c.add_argument("--segment", required=True)
    c.add_argument("--volume", help="scan to clean (default: the segment's first one)")
    c.add_argument("--name", default="Claude is my friend", help="name shown in the Volume list")
    c.add_argument("--keep", type=float, default=0.25, help="share of the papyrus to keep, 0..1 (default 0.25)")
    i = sub.add_parser("ink", help="make ink maps from a surface mesh and the scroll's 3D scan, on this computer")
    i.add_argument("--scroll", required=True)
    i.add_argument("--mesh", required=True, help="tifxyz folder: a path inside the bucket, or a folder on this computer")
    i.add_argument("--volume", required=True, help="3D scan the mesh was made on (see `scrollkit volumes`)")
    i.add_argument("--window", type=_window, help="y,x,height,width in surface pixels (default: the whole surface)")
    i.add_argument("--straighten", action="store_true", help="turn the surface so that its fibres run along the axes")
    i.add_argument("--models", type=lambda t: [m.strip() for m in t.split(",")],
                   default=["reader-v4", "argus-v3", "reader-v3"], help="default: reader-v4,argus-v3,reader-v3")
    i.add_argument("--out", type=Path, help="folder for the results (default: under ~/.scrollkit/ink)")
    i.add_argument("--work", type=Path, help="folder for the models and their environment (default: ~/.scrollkit/work)")
    return p.parse_args(argv)


def _cmd_volumes(a) -> None:
    from .catalog import Catalog

    for vol in Catalog(Settings.default()).list_volumes(a.scroll):
        print(vol.name)


def _cmd_export_dicom(a) -> None:
    from zarr.storage import FsspecStore

    from .catalog import Catalog
    from .dicom import export_dicom, open_scroll_volume, scroll_voxel_um

    settings = Settings.default()
    vols = Catalog(settings).list_volumes(a.scroll)
    if not vols:
        raise SystemExit(f"no 3D volumes found for scroll {a.scroll!r}")
    match = [v for v in vols if a.volume in (None, v.name)]
    if not match:
        raise SystemExit(f"unknown volume {a.volume!r}; available: " + ", ".join(v.name for v in vols))
    vol = match[0]
    # read straight from S3: the export streams through once, so it should not fill the 10 GB viewer cache
    store = FsspecStore.from_url(f"s3://{settings.bucket}/{vol.path}", storage_options={"anon": True}, read_only=True)
    levels = open_scroll_volume(store)
    shape = levels[0].shape
    center = a.center or tuple(n // 2 for n in shape)
    print(f"{vol.name}: {shape[0]}x{shape[1]}x{shape[2]} voxels; exporting {a.size} at level {a.level} "
          f"around z,y,x={center} ...")
    try:
        out = export_dicom(levels, a.out, level=a.level, center=center, size=a.size, voxel_um=scroll_voxel_um(vol.name),
                           scroll=a.scroll, volume_name=vol.name)
    except ValueError as e:
        raise SystemExit(f"error: {e}")
    print(f"done: {len(list(out.glob('*.dcm')))} DICOM slices in {out}")


def _cmd_clean_weave(a) -> None:
    import re
    import time

    import zarr
    from zarr.storage import FsspecStore

    from .catalog import Catalog
    from .export import voxel_um
    from .weave import build

    if not 0 < a.keep < 1:
        raise SystemExit("--keep must be between 0 and 1")
    if not re.fullmatch(r"[\w\- .]+", a.name) or a.name.strip(". ") != a.name:
        raise SystemExit("--name may contain letters, digits, spaces, '-', '_' and '.'")
    settings = Settings.default()
    vols = Catalog(settings).describe(a.scroll, a.segment).volumes
    vol = next((v for v in vols if a.volume in (None, v.name)), None)
    if vol is None:
        raise SystemExit("no such scan; available: " + (", ".join(v.name for v in vols) or "none"))
    # read straight from S3: the scan streams through once, so it should not fill the viewer cache
    store = FsspecStore.from_url(f"s3://{settings.bucket}/{vol.path}", storage_options={"anon": True}, read_only=True)
    g = zarr.open_group(store, mode="r")
    try:
        um = voxel_um(vol.name)
    except ValueError:
        um = None
    out = Path(settings.volumes_dir) / a.scroll / a.segment / f"{a.name}.zarr"
    t = time.time()
    build(g["0"], out, n_levels=len(list(g.array_keys())), source=vol.name, voxel_um=um, keep=a.keep,
          progress=lambda i, n: print(f"strip {i}/{n}  {time.time() - t:.0f} s", flush=True))
    print(f"done: {out}")


def _cmd_ink(a) -> None:
    import subprocess
    import sys

    import aiohttp

    from . import ink

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")   # the models' progress bar has characters some consoles lack
    try:
        ink.run(a.scroll, a.mesh, a.volume, a.window, a.straighten, a.models, a.out, a.work)
    except aiohttp.ClientError:      # some of these are OSErrors too; _run explains them
        raise
    except subprocess.CalledProcessError as e:
        raise SystemExit(f"error: `{' '.join(str(c) for c in e.cmd)}` failed (code {e.returncode}); see its message above")
    except (ValueError, RuntimeError, OSError) as e:
        raise SystemExit(f"error: {e}")
    except KeyboardInterrupt:
        raise SystemExit("stopped; run the same command again to continue")


def build_settings(a: argparse.Namespace) -> Settings:
    s = Settings.default()
    if a.cache_dir:
        s.cache_dir = a.cache_dir
    if a.cache_gb:
        s.cache_limit_bytes = int(a.cache_gb * GB)
    if a.labels_dir:
        s.labels_dir = a.labels_dir
    if getattr(a, "drive_dir", None):
        s.drive_dir = a.drive_dir
    return s


def _run(a) -> None:
    """A command other than `serve`, with a plain message when S3 cannot be reached."""
    import aiohttp
    from botocore.exceptions import BotoCoreError

    command = {"volumes": _cmd_volumes, "export-dicom": _cmd_export_dicom, "clean-weave": _cmd_clean_weave,
               "ink": _cmd_ink}[a.cmd]
    try:
        command(a)
    except (BotoCoreError, aiohttp.ClientError) as e:
        raise SystemExit(f"error: cannot reach the scan data on S3 ({e}). "
                         "Check the internet connection and run the same command again.")


def main(argv=None) -> None:
    a = parse_args(argv)
    if a.cmd != "serve":
        return _run(a)
    import uvicorn

    from .server.app import create_app

    settings = build_settings(a)
    url = f"http://{'127.0.0.1' if a.host in ('0.0.0.0', '::') else a.host}:{a.port}/"
    print(f"scrollkit: {url}  (cache {settings.cache_dir}, limit {settings.cache_limit_bytes / GB:.1f} GB; "
          f"labels {settings.labels_dir}"
          + (f"; Drive {settings.drive_dir}" if settings.drive_dir else "") + ")")
    if a.open_browser:
        threading.Timer(1.5, webbrowser.open, args=(url,)).start()
    uvicorn.run(create_app(settings), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
