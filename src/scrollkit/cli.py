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


def main(argv=None) -> None:
    a = parse_args(argv)
    if a.cmd == "volumes":
        return _cmd_volumes(a)
    if a.cmd == "export-dicom":
        return _cmd_export_dicom(a)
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
