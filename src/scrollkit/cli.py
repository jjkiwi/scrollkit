"""Command line entry point: `scrollkit serve`."""
from __future__ import annotations

import argparse
import threading
import webbrowser
from pathlib import Path

from .config import GB, Settings


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="scrollkit")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="start the viewer")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--cache-dir", type=Path)
    s.add_argument("--cache-gb", type=float)
    s.add_argument("--labels-dir", type=Path)
    s.add_argument("--open-browser", action=argparse.BooleanOptionalAction, default=True)
    return p.parse_args(argv)


def build_settings(a: argparse.Namespace) -> Settings:
    s = Settings.default()
    if a.cache_dir:
        s.cache_dir = a.cache_dir
    if a.cache_gb:
        s.cache_limit_bytes = int(a.cache_gb * GB)
    if a.labels_dir:
        s.labels_dir = a.labels_dir
    return s


def main(argv=None) -> None:
    a = parse_args(argv)
    import uvicorn

    from .server.app import create_app

    settings = build_settings(a)
    url = f"http://{'127.0.0.1' if a.host in ('0.0.0.0', '::') else a.host}:{a.port}/"
    print(f"scrollkit: {url}  (cache {settings.cache_dir}, limit {settings.cache_limit_bytes / GB:.1f} GB; "
          f"labels {settings.labels_dir})")
    if a.open_browser:
        threading.Timer(1.5, webbrowser.open, args=(url,)).start()
    uvicorn.run(create_app(settings), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
