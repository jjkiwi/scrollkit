"""Run scrollkit inside Google Colab: one call starts the server and opens it in a Colab window."""
from __future__ import annotations

import threading
import time
import urllib.request
from pathlib import Path

from .config import GB, Settings


def _in_colab() -> bool:
    try:
        import google.colab  # noqa: F401
    except ImportError:
        return False
    return True


def launch(port: int = 8765, labels_dir: str = "/content/drive/MyDrive/scrollkit-labels",
           cache_gb: float = 10, mount_drive: bool = True, drive_dir: str | None = None) -> None:
    if not _in_colab():
        raise RuntimeError("Not running in Google Colab; use `scrollkit serve`")
    from google.colab import drive, output  # type: ignore

    if mount_drive:
        drive.mount("/content/drive")
    else:
        labels_dir = "/content/scrollkit-labels"
    import uvicorn

    from .server.app import create_app

    settings = Settings(cache_dir=Path("/content/scrollkit-cache"), labels_dir=Path(labels_dir),
                        cache_limit_bytes=int(cache_gb * GB), drive_dir=Path(drive_dir) if drive_dir else None)
    server = uvicorn.Server(uvicorn.Config(create_app(settings), host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    deadline = time.time() + 30
    while time.time() < deadline:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/api/cache", timeout=2)
            break
        except OSError:
            time.sleep(0.5)
    else:
        raise RuntimeError("scrollkit server did not start within 30 s")
    print(f"scrollkit running. Labels are saved to {labels_dir}")
    output.serve_kernel_port_as_window(port)
