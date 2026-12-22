"""Runtime settings for scrollkit."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_BUCKET = "vesuvius-challenge-open-data"
GB = 1024**3


@dataclass
class Settings:
    cache_dir: Path
    labels_dir: Path
    cache_limit_bytes: int = 10 * GB
    bucket: str = DEFAULT_BUCKET
    drive_dir: Path | None = None   # shared Google Drive folder (labels mirror + Colab runs)
    volumes_dir: Path | None = None   # scans made on this computer (scrollkit clean-weave)
    maps_dir: Path | None = None      # ink maps made elsewhere and dropped here (see maps.py)

    @classmethod
    def default(cls) -> "Settings":
        home = Path.home() / ".scrollkit"
        cache_dir = Path(os.environ.get("SCROLLKIT_CACHE_DIR", home / "cache"))
        labels_dir = Path(os.environ.get("SCROLLKIT_LABELS_DIR", home / "labels"))
        gb = float(os.environ.get("SCROLLKIT_CACHE_GB", "10"))
        drive = os.environ.get("SCROLLKIT_DRIVE_DIR")
        return cls(cache_dir=cache_dir, labels_dir=labels_dir, cache_limit_bytes=int(gb * GB),
                   drive_dir=Path(drive) if drive else None,
                   volumes_dir=Path(os.environ.get("SCROLLKIT_VOLUMES_DIR", home / "volumes")),
                   maps_dir=Path(os.environ.get("SCROLLKIT_MAPS_DIR", home / "maps")))
