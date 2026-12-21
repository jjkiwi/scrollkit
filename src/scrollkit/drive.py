"""Layout of the shared Google Drive folder used to hand labels to Colab and runs back to scrollkit."""
from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

RUN_ID_RE = r"^\d{4}-\d{8}-\d{4}$"


def labels_mirror_dir(drive: Path) -> Path:
    return Path(drive) / "labels"


def manifest_path(drive: Path) -> Path:
    return Path(drive) / "labels-manifest.json"


def runs_dir(drive: Path) -> Path:
    return Path(drive) / "runs"


def next_run_id(runs: Path, now: datetime) -> str:
    """`NNNN-YYYYMMDD-HHMM`, NNNN one above the highest existing run number."""
    top = 0
    if Path(runs).is_dir():
        for d in Path(runs).iterdir():
            if d.is_dir() and re.match(RUN_ID_RE, d.name):
                top = max(top, int(d.name[:4]))
    return f"{top + 1:04d}-{now:%Y%m%d-%H%M}"
