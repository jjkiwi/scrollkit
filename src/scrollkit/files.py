"""Small file helpers."""
from __future__ import annotations

import time
from pathlib import Path


def replace_file(tmp: Path, dst: Path) -> None:
    """Rename over `dst`, retried for a second: Windows refuses it while another program is reading `dst`."""
    for attempt in range(20):
        try:
            Path(tmp).replace(dst)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.05)
