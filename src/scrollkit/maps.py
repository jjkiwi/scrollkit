"""Ink maps made elsewhere (e.g. in the Colab notebook) and dropped into a folder on this computer.

The file name says what a map belongs to: `<name>__<scroll>__<segment>__<volume>.tif`, anywhere under the folder.
They are listed as `mine-<name>`, so like the user's own runs they never mix into the published maps' consensus.
"""
from __future__ import annotations

import re
from pathlib import Path

from .catalog import PredictionInfo

SEP = "__"


def map_filename(name: str, scroll: str, segment: str, volume: str) -> str:
    return SEP.join((name, scroll, segment, volume)) + ".tif"


def local_maps(root: Path | None, scroll: str, segment: str) -> list[PredictionInfo]:
    if root is None or not Path(root).is_dir():
        return []
    found: dict[tuple[str, str], PredictionInfo] = {}
    for p in sorted(Path(root).rglob("*.tif"), key=lambda p: (len(p.name), str(p))):
        parts = re.sub(r" \(\d+\)$", "", p.stem).split(SEP)   # "map (1).tif": the browser downloaded it twice
        if len(parts) != 4 or parts[1:3] != [scroll, segment]:
            continue
        found.setdefault((parts[0], parts[3]), PredictionInfo(f"mine-{parts[0]}", str(p), parts[3], local=p))
    return list(found.values())
