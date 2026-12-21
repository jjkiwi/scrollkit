"""Read finished Colab training runs from the shared Drive folder (written by `scrollkit.train.run`)."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from .drive import RUN_ID_RE, runs_dir


@dataclass
class RunInfo:
    id: str
    created: str
    status: str
    settings: dict = field(default_factory=dict)
    heldout: dict | None = None        # the whole heldout.json
    base_heldout: dict | None = None   # heldout.json["base"]
    val: dict | None = None
    labels_used: dict = field(default_factory=dict)


def _read_json(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _safe(*parts: str) -> bool:
    return all(p and p not in (".", "..") and "/" not in p and "\\" not in p for p in parts)


def list_runs(drive: Path) -> list[RunInfo]:
    """Finished runs only (status 'done'), newest first; unreadable run.json files are skipped."""
    root = runs_dir(drive)
    if not root.is_dir():
        return []
    out = []
    for d in sorted(root.iterdir(), reverse=True):
        if not (d.is_dir() and re.match(RUN_ID_RE, d.name)):
            continue
        meta = _read_json(d / "run.json")
        if not isinstance(meta, dict) or meta.get("status") != "done":
            continue
        if not _files_synced(d, meta.get("files")):
            continue   # Drive delivered run.json before the maps: list the run once everything is here
        held = _read_json(d / "heldout.json")
        held = held if isinstance(held, dict) else None
        out.append(RunInfo(id=d.name, created=str(meta.get("created", "")), status="done",
                           settings=meta.get("settings") or {}, heldout=held,
                           base_heldout=(held or {}).get("base"), val=meta.get("val"),
                           labels_used=meta.get("labels_used") or {}))
    return out


def _files_synced(d: Path, files) -> bool:
    if not isinstance(files, dict):
        return True   # older run folders carry no file list
    for rel, size in files.items():
        p = d / rel
        if not (_safe(*rel.split("/")) and p.is_file() and p.stat().st_size == size):
            return False
    return True


def _seg_dir(drive: Path, run_id: str, scroll: str, segment: str, volume: str) -> Path | None:
    if not (re.match(RUN_ID_RE, run_id) and _safe(scroll, segment, volume)):
        return None
    return runs_dir(drive) / run_id / scroll / segment / volume


def run_prediction(drive: Path, run_id: str, scroll: str, segment: str, volume: str) -> Path | None:
    d = _seg_dir(drive, run_id, scroll, segment, volume)
    p = d / "prediction.tif" if d else None
    return p if p and p.is_file() else None


def run_uncertain(drive: Path, run_id: str, scroll: str, segment: str, volume: str) -> list[dict]:
    d = _seg_dir(drive, run_id, scroll, segment, volume)
    data = _read_json(d / "uncertain.json") if d else None
    return data if isinstance(data, list) else []
