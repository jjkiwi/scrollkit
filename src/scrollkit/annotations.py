"""Reading aids for one (segment, volume): pinned letter templates, text guide lines and place pins.

Kept in `annotations.json` next to the labels, separate from the ink/not-ink masks, so they never
end up in training data. Coordinates are level-0 pixels of the surface volume.

Several browser tabs may show the same segment, so a tab never sends its whole document: it sends an
`Edit` (items added, ids deleted), which is applied to the file as it is now. A tab that has not heard
of an item therefore cannot remove it.
"""
from __future__ import annotations

import json
import os
import threading
import uuid
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, confloat, constr

from .files import replace_file

FILE = "annotations.json"
LETTERS = "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ"
MAX_ITEMS = 5000
KINDS = ("stamps", "lines", "pins")
_lock = threading.Lock()   # reading, changing and writing the file is one step

Coord = confloat(allow_inf_nan=False, ge=-1e7, le=1e7)
Ident = constr(min_length=1, max_length=40)


class Stamp(BaseModel):
    id: Ident
    x: Coord
    y: Coord
    letter: constr(pattern=f"^[{LETTERS}]$")
    height_mm: confloat(ge=0.5, le=10)
    note: constr(max_length=40) = ""


class Line(BaseModel):
    id: Ident
    x0: Coord
    y0: Coord
    x1: Coord
    y1: Coord


class Pin(BaseModel):
    """A remembered place: position on the segment plus the depth layer it was seen on."""
    id: Ident
    x: Coord
    y: Coord
    layer: int = Field(ge=0, le=10000)
    note: constr(max_length=80) = ""
    offset: float | None = Field(default=None, ge=-60, le=60)   # set when seen in the 3D-scan (deep) view


class Annotations(BaseModel):
    stamps: list[Stamp] = Field(default_factory=list, max_length=MAX_ITEMS)
    lines: list[Line] = Field(default_factory=list, max_length=MAX_ITEMS)
    pins: list[Pin] = Field(default_factory=list, max_length=MAX_ITEMS)
    auto_notink: bool = False  # export the space between detected text lines as not-ink


class Edit(BaseModel):
    """Changes made in one browser tab. An item whose id is already in the file replaces it."""
    model_config = ConfigDict(extra="forbid")

    stamps: list[Stamp] = Field(default_factory=list, max_length=MAX_ITEMS)
    lines: list[Line] = Field(default_factory=list, max_length=MAX_ITEMS)
    pins: list[Pin] = Field(default_factory=list, max_length=MAX_ITEMS)
    delete: list[Ident] = Field(default_factory=list, max_length=len(KINDS) * MAX_ITEMS)
    auto_notink: bool | None = None      # None: leave as it is


class AlreadyExists(Exception):
    """A whole document was sent for a segment that already has one."""


def load(folder: Path) -> Annotations:
    with _lock:
        return _load(folder)


def edit(folder: Path, change: Edit) -> Annotations:
    """Apply one tab's changes to the saved aids and return the result."""
    with _lock:
        doc = _load(folder)
        gone = set(change.delete)
        for kind in KINDS:
            items = {i.id: i for i in getattr(doc, kind) if i.id not in gone}
            items.update((i.id, i) for i in getattr(change, kind))
            if len(items) > MAX_ITEMS:
                raise ValueError(f"too many {kind} on this segment (limit {MAX_ITEMS})")
            setattr(doc, kind, list(items.values()))
        if change.auto_notink is not None:
            doc.auto_notink = change.auto_notink
        _save(folder, doc)
        return doc


def create(folder: Path, doc: Annotations) -> None:
    """Save a whole document, only where there is none yet: it says nothing about what its sender has seen."""
    with _lock:
        if (Path(folder) / FILE).exists():
            raise AlreadyExists(folder)
        _save(folder, doc)


def _load(folder: Path) -> Annotations:
    p = Path(folder) / FILE
    if not p.exists():
        return Annotations()
    return Annotations.model_validate_json(p.read_text(encoding="utf-8"))


def _save(folder: Path, doc: Annotations) -> None:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / f"{FILE}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(json.dumps(doc.model_dump(), ensure_ascii=False, indent=1))
            f.flush()
            os.fsync(f.fileno())
        replace_file(tmp, folder / FILE)
    finally:
        tmp.unlink(missing_ok=True)
