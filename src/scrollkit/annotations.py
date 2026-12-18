"""Reading aids for one (segment, volume): pinned letter templates, text guide lines and place pins.

Kept in `annotations.json` next to the labels, separate from the ink/not-ink masks, so they never
end up in training data. Coordinates are level-0 pixels of the surface volume.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from pydantic import BaseModel, Field, confloat, constr

FILE = "annotations.json"
LETTERS = "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ"
MAX_ITEMS = 5000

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


def load(folder: Path) -> Annotations:
    p = Path(folder) / FILE
    if not p.exists():
        return Annotations()
    return Annotations.model_validate_json(p.read_text(encoding="utf-8"))


def save(folder: Path, doc: Annotations) -> None:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / (FILE + ".tmp")
    tmp.write_text(json.dumps(doc.model_dump(), ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, folder / FILE)
