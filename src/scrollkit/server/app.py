"""FastAPI app: tiles, label editing and export."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .. import annotations as ann
from .. import consensus as cs
from .. import export as ex
from ..cache import get_cache
from ..config import Settings
from ..imaging import encode_png_rgba, encode_webp
from ..predictions import colorize
from ..volume import render_tile
from .state import AppState, NotFound

STATIC = Path(__file__).resolve().parent.parent / "static"
PLACEHOLDER = "<!doctype html><html><body><h1>scrollkit</h1><p>Frontend not built.</p></body></html>"


class StrokeIn(BaseModel):
    cls: Literal["ink", "notink", "erase"]
    radius: float
    points: list[tuple[float, float]]
    layer: int | None = None


class ExportIn(BaseModel):
    format: Literal["official", "png"] = "official"


def create_app(settings: Settings, catalog=None, store_opener=None) -> FastAPI:
    app = FastAPI(title="scrollkit")
    st = AppState(settings, catalog, store_opener)
    app.state.scrollkit = st

    @app.exception_handler(NotFound)
    async def _nf(_: Request, e: NotFound):
        return JSONResponse({"detail": str(e)}, status_code=404)

    @app.exception_handler(ValueError)
    async def _ve(_: Request, e: ValueError):
        return JSONResponse({"detail": str(e)}, status_code=422)

    @app.get("/api/scrolls")
    def scrolls():
        return st.catalog.list_scrolls()

    @app.get("/api/scrolls/{scroll}/segments")
    def segments(scroll: str):
        return st.catalog.list_segments(scroll)

    @app.get("/api/segments/{scroll}/{segment}")
    def segment(scroll: str, segment: str):
        info = st.segment(scroll, segment)
        out = asdict(info)
        out["virtual_predictions"] = ["@agree", "@dispute"] if len(info.predictions) >= 2 else []
        for v in out["volumes"]:
            vol = st.volume(scroll, segment, v["name"])
            v["levels"] = [list(l) for l in vol.levels]
            v["depth"] = vol.depth
            try:
                v["voxel_um"] = ex.voxel_um(v["name"])
            except ValueError:
                v["voxel_um"] = None
        return out

    @app.get("/api/tiles/volume/{scroll}/{segment}/{volume}/{level}/{ty}/{tx}.webp")
    def volume_tile(scroll: str, segment: str, volume: str, level: int, ty: int, tx: int,
                    layer: int, mode: str = "single", radius: int = 0, lo: int = 0, hi: int = 255):
        vol = st.volume(scroll, segment, volume)
        img = render_tile(vol, level, ty, tx, layer=layer, mode=mode, radius=radius, lo=lo, hi=hi)
        return Response(encode_webp(img), media_type="image/webp",
                        headers={"Cache-Control": "max-age=86400"})

    @app.get("/api/tiles/pred/{scroll}/{segment}/{volume}/{pred}/{level}/{ty}/{tx}.png")
    def pred_tile(scroll: str, segment: str, volume: str, pred: str, level: int, ty: int, tx: int,
                  threshold: int = 128):
        if pred.startswith("@"):
            rgba = _virtual_pred(scroll, segment, volume, pred, level, ty, tx, threshold)
        else:
            ov = st.prediction(scroll, segment, volume, pred)
            rgba = colorize(ov.tile(level, ty, tx), threshold)
        return Response(encode_png_rgba(rgba), media_type="image/png",
                        headers={"Cache-Control": "max-age=86400"})

    def _virtual_pred(scroll, segment, volume, pred, level, ty, tx, threshold):
        render = {"@agree": cs.agreement_rgba, "@dispute": cs.dispute_rgba, "@mean": cs.mean_rgba}.get(pred)
        if render is None:
            raise NotFound(f"unknown combined prediction {pred}")
        s = cs.stack(st.all_predictions(scroll, segment, volume), level, ty, tx)
        return render(s, threshold)

    @app.get("/api/tiles/labels/{scroll}/{segment}/{volume}/{level}/{ty}/{tx}.png")
    def label_tile(scroll: str, segment: str, volume: str, level: int, ty: int, tx: int, v: int = 0):
        rgba = st.labels(scroll, segment, volume).tile(level, ty, tx)
        return Response(encode_png_rgba(rgba), media_type="image/png", headers={"Cache-Control": "no-store"})

    @app.post("/api/labels/{scroll}/{segment}/{volume}/stroke")
    def stroke(scroll: str, segment: str, volume: str, body: StrokeIn):
        ls = st.labels(scroll, segment, volume)
        if body.layer is not None:
            ls.note_layer(body.layer)
        r = ls.apply_stroke(body.cls, body.points, body.radius)
        return {"stroke_id": r.stroke_id, "bbox": list(r.bbox) if r.bbox else None}

    @app.post("/api/labels/{scroll}/{segment}/{volume}/undo")
    def undo(scroll: str, segment: str, volume: str):
        b = st.labels(scroll, segment, volume).undo()
        return {"bbox": list(b) if b else None}

    @app.post("/api/labels/{scroll}/{segment}/{volume}/export")
    def export(scroll: str, segment: str, volume: str, body: ExportIn):
        ls = st.labels(scroll, segment, volume)
        root = Path(settings.labels_dir) / "_exports" / scroll
        path = ex.export_official(ls, root) if body.format == "official" else ex.export_png(ls, root / "png")
        return {"path": str(path)}

    def _ann_dir(scroll: str, segment: str, volume: str) -> Path:
        st.volume(scroll, segment, volume)  # 404 for anything that is not a real volume of the segment
        return Path(settings.labels_dir) / scroll / segment / volume

    @app.get("/api/annotations/{scroll}/{segment}/{volume}")
    def get_annotations(scroll: str, segment: str, volume: str):
        return ann.load(_ann_dir(scroll, segment, volume)).model_dump()

    @app.put("/api/annotations/{scroll}/{segment}/{volume}")
    def put_annotations(scroll: str, segment: str, volume: str, body: ann.Annotations):
        ann.save(_ann_dir(scroll, segment, volume), body)
        return {"ok": True}

    @app.get("/api/cache")
    def cache():
        c = get_cache(settings)
        return {"used_bytes": c.used_bytes(), "limit_bytes": c.limit_bytes}

    @app.get("/", response_class=HTMLResponse)
    def index():
        idx = STATIC / "index.html"
        nc = {"Cache-Control": "no-cache"}  # assets are content-hashed; only the page itself must be revalidated
        return FileResponse(idx, headers=nc) if idx.exists() else HTMLResponse(PLACEHOLDER, headers=nc)

    if (STATIC / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=STATIC / "assets"), name="assets")
    return app
