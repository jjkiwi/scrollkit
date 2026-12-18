"""FastAPI app: tiles, label editing and export."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Literal

import numpy as np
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
from ..predictions import INK_RGB, colorize
from ..textlines import to_json
from .. import fibers as fb
from ..deep import sample as deep_sample
from ..volume import TILE, apply_window, diff_tile, render_tile
from ..volume import project as vol_project
from .state import AppState, Conflict, NotFound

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

    @app.exception_handler(Conflict)
    async def _cf(_: Request, e: Conflict):
        return JSONResponse({"detail": str(e)}, status_code=409)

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
        n = len(info.predictions)
        out["virtual_predictions"] = (["@agree", "@dispute"] if n >= 2 else []) + (["@lines"] if n else [])
        for v in out["volumes"]:
            vol = st.volume(scroll, segment, v["name"])
            v["levels"] = [list(l) for l in vol.levels]
            reason = st.deep_reason(scroll, segment, v["name"])
            v["deep"], v["deep_reason"] = reason is None, reason
            v["comparable"] = [o.name for o in info.volumes
                               if o.name != v["name"] and st.volume(scroll, segment, o.name).levels == vol.levels]
            v["depth"] = vol.depth
            try:
                v["voxel_um"] = ex.voxel_um(v["name"])
            except ValueError:
                v["voxel_um"] = None
        return out

    @app.get("/api/tiles/volume/{scroll}/{segment}/{volume}/{level}/{ty}/{tx}.webp")
    def volume_tile(scroll: str, segment: str, volume: str, level: int, ty: int, tx: int,
                    layer: int, mode: str = "single", radius: int = 0, lo: int = 0, hi: int = 255,
                    fiber: int = 0, fibermode: Literal["axes", "learned"] = "axes", other: str | None = None):
        vol = st.volume(scroll, segment, volume)
        if mode == "diff":
            if not other:
                raise ValueError("mode=diff needs other=<volume name>")
            ovol = st.volume(scroll, segment, other)
            img = diff_tile(vol, ovol, level, ty, tx, layer,
                            st.layer_stats(scroll, segment, volume, layer), st.layer_stats(scroll, segment, other, layer))
            return Response(encode_webp(img), media_type="image/webp", headers={"Cache-Control": "max-age=86400"})
        gain_fn, used = None, "axes"
        if fiber > 0 and fibermode == "learned":
            gain_fn = _learned_gain_fn(scroll, segment, volume, vol, level, ty, tx, layer, mode, radius, fiber)
            used = "learned" if gain_fn else "axes"
        img = render_tile(vol, level, ty, tx, layer=layer, mode=mode, radius=radius, lo=lo, hi=hi,
                          fiber=fiber, gain_fn=gain_fn)
        headers = {"Cache-Control": "max-age=86400"}
        if fiber > 0:
            headers["X-Fiber-Mode"] = used
        return Response(encode_webp(img), media_type="image/webp", headers=headers)

    @app.get("/api/tiles/deep/{scroll}/{segment}/{volume}/{level}/{ty}/{tx}.webp")
    def deep_tile(scroll: str, segment: str, volume: str, level: int, ty: int, tx: int,
                  offset: float = 0.0, lo: int = 0, hi: int = 255):
        if not -60 <= offset <= 60:
            raise ValueError("offset must be within -60..60 voxels")
        if lo >= hi:
            raise ValueError("contrast window needs lo < hi")
        mesh, levels = st.deep(scroll, segment, volume)
        xyz, ok = mesh.points(level, ty, tx, offset)
        img = deep_sample(levels, xyz, ok, min(level, len(levels) - 1))
        if lo != 0 or hi != 255:
            img = np.where(img > 0, apply_window(img, lo, hi), 0).astype(np.uint8)
        return Response(encode_webp(img), media_type="image/webp", headers={"Cache-Control": "max-age=86400"})

    bg_cache: dict = {}

    def _learned_gain_fn(scroll, segment, volume, vol, level, ty, tx, layer, mode, radius, fiber):
        """Gain learned from the background between text lines near this tile, or None (-> axes)."""
        try:
            ls = st.line_state(scroll, segment, volume)
        except (Conflict, ValueError):
            return None
        key = (scroll, segment, volume, level, layer, mode, radius, ty // 4, tx // 4)
        bg = bg_cache.get(key)
        if bg is None:
            bg = _background_power(ls, vol, level, ty, tx, layer, mode, radius)
            if len(bg_cache) > 256:
                bg_cache.clear()
            bg_cache[key] = bg
        if bg is False:
            return None
        return lambda src: fb.learned_gain(fb.power(src), bg, fiber)

    def _background_power(ls, vol, level, ty, tx, layer, mode, radius, n=6):
        size = TILE + 2 * fb.MARGIN
        f = 2**level
        k = ls.scale / f                           # level px per analysed px
        ay0, ax0 = int((ty - 3) * TILE / k), int((tx - 3) * TILE / k)
        ay1, ax1 = int((ty + 4) * TILE / k), int((tx + 4) * TILE / k)
        ay0, ax0 = max(ay0, 0), max(ax0, 0)
        pts = np.argwhere(ls.inter[ay0:ay1, ax0:ax1])
        if len(pts) == 0:
            return False
        acc, got = None, 0
        for i in np.linspace(0, len(pts) - 1, min(4 * n, len(pts))).astype(int):
            cy, cx = (pts[i] + (ay0, ax0)) * k
            win = vol_project(vol, level, int(cy) - size // 2, int(cx) - size // 2, size, size, layer, mode, radius)
            if (win > 0).mean() < 0.9:
                continue
            p = fb.power(win)
            acc = p if acc is None else acc + p
            got += 1
            if got == n:
                break
        return acc / got if got else False

    @app.get("/api/tiles/pred/{scroll}/{segment}/{volume}/{pred}/{level}/{ty}/{tx}.png")
    def pred_tile(scroll: str, segment: str, volume: str, pred: str, level: int, ty: int, tx: int,
                  threshold: int = 128, q: float = 0.98):
        if pred.startswith("@"):
            rgba = _virtual_pred(scroll, segment, volume, pred, level, ty, tx, threshold, q)
        else:
            ov = st.prediction(scroll, segment, volume, pred)
            rgba = colorize(ov.tile(level, ty, tx), threshold)
        return Response(encode_png_rgba(rgba), media_type="image/png",
                        headers={"Cache-Control": "max-age=86400"})

    def _virtual_pred(scroll, segment, volume, pred, level, ty, tx, threshold, q):
        if pred == "@lines":
            return _lines_tile(scroll, segment, volume, level, ty, tx, q)
        render = {"@agree": cs.agreement_rgba, "@dispute": cs.dispute_rgba, "@mean": cs.mean_rgba}.get(pred)
        if render is None:
            raise NotFound(f"unknown combined prediction {pred}")
        s = cs.stack(st.all_predictions(scroll, segment, volume), level, ty, tx)
        return render(s, threshold)

    def _lines_tile(scroll, segment, volume, level, ty, tx, q):
        if not 0.5 <= q < 1.0:
            raise ValueError("q must be in [0.5, 1)")
        ls = st.line_state(scroll, segment, volume)
        mean = cs.mean_map(cs.stack(st.all_predictions(scroll, segment, volume), level, ty, tx))
        f = 2**level
        ys = (ty * TILE + np.arange(TILE)) * f
        xs = (tx * TILE + np.arange(TILE)) * f
        keep = ls.rows(ys, xs, ls.band) & (mean > ls.rows(ys, xs, ls.threshold(q)))
        rgba = np.zeros((TILE, TILE, 4), np.uint8)
        rgba[keep, 0], rgba[keep, 1], rgba[keep, 2] = INK_RGB
        rgba[keep, 3] = np.maximum(mean[keep], 170)
        return rgba

    @app.get("/api/textlines/{scroll}/{segment}/{volume}")
    def textlines(scroll: str, segment: str, volume: str):
        return to_json(st.line_state(scroll, segment, volume).model)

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
        extra = None
        if ann.load(_ann_dir(scroll, segment, volume)).auto_notink:
            lst = st.line_state(scroll, segment, volume)
            xs = np.arange(ls.shape[1])
            extra = lambda r0, r1: lst.rows(np.arange(r0, r1), xs, lst.inter)  # noqa: E731
        path = (ex.export_official(ls, root, extra_notink=extra) if body.format == "official"
                else ex.export_png(ls, root / "png", extra_notink=extra))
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
