"""FastAPI app: tiles, label editing and export."""
from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import asdict
import json
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .. import annotations as ann
from .. import consensus as cs
from .. import export as ex
from ..cache import get_cache
from ..config import Settings
from ..imaging import encode_png_rgba, encode_webp
from ..predictions import INK_RGB, colorize
from ..runs import run_prediction, run_uncertain
from ..textlines import to_json
from .. import fibers as fb
from ..deep import sample as deep_sample
from ..textlines import match_level
from ..volume import TILE, apply_window, diff_tile, render_tile
from ..volume import project as vol_project
from .state import AppState, Conflict, NotFound, NotReady, published_only

STATIC = Path(__file__).resolve().parent.parent / "static"
PLACEHOLDER = "<!doctype html><html><body><h1>scrollkit</h1><p>Frontend not built.</p></body></html>"


class StrokeIn(BaseModel):
    cls: Literal["ink", "notink", "erase"]
    radius: float
    points: list[tuple[float, float]]
    layer: int | None = None


class ExportIn(BaseModel):
    format: Literal["official", "png"] = "official"


class Export3dIn(BaseModel):
    below: int = Field(default=2, ge=0, le=60)
    above: int = Field(default=2, ge=0, le=60)


def create_app(settings: Settings, catalog=None, store_opener=None) -> FastAPI:
    st = AppState(settings, catalog, store_opener)

    @asynccontextmanager
    async def lifespan(_app):
        if st.mirror:
            st.mirror.start()
        try:
            yield
        finally:
            if st.mirror:
                st.mirror.stop()

    app = FastAPI(title="scrollkit", lifespan=lifespan)
    app.state.scrollkit = st

    @app.get("/api/runs/{scroll}/{segment}/{volume}")
    def runs(scroll: str, segment: str, volume: str):
        drive = settings.drive_dir
        if not drive:
            return {"runs": []}
        volume = st.source(scroll, segment, volume)
        out = []
        for r in st.runs():
            held = r.heldout or {}
            out.append({"id": r.id, "created": r.created, "labels_used": r.labels_used, "val": r.val,
                        "settings": r.settings, "heldout": held.get("run"), "base_heldout": r.base_heldout,
                        "heldout_segment": held.get("segment"),
                        "has_prediction": run_prediction(drive, r.id, scroll, segment, volume) is not None,
                        "uncertain": run_uncertain(drive, r.id, scroll, segment, volume)})
        return {"runs": out}

    @app.get("/api/drive/status")
    def drive_status():
        return st.mirror.status() if st.mirror else {"enabled": False}

    @app.exception_handler(NotFound)
    async def _nf(_: Request, e: NotFound):
        return JSONResponse({"detail": str(e)}, status_code=404)

    @app.exception_handler(NotReady)
    async def _nr(_: Request, e: NotReady):
        return JSONResponse({"detail": str(e)}, status_code=503, headers={"Cache-Control": "no-store", "Retry-After": "5"})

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
        for p in out["predictions"] + out["volumes"]:
            p.pop("local", None)
        n = len(published_only(info.predictions))   # combined views use the organizers' maps only
        out["virtual_predictions"] = (["@agree", "@dispute"] if n >= 2 else []) + (["@lines"] if n else [])
        for v in out["volumes"]:
            vol = st.volume(scroll, segment, v["name"])
            v["levels"] = [list(l) for l in vol.levels]
            reason = st.deep_reason(scroll, segment, v["name"])
            v["deep"], v["deep_reason"] = reason is None, reason
            same = [o.name for o in info.volumes if o.name != v["name"] and not o.local
                    and st.volume(scroll, segment, o.name).levels == vol.levels]
            v["comparable"] = sorted(same, key=lambda n: n != v["source"])   # a cleaned scan blinks with its original
            v["depth"] = vol.depth
            try:
                v["voxel_um"] = v["voxel_um"] or ex.voxel_um(v["name"])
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
            gain = st.fiber_gain(scroll, segment, volume, level, layer, mode, radius, fiber)
            gain_fn = (lambda src: gain) if gain is not None else None
            used = "learned" if gain is not None else "axes"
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
        nlev = len(st.volume(scroll, segment, volume).levels)
        if not 0 <= level < nlev or ty < 0 or tx < 0:
            raise ValueError(f"tile out of range (level 0..{nlev - 1}, non-negative ty/tx)")
        mesh, levels = st.deep(scroll, segment, volume)
        xyz, ok = mesh.points(level, ty, tx, offset)
        img = deep_sample(levels, xyz, ok, min(level, len(levels) - 1))
        if lo != 0 or hi != 255:
            img = np.where(img > 0, apply_window(img, lo, hi), 0).astype(np.uint8)
        return Response(encode_webp(img), media_type="image/webp", headers={"Cache-Control": "max-age=86400"})

    @app.get("/api/tiles/pred/{scroll}/{segment}/{volume}/{pred}/{level}/{ty}/{tx}.png")
    def pred_tile(request: Request, scroll: str, segment: str, volume: str, pred: str, level: int, ty: int, tx: int,
                  threshold: int = 128, q: float = 0.98):
        headers = {"Cache-Control": "max-age=86400"}
        if pred.startswith("@"):
            rgba = _virtual_pred(scroll, segment, volume, pred, level, ty, tx, threshold, q)
        else:
            ov = st.prediction(scroll, segment, volume, pred)
            if ov.version:      # a map on this computer may be made again: the browser asks each time if it changed
                headers = {"Cache-Control": "no-cache", "ETag": f'"{ov.version}"'}
                if request.headers.get("if-none-match") == headers["ETag"]:
                    return Response(status_code=304, headers=headers)
            rgba = colorize(ov.tile(level, ty, tx), threshold)
        return Response(encode_png_rgba(rgba), media_type="image/png", headers=headers)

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
        ls = st.line_state(scroll, segment, volume, wait=False)
        mean = cs.mean_map(cs.stack(st.all_predictions(scroll, segment, volume), level, ty, tx))
        f = 2**level
        ys = (ty * TILE + np.arange(TILE)) * f
        xs = (tx * TILE + np.arange(TILE)) * f
        judged = match_level(mean, max(1, ls.scale // f))   # same averaging as the threshold's level
        keep = ls.rows(ys, xs, ls.band) & (judged > ls.rows(ys, xs, ls.threshold(q)))
        rgba = np.zeros((TILE, TILE, 4), np.uint8)
        rgba[keep, 0], rgba[keep, 1], rgba[keep, 2] = INK_RGB
        rgba[keep, 3] = np.maximum(mean[keep], 170)
        return rgba

    @app.get("/api/probe/{scroll}/{segment}/{volume}")
    def depth_probe(scroll: str, segment: str, volume: str, x: float, y: float, r: int = 2):
        """Brightness profile at one point: the segment's layers, and along the normal in the 3D scan."""
        from ..deep import probe
        from ..volume import probe_layers
        vol = st.volume(scroll, segment, volume)
        _, h, w = vol.levels[0]
        if not (0 <= x < w and 0 <= y < h) or not 0 <= r <= 10:
            raise ValueError(f"point must be inside the segment (0..{w - 1}, 0..{h - 1}), r in 0..10")
        out = {"x": x, "y": y, "layers": probe_layers(vol, x, y, r), "deep": None,
               "deep_reason": st.deep_reason(scroll, segment, volume)}
        if out["deep_reason"] is None:
            try:     # the layer profile needs nothing 3D: keep it whatever goes wrong with the 3D read
                mesh, levels = st.deep(scroll, segment, volume)
                offs, vals = probe(mesh, levels, x, y, range(-60, 61, 2), r)
                out["deep"] = {"offsets": offs, "values": vals}
            except Exception as e:  # noqa: BLE001 - remote/zarr/mesh errors all mean "no 3D profile"
                out["deep_reason"] = f"could not read the 3D scan ({type(e).__name__}: {e})"
        return out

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
        extra, note = None, ""
        if ann.load(_ann_dir(scroll, segment, volume)).auto_notink:
            try:
                lst = st.line_state(scroll, segment, volume)
            except (Conflict, ValueError) as e:
                note = f"space between lines skipped as not-ink: {e}"
            else:
                xs = np.arange(ls.shape[1])
                extra = lambda r0, r1: lst.rows(np.arange(r0, r1), xs, lst.inter)  # noqa: E731
        path = (ex.export_official(ls, root, extra_notink=extra) if body.format == "official"
                else ex.export_png(ls, root / "png", extra_notink=extra))
        return {"path": str(path), "note": note}

    @app.post("/api/labels/{scroll}/{segment}/{volume}/export3d")
    def export3d(scroll: str, segment: str, volume: str, body: Export3dIn):
        """Hand labels projected along the surface normal into the scroll's 3D volume (sparse OME-Zarr)."""
        from ..catalog import scroll_volume_for
        from ..dicom import scroll_voxel_um
        from ..project3d import busy, export_dir, project_labels
        volume = st.source(scroll, segment, volume)
        ls = st.labels(scroll, segment, volume)
        mesh, levels = st.deep(scroll, segment, volume)       # 409 with the reason when there is no mesh/volume
        sv = scroll_volume_for(st.catalog.list_volumes(scroll), volume)
        try:
            um = scroll_voxel_um(sv.name)
        except ValueError:
            um = None
        try:
            with busy((scroll, segment, volume)):
                out = export_dir(Path(settings.labels_dir) / "_exports3d" / scroll / segment / volume,
                                 body.below, body.above)
                path = project_labels(ls, mesh, tuple(levels[0].shape), out, below=body.below, above=body.above,
                                      voxel_um=um, extra_attrs={"scroll_volume": sv.name})
        except RuntimeError as e:
            raise Conflict(str(e)) from e
        info = json.loads((path / "labels3d.json").read_text())
        return {"path": str(path / "labels3d.zarr"), "voxels": info["voxels"], "bbox": info["bbox"]}

    def _ann_dir(scroll: str, segment: str, volume: str) -> Path:
        st.volume(scroll, segment, volume)  # 404 for anything that is not a real volume of the segment
        return Path(settings.labels_dir) / scroll / segment / st.source(scroll, segment, volume)

    @app.get("/api/annotations/{scroll}/{segment}/{volume}")
    def get_annotations(scroll: str, segment: str, volume: str):
        return ann.load(_ann_dir(scroll, segment, volume)).model_dump(exclude_none=True)

    @app.put("/api/annotations/{scroll}/{segment}/{volume}")
    def put_annotations(scroll: str, segment: str, volume: str, body: ann.Annotations):
        """Whole document, as pages from before PATCH send it: accepted only where nothing is saved yet."""
        try:
            ann.create(_ann_dir(scroll, segment, volume), body)
        except ann.AlreadyExists as e:
            raise Conflict("this browser tab is out of date. Reload the page (Ctrl+F5), "
                           "then make the last change again.") from e
        return {"ok": True}

    @app.patch("/api/annotations/{scroll}/{segment}/{volume}")
    def edit_annotations(scroll: str, segment: str, volume: str, body: ann.Edit):
        return ann.edit(_ann_dir(scroll, segment, volume), body).model_dump(exclude_none=True)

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
