import fsspec
import numpy as np
import pytest
import tifffile
from fastapi.testclient import TestClient

from scrollkit.catalog import PredictionInfo, SegmentInfo, VolumeInfo
from scrollkit.config import Settings
from scrollkit.server.app import create_app

VOL = "7.91um-53keV-volume-20241024131838"
BASE = f"/api/tiles/volume/S/seg/{VOL}"
LBL = f"/api/labels/S/seg/{VOL}"


class FakeCatalog:
    def __init__(self, bucket_dir, preds=("p.tif",)):
        self.fs = fsspec.filesystem("file")
        self.bucket_dir = bucket_dir
        self.preds = preds

    def list_scrolls(self):
        return ["S"]

    def list_segments(self, scroll):
        return ["seg"] if scroll == "S" else []

    def describe(self, scroll, segment):
        if (scroll, segment) != ("S", "seg"):
            return SegmentInfo(scroll, segment)
        return SegmentInfo(
            "S", "seg",
            volumes=[VolumeInfo(VOL, f"S/segments/seg/surface-volumes/{VOL}.zarr")],
            predictions=[PredictionInfo(p, p, VOL) for p in self.preds],
            meshes=[],
        )


@pytest.fixture
def client(tmp_path, v2_volume_store):
    bucket = tmp_path / "bucket"
    bucket.mkdir()
    pred = np.zeros((600, 700), np.uint8)
    pred[100:150, 100:150] = 230
    tifffile.imwrite(bucket / "p.tif", pred, tile=(64, 64), compression="zlib")
    s = Settings(cache_dir=tmp_path / "cache", labels_dir=tmp_path / "labels",
                 cache_limit_bytes=10**9, bucket=str(bucket).replace("\\", "/"))
    app = create_app(s, catalog=FakeCatalog(bucket), store_opener=lambda settings, path: v2_volume_store)
    return TestClient(app)


def test_lists(client):
    assert client.get("/api/scrolls").json() == ["S"]
    assert client.get("/api/scrolls/S/segments").json() == ["seg"]
    info = client.get("/api/segments/S/seg").json()
    assert info["volumes"][0]["name"] == VOL
    assert info["volumes"][0]["levels"][0] == [33, 600, 700]
    assert info["volumes"][0]["depth"] == 33
    assert info["predictions"][0]["volume_hint"] == VOL


def test_unknown_segment_404(client):
    assert client.get("/api/segments/S/nope").status_code == 404
    assert client.get(f"/api/tiles/volume/S/seg/nope/0/0/0.webp?layer=1").status_code == 404


def test_tile_endpoint_returns_webp(client):
    r = client.get(f"{BASE}/0/1/1.webp?layer=5&mode=max&radius=2&lo=0&hi=255")
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/webp"
    assert "max-age" in r.headers["cache-control"]


def test_invalid_layer_is_422(client):
    r = client.get(f"{BASE}/0/0/0.webp?layer=99")
    assert r.status_code == 422
    assert "layer" in r.json()["detail"]


def test_prediction_tile(client):
    r = client.get(f"/api/tiles/pred/S/seg/{VOL}/p.tif/0/0/0.png?threshold=128")
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    assert client.get(f"/api/tiles/pred/S/seg/{VOL}/missing.tif/0/0/0.png").status_code == 404


def test_stroke_then_label_tile_nonempty(client):
    empty = client.get(f"/api/tiles/labels/S/seg/{VOL}/0/0/0.png?v=0")
    assert empty.headers["cache-control"] == "no-store"
    r = client.post(f"{LBL}/stroke", json={"cls": "ink", "radius": 5, "points": [[20, 20], [40, 20]], "layer": 16})
    assert r.status_code == 200
    body = r.json()
    assert body["bbox"] == [15, 15, 26, 46] and body["stroke_id"] >= 1
    full = client.get(f"/api/tiles/labels/S/seg/{VOL}/0/0/0.png?v=1")
    assert len(full.content) != len(empty.content)


def test_bad_stroke_is_422(client):
    r = client.post(f"{LBL}/stroke", json={"cls": "paint", "radius": 5, "points": [[1, 1]]})
    assert r.status_code == 422


def test_undo_endpoint(client):
    client.post(f"{LBL}/stroke", json={"cls": "ink", "radius": 3, "points": [[50, 50]]})
    assert client.post(f"{LBL}/undo").json()["bbox"] == [47, 47, 54, 54]
    assert client.post(f"{LBL}/undo").json()["bbox"] is None


def test_export_official_endpoint_creates_files(client, tmp_path):
    client.post(f"{LBL}/stroke", json={"cls": "ink", "radius": 3, "points": [[50, 50]]})
    r = client.post(f"{LBL}/export", json={"format": "official"})
    assert r.status_code == 200
    path = r.json()["path"]
    assert (tmp_path / "labels" / "_exports") in __import__("pathlib").Path(path).parents
    assert (__import__("pathlib").Path(path) / "inklabels.zarr").exists()


def test_export_png_too_large_is_422(client, monkeypatch):
    import scrollkit.export as ex

    monkeypatch.setattr(ex, "PNG_MAX_PIXELS", 10)
    r = client.post(f"{LBL}/export", json={"format": "png"})
    assert r.status_code == 422
    assert "too large" in r.json()["detail"]


def test_cache_endpoint(client):
    j = client.get("/api/cache").json()
    assert j["limit_bytes"] == 10**9 and j["used_bytes"] >= 0


def test_index_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "<html" in r.text.lower()


ANN = f"/api/annotations/S/seg/{VOL}"
DOC = {
    "stamps": [{"id": "s1", "x": 120.5, "y": 80, "letter": "Τ", "height_mm": 2.5, "note": "T?"}],
    "lines": [{"id": "l1", "x0": 10, "y0": 300, "x1": 690, "y1": 310}],
    "pins": [{"id": "p1", "x": 350, "y": 290, "layer": 16, "note": "A and T?"}],
}


def test_segment_info_reports_voxel_size(client):
    assert client.get("/api/segments/S/seg").json()["volumes"][0]["voxel_um"] == 7.91


def test_annotations_start_empty(client):
    assert client.get(ANN).json() == {"stamps": [], "lines": [], "pins": [], "auto_notink": False}


def test_annotations_roundtrip_and_live_next_to_labels(client, tmp_path):
    assert client.put(ANN, json=DOC).status_code == 200
    assert client.get(ANN).json() == dict(DOC, auto_notink=False)
    assert (tmp_path / "labels" / "S" / "seg" / VOL / "annotations.json").is_file()


def test_annotations_reject_bad_input(client):
    bad_letter = {"stamps": [dict(DOC["stamps"][0], letter="Q")], "lines": []}
    assert client.put(ANN, json=bad_letter).status_code == 422
    bad_height = {"stamps": [dict(DOC["stamps"][0], height_mm=50)], "lines": []}
    assert client.put(ANN, json=bad_height).status_code == 422
    too_many = {"stamps": [], "lines": [dict(DOC["lines"][0], id=f"l{i}") for i in range(5001)]}
    assert client.put(ANN, json=too_many).status_code == 422
    bad_layer = {"stamps": [], "lines": [], "pins": [dict(DOC["pins"][0], layer=-1)]}
    assert client.put(ANN, json=bad_layer).status_code == 422
    assert client.get(ANN).json() == {"stamps": [], "lines": [], "pins": [], "auto_notink": False}


def test_annotations_written_before_pins_existed_still_load(client, tmp_path):
    d = tmp_path / "labels" / "S" / "seg" / VOL
    d.mkdir(parents=True)
    (d / "annotations.json").write_text('{"stamps": [], "lines": []}', encoding="utf-8")
    assert client.get(ANN).json()["pins"] == []


def _pin(i, **kw):
    return {"id": i, "x": 1, "y": 2, "layer": 3, "note": "", **kw}


def test_two_tabs_adding_different_pins_keep_both(client):
    client.patch(ANN, json={"pins": [_pin("a")]})
    r = client.patch(ANN, json={"pins": [_pin("b")]})     # this tab has never heard of "a"
    assert r.status_code == 200
    assert [p["id"] for p in r.json()["pins"]] == ["a", "b"]
    assert client.get(ANN).json() == r.json()


def test_outdated_client_cannot_overwrite_aids(client):
    """A browser tab from before this change sends its whole (old) document."""
    old = client.get(ANN).json()
    client.patch(ANN, json={"pins": [_pin(f"p{i}") for i in range(13)]})
    r = client.put(ANN, json=dict(old, pins=[_pin("mine")]))
    assert r.status_code == 409 and "reload" in r.json()["detail"].lower()
    assert len(client.get(ANN).json()["pins"]) == 13
    client.patch(ANN, json={"delete": [f"p{i}" for i in range(13)]})
    assert client.put(ANN, json=DOC).status_code == 409   # nor bring back what another tab deleted
    assert client.get(ANN).json()["pins"] == []


def test_annotations_edit_deletes_by_id_and_keeps_the_rest(client):
    client.put(ANN, json=DOC)
    client.patch(ANN, json={"auto_notink": True})
    doc = client.patch(ANN, json={"delete": ["s1", "l1", "gone already"]}).json()
    assert doc == {"stamps": [], "lines": [], "pins": DOC["pins"], "auto_notink": True}
    doc = client.patch(ANN, json={"pins": [dict(DOC["pins"][0], note="moved")]}).json()
    assert [p["note"] for p in doc["pins"]] == ["moved"]   # same id: replaced, not doubled


def test_annotations_edit_rejects_bad_input_and_changes_nothing(client):
    client.patch(ANN, json={"pins": [_pin("a")]})
    assert client.patch(ANN, json={"pins": [_pin("b", layer=-1)]}).status_code == 422
    assert client.patch(ANN, json={"remove": ["a"]}).status_code == 422       # a misspelt request is not a no-op
    lines = [dict(DOC["lines"][0], id=f"l{i}") for i in range(5000)]
    assert client.patch(ANN, json={"lines": lines}).status_code == 200
    r = client.patch(ANN, json={"lines": [dict(DOC["lines"][0], id="one more")]})
    assert r.status_code == 422 and "5000" in r.json()["detail"]
    doc = client.get(ANN).json()
    assert len(doc["pins"]) == 1 and len(doc["lines"]) == 5000


def test_annotations_edited_at_the_same_time_all_survive(client):
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(8) as ex:
        codes = list(ex.map(lambda i: client.patch(ANN, json={"pins": [_pin(f"p{i}")]}).status_code, range(40)))
    assert codes == [200] * 40
    assert {p["id"] for p in client.get(ANN).json()["pins"]} == {f"p{i}" for i in range(40)}


def test_annotations_file_survives_a_failed_write(client, tmp_path, monkeypatch):
    from scrollkit import annotations as ann
    client.patch(ANN, json={"pins": [_pin("a")]})

    def broken(*_):
        raise OSError("disk full")

    monkeypatch.setattr(ann.os, "replace", broken)
    with pytest.raises(OSError):
        client.patch(ANN, json={"pins": [_pin("b")]})
    monkeypatch.undo()
    assert [p["id"] for p in client.get(ANN).json()["pins"]] == ["a"]
    assert [f.name for f in (tmp_path / "labels" / "S" / "seg" / VOL).iterdir()] == ["annotations.json"]


def test_annotations_unknown_volume_404(client):
    assert client.patch("/api/annotations/S/seg/nope", json={}).status_code == 404
    assert client.get("/api/annotations/S/seg/nope").status_code == 404
    assert client.put("/api/annotations/S/seg/nope", json=DOC).status_code == 404


def test_index_page_is_never_cached(client):
    # a stale index.html points at the previous build's assets, so updates would not show up
    assert client.get("/").headers.get("cache-control") == "no-cache"


@pytest.fixture
def client2(tmp_path, v2_volume_store):
    bucket = tmp_path / "bucket2"
    bucket.mkdir()
    for name, val in (("p.tif", 230), ("q.tif", 30)):
        pred = np.zeros((600, 700), np.uint8)
        pred[100:150, 100:150] = val
        tifffile.imwrite(bucket / name, pred, tile=(64, 64), compression="zlib")
    s = Settings(cache_dir=tmp_path / "cache2", labels_dir=tmp_path / "labels2",
                 cache_limit_bytes=10**9, bucket=str(bucket).replace("\\", "/"))
    app = create_app(s, catalog=FakeCatalog(bucket, ("p.tif", "q.tif")),
                     store_opener=lambda settings, path: v2_volume_store)
    return TestClient(app)


def test_virtual_prediction_tiles(client2):
    for name in ("@agree", "@dispute", "@mean"):
        r = client2.get(f"/api/tiles/pred/S/seg/{VOL}/{name}/0/0/0.png?threshold=128")
        assert r.status_code == 200, name
        assert r.headers["content-type"] == "image/png"
    assert client2.get(f"/api/tiles/pred/S/seg/{VOL}/@nope/0/0/0.png").status_code == 404


def test_virtual_predictions_offered_only_with_two_maps(client, client2):
    assert client2.get("/api/segments/S/seg").json()["virtual_predictions"] == ["@agree", "@dispute", "@lines"]
    assert client.get("/api/segments/S/seg").json()["virtual_predictions"] == ["@lines"]


@pytest.fixture
def lines_client(tmp_path, v2_volume_store, monkeypatch):
    """Predictions: strong blobs on rows 150 and 450, weak noise elsewhere; line model fixed by the test."""
    from scrollkit import textlines
    from scrollkit.server import state as state_mod
    bucket = tmp_path / "bucket3"
    bucket.mkdir()
    rng = np.random.default_rng(0)
    pred = rng.integers(1, 60, size=(600, 700)).astype(np.uint8)
    pred[140:160, 100:600] = 220
    pred[440:460, 100:600] = 220
    pred[300, 350] = 120          # between the lines: noise that must disappear
    tifffile.imwrite(bucket / "p.tif", pred, tile=(64, 64), compression="zlib")
    calls = []
    model = textlines.LineModel(period=300.0, half=60.0, scale=1,
                                lines=[[(0.0, 150.0), (700.0, 150.0)], [(0.0, 450.0), (700.0, 450.0)]])

    def fake_find_lines(img, valid, scale=8, voxel_um=7.91):
        calls.append(img.shape)
        return model
    monkeypatch.setattr(state_mod, "find_lines", fake_find_lines)
    monkeypatch.setattr(state_mod, "LINE_LEVEL", 0)
    s = Settings(cache_dir=tmp_path / "cache3", labels_dir=tmp_path / "labels3",
                 cache_limit_bytes=10**9, bucket=str(bucket).replace("\\", "/"))
    app = create_app(s, catalog=FakeCatalog(bucket), store_opener=lambda settings, path: v2_volume_store)
    return TestClient(app), calls


def test_textlines_endpoint_returns_lines(lines_client):
    c, _ = lines_client
    r = c.get(f"/api/textlines/S/seg/{VOL}")
    assert r.status_code == 200
    j = r.json()
    assert j["period"] == 300.0 and len(j["lines"]) == 2


def test_textlines_cached(lines_client):
    c, calls = lines_client
    c.get(f"/api/textlines/S/seg/{VOL}")
    c.get(f"/api/textlines/S/seg/{VOL}")
    c.get(f"/api/tiles/pred/S/seg/{VOL}/@lines/0/1/1.png?q=0.98")
    assert len(calls) == 1


def test_lines_overlay_hides_interline_noise(lines_client):
    import io
    from PIL import Image
    c, _ = lines_client
    c.get(f"/api/textlines/S/seg/{VOL}")   # tiles never wait for the build
    r = c.get(f"/api/tiles/pred/S/seg/{VOL}/@lines/0/1/1.png?q=0.98")   # tile covers rows/cols 256..511
    assert r.status_code == 200
    a = np.asarray(Image.open(io.BytesIO(r.content)))[..., 3]
    assert a[300 - 256, 350 - 256] == 0          # interline noise gone
    assert a[450 - 256, 400 - 256] > 0           # strong pixel in a band kept


def test_textlines_without_predictions_is_409(tmp_path, v2_volume_store):
    s = Settings(cache_dir=tmp_path / "c4", labels_dir=tmp_path / "l4", cache_limit_bytes=10**9,
                 bucket=str(tmp_path).replace("\\", "/"))
    app = create_app(s, catalog=FakeCatalog(tmp_path, ()), store_opener=lambda settings, path: v2_volume_store)
    assert TestClient(app).get(f"/api/textlines/S/seg/{VOL}").status_code == 409


def test_export_uses_interline_as_notink_when_enabled(lines_client):
    import io
    from pathlib import Path
    from PIL import Image
    c, _ = lines_client
    url = f"/api/annotations/S/seg/{VOL}"
    doc = c.get(url).json()
    assert doc["auto_notink"] is False
    out = Path(c.post(f"{LBL}/export", json={"format": "png"}).json()["path"])
    assert (np.asarray(Image.open(out / "notink.png")) == 0).all()
    doc["auto_notink"] = True
    assert c.put(url, json=doc).status_code == 200
    out = Path(c.post(f"{LBL}/export", json={"format": "png"}).json()["path"])
    notink = np.asarray(Image.open(out / "notink.png"))
    assert notink[300, 350] == 255      # middle of the gap between the lines
    assert notink[150, 350] == 0        # on a line


def test_fiber_filter_tile_and_learned_fallback(client):
    r = client.get(f"{BASE}/0/1/1.webp?layer=5&fiber=60")
    assert r.status_code == 200 and r.headers["x-fiber-mode"] == "axes"
    r = client.get(f"{BASE}/0/1/1.webp?layer=5&fiber=60&fibermode=learned")
    assert r.status_code == 200 and r.headers["x-fiber-mode"] == "axes"   # no usable line model -> axes
    assert client.get(f"{BASE}/0/1/1.webp?layer=5&fiber=101").status_code == 422


def test_fiber_learned_uses_line_model(lines_client):
    c, _ = lines_client
    c.get(f"/api/textlines/S/seg/{VOL}")   # tiles never wait for the build
    r = c.get(f"{BASE}/0/1/1.webp?layer=5&fiber=60&fibermode=learned")
    assert r.status_code == 200 and r.headers["x-fiber-mode"] == "learned"


def test_diff_requires_same_shape(client2):
    r = client2.get(f"{BASE}/0/1/1.webp?layer=5&mode=diff&other={VOL}")
    assert r.status_code == 200
    assert client2.get(f"{BASE}/0/1/1.webp?layer=5&mode=diff&other=nope").status_code == 404
    assert client2.get(f"{BASE}/0/1/1.webp?layer=5&mode=diff").status_code == 422
    info = client2.get("/api/segments/S/seg").json()
    assert info["volumes"][0]["comparable"] == []      # only one volume in the fake segment


def test_deep_view_without_mesh_is_409_with_reason(client):
    v = client.get("/api/segments/S/seg").json()["volumes"][0]
    assert v["deep"] is False and "mesh" in v["deep_reason"]
    r = client.get(f"/api/tiles/deep/S/seg/{VOL}/0/0/0.webp?offset=5")
    assert r.status_code == 409 and "mesh" in r.json()["detail"]
    assert client.get(f"/api/tiles/deep/S/seg/{VOL}/0/0/0.webp?offset=500").status_code == 422


def test_tiles_do_not_wait_for_a_line_model_being_built(lines_client, monkeypatch):
    """Review #2: tile requests must not block on the (slow) first build of the line model."""
    import threading

    from scrollkit.server import state as state_mod
    c, _ = lines_client
    gate, built = threading.Event(), []
    slow = state_mod.find_lines

    def blocked(*a, **k):
        gate.wait(60)
        built.append(1)
        return slow(*a, **k)
    monkeypatch.setattr(state_mod, "find_lines", blocked)
    r = c.get(f"{BASE}/0/1/1.webp?layer=5&fiber=60&fibermode=learned")
    assert r.status_code == 200 and r.headers["x-fiber-mode"] == "axes"
    r = c.get(f"/api/tiles/pred/S/seg/{VOL}/@lines/0/0/0.png?q=0.98")
    assert r.status_code == 503 and r.headers.get("cache-control") == "no-store"
    assert not built               # both answers came while the build was still held up
    gate.set()
    assert c.get(f"/api/textlines/S/seg/{VOL}").status_code == 200
    r = c.get(f"{BASE}/0/1/1.webp?layer=5&fiber=60&fibermode=learned")
    assert r.headers["x-fiber-mode"] == "learned"


def test_learned_fibre_gain_is_the_same_for_every_tile(lines_client):
    """Review #3: one learned gain per layer, so tiles neither seam nor depend on request order."""
    c, _ = lines_client
    c.get(f"/api/textlines/S/seg/{VOL}")
    st = c.app.state.scrollkit
    g1 = st.fiber_gain("S", "seg", VOL, 0, 5, "single", 0, 60)
    g2 = st.fiber_gain("S", "seg", VOL, 0, 5, "single", 0, 60)
    assert g1 is not None and g1 is g2


def test_export_with_auto_notink_but_no_line_model_still_exports_hand_labels(tmp_path, v2_volume_store):
    """Review minor #6: no predictions -> export the hand labels and say the interline mask was skipped."""
    bucket = tmp_path / "bucket4"
    bucket.mkdir()
    s = Settings(cache_dir=tmp_path / "cache4", labels_dir=tmp_path / "labels4",
                 cache_limit_bytes=10**9, bucket=str(bucket).replace("\\", "/"))
    c = TestClient(create_app(s, catalog=FakeCatalog(bucket, preds=()), store_opener=lambda settings, path: v2_volume_store))
    url = f"/api/annotations/S/seg/{VOL}"
    doc = c.get(url).json()
    doc["auto_notink"] = True
    assert c.put(url, json=doc).status_code == 200
    r = c.post(f"{LBL}/export", json={"format": "png"})
    assert r.status_code == 200 and "skipped" in r.json()["note"]


def test_combined_overlays_do_not_reopen_predictions_beyond_lru(tmp_path, v2_volume_store):
    """Review minor #13: a segment with more predictions than the LRU must not re-open them on every tile."""
    bucket = tmp_path / "bucket5"
    bucket.mkdir()
    names = tuple(f"p{i}.tif" for i in range(10))
    for n in names:
        tifffile.imwrite(bucket / n, np.full((600, 700), 200, np.uint8), tile=(64, 64), compression="zlib")
    s = Settings(cache_dir=tmp_path / "cache5", labels_dir=tmp_path / "labels5",
                 cache_limit_bytes=10**9, bucket=str(bucket).replace("\\", "/"))
    c = TestClient(create_app(s, catalog=FakeCatalog(bucket, preds=names), store_opener=lambda settings, path: v2_volume_store))
    st = c.app.state.scrollkit
    first = st.all_predictions("S", "seg", VOL)
    assert all(a is b for a, b in zip(first, st.all_predictions("S", "seg", VOL)))


def test_deep_tile_rejects_bad_tile_indices(client):
    """Review minor #10: invalid level / negative tile index -> 422, never edge data."""
    for q in ("0/-1/0", "0/0/-3", "99/0/0"):
        assert client.get(f"/api/tiles/deep/S/seg/{VOL}/{q}.webp").status_code == 422


def test_segment_info_survives_a_failing_volume_listing(tmp_path, v2_volume_store):
    """Review note: an S3 error while checking the deep view must not break loading the segment."""
    bucket = tmp_path / "bucket6"
    bucket.mkdir()

    class Flaky(FakeCatalog):
        def describe(self, scroll, segment):
            info = super().describe(scroll, segment)
            info.meshes = ["seg-on-20241024131838-7.91um.tifxyz"]   # mesh exists, so the volume list is needed
            return info

        def list_volumes(self, scroll):
            raise OSError("S3 is having a bad day")
    s = Settings(cache_dir=tmp_path / "c6", labels_dir=tmp_path / "l6", cache_limit_bytes=10**9,
                 bucket=str(bucket).replace("\\", "/"))
    c = TestClient(create_app(s, catalog=Flaky(bucket, preds=()), store_opener=lambda settings, path: v2_volume_store))
    r = c.get("/api/segments/S/seg")
    assert r.status_code == 200 and r.json()["volumes"][0]["deep"] is False


def test_pin_remembers_deep_offset(client):
    url = f"/api/annotations/S/seg/{VOL}"
    doc = client.get(url).json()
    doc["pins"] = [{"id": "a", "x": 1, "y": 2, "layer": 16, "note": "", "offset": -12}]
    assert client.put(url, json=doc).status_code == 200
    assert client.get(url).json()["pins"][0]["offset"] == -12


def test_probe_endpoint_layers_and_no_deep_reason(client):
    r = client.get(f"/api/probe/S/seg/{VOL}?x=330&y=230&r=2")
    assert r.status_code == 200
    j = r.json()
    assert len(j["layers"]) == 33 and j["layers"][5] == 50.0       # the fixture's flat 50 block
    assert j["deep"] is None and "mesh" in j["deep_reason"]
    assert client.get(f"/api/probe/S/seg/{VOL}?x=-5&y=0").status_code == 422


def test_export3d_needs_a_mesh_and_validates_thickness(client):
    client.post(f"{LBL}/stroke", json={"cls": "ink", "points": [[330, 230]], "radius": 3})
    r = client.post(f"{LBL}/export3d", json={"below": 2, "above": 2})
    assert r.status_code == 409 and "mesh" in r.json()["detail"]
    assert client.post(f"{LBL}/export3d", json={"below": -1, "above": 2}).status_code == 422
    assert client.post(f"{LBL}/export3d", json={"below": 100, "above": 100}).status_code == 422


def test_probe_keeps_the_layer_profile_when_the_3d_read_fails(tmp_path, v2_volume_store):
    """Review: mesh listed and volume listed, but the mesh files cannot be read -> still 200 with layers."""
    from scrollkit.catalog import VolumeInfo
    bucket = tmp_path / "bucket7"
    bucket.mkdir()

    class Broken(FakeCatalog):
        def describe(self, scroll, segment):
            info = super().describe(scroll, segment)
            info.meshes = ["seg-on-20241024131838-7.91um.tifxyz"]
            return info

        def list_volumes(self, scroll):
            return [VolumeInfo(name="20241024131838-7.910um-53keV-masked", path="S/volumes/x.zarr")]
    s = Settings(cache_dir=tmp_path / "c7", labels_dir=tmp_path / "l7", cache_limit_bytes=10**9,
                 bucket=str(bucket).replace("\\", "/"))
    c = TestClient(create_app(s, catalog=Broken(bucket, preds=()), store_opener=lambda settings, path: v2_volume_store))
    r = c.get(f"/api/probe/S/seg/{VOL}?x=330&y=230")
    assert r.status_code == 200, r.text
    j = r.json()
    assert len(j["layers"]) == 33 and j["deep"] is None and j["deep_reason"]


def test_drive_status_disabled_without_drive(client):
    assert client.get("/api/drive/status").json() == {"enabled": False}


def test_drive_status_reports_sync(tmp_path, v2_volume_store):
    s = Settings(cache_dir=tmp_path / "cache", labels_dir=tmp_path / "labels", cache_limit_bytes=10**9,
                 bucket=str(tmp_path).replace("\\", "/"), drive_dir=tmp_path / "drive")
    app = create_app(s, catalog=FakeCatalog(tmp_path), store_opener=lambda settings, path: v2_volume_store)
    with TestClient(app) as c:
        assert c.post(f"{LBL}/stroke", json={"cls": "ink", "points": [[50, 50]], "radius": 6}).status_code == 200
        app.state.scrollkit.mirror.sync_once()
        st = c.get("/api/drive/status").json()
    assert st["enabled"] is True and st["copied"] > 0 and st["error"] is None and st["last_sync"]


def _drive_app(tmp_path, v2_volume_store):
    import json as _json
    bucket = tmp_path / "bucket"
    bucket.mkdir(exist_ok=True)
    tifffile.imwrite(bucket / "p.tif", np.zeros((600, 700), np.uint8), tile=(64, 64), compression="zlib")
    drive = tmp_path / "drive"
    run = drive / "runs" / "0001-20270104-1530"
    seg = run / "S" / "seg" / VOL
    seg.mkdir(parents=True)
    pred = np.zeros((600, 700), np.uint8)
    pred[10:60, 10:60] = 250
    tifffile.imwrite(seg / "prediction.tif", pred, tile=(64, 64), compression="zlib")
    (seg / "uncertain.json").write_text(_json.dumps([{"x": 30, "y": 40, "layer": 16, "p": 0.5, "why": "w"}]))
    (run / "heldout.json").write_text(_json.dumps({"segment": "h", "base": {"f05": 0.4, "prauc": 0.5},
                                                   "run": {"f05": 0.45, "prauc": 0.55}}))
    (run / "run.json").write_text(_json.dumps({"id": run.name, "created": "2027-01-04T15:30:00", "status": "done",
                                               "settings": {}, "labels_used": {}, "val": {"f1": 0.6}}))
    s = Settings(cache_dir=tmp_path / "cache", labels_dir=tmp_path / "labels", cache_limit_bytes=10**9,
                 bucket=str(bucket).replace("\\", "/"), drive_dir=drive)
    return create_app(s, catalog=FakeCatalog(bucket), store_opener=lambda settings, path: v2_volume_store)


def test_segment_lists_mine_prediction_with_its_volume(tmp_path, v2_volume_store):
    c = TestClient(_drive_app(tmp_path, v2_volume_store))
    preds = c.get("/api/segments/S/seg").json()["predictions"]
    mine = [p for p in preds if p["name"] == "mine-0001-20270104-1530"]
    assert len(mine) == 1 and mine[0]["volume_hint"] == VOL
    r = c.get(f"/api/tiles/pred/S/seg/{VOL}/mine-0001-20270104-1530/0/0/0.png")
    assert r.status_code == 200


def test_map_dropped_in_the_maps_folder_is_listed_and_drawn(tmp_path, v2_volume_store):
    import dataclasses
    from scrollkit.maps import map_filename
    app = _drive_app(tmp_path, v2_volume_store)
    st = app.state.scrollkit
    maps = tmp_path / "maps"
    maps.mkdir()
    st.settings = dataclasses.replace(st.settings, drive_dir=None, maps_dir=maps)
    pred = np.full((600, 700), 200, np.uint8)
    tifffile.imwrite(maps / map_filename("reader-v4", "S", "seg", VOL), pred)
    tifffile.imwrite(maps / map_filename("reader-v4", "S", "seg", "gone-scan"), pred)
    c = TestClient(app)
    mine = [p for p in c.get("/api/segments/S/seg").json()["predictions"] if p["name"].startswith("mine-")]
    assert [(p["name"], p["volume_hint"]) for p in mine] == [("mine-reader-v4", VOL)]
    assert c.get(f"/api/tiles/pred/S/seg/{VOL}/mine-reader-v4/0/0/0.png").status_code == 200


def test_a_map_made_again_is_shown_at_once(client, tmp_path):
    """`scrollkit ink` writes a new map under the same name while the viewer runs: neither the server nor the browser
    may keep the old one, and an unchanged map is not sent twice."""
    import dataclasses
    import io

    from PIL import Image
    maps = tmp_path / "maps"
    maps.mkdir()
    tif = maps / f"mean__S__seg__{VOL}.tif"
    tifffile.imwrite(tif, np.full((600, 700), 200, np.uint8), tile=(64, 64))
    st = client.app.state.scrollkit
    st.settings = dataclasses.replace(st.settings, maps_dir=maps)
    url = f"/api/tiles/pred/S/seg/{VOL}/mine-mean/0/0/0.png?threshold=100"
    alpha = lambda r: np.asarray(Image.open(io.BytesIO(r.content)))[50, 50, 3]  # noqa: E731
    r = client.get(url)
    assert alpha(r) == 200 and r.headers["cache-control"] == "no-cache"
    same = client.get(url, headers={"If-None-Match": r.headers["etag"]})
    assert same.status_code == 304 and not same.content and same.headers["etag"] == r.headers["etag"]
    tifffile.imwrite(tif, np.full((600, 700), 120, np.uint8), tile=(64, 64), description="second run")
    new = client.get(url, headers={"If-None-Match": r.headers["etag"]})
    assert new.status_code == 200 and alpha(new) == 120 and new.headers["etag"] != r.headers["etag"]
    tif.unlink()
    assert client.get(url).status_code == 404
    published = client.get(f"/api/tiles/pred/S/seg/{VOL}/p.tif/0/0/0.png")
    assert published.headers["cache-control"] == "max-age=86400"        # these never change

def test_runs_endpoint_empty_without_drive(client):
    assert client.get(f"/api/runs/S/seg/{VOL}").json() == {"runs": []}


def test_runs_endpoint_lists_scores_and_uncertain(tmp_path, v2_volume_store):
    c = TestClient(_drive_app(tmp_path, v2_volume_store))
    runs = c.get(f"/api/runs/S/seg/{VOL}").json()["runs"]
    assert len(runs) == 1
    r = runs[0]
    assert r["id"] == "0001-20270104-1530" and r["has_prediction"] is True
    assert r["heldout"]["f05"] == 0.45 and r["base_heldout"]["f05"] == 0.4 and r["val"]["f1"] == 0.6
    assert r["uncertain"][0]["x"] == 30


def test_mine_map_resolves_per_volume_and_stays_out_of_consensus():
    from pathlib import Path as _P

    from scrollkit.catalog import PredictionInfo
    from scrollkit.server.state import pick_prediction, published_only

    a = PredictionInfo("mine-0001", "a.tif", "volA", local=_P("a.tif"))
    b = PredictionInfo("mine-0001", "b.tif", "volB", local=_P("b.tif"))
    pub = PredictionInfo("x-july.tif", "s3/x.tif", "volA")
    preds = [pub, a, b]
    assert pick_prediction(preds, "mine-0001", "volB") is b
    assert pick_prediction(preds, "mine-0001", "volA") is a
    assert pick_prediction(preds, "x-july.tif", "volB") is pub      # published maps keep resolving by name
    assert pick_prediction(preds, "nope", "volA") is None
    assert published_only(preds) == [pub]


def _app_with_cleaned(tmp_path, v2_volume_store):
    import zarr as _z
    from zarr.storage import LocalStore as _LS
    bucket = tmp_path / "bucket"
    bucket.mkdir()
    tifffile.imwrite(bucket / "p.tif", np.zeros((600, 700), np.uint8), tile=(64, 64), compression="zlib")
    out = tmp_path / "vols" / "S" / "seg" / "Claude is my friend.zarr"
    g = _z.open_group(_LS(out), mode="w")
    for i, (h, w) in enumerate([(600, 700), (300, 350), (150, 175)]):
        g.create_array(str(i), shape=(33, h, w), dtype="uint8", chunks=(33, 256, 256), fill_value=255)
    g.attrs["scrollkit"] = {"white": True, "complete": True, "source": VOL, "voxel_um": 7.91}
    s = Settings(cache_dir=tmp_path / "cache", labels_dir=tmp_path / "labels", cache_limit_bytes=10**9,
                 bucket=str(bucket).replace("\\", "/"), volumes_dir=tmp_path / "vols")
    return TestClient(create_app(s, catalog=FakeCatalog(bucket), store_opener=lambda settings, path: v2_volume_store))


def test_cleaned_scan_is_listed_next_to_its_source(tmp_path, v2_volume_store):
    c = _app_with_cleaned(tmp_path, v2_volume_store)
    src, mine = c.get("/api/segments/S/seg").json()["volumes"]
    assert (src["name"], src["source"], src["comparable"]) == (VOL, None, [])
    assert (mine["name"], mine["source"], mine["voxel_um"]) == ("Claude is my friend", VOL, 7.91)
    assert mine["comparable"] == [VOL]                     # B blinks between the cleaned scan and the original
    assert c.get("/api/tiles/volume/S/seg/Claude is my friend/0/0/0.webp?layer=3").status_code == 200


def test_labels_and_pins_on_cleaned_scan_belong_to_the_source(tmp_path, v2_volume_store):
    c = _app_with_cleaned(tmp_path, v2_volume_store)
    body = {"cls": "ink", "points": [[200, 200]], "radius": 8, "layer": 16}
    assert c.post("/api/labels/S/seg/Claude is my friend/stroke", json=body).status_code == 200
    pin = {"stamps": [], "lines": [], "pins": [{"id": "a", "x": 5, "y": 6, "layer": 3, "note": ""}]}
    assert c.put("/api/annotations/S/seg/Claude is my friend", json=pin).status_code == 200
    assert c.get(f"/api/annotations/S/seg/{VOL}").json()["pins"][0]["x"] == 5
    assert [p.name for p in (tmp_path / "labels" / "S" / "seg").iterdir()] == [VOL]
