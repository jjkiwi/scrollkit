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
    assert client.get(ANN).json() == {"stamps": [], "lines": [], "pins": []}


def test_annotations_roundtrip_and_live_next_to_labels(client, tmp_path):
    assert client.put(ANN, json=DOC).status_code == 200
    assert client.get(ANN).json() == DOC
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
    assert client.get(ANN).json() == {"stamps": [], "lines": [], "pins": []}


def test_annotations_written_before_pins_existed_still_load(client, tmp_path):
    d = tmp_path / "labels" / "S" / "seg" / VOL
    d.mkdir(parents=True)
    (d / "annotations.json").write_text('{"stamps": [], "lines": []}', encoding="utf-8")
    assert client.get(ANN).json()["pins"] == []


def test_annotations_unknown_volume_404(client):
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
    assert client2.get("/api/segments/S/seg").json()["virtual_predictions"] == ["@agree", "@dispute"]
    assert client.get("/api/segments/S/seg").json()["virtual_predictions"] == []
