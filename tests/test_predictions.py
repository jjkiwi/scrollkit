import fsspec
import numpy as np
import pytest
import tifffile

from scrollkit.cache import get_cache
from scrollkit.catalog import PredictionInfo
from scrollkit.config import Settings
from scrollkit.predictions import PredictionOverlay, colorize
from scrollkit.volume import TILE


def _setup(tmp_path, arr, limit=10**9, name="p.tif"):
    data = tmp_path / "bucket"
    data.mkdir(exist_ok=True)
    tifffile.imwrite(data / name, arr, tile=(64, 64), compression="zlib")
    s = Settings(cache_dir=tmp_path / "cache", labels_dir=tmp_path / "labels",
                 cache_limit_bytes=limit, bucket=str(data).replace("\\", "/"))
    return s, PredictionInfo(name=name, path=name, volume_hint=None)


def _pattern(h, w):
    y, x = np.mgrid[0:h, 0:w]
    return ((y * 7 + x * 3) % 251).astype(np.uint8)


def test_same_shape_tile_matches_source(tmp_path):
    src = _pattern(600, 700)
    s, p = _setup(tmp_path, src)
    ov = PredictionOverlay.load(fsspec.filesystem("file"), s, p, (600, 700))
    np.testing.assert_array_equal(ov.tile(0, 1, 1), src[256:512, 256:512])


def test_half_resolution_prediction_is_scaled(tmp_path):
    src = _pattern(300, 350)
    s, p = _setup(tmp_path, src)
    ov = PredictionOverlay.load(fsspec.filesystem("file"), s, p, (600, 700))
    t = ov.tile(0, 1, 1)  # covers target rows/cols 256..511
    assert t[400 - 256, 500 - 256] == src[200, 250]


def test_lower_level_samples_pyramid(tmp_path):
    src = _pattern(600, 700)
    s, p = _setup(tmp_path, src)
    ov = PredictionOverlay.load(fsspec.filesystem("file"), s, p, (600, 700))
    t = ov.tile(1, 0, 0)
    assert t.shape == (TILE, TILE)
    # target level-1 pixel (10, 20) -> source 2x2 block mean at (20..21, 40..41)
    assert abs(int(t[10, 20]) - src[20:22, 40:42].mean()) <= 1


def test_edge_tile_padded_transparent(tmp_path):
    src = np.full((600, 700), 200, np.uint8)
    s, p = _setup(tmp_path, src)
    ov = PredictionOverlay.load(fsspec.filesystem("file"), s, p, (600, 700))
    t = ov.tile(0, 2, 2)
    assert t.shape == (TILE, TILE)
    assert (t[: 600 - 512, : 700 - 512] == 200).all()
    assert (t[600 - 512 :, :] == 0).all() and (t[:, 700 - 512 :] == 0).all()
    rgba = colorize(t, threshold=10)
    assert (rgba[600 - 512 :, :, 3] == 0).all()


def test_colorize_threshold():
    rgba = colorize(np.array([[5, 128, 250]], np.uint8), threshold=100)
    assert rgba.shape == (1, 3, 4)
    assert rgba[0, 0, 3] == 0
    assert tuple(rgba[0, 1]) == (255, 200, 0, 128)
    assert rgba[0, 2, 3] == 250


def test_overlay_counted_in_cache_and_evicted(tmp_path):
    src = _pattern(600, 700)
    s, p = _setup(tmp_path, src, limit=2_000_000)
    fs = fsspec.filesystem("file")
    PredictionOverlay.load(fs, s, p, (600, 700))
    cache = get_cache(s)
    used = cache.used_bytes()
    zdir = s.cache_dir / "predictions" / "p.tif.zarr"
    assert zdir.exists()
    on_disk = sum(f.stat().st_size for f in zdir.rglob("*") if f.is_file())
    assert used >= on_disk > 0  # converted pyramid is accounted for
    cache.put("filler", bytes(2_000_000 - 1000))  # forces eviction of the overlay
    assert not zdir.exists()
    # loading again rebuilds it
    ov = PredictionOverlay.load(fs, s, p, (600, 700))
    np.testing.assert_array_equal(ov.tile(0, 0, 0), src[:256, :256])


def test_prediction_larger_than_cache_raises(tmp_path):
    noise = np.random.default_rng(1).integers(0, 255, (600, 700), dtype=np.uint8)  # incompressible
    s, p = _setup(tmp_path, noise, limit=100_000)
    with pytest.raises(ValueError, match="cache"):
        PredictionOverlay.load(fsspec.filesystem("file"), s, p, (600, 700))


def test_viewing_overlay_keeps_it_cached(tmp_path, monkeypatch):
    import scrollkit.predictions as pr

    monkeypatch.setattr(pr, "TOUCH_INTERVAL_S", 0)
    src = _pattern(600, 700)
    s, p = _setup(tmp_path, src, limit=2_000_000)
    ov = PredictionOverlay.load(fsspec.filesystem("file"), s, p, (600, 700))
    cache = get_cache(s)
    room = cache.limit_bytes - cache.used_bytes()
    cache.put("chunk-a", bytes(room // 2))  # newer than the overlay
    ov.tile(0, 0, 0)  # viewing the overlay must make it recent again
    cache.put("chunk-b", bytes(room // 2 + 10))  # forces one eviction
    assert ov.dir.exists()
    assert cache.get("chunk-a") is None


def test_tile_while_rebuilding_does_not_crash(tmp_path):
    import threading

    src = _pattern(600, 700)
    s, p = _setup(tmp_path, src)
    ov = PredictionOverlay.load(fsspec.filesystem("file"), s, p, (600, 700))
    errors = []

    def view():
        try:
            for _ in range(20):
                ov.tile(0, 0, 0)
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    def evict():
        for _ in range(5):
            (ov.dir / "DONE").unlink(missing_ok=True)
            ov.tile(0, 1, 1)

    ts = [threading.Thread(target=view) for _ in range(4)] + [threading.Thread(target=evict)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert errors == []


def test_local_prediction_overlay_converts_without_fs(tmp_path):
    src = _pattern(600, 700)
    tif = tmp_path / "run" / "prediction.tif"
    tif.parent.mkdir()
    tifffile.imwrite(tif, src, tile=(64, 64), compression="zlib")
    s = Settings(cache_dir=tmp_path / "cache", labels_dir=tmp_path / "labels", cache_limit_bytes=10**9)
    p = PredictionInfo(name="mine-0001-20270104-1530", path=str(tif), volume_hint=None, local=tif)
    ov = PredictionOverlay.load(None, s, p, (600, 700))
    np.testing.assert_array_equal(ov.tile(0, 1, 1), src[256:512, 256:512])
    assert ov.dir.name != "mine-0001-20270104-1530.zarr"     # keyed by the file, not the shared run name
