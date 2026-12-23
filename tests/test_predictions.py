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


class _HookedLevel:
    """A pyramid level that runs `before_read` once, right before the pixels are read."""

    def __init__(self, arr, before_read):
        self.arr, self.shape, self._hook = arr, arr.shape, before_read

    def __getitem__(self, idx):
        hook, self._hook = self._hook, None
        if hook:
            hook()
        return self.arr[idx]


def test_rebuild_waits_for_a_tile_that_is_being_read(tmp_path, monkeypatch):
    """The map must not be deleted and rewritten under a reader: Windows refuses it (PermissionError)."""
    import threading

    import scrollkit.predictions as pr

    src = _pattern(600, 700)
    s, p = _setup(tmp_path, src)
    ov = PredictionOverlay.load(fsspec.filesystem("file"), s, p, (600, 700))
    reading, rebuilding, errors, out = threading.Event(), threading.Event(), [], {}
    order = []
    real_convert = pr._convert

    def convert(*a):
        order.append("rebuild")
        rebuilding.set()
        return real_convert(*a)

    monkeypatch.setattr(pr, "_convert", convert)

    def hold():   # one chunk open, as in the middle of a read, while the other thread wants to rebuild
        with open(ov.dir / "0" / "c" / "0" / "0", "rb"):
            reading.set()
            rebuilding.wait(1)   # a correct rebuild cannot start before this read ends
        order.append("read done")

    ov._levels = [_HookedLevel(ov._levels[0], hold), *ov._levels[1:]]

    def run(name, fn):
        try:
            out[name] = fn()
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    a = threading.Thread(target=run, args=("a", lambda: ov.tile(0, 0, 0)))
    a.start()
    assert reading.wait(30)
    (ov.dir / "DONE").unlink()
    b = threading.Thread(target=run, args=("b", lambda: ov.tile(0, 1, 1)))
    b.start()
    a.join()
    b.join()
    assert errors == []
    assert order[0] == "read done"
    np.testing.assert_array_equal(out["a"], src[:256, :256])
    np.testing.assert_array_equal(out["b"], src[256:512, 256:512])


def test_tile_evicted_while_being_read_is_never_blank(tmp_path):
    """Eviction between the check and the read left missing chunks, which zarr reads as zeros."""
    src = _pattern(600, 700)
    s, p = _setup(tmp_path, src, limit=2_000_000)
    ov = PredictionOverlay.load(fsspec.filesystem("file"), s, p, (600, 700))
    evict = lambda: get_cache(s).put("filler", bytes(2_000_000 - 1000))  # noqa: E731
    ov._levels = [_HookedLevel(ov._levels[0], evict), *ov._levels[1:]]
    np.testing.assert_array_equal(ov.tile(0, 0, 0), src[:256, :256])


def test_eviction_removes_the_done_marker_first(tmp_path, monkeypatch):
    """A half-deleted map must never look complete."""
    import scrollkit.cache as ca

    s, p = _setup(tmp_path, _pattern(600, 700), limit=2_000_000)
    ov = PredictionOverlay.load(fsspec.filesystem("file"), s, p, (600, 700))
    seen = []
    monkeypatch.setattr(ca.shutil, "rmtree", lambda d, **k: seen.append((ov.dir / "DONE").exists()))
    get_cache(s).put("filler", bytes(2_000_000 - 1000))
    assert seen == [False]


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
