"""Tests against the real public bucket. Run with: pytest -m online"""
import pytest

from scrollkit.catalog import Catalog
from scrollkit.config import Settings

pytestmark = pytest.mark.online

DEMO_SCROLL = "PHerc0172"
DEMO_SEG = "20250917143559-w062_20250917143559205_flatboi"
DEMO_VOL = "7.91um-53keV-volume-20241024131838"
CHECK_SCROLL = "PHerc1667"
CHECK_SEG = "20240304141531-w013_20240304141531_flatboi"
CHECK_VOL = "2.399um-0.22m-78keV-volume-20251217075048"
CHECK_LABELS = f"{CHECK_SCROLL}/segments/{CHECK_SEG}/ink-labels/2.399um-volume-20251217075048/20260918"


@pytest.fixture(scope="module")
def settings(tmp_path_factory):
    d = tmp_path_factory.mktemp("online")
    return Settings(cache_dir=d / "cache", labels_dir=d / "labels", cache_limit_bytes=2 * 1024**3)


def test_online_catalog_demo_segment(settings):
    info = Catalog(settings).describe(DEMO_SCROLL, DEMO_SEG)
    assert DEMO_VOL in [v.name for v in info.volumes]
    assert any(p.volume_hint == DEMO_VOL for p in info.predictions)


def test_online_demo_tile(settings):
    from scrollkit.cache import get_cache, open_remote_store
    from scrollkit.volume import SurfaceVolume, render_tile

    path = f"{DEMO_SCROLL}/segments/{DEMO_SEG}/surface-volumes/{DEMO_VOL}.zarr"
    v = SurfaceVolume.open(open_remote_store(settings, path))
    lvl = 3
    _, h, w = v.levels[lvl]
    ty, tx = h // 2 // 256, w // 2 // 256
    t = render_tile(v, lvl, ty, tx, layer=v.depth // 2)
    assert t.any()
    used = get_cache(settings).used_bytes()
    render_tile(v, lvl, ty, tx, layer=v.depth // 2)
    assert get_cache(settings).used_bytes() == used


def test_online_demo_prediction_aligned(settings):
    from scrollkit.cache import open_remote_store
    from scrollkit.predictions import PredictionOverlay
    from scrollkit.volume import SurfaceVolume

    cat = Catalog(settings)
    info = cat.describe(DEMO_SCROLL, DEMO_SEG)
    pred = next(p for p in info.predictions if p.volume_hint == DEMO_VOL)
    vol = SurfaceVolume.open(
        open_remote_store(settings, f"{DEMO_SCROLL}/segments/{DEMO_SEG}/surface-volumes/{DEMO_VOL}.zarr")
    )
    ov = PredictionOverlay.load(cat.fs, settings, pred, vol.levels[0][1:])
    lvl = 4
    _, h, w = vol.levels[lvl]
    assert any(ov.tile(lvl, ty, tx).any() for ty in range(h // 256 + 1) for tx in range(w // 256 + 1))
