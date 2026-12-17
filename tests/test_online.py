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
