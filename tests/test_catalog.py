import io
import json

import fsspec
import numpy as np
import pytest
import tifffile

from scrollkit.catalog import Catalog, load_tifxyz
from scrollkit.config import Settings

SEG = "20250917143559-w062_20250917143559205_flatboi"
V1 = "7.91um-53keV-volume-20241024131838"
V2 = "7.91um-53keV-volume-20261206143101"


def _pred(vol, model):
    return f"PHerc0172-20250917143559-{vol}-{model}-tile64-stride16"


@pytest.fixture
def fs(tmp_path):
    fs = fsspec.filesystem("memory")
    fs.store.clear()
    fs.pseudo_dirs.clear()
    root = f"/bucket/PHerc0172/segments/{SEG}"
    for v in (V1, V2):
        fs.pipe(f"{root}/surface-volumes/{v}.zarr/.zgroup", b"{}")
        for m in ("20250713185324-timesformer_a", "20251222202946-timesformer_b"):
            fs.pipe(f"{root}/ink-detection/{_pred(v, m)}.tif", b"x")
            fs.pipe(f"{root}/ink-detection/downsampled/{_pred(v, m)}-ds8.jpg", b"x")
    for mesh in ("a.tifxyz", "b.tifxyz", "c.tifxyz"):
        fs.pipe(f"{root}/mesh/{mesh}/meta.json", b"{}")
    for d in ("_apps", "metadata", "PHerc1667"):
        fs.pipe(f"/bucket/{d}/x", b"x")
    return fs


def settings(tmp_path):
    return Settings(cache_dir=tmp_path / "c", labels_dir=tmp_path / "l", bucket="bucket")


def test_describe_segment(fs, tmp_path):
    info = Catalog(settings(tmp_path), fs=fs).describe("PHerc0172", SEG)
    assert sorted(v.name for v in info.volumes) == [V1, V2]
    assert len(info.predictions) == 4
    assert all(p.name.endswith(".tif") for p in info.predictions)
    hints = {p.name: p.volume_hint for p in info.predictions}
    assert hints[_pred(V1, "20250713185324-timesformer_a") + ".tif"] == V1
    assert len(info.meshes) == 3


def test_volume_hint_prefers_longest_match(fs, tmp_path):
    root = f"/bucket/PHerc0172/segments/{SEG}"
    fs.pipe(f"{root}/surface-volumes/{V1}-t2.zarr/.zgroup", b"{}")
    fs.pipe(f"{root}/ink-detection/{_pred(V1 + '-t2', 'm')}.tif", b"x")
    info = Catalog(settings(tmp_path), fs=fs).describe("PHerc0172", SEG)
    hints = {p.name: p.volume_hint for p in info.predictions}
    assert hints[_pred(V1 + "-t2", "m") + ".tif"] == V1 + "-t2"


def test_list_scrolls_skips_internal(fs, tmp_path):
    scrolls = Catalog(settings(tmp_path), fs=fs).list_scrolls()
    assert scrolls == ["PHerc0172", "PHerc1667"]


def test_list_segments(fs, tmp_path):
    assert Catalog(settings(tmp_path), fs=fs).list_segments("PHerc0172") == [SEG]


def _tif(a):
    b = io.BytesIO()
    tifffile.imwrite(b, a)
    return b.getvalue()


def test_load_tifxyz(fs):
    p = "/bucket/mesh/a.tifxyz"
    for c in "xyz":
        fs.pipe(f"{p}/{c}.tif", _tif(np.ones((4, 5), np.float32)))
    fs.pipe(f"{p}/meta.json", json.dumps({"format": "tifxyz", "scale": [0.05, 0.05]}).encode())
    t = load_tifxyz(fs, p)
    assert t.x.shape == t.y.shape == t.z.shape == (4, 5)
    assert t.meta["format"] == "tifxyz"


def test_list_scroll_volumes_skips_vcd3d_variants(fs, tmp_path):
    for v in ("20241024131838-7.910um-53keV-masked", "20241024131838-7.910um-53keV-masked-fast-q1-c64-v0.3.2.vcd3d"):
        fs.pipe(f"/bucket/PHerc0172/volumes/{v}.zarr/.zgroup", b"{}")
    vols = Catalog(settings(tmp_path), fs=fs).list_volumes("PHerc0172")
    assert [(v.name, v.path) for v in vols] == [
        ("20241024131838-7.910um-53keV-masked", "PHerc0172/volumes/20241024131838-7.910um-53keV-masked.zarr")]
