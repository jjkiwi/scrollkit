import numpy as np
import pytest
import zarr
from zarr.storage import LocalStore

SHAPE = (33, 600, 700)


def make_source():
    rng = np.random.default_rng(0)
    a = rng.integers(20, 120, size=SHAPE, dtype=np.uint8)
    a[:, 0:128, 0:128] = 0  # never written -> missing chunk (sparse segment)
    a[:, 200:260, 300:360] = 50
    a[10, 210, 310] = 255  # bright voxel only on layer 10
    return a


def _write_pyramid(root, src, zarr_format, chunks, shards=None, levels=3):
    g = zarr.open_group(LocalStore(root), mode="w", zarr_format=zarr_format)
    cur = src
    for lvl in range(levels):
        kw = dict(name=str(lvl), shape=cur.shape, dtype="uint8", chunks=chunks, fill_value=0)
        if zarr_format == 2:
            kw["compressors"] = None
        if shards is not None:
            kw["shards"] = shards
        arr = g.create_array(**kw)
        arr[:] = cur
        cur = cur[:, ::2, ::2]
    return root


@pytest.fixture
def source():
    return make_source()


@pytest.fixture
def v2_volume_store(tmp_path, source):
    _write_pyramid(tmp_path / "v2.zarr", source, 2, (33, 128, 128))
    return LocalStore(tmp_path / "v2.zarr", read_only=True)


@pytest.fixture
def v3_volume_store(tmp_path, source):
    _write_pyramid(tmp_path / "v3.zarr", source[:16], 3, (16, 64, 64), shards=(16, 256, 256))
    return LocalStore(tmp_path / "v3.zarr", read_only=True)
