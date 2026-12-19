import numpy as np
import pytest

from scrollkit.volume import TILE, SurfaceVolume, render_tile


def test_levels_from_fixture(v2_volume_store):
    v = SurfaceVolume.open(v2_volume_store)
    assert v.levels == [(33, 600, 700), (33, 300, 350), (33, 150, 175)]
    assert v.depth == 33


def test_missing_chunk_renders_zero(v2_volume_store, tmp_path):
    assert not (tmp_path / "v2.zarr" / "0" / "0.0.0").exists()
    v = SurfaceVolume.open(v2_volume_store)
    t = render_tile(v, 0, 0, 0, layer=16, mode="single", radius=0, lo=0, hi=255)
    assert t.shape == (TILE, TILE)
    assert (t[:128, :128] == 0).all()


def test_edge_tile_is_padded(v2_volume_store, source):
    v = SurfaceVolume.open(v2_volume_store)
    t = render_tile(v, 0, 2, 2, layer=5, mode="single", radius=0, lo=0, hi=255)
    assert t.shape == (TILE, TILE)
    # rows 512..599, cols 512..699 exist; the rest is outside the image
    np.testing.assert_array_equal(t[: 600 - 512, : 700 - 512], source[5, 512:600, 512:700])
    assert (t[600 - 512 :, :] == 0).all()
    assert (t[:, 700 - 512 :] == 0).all()


def test_max_mode(v2_volume_store):
    v = SurfaceVolume.open(v2_volume_store)
    # pixel (210, 310) lies in tile (0, 1) at local (210, 54)
    m = render_tile(v, 0, 0, 1, layer=12, mode="max", radius=2, lo=0, hi=255)
    s = render_tile(v, 0, 0, 1, layer=12, mode="single", radius=0, lo=0, hi=255)
    assert m[210, 54] == 255
    assert s[210, 54] == 50


def test_mean_mode(v2_volume_store, source):
    v = SurfaceVolume.open(v2_volume_store)
    t = render_tile(v, 0, 1, 1, layer=1, mode="mean", radius=1, lo=0, hi=255)
    expected = np.round(source[0:3, 256:512, 256:512].mean(axis=0)).astype(np.uint8)
    np.testing.assert_array_equal(t, expected)


def test_layer_window_clipped_at_bounds(v2_volume_store, source):
    v = SurfaceVolume.open(v2_volume_store)
    t = render_tile(v, 0, 1, 1, layer=0, mode="max", radius=3, lo=0, hi=255)
    np.testing.assert_array_equal(t, source[0:4, 256:512, 256:512].max(axis=0))


def test_contrast_window(v2_volume_store):
    v = SurfaceVolume.open(v2_volume_store)
    t = render_tile(v, 0, 0, 1, layer=5, mode="single", radius=0, lo=40, hi=60)
    # region 200:260, 300:360 is 50 -> mid grey
    assert t[220, 60] in (127, 128)


def test_contrast_endpoints():
    from scrollkit.volume import apply_window

    out = apply_window(np.array([100, 150, 200, 0, 255], np.uint8), 100, 200)
    assert list(out[[0, 2, 3, 4]]) == [0, 255, 0, 255]
    assert out[1] in (127, 128)


def test_v3_sharded_reads(v3_volume_store, source):
    v = SurfaceVolume.open(v3_volume_store)
    assert v.depth == 16
    t = render_tile(v, 1, 0, 0, layer=3, mode="single", radius=0, lo=0, hi=255)
    np.testing.assert_array_equal(t[:256, :256], source[3, ::2, ::2][:256, :256])


@pytest.mark.parametrize(
    "kw",
    [dict(level=5), dict(layer=33), dict(layer=-1), dict(lo=10, hi=10)],
)
def test_invalid_input_raises(v2_volume_store, kw):
    v = SurfaceVolume.open(v2_volume_store)
    args = dict(level=0, ty=0, tx=0, layer=1, mode="single", radius=0, lo=0, hi=255)
    args.update(kw)
    with pytest.raises(ValueError):
        render_tile(v, **args)


def _vol_from(tmp_path, name, arr):
    import zarr
    from zarr.storage import LocalStore
    g = zarr.open_group(LocalStore(tmp_path / name), mode="w", zarr_format=2)
    cur = arr
    for lvl in range(3):
        a = g.create_array(str(lvl), shape=cur.shape, dtype="uint8", chunks=(arr.shape[0], 128, 128), fill_value=0)
        a[:] = cur
        cur = cur[:, ::2, ::2]
    return SurfaceVolume.open(LocalStore(tmp_path / name, read_only=True))


def test_diff_of_identical_scans_is_flat_128(tmp_path, source):
    from scrollkit.volume import diff_tile, layer_stats
    a = _vol_from(tmp_path, "a.zarr", source)
    st = layer_stats(a, 5)
    t = diff_tile(a, a, 0, 1, 1, 5, st, st)
    inside = t > 0
    assert inside.any() and (t[inside] == 128).all()


def test_diff_uses_global_stats_not_per_tile(tmp_path):
    from scrollkit.volume import diff_tile, layer_stats
    yy, xx = np.mgrid[0:512, 0:512]
    ramp = (40 + xx / 8).astype(np.uint8)
    a_arr = np.stack([ramp] * 3)
    b_arr = np.stack([np.clip(ramp.astype(int) * 2, 1, 255).astype(np.uint8)] * 3)  # same pattern, other gain
    a, b = _vol_from(tmp_path, "a.zarr", a_arr), _vol_from(tmp_path, "b.zarr", b_arr)
    sa, sb = layer_stats(a, 1), layer_stats(b, 1)
    left, right = diff_tile(a, b, 0, 0, 0, 1, sa, sb), diff_tile(a, b, 0, 0, 1, 1, sa, sb)
    # after normalisation the two scans agree, so the difference is flat and continuous across the border
    assert abs(int(left[100, 255]) - int(right[100, 0])) <= 2
    assert np.abs(left.astype(int) - 128).max() <= 6


def test_diff_outside_segment_is_black(tmp_path, source):
    from scrollkit.volume import diff_tile, layer_stats
    a = _vol_from(tmp_path, "a.zarr", source)
    t = diff_tile(a, a, 0, 0, 0, 5, layer_stats(a, 5), layer_stats(a, 5))
    assert (t[:128, :128] == 0).all()   # the fixture leaves this corner unwritten


def test_probe_layers_means_a_patch_and_skips_zeros(tmp_path):
    from scrollkit.volume import probe_layers
    arr = np.zeros((4, 256, 256), np.uint8)
    for z in range(4):
        arr[z, 100:110, 100:110] = 10 * (z + 1)
    arr[2, 100:110, 100:110] = 0          # no data on layer 2 here
    vol = _vol_from(tmp_path, "p.zarr", arr)
    assert probe_layers(vol, 104, 104, r=2) == [10.0, 20.0, None, 40.0]
