import numpy as np
import zarr
from zarr.storage import LocalStore

from scrollkit.fibers import MARGIN, axes_gain, filter_image, learned_gain
from scrollkit.volume import TILE, SurfaceVolume, render_tile


def grid_and_stroke(h=768, w=768):
    yy, xx = np.mgrid[0:h, 0:w]
    grid = 30 * np.sin(2 * np.pi * yy / 9) + 30 * np.sin(2 * np.pi * xx / 13)
    stroke = (np.abs((yy - h / 2) - (xx - w / 2)) < 6) * 80.0          # 45° stroke
    return np.clip(120 + grid + stroke, 0, 255).astype(np.uint8), grid, stroke > 0


def test_axes_filter_removes_grid_keeps_diagonal():
    img, grid, on = grid_and_stroke()
    out = filter_image(img, axes_gain(img.shape, 100)).astype(float)
    off = ~np.isclose(grid, 0) & ~on
    before = img[~on].astype(float).std()
    after = out[~on].std()
    assert after <= 0.2 * before                       # grid energy down >= 80 %
    contrast_before = img[on].mean() - img[~on].mean()
    contrast_after = out[on].mean() - out[~on].mean()
    assert contrast_after >= 0.75 * contrast_before    # stroke contrast down <= 25 %


def test_fiber_zero_is_identity():
    img, _, _ = grid_and_stroke(64, 64)
    np.testing.assert_array_equal(filter_image(img, axes_gain(img.shape, 0)), img)


def test_learned_gain_suppresses_background_band():
    tile = np.ones((8, 8)) * 10.0
    bg = np.zeros((8, 8))
    bg[0, 3] = 10.0     # background has all its power at one frequency
    g = learned_gain(tile, bg, 100, floor=0.15)
    assert g[0, 3] == 0.15 and g[4, 4] == 1.0


def _volume(tmp_path, img):
    g = zarr.open_group(LocalStore(tmp_path / "v.zarr"), mode="w", zarr_format=2)
    a = g.create_array("0", shape=(3,) + img.shape, dtype="uint8", chunks=(3, 128, 128), fill_value=0)
    a[:] = np.stack([img] * 3)
    return SurfaceVolume.open(LocalStore(tmp_path / "v.zarr", read_only=True))


def test_no_seams_between_tiles(tmp_path):
    img, _, _ = grid_and_stroke(768, 1024)
    vol = _volume(tmp_path, img)
    left = render_tile(vol, 0, 1, 1, layer=1, fiber=80)
    right = render_tile(vol, 0, 1, 2, layer=1, fiber=80)
    joined = np.concatenate([left, right], axis=1).astype(int)
    big = filter_image(img[TILE - MARGIN : 2 * TILE + MARGIN, TILE - MARGIN : 3 * TILE + MARGIN],
                       axes_gain((TILE + 2 * MARGIN, 2 * TILE + 2 * MARGIN), 80))
    ref = big[MARGIN:-MARGIN, MARGIN:-MARGIN].astype(int)
    assert np.percentile(np.abs(joined - ref), 99) <= 2
