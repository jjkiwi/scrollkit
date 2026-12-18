import numpy as np
import pytest

from scrollkit.textlines import (LineModel, background_threshold, band_masks, find_lines, from_json,
                                 line_period, to_json)

PERIOD = 73


def synth(h=900, w=1000, n=6, slope=0.02, y0=120, border=0, seed=0):
    rng = np.random.default_rng(seed)
    img = np.clip(rng.normal(40, 12, (h, w)), 0, 255)
    yy, xx = np.mgrid[0:h, 0:w]
    truth = []
    for k in range(n):
        f = lambda x, k=k: y0 + k * PERIOD + slope * x
        truth.append(f)
        for cx in range(8, w - 8, 14):
            cy = f(cx) + rng.normal(0, 2)
            img[(yy - cy) ** 2 + (xx - cx) ** 2 <= 36] = 200
    img = img.astype(np.uint8)
    valid = np.ones_like(img, bool)
    if border:
        big = np.zeros((h + 2 * border, w + 2 * border), np.uint8)
        big[border:-border, border:-border] = img
        img, valid = big, big > 0
        valid[border:-border, border:-border] = True
        truth = [lambda x, f=f: f(x - border) + border for f in truth]
    return img, valid, truth


def test_period_of_synthetic_lines():
    img, valid, _ = synth()
    assert abs(line_period(img, valid) - PERIOD) <= 3


def test_lines_are_continuous_across_strips():
    img, valid, truth = synth()
    m = find_lines(img, valid, scale=1, voxel_um=7.91 * 8)
    assert len(m.lines) == 6
    for line, f in zip(sorted(m.lines, key=lambda l: l[0][1]), truth):
        xs = [p[0] for p in line]
        assert max(xs) - min(xs) >= 0.9 * 1000 - 2 * PERIOD
        assert max(abs(y - f(x)) for x, y in line) < 5


def test_zero_margin_ignored():
    img, valid, truth = synth(border=200)
    assert abs(line_period(img, valid) - PERIOD) <= 3
    m = find_lines(img, valid, scale=1, voxel_um=7.91 * 8)
    assert len(m.lines) == 6
    for line in m.lines:
        assert all(200 <= y <= img.shape[0] - 200 for _, y in line)


def test_interline_excludes_bands():
    img, valid, truth = synth()
    m = find_lines(img, valid, scale=1, voxel_um=7.91 * 8)
    band, inter = band_masks(m, img.shape, 1)
    assert not (band & inter).any()
    for f in truth:
        assert band[int(round(f(500))), 500]
    assert inter.sum() > 0.2 * img.size


def test_background_threshold_tracks_local_noise():
    rng = np.random.default_rng(1)
    img = np.zeros((600, 600), np.uint8)
    img[:, :300] = np.clip(rng.normal(40, 5, (600, 300)), 0, 255)
    img[:, 300:] = np.clip(rng.normal(90, 5, (600, 300)), 0, 255)
    inter = np.ones_like(img, bool)
    inter[:, 280:320] = False
    inter[:150, :150] = False
    t = background_threshold(img, inter, q=0.98, cell=100)
    assert t[300, 50] < t[300, 550]
    assert 40 < t[300, 50] < 70 and 90 < t[300, 550] < 120
    empty = background_threshold(img, np.zeros_like(inter), cell=100)
    assert (empty == 255).all()


def test_json_roundtrip():
    m = LineModel(period=584.0, half=175.2, lines=[[(0.0, 10.0), (100.0, 12.5)]], scale=8)
    assert from_json(to_json(m)) == m


def _slopes(line):
    return [abs((y1 - y0) / (x1 - x0)) for (x0, y0), (x1, y1) in zip(line, line[1:])]


def test_lines_stay_nearly_horizontal_in_noise():
    rng = np.random.default_rng(3)
    img, valid, _ = synth(seed=3)
    noise = rng.random(img.shape) < 0.01
    img = img.copy()
    img[noise] = 200
    m = find_lines(img, valid, scale=1, voxel_um=7.91 * 8)
    assert all(s <= 0.2 for line in m.lines for s in _slopes(line))


def test_gap_in_a_line_is_bridged():
    img, valid, truth = synth(n=3)
    img[:, 400:660] = 40   # no ink over a 260 px stretch (~3.6 periods)
    m = find_lines(img, valid, scale=1, voxel_um=7.91 * 8)
    assert len(m.lines) == 3


def test_background_threshold_is_smooth_between_cells():
    """Review minor #7: no rectangular steps where neighbouring cells have different backgrounds."""
    from scrollkit.textlines import background_threshold
    img = np.tile(np.linspace(0, 200, 600).astype(np.uint8), (300, 1))
    inter = np.ones_like(img, bool)
    t = background_threshold(img, inter, q=0.5, cell=100)
    steps = np.abs(np.diff(t[150], axis=0))
    assert steps.max() < 5 and len(np.unique(t[150])) > 50


def test_match_level_averages_like_the_analysed_level():
    """Review minor #7: zoomed-in tiles are compared after averaging to the analysed resolution."""
    from scrollkit.textlines import match_level
    tile = np.zeros((32, 32), np.uint8)
    tile[16, 16] = 160
    assert match_level(tile, 1) is tile
    out = match_level(tile, 4)
    assert out[16, 16] == 10 and out.max() == 10
