import json

import numpy as np
import pytest

from scrollkit.labels import UNDO_DEPTH, LabelStore
from scrollkit.volume import TILE


@pytest.fixture
def store(tmp_path):
    return LabelStore(tmp_path, "PHerc0172", "seg", "vol", (600, 700))


def test_stroke_paints_ink_disc(store):
    store.apply_stroke("ink", [(100, 100)], 5)
    ink = store.ink_array()
    assert ink[100, 100] == 255
    assert ink[100, 104] == 255
    assert ink[100, 110] == 0
    assert store.notink_array()[100, 100] == 0


def test_stroke_connects_points(store):
    store.apply_stroke("ink", [(100, 100), (200, 100)], 3)
    assert (store.ink_array()[100, 100:201] == 255).all()


def test_notink_overrides_ink(store):
    store.apply_stroke("ink", [(50, 50)], 5)
    store.apply_stroke("notink", [(50, 50)], 5)
    assert store.ink_array()[50, 50] == 0
    assert store.notink_array()[50, 50] == 255


def test_erase_clears_both(store):
    store.apply_stroke("ink", [(50, 50)], 5)
    store.apply_stroke("notink", [(80, 80)], 5)
    store.apply_stroke("erase", [(50, 50), (80, 80)], 8)
    assert store.ink_array()[50, 50] == 0 and store.notink_array()[80, 80] == 0


def test_undo_restores_previous(store):
    store.apply_stroke("ink", [(50, 50)], 5)
    store.apply_stroke("notink", [(50, 50)], 5)
    bbox = store.undo()
    assert bbox is not None
    assert store.ink_array()[50, 50] == 255
    assert store.notink_array()[50, 50] == 0
    store.undo()
    assert store.ink_array()[50, 50] == 0
    assert store.undo() is None


def test_undo_stack_limit_50(store):
    assert UNDO_DEPTH == 50
    for i in range(60):
        store.apply_stroke("ink", [(10 + i * 5, 10)], 1)
    n = 0
    while store.undo() is not None:
        n += 1
    assert n == 50
    assert store.ink_array()[10, 10] == 255  # first strokes are beyond the undo horizon


def test_persists_after_reopen(tmp_path, store):
    store.apply_stroke("ink", [(300, 300)], 4)
    store.note_layer(16)
    again = LabelStore(tmp_path, "PHerc0172", "seg", "vol", (600, 700))
    assert again.ink_array()[300, 300] == 255
    meta = json.loads((tmp_path / "PHerc0172" / "seg" / "vol" / "meta.json").read_text())
    assert meta["shape"] == [600, 700]
    assert meta["layers_viewed"] == [16]


def test_reopen_with_other_shape_raises(tmp_path, store):
    with pytest.raises(ValueError):
        LabelStore(tmp_path, "PHerc0172", "seg", "vol", (601, 700))


def test_stroke_clipped_at_edges(store):
    r = store.apply_stroke("ink", [(-3, 5)], 10)
    assert store.ink_array()[5, 0] == 255
    assert r.bbox[0] >= 0 and r.bbox[1] == 0


def test_stroke_fully_outside_is_noop(store):
    r = store.apply_stroke("ink", [(-100, -100)], 5)
    assert r.bbox is None
    assert store.undo() is None


@pytest.mark.parametrize("kw", [dict(points=[]), dict(radius=0), dict(cls="paint")])
def test_invalid_stroke_raises(store, kw):
    args = dict(cls="ink", points=[(1, 1)], radius=2)
    args.update(kw)
    with pytest.raises(ValueError):
        store.apply_stroke(**args)


def test_bbox_returned(store):
    r = store.apply_stroke("ink", [(100, 50), (120, 60)], 5)
    assert r.bbox == (45, 95, 66, 126)  # y0, x0, y1 (exclusive), x1 (exclusive)
    assert isinstance(r.stroke_id, int)


def test_tile_rgba_colors(store):
    store.apply_stroke("ink", [(10, 10)], 3)
    store.apply_stroke("notink", [(300, 10)], 3)
    t = store.tile(0, 0, 0)
    assert t.shape == (TILE, TILE, 4)
    assert tuple(t[10, 10]) == (255, 0, 60, 160)
    assert tuple(t[100, 100]) == (0, 0, 0, 0)
    t2 = store.tile(0, 0, 1)
    assert tuple(t2[10, 300 - 256]) == (0, 120, 255, 120)


def test_tile_lower_level_keeps_thin_strokes(store):
    store.apply_stroke("ink", [(100, 100)], 1)
    t = store.tile(3, 0, 0)  # 8x downsample: max-pooling must keep it
    assert tuple(t[100 // 8, 100 // 8]) == (255, 0, 60, 160)


def test_tile_outside_is_transparent(store):
    assert not store.tile(0, 5, 5).any()


def test_huge_stroke_is_rejected_without_allocating(tmp_path):
    big = LabelStore(tmp_path, "S", "seg", "vol", (41600, 79600))
    with pytest.raises(ValueError, match="zoom in"):
        big.apply_stroke("ink", [(1000, 1000), (79000, 41000)], 600)
    assert big.undo() is None
