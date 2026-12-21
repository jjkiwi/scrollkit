import numpy as np
import pytest

from scrollkit.train.patches import PatchIndex, layer_window, normalize, targets


def test_layer_window():
    assert layer_window(33) == (3, 29)
    assert layer_window(65) == (19, 45)
    assert layer_window(26) == (0, 26)
    with pytest.raises(ValueError):
        layer_window(20)


def test_normalize_uint16_and_clip():
    assert normalize(np.array([51200], np.uint16))[0] == pytest.approx(200 / 255)
    assert normalize(np.array([250], np.uint8))[0] == pytest.approx(200 / 255)
    assert normalize(np.array([100], np.uint8))[0] == pytest.approx(100 / 255)
    assert normalize(np.array([1], np.uint8)).dtype == np.float32


def test_targets_masking():
    ink = np.zeros((64, 64), np.uint8)
    notink = np.zeros((64, 64), np.uint8)
    ink[0:8, 0:16] = 1          # cell (0,0): half labelled, all ink
    notink[16:20, 0:16] = 1     # cell (1,0): 25 % labelled -> ignored
    ink[32:48, 32:40] = 1       # cell (2,2): half ink + half not-ink -> fully labelled, fraction 0.5
    notink[32:48, 40:48] = 1
    t, w = targets(ink, notink)
    assert t.shape == w.shape == (4, 4)
    assert w[0, 0] == 1 and t[0, 0] == 1
    assert w[1, 0] == 0
    assert w[2, 2] == 1 and t[2, 2] == pytest.approx(0.5)
    assert w[3, 3] == 0


def _two_strokes():
    ink = np.zeros((600, 800), np.uint8)
    notink = np.zeros_like(ink)
    ink[100:140, 50:300] = 1
    notink[400:440, 450:750] = 1
    return ink, notink


def test_val_split_by_component():
    ink, notink = _two_strokes()
    valid = np.ones_like(ink)
    idx = PatchIndex.build(ink, notink, valid, val_fraction=0.4, seed=1)
    assert len(idx.train) and len(idx.val)
    lab = (ink | notink).astype(bool)

    def covered(pts):
        m = np.zeros_like(lab)
        for y, x in pts:
            m[y:y + 64, x:x + 64] = True
        return m & lab

    tr, va = covered(idx.train), covered(idx.val)
    assert not (tr & va).any()                       # no labelled pixel seen by both sets
    assert idx.classes == {"ink": int(ink.sum()), "notink": int(notink.sum())}


def test_single_stroke_keeps_everything_in_train():
    ink = np.zeros((300, 300), np.uint8)
    ink[100:140, 50:250] = 1
    idx = PatchIndex.build(ink, np.zeros_like(ink), np.ones_like(ink), val_fraction=0.5)
    assert len(idx.train) and len(idx.val) == 0


def test_patches_stay_inside_image_and_valid():
    ink, notink = _two_strokes()
    valid = np.ones_like(ink)
    valid[:, 400:] = 0                                 # right half has no scan
    idx = PatchIndex.build(ink, notink, valid)
    for y, x in np.concatenate([idx.train, idx.val]) if len(idx.val) else idx.train:
        assert 0 <= y <= 600 - 64 and 0 <= x <= 800 - 64
        assert valid[y:y + 64, x:x + 64].any()
