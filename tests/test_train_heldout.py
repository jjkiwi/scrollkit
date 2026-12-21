import numpy as np
import pytest

from scrollkit.train.heldout import pick_level, resample_depth, scores


def test_resample_depth_109_to_33_keeps_middle_peak():
    z = np.arange(109, dtype=np.float32)
    stack = np.exp(-((z - 54) ** 2) / 20)[:, None, None] * np.ones((1, 3, 4), np.float32) * 200
    out = resample_depth(stack.astype(np.uint8), 2.399, 7.91, 33)
    assert out.shape == (33, 3, 4) and out.dtype == np.uint8
    assert int(np.argmax(out[:, 1, 1])) == 16


def test_resample_depth_spacing():
    stack = np.repeat(np.arange(109, dtype=np.uint8)[:, None, None], 2, 1)
    out = resample_depth(stack, 2.399, 7.91, 33)
    step = 7.91 / 2.399
    assert out[17, 0, 0] == pytest.approx(54 + step, abs=1)
    assert out[0, 0, 0] == pytest.approx(54 - 16 * step, abs=1)


def test_resample_depth_refuses_too_thin():
    with pytest.raises(ValueError):
        resample_depth(np.zeros((20, 2, 2), np.uint8), 2.399, 7.91, 33)


def test_pick_level():
    assert pick_level([2.4, 4.8, 9.6, 19.2]) == 2
    assert pick_level([7.91, 15.82]) == 0


def test_scores_perfect_and_constant():
    ink = np.zeros((50, 50), np.uint8)
    ink[10:20, :] = 255
    sup = np.full_like(ink, 255)
    s = scores(ink.copy(), ink, sup)
    assert s["f05"] == pytest.approx(1.0) and s["prauc"] == pytest.approx(1.0)
    c = scores(np.full_like(ink, 100), ink, sup)
    assert c["prauc"] == pytest.approx((ink > 0).mean(), abs=0.01)
    assert c["f05"] == 0.0


def test_scores_ignore_unsupervised_pixels():
    ink = np.zeros((40, 40), np.uint8)
    ink[:10] = 255
    sup = np.zeros_like(ink)
    sup[:20] = 255
    pred = ink.copy()
    pred[30:] = 255                       # wrong, but outside supervision
    assert scores(pred, ink, sup)["f05"] == pytest.approx(1.0)


def test_load_heldout_reads_strips_only_where_supervised(tmp_path):
    import zarr
    from zarr.storage import LocalStore

    from scrollkit.train import heldout as H

    h, w = 1300, 900
    vol = zarr.open_group(LocalStore(tmp_path / "vol"), mode="w")
    vol.attrs["multiscales"] = [{"datasets": [{"coordinateTransformations": [{"scale": [2.399, s, s]}]} for s in (2.399, 4.798, 9.596)]}]
    data = (np.arange(109, dtype=np.uint8)[:, None, None] * np.ones((1, h, w), np.uint8))
    for lvl in ("0", "1"):
        vol.create_array(lvl, shape=(109, 4, 4), dtype="uint8")
    vol.create_array("2", data=data, chunks=(109, 128, 128))
    sup = np.zeros((h, w), np.uint8)
    sup[100:200, 50:150] = 255
    sup[1100:1200, 700:800] = 255
    ink = np.zeros_like(sup)
    ink[120:130, 60:140] = 255
    labels = {}
    for name, arr in (("supervision.zarr", sup), ("inklabels.zarr", ink)):
        g = zarr.open_group(LocalStore(tmp_path / name), mode="w")
        g.create_array("2", data=arr, chunks=(256, 256))
        labels[name] = g
    reads = []

    def opener(path):
        if path == H.HELDOUT["volume"]:
            return vol
        return labels[path.rsplit("/", 1)[1]]

    d = H.load_heldout(tmp_path / "cache", _open=opener, _on_read=reads.append)
    assert d.stack.shape == (33, 1100, 750) and d.ink.shape == d.supervised.shape == (1100, 750)
    assert d.stack[16, 50, 50] == 54                          # middle layer value
    assert d.stack[:, :, 200:600].max() == 0                  # columns without supervision were not read
    assert len(reads) < 1100 // H.STRIP + 2
    assert (tmp_path / "cache" / "heldout-PHerc1667-w028.npz").is_file()
    again = H.load_heldout(tmp_path / "cache", _open=lambda p: 1 / 0)   # served from the cache
    np.testing.assert_array_equal(again.stack, d.stack)
