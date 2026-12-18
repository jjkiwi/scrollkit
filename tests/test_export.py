import numpy as np
import pytest
import zarr
from PIL import Image
from zarr.storage import LocalStore

from scrollkit.export import export_official, export_png, res_tag, voxel_um
from scrollkit.labels import LabelStore


def test_res_tag():
    assert res_tag("2.399um-0.22m-78keV-volume-20251217075048") == "2.399um-volume-20251217075048"
    assert res_tag("7.91um-53keV-volume-20241024131838") == "7.91um-volume-20241024131838"
    assert res_tag("1.129um-0.22m-59keV-volume-20260323082859-L1-t2") == "1.129um-volume-20260323082859"
    assert voxel_um("7.91um-53keV-volume-20241024131838") == pytest.approx(7.91)


def test_res_tag_unparseable_raises():
    with pytest.raises(ValueError):
        res_tag("weird-volume-name")


@pytest.fixture
def labels(tmp_path):
    s = LabelStore(tmp_path / "labels", "PHerc0172", "seg", "7.91um-53keV-volume-20241024131838", (600, 700))
    s.apply_stroke("ink", [(100, 100), (300, 120)], 6)
    s.apply_stroke("notink", [(500, 400)], 20)
    return s


def test_official_layout_and_values(tmp_path, labels):
    out = export_official(labels, tmp_path / "out", date="20261218")
    assert out == tmp_path / "out" / "seg" / "ink-labels" / "7.91um-volume-20241024131838" / "20261218"
    ink_g = zarr.open_group(LocalStore(out / "inklabels.zarr"), mode="r")
    sup_g = zarr.open_group(LocalStore(out / "supervision.zarr"), mode="r")
    assert ink_g.metadata.zarr_format == 3
    ome = ink_g.attrs["ome"]
    assert ome["version"] == "0.5"
    ds = ome["multiscales"][0]["datasets"]
    assert [d["path"] for d in ds] == ["0", "1", "2", "3", "4", "5"]
    assert ds[1]["coordinateTransformations"][0]["scale"] == pytest.approx([15.82, 15.82])
    assert [a["name"] for a in ome["multiscales"][0]["axes"]] == ["y", "x"]
    assert ink_g.attrs["canvas_size"] == [600, 700]
    ink0 = ink_g["0"][:]
    np.testing.assert_array_equal(ink0, labels.ink_array()[:])
    sup0 = sup_g["0"][:]
    expected = ((labels.ink_array()[:] > 0) | (labels.notink_array()[:] > 0)).astype(np.uint8) * 255
    np.testing.assert_array_equal(sup0, expected)
    assert set(np.unique(sup0)) <= {0, 255}
    assert ink_g["5"].shape == (19, 22)  # ceil(600/32), ceil(700/32)
    assert ink_g["0"].dtype == np.uint8
    assert ink_g["0"].metadata.dimension_names == ("y", "x")
    assert ink_g["5"][100 // 32, 100 // 32] == 255  # max-pooled: the stroke survives downsampling
    assert (out / "scrollkit.json").exists()


def test_png_roundtrip_small(tmp_path, labels):
    out = export_png(labels, tmp_path / "png")
    ink = np.array(Image.open(out / "inklabels.png"))
    mask = np.array(Image.open(out / "mask.png"))
    notink = np.array(Image.open(out / "notink.png"))
    np.testing.assert_array_equal(ink, labels.ink_array()[:])
    np.testing.assert_array_equal(notink, labels.notink_array()[:])
    assert mask[400, 500] == 255 and mask[100, 100] == 255 and mask[0, 0] == 0


def test_png_refuses_huge(tmp_path):
    big = LabelStore(tmp_path, "PHerc1667", "seg", "2.399um-volume-x", (41600, 79600))
    with pytest.raises(ValueError, match="too large for PNG"):
        export_png(big, tmp_path / "png")


class _NoFullRead:
    def __init__(self, arr):
        self._a = arr
        self.shape = arr.shape

    def __getitem__(self, key):
        rows = key[0] if isinstance(key, tuple) else key
        if not isinstance(rows, slice) or rows.stop is None or (rows.stop - (rows.start or 0)) > 4096:
            raise AssertionError("export must read in row strips")
        return self._a[key]


def test_official_export_streams(tmp_path, monkeypatch):
    s = LabelStore(tmp_path / "l", "S", "seg", "7.91um-53keV-volume-1", (9000, 300))
    s.apply_stroke("ink", [(10, 8500)], 5)
    ink, notink = s.ink_array(), s.notink_array()
    monkeypatch.setattr(s, "ink_array", lambda: _NoFullRead(ink))
    monkeypatch.setattr(s, "notink_array", lambda: _NoFullRead(notink))
    out = export_official(s, tmp_path / "out", date="20261218")
    g = zarr.open_group(LocalStore(out / "inklabels.zarr"), mode="r")
    assert g["0"][8500, 10] == 255


def _everywhere(r0, r1):
    return np.ones((r1 - r0, 700), bool)


def test_auto_notink_never_overrides_hand_ink(tmp_path, labels):
    out = export_official(labels, tmp_path / "out", date="20261218", extra_notink=_everywhere)
    ink0 = zarr.open_group(LocalStore(out / "inklabels.zarr"), mode="r")["0"][:]
    sup0 = zarr.open_group(LocalStore(out / "supervision.zarr"), mode="r")["0"][:]
    np.testing.assert_array_equal(ink0, labels.ink_array()[:])   # ink stays ink
    assert (sup0 == 255).all()                                    # everything else becomes supervised not-ink
    png = export_png(labels, tmp_path / "png", extra_notink=_everywhere)
    notink = np.asarray(Image.open(png / "notink.png"))
    ink = labels.ink_array()[:] > 0
    assert (notink[ink] == 0).all() and (notink[~ink] == 255).all()


def test_auto_notink_off_by_default(tmp_path, labels):
    out = export_official(labels, tmp_path / "out", date="20261218")
    sup0 = zarr.open_group(LocalStore(out / "supervision.zarr"), mode="r")["0"][:]
    expected = ((labels.ink_array()[:] > 0) | (labels.notink_array()[:] > 0)).astype(np.uint8) * 255
    np.testing.assert_array_equal(sup0, expected)
