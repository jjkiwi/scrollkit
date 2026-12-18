import numpy as np
import pydicom
import pytest
import zarr
from zarr.storage import LocalStore

from scrollkit.dicom import crop_box, export_dicom, open_scroll_volume, scroll_voxel_um

VOL_SHAPE = (40, 300, 260)


@pytest.fixture
def scroll_volume(tmp_path):
    rng = np.random.default_rng(1)
    src = rng.integers(10, 200, size=VOL_SHAPE, dtype=np.uint8)
    src[:, :20, :] = 0  # masked area outside the scroll
    g = zarr.open_group(LocalStore(tmp_path / "vol.zarr"), mode="w", zarr_format=2)
    cur = src
    for lvl in range(3):
        a = g.create_array(name=str(lvl), shape=cur.shape, dtype="uint8", chunks=(16, 64, 64),
                           fill_value=0, compressors=None)
        a[:] = cur
        cur = cur[::2, ::2, ::2]
    return src, LocalStore(tmp_path / "vol.zarr", read_only=True)


def _read_series(out):
    files = sorted(out.glob("*.dcm"))
    return [pydicom.dcmread(f) for f in files]


def test_crop_box_is_centered_and_clamped_inside_the_volume():
    assert crop_box((100, 100, 100), center=(50, 50, 50), size=(10, 20, 30)) == ((45, 40, 35), (10, 20, 30))
    # near the edge the box slides inside instead of shrinking
    assert crop_box((100, 100, 100), center=(2, 99, 50), size=(10, 10, 10)) == ((0, 90, 45), (10, 10, 10))
    # bigger than the volume: shrinks to the volume
    assert crop_box((8, 100, 100), center=(4, 50, 50), size=(20, 10, 10)) == ((0, 45, 45), (8, 10, 10))


def test_export_writes_one_ct_slice_per_z_with_exact_voxels(tmp_path, scroll_volume):
    src, store = scroll_volume
    vol = open_scroll_volume(store)
    out = export_dicom(vol, tmp_path / "out", level=0, center=(20, 150, 130), size=(8, 64, 48),
                       voxel_um=7.91, scroll="PHerc0172", volume_name="20241024131838-7.910um-53keV-masked")
    series = _read_series(out)
    assert len(series) == 8
    for i, ds in enumerate(series):
        assert ds.Modality == "CT"
        assert ds.SOPClassUID == pydicom.uid.CTImageStorage
        assert (ds.Rows, ds.Columns) == (64, 48)
        assert ds.BitsAllocated == 16 and ds.PixelRepresentation == 0
        assert ds.InstanceNumber == i + 1
        np.testing.assert_array_equal(ds.pixel_array, src[16 + i, 118:182, 106:154])
    assert len({ds.SeriesInstanceUID for ds in series}) == 1
    assert len({ds.SOPInstanceUID for ds in series}) == 8
    assert series[0].PatientID == "PHerc0172"


def test_geometry_is_in_millimetres_and_follows_the_level(tmp_path, scroll_volume):
    _, store = scroll_volume
    vol = open_scroll_volume(store)
    out = export_dicom(vol, tmp_path / "out", level=1, center=(20, 150, 130), size=(4, 32, 32),
                       voxel_um=7.91, scroll="S", volume_name="v")
    series = _read_series(out)
    mm = 0.00791 * 2
    assert [float(v) for v in series[0].PixelSpacing] == pytest.approx([mm, mm])
    assert float(series[0].SliceThickness) == pytest.approx(mm)
    assert [float(v) for v in series[0].ImageOrientationPatient] == [1, 0, 0, 0, 1, 0]
    # positions are level-0 voxel coordinates in mm: (x, y, z); level-1 box origin is (8, 59, 49)
    z = [float(ds.ImagePositionPatient[2]) for ds in series]
    assert z == pytest.approx([(8 + i) * mm for i in range(4)])
    assert float(series[0].ImagePositionPatient[0]) == pytest.approx(49 * mm)
    assert float(series[0].ImagePositionPatient[1]) == pytest.approx(59 * mm)


def test_window_ignores_masked_zero_voxels(tmp_path, scroll_volume):
    _, store = scroll_volume
    vol = open_scroll_volume(store)
    out = export_dicom(vol, tmp_path / "out", level=0, center=(20, 30, 130), size=(4, 40, 40),
                       voxel_um=7.91, scroll="S", volume_name="v")
    ds = _read_series(out)[0]
    lo = float(ds.WindowCenter) - float(ds.WindowWidth) / 2
    assert lo >= 10  # data is 10..199 outside the zero mask


def test_too_large_crop_is_rejected_before_reading(tmp_path, scroll_volume):
    _, store = scroll_volume
    vol = open_scroll_volume(store)
    with pytest.raises(ValueError, match="higher --level"):
        export_dicom(vol, tmp_path / "out", level=0, center=(20, 150, 130), size=(40, 300, 260),
                     voxel_um=7.91, scroll="S", volume_name="v", max_voxels=1000)
    assert not (tmp_path / "out").exists()


def test_refuses_to_write_into_a_non_empty_folder(tmp_path, scroll_volume):
    _, store = scroll_volume
    vol = open_scroll_volume(store)
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "old.dcm").write_bytes(b"x")
    with pytest.raises(ValueError, match="not empty"):
        export_dicom(vol, tmp_path / "out", level=0, center=(20, 150, 130), size=(2, 8, 8),
                     voxel_um=7.91, scroll="S", volume_name="v")


def test_voxel_size_is_read_from_scroll_volume_names():
    assert scroll_voxel_um("20241024131838-7.910um-53keV-masked") == 7.91
    assert scroll_voxel_um("20260323082859-1.129um-0.2m-59keV-masked") == 1.129
    with pytest.raises(ValueError):
        scroll_voxel_um("no-size-here")
