"""Export a box of a scroll's 3D CT volume as a DICOM CT series (one file per z slice).

Coordinates (`center`) are level-0 voxel indices (z, y, x) of the scroll volume. Positions in the
DICOM headers are millimetres in level-0 space, so measurements in a CT viewer are real sizes.
Values are the raw scan intensities (not Hounsfield units), stored as unsigned 16-bit.
"""
from __future__ import annotations

import datetime as _dt
import re
from pathlib import Path

import numpy as np
import pydicom
import zarr
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

MAX_VOXELS = 1024**3  # ~2 GB of DICOM files (16-bit)
SLAB = 32  # z slices read at once
_UM_RE = re.compile(r"(?:^|-)([0-9]+(?:\.[0-9]+)?)um(?:-|$)")


def scroll_voxel_um(volume_name: str) -> float:
    """Voxel size from a scroll volume name such as '20241024131838-7.910um-53keV-masked'."""
    m = _UM_RE.search(volume_name)
    if not m:
        raise ValueError(f"cannot read voxel size from volume name {volume_name!r}")
    return float(m.group(1))


def open_scroll_volume(store) -> list[zarr.Array]:
    """Open an OME-Zarr scroll volume; returns its pyramid levels (0 = full resolution)."""
    g = zarr.open_group(store, mode="r")
    levels = []
    while str(len(levels)) in g:
        levels.append(g[str(len(levels))])
    if not levels:
        raise ValueError("not a multiscale volume: no level '0'")
    for a in levels:
        if a.ndim != 3 or a.dtype not in (np.uint8, np.uint16):
            raise ValueError(f"unsupported volume array: ndim={a.ndim} dtype={a.dtype}")
    return levels


def crop_box(shape, center, size) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Box of `size` centred on `center`, slid (and if needed shrunk) to lie inside `shape`."""
    origin, out = [], []
    for n, c, s in zip(shape, center, size):
        s = max(1, min(int(s), int(n)))
        o = min(max(int(c) - s // 2, 0), int(n) - s)
        origin.append(o)
        out.append(s)
    return tuple(origin), tuple(out)


def _window(sample: np.ndarray) -> tuple[float, float]:
    v = sample[sample > 0]
    if v.size == 0:
        return 128.0, 256.0
    lo, hi = np.percentile(v, [1, 99.5])
    hi = max(hi, lo + 1)
    return float((lo + hi) / 2), float(hi - lo)


def _ds(v: float) -> str:
    return f"{v:.10g}"[:16]


def export_dicom(levels: list[zarr.Array], out_dir, *, level: int, center, size, voxel_um: float,
                 scroll: str, volume_name: str, max_voxels: int = MAX_VOXELS) -> Path:
    if not 0 <= level < len(levels):
        raise ValueError(f"level must be 0..{len(levels) - 1}")
    arr = levels[level]
    f = 2**level
    c_l = [int(c) // f for c in center]
    origin, box = crop_box(arr.shape, c_l, size)
    n = box[0] * box[1] * box[2]
    if n > max_voxels:
        raise ValueError(f"crop has {n:,} voxels (limit {max_voxels:,}); use a smaller --size or a higher --level")
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"output folder {out} is not empty")
    out.mkdir(parents=True, exist_ok=True)

    z0, y0, x0 = origin
    dz, dy, dx = box
    mm = voxel_um * f / 1000.0
    mid = z0 + dz // 2
    wc, ww = _window(np.asarray(arr[mid:mid + 1, y0:y0 + dy, x0:x0 + dx]))

    now = _dt.datetime.now()
    date, time = now.strftime("%Y%m%d"), now.strftime("%H%M%S")
    study, series, frame = generate_uid(), generate_uid(), generate_uid()
    desc = f"{volume_name} L{level} z{z0 * f} y{y0 * f} x{x0 * f}"[:64]

    for s0 in range(0, dz, SLAB):
        slab = np.asarray(arr[z0 + s0:z0 + min(s0 + SLAB, dz), y0:y0 + dy, x0:x0 + dx])
        for k in range(slab.shape[0]):
            i = s0 + k
            meta = FileMetaDataset()
            meta.MediaStorageSOPClassUID = CTImageStorage
            meta.MediaStorageSOPInstanceUID = generate_uid()
            meta.TransferSyntaxUID = ExplicitVRLittleEndian
            ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
            ds.SOPClassUID = CTImageStorage
            ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
            ds.Modality = "CT"
            ds.Manufacturer = "Vesuvius Challenge open data (scrollkit export)"
            ds.PatientName = scroll
            ds.PatientID = scroll
            ds.PatientBirthDate = ""
            ds.PatientSex = "O"
            ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.FrameOfReferenceUID = study, series, frame
            ds.StudyID, ds.SeriesNumber, ds.AccessionNumber = "1", 1, ""
            ds.StudyDate = ds.SeriesDate = ds.ContentDate = date
            ds.StudyTime = ds.SeriesTime = ds.ContentTime = time
            ds.ReferringPhysicianName = ""
            ds.StudyDescription = f"{scroll} micro-CT"[:64]
            ds.SeriesDescription = desc
            ds.ImageType = ["DERIVED", "SECONDARY", "AXIAL"]
            ds.InstanceNumber = i + 1
            ds.ImagePositionPatient = [_ds(x0 * mm), _ds(y0 * mm), _ds((z0 + i) * mm)]
            ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
            ds.SliceLocation = _ds((z0 + i) * mm)
            ds.PositionReferenceIndicator = ""
            ds.PixelSpacing = [_ds(mm), _ds(mm)]
            ds.SliceThickness = _ds(mm)
            ds.SpacingBetweenSlices = _ds(mm)
            ds.KVP = ""
            ds.AcquisitionNumber = 1
            ds.SamplesPerPixel = 1
            ds.PhotometricInterpretation = "MONOCHROME2"
            ds.Rows, ds.Columns = dy, dx
            ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
            ds.RescaleIntercept, ds.RescaleSlope, ds.RescaleType = 0, 1, "US"
            ds.WindowCenter, ds.WindowWidth = _ds(wc), _ds(ww)
            ds.PixelData = np.ascontiguousarray(slab[k], dtype="<u2").tobytes()
            ds.save_as(out / f"IM{i + 1:05d}.dcm", enforce_file_format=True)
    return out
