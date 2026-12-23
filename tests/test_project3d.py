import json

import numpy as np
import pytest
import zarr
from zarr.storage import LocalStore

from scrollkit.deep import SIGN, SurfaceMesh
from scrollkit.labels import LabelStore
from scrollkit.project3d import CLASS_INK, CLASS_NOTINK, project_labels
from test_deep import flat_mesh  # noqa: E402

VOL = "7.91um-53keV-volume-20241024131838"


def _store(tmp_path):
    return LabelStore(tmp_path / "labels", "S", "seg", VOL, (800, 1000))


def _read(out):
    g = zarr.open_group(LocalStore(out / "labels3d.zarr", read_only=True), mode="r")
    return g["0"], g.attrs.asdict(), json.loads((out / "labels3d.json").read_text())


def test_ink_lands_on_the_surface_and_along_the_normal(tmp_path):
    s = _store(tmp_path)
    s.apply_stroke("ink", [(340.0, 120.0)], 1.0)
    mesh = SurfaceMesh(flat_mesh(), (800, 1000))
    out = project_labels(s, mesh, (200, 800, 1000), tmp_path / "out", below=2, above=2)
    a, attrs, info = _read(out)
    assert a.shape == (200, 800, 1000) and a.chunks == (128, 128, 128)
    col = np.asarray(a[:, 120, 340])
    assert set(np.nonzero(col)[0]) == {98, 99, 100, 101, 102} and (col[98:103] == CLASS_INK).all()
    assert info["voxels"]["ink"] >= 5 and info["voxels"]["notink"] == 0
    assert attrs["scrollkit"]["below"] == 2 and "middle" in attrs["scrollkit"]["position"] and attrs["ome"]["version"] == "0.5"


def test_a_label_lands_on_the_voxel_nearest_to_the_middle_of_its_pixel(tmp_path):
    t = flat_mesh()
    t.x += 0.4          # pixel column 340 is centred at x = 340.4, whose nearest voxel is 340
    t.y += 0.6          # pixel row 120 at y = 120.6 -> 121
    s = _store(tmp_path)
    s.apply_stroke("ink", [(340.0, 120.0)], 0.5)
    a, _, _ = _read(project_labels(s, SurfaceMesh(t, (800, 1000)), (200, 800, 1000), tmp_path / "out", below=0, above=0))
    rows, cols = np.nonzero(np.asarray(s.ink_array()[:]))
    assert sorted(zip(*(v.tolist() for v in np.nonzero(a[100])))) == sorted(zip((rows + 1).tolist(), cols.tolist()))


def test_ink_wins_over_notink_and_offsets_are_asymmetric(tmp_path):
    s = _store(tmp_path)
    s.apply_stroke("notink", [(340.0, 120.0)], 3.0)
    s.apply_stroke("ink", [(340.0, 120.0)], 1.0)
    mesh = SurfaceMesh(flat_mesh(), (800, 1000))
    out = project_labels(s, mesh, (200, 800, 1000), tmp_path / "out", below=0, above=3)
    a, _, _ = _read(out)
    col = np.asarray(a[:, 120, 340])
    nz = np.nonzero(col)[0]
    assert len(nz) == 4 and (col[nz] == CLASS_INK).all()           # 0..+3 only, ink wins
    side = np.asarray(a[:, 120, 342])
    assert (side[np.nonzero(side)[0]] == CLASS_NOTINK).all() and np.count_nonzero(side) == 4


def test_invalid_mesh_and_outside_volume_are_skipped(tmp_path):
    s = _store(tmp_path)
    s.apply_stroke("ink", [(140.0, 140.0)], 2.0)       # inside the mesh hole
    s.apply_stroke("ink", [(900.0, 700.0)], 2.0)       # maps outside a small volume
    mesh = SurfaceMesh(flat_mesh(hole=True), (800, 1000))
    out = project_labels(s, mesh, (200, 600, 800), tmp_path / "out")
    _, _, info = _read(out)
    assert info["voxels"]["ink"] == 0


def test_too_many_voxels_is_refused(tmp_path):
    s = _store(tmp_path)
    s.apply_stroke("ink", [(300.0, 300.0), (700.0, 300.0)], 40.0)
    mesh = SurfaceMesh(flat_mesh(), (800, 1000))
    with pytest.raises(ValueError, match="thickness"):
        project_labels(s, mesh, (200, 800, 1000), tmp_path / "out", below=10, above=10, max_voxels=10_000)


def test_only_chunks_with_labels_are_written(tmp_path):
    s = _store(tmp_path)
    s.apply_stroke("ink", [(340.0, 120.0)], 1.0)
    mesh = SurfaceMesh(flat_mesh(), (800, 1000))
    out = project_labels(s, mesh, (200, 800, 1000), tmp_path / "out")
    chunks = [p for p in (out / "labels3d.zarr" / "0" / "c").rglob("*") if p.is_file()]
    assert len(chunks) == 1


def test_projection_memory_stays_small_per_voxel(tmp_path):
    import tracemalloc
    s = _store(tmp_path)
    for y in range(100, 700, 40):
        s.apply_stroke("ink", [(100.0, float(y)), (900.0, float(y))], 20.0)     # ~480k labelled pixels
    mesh = SurfaceMesh(flat_mesh(), (800, 1000))
    tracemalloc.start()
    out = project_labels(s, mesh, (200, 800, 1000), tmp_path / "out", below=2, above=2)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    _, _, info = _read(out)
    n = info["voxels"]["ink"]
    assert n > 2_000_000
    assert peak < 20 * n, (peak, n)       # a few bytes per voxel, not a dozen int64 copies


def test_each_export_gets_its_own_folder_and_a_second_concurrent_one_is_refused(tmp_path):
    import datetime as dt

    from scrollkit.project3d import busy, export_dir
    t = dt.datetime(2026, 12, 19, 14, 3, 7)
    a = export_dir(tmp_path, 2, 2, t)
    b = export_dir(tmp_path, 4, 4, t)
    assert a != b and a.parent == tmp_path and "20261219" in a.name and "pm2" in a.name
    a.mkdir()
    assert export_dir(tmp_path, 2, 2, t) != a                     # same second, same thickness: still new
    with busy(("S", "seg", "v")):
        with pytest.raises(RuntimeError, match="already"):
            with busy(("S", "seg", "v")):
                pass
    with busy(("S", "seg", "v")):                                  # released after the first finished
        pass
