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
    assert attrs["scrollkit"]["below"] == 2 and attrs["ome"]["version"] == "0.5"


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
