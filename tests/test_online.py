"""Tests against the real public bucket. Run with: pytest -m online"""
import pytest

from scrollkit.catalog import Catalog
from scrollkit.config import Settings

pytestmark = pytest.mark.online

DEMO_SCROLL = "PHerc0172"
DEMO_SEG = "20250917143559-w062_20250917143559205_flatboi"
DEMO_VOL = "7.91um-53keV-volume-20241024131838"
CHECK_SCROLL = "PHerc1667"
CHECK_SEG = "20240304141531-w013_20240304141531_flatboi"
CHECK_VOL = "2.399um-0.22m-78keV-volume-20251217075048"
CHECK_LABELS = f"{CHECK_SCROLL}/segments/{CHECK_SEG}/ink-labels/2.399um-volume-20251217075048/20260918"


@pytest.fixture(scope="module")
def settings(tmp_path_factory):
    d = tmp_path_factory.mktemp("online")
    return Settings(cache_dir=d / "cache", labels_dir=d / "labels", cache_limit_bytes=2 * 1024**3)


def test_online_catalog_demo_segment(settings):
    info = Catalog(settings).describe(DEMO_SCROLL, DEMO_SEG)
    assert DEMO_VOL in [v.name for v in info.volumes]
    assert any(p.volume_hint == DEMO_VOL for p in info.predictions)


def test_online_demo_tile(settings):
    from scrollkit.cache import get_cache, open_remote_store
    from scrollkit.volume import SurfaceVolume, render_tile

    path = f"{DEMO_SCROLL}/segments/{DEMO_SEG}/surface-volumes/{DEMO_VOL}.zarr"
    v = SurfaceVolume.open(open_remote_store(settings, path))
    lvl = 3
    _, h, w = v.levels[lvl]
    ty, tx = h // 2 // 256, w // 2 // 256
    t = render_tile(v, lvl, ty, tx, layer=v.depth // 2)
    assert t.any()
    used = get_cache(settings).used_bytes()
    render_tile(v, lvl, ty, tx, layer=v.depth // 2)
    assert get_cache(settings).used_bytes() == used


def test_online_demo_prediction_aligned(settings):
    from scrollkit.cache import open_remote_store
    from scrollkit.predictions import PredictionOverlay
    from scrollkit.volume import SurfaceVolume

    cat = Catalog(settings)
    info = cat.describe(DEMO_SCROLL, DEMO_SEG)
    pred = next(p for p in info.predictions if p.volume_hint == DEMO_VOL)
    vol = SurfaceVolume.open(
        open_remote_store(settings, f"{DEMO_SCROLL}/segments/{DEMO_SEG}/surface-volumes/{DEMO_VOL}.zarr")
    )
    ov = PredictionOverlay.load(cat.fs, settings, pred, vol.levels[0][1:])
    lvl = 4
    _, h, w = vol.levels[lvl]
    assert any(ov.tile(lvl, ty, tx).any() for ty in range(h // 256 + 1) for tx in range(w // 256 + 1))


def test_online_official_labels_compatible(settings, tmp_path):
    import numpy as np
    import zarr

    from scrollkit.cache import open_remote_store
    from scrollkit.export import export_official
    from scrollkit.labels import LabelStore

    off = zarr.open_group(open_remote_store(settings, f"{CHECK_LABELS}/inklabels.zarr"), mode="r")
    sup = zarr.open_group(open_remote_store(settings, f"{CHECK_LABELS}/supervision.zarr"), mode="r")
    o5 = off["5"]
    lvl5 = o5[:]  # small (1300 x 2488)
    assert lvl5.any(), "expected ink in the official labels"
    y, x = np.argwhere(lvl5 > 0)[len(np.argwhere(lvl5 > 0)) // 2] * 32
    win = off["0"][y : y + 512, x : x + 512]
    official_values = set(np.unique(win).tolist()) | set(np.unique(sup["0"][y : y + 512, x : x + 512]).tolist())

    s = LabelStore(tmp_path / "l", CHECK_SCROLL, CHECK_SEG, CHECK_VOL, (600, 700))
    s.apply_stroke("ink", [(100, 100)], 5)
    ours = zarr.open_group(export_official(s, tmp_path / "o", date="20261218") / "inklabels.zarr", mode="r")

    assert official_values <= {0, 255}, f"official label values are {official_values}"
    assert off.metadata.zarr_format == ours.metadata.zarr_format == 3
    assert off["0"].dtype == ours["0"].dtype
    assert sorted(off.array_keys()) == sorted(ours.array_keys())
    oms, ums = off.attrs["ome"]["multiscales"][0], ours.attrs["ome"]["multiscales"][0]
    assert [a["name"] for a in oms["axes"]] == [a["name"] for a in ums["axes"]]
    assert off.attrs["ome"]["version"] == ours.attrs["ome"]["version"]


@pytest.mark.online
def test_online_dicom_export_of_scroll_volume(settings, tmp_path):
    import pydicom
    from zarr.storage import FsspecStore

    from scrollkit.dicom import export_dicom, open_scroll_volume, scroll_voxel_um

    vol = Catalog(settings).list_volumes("PHerc0172")[0]
    store = FsspecStore.from_url(f"s3://{settings.bucket}/{vol.path}", storage_options={"anon": True}, read_only=True)
    levels = open_scroll_volume(store)
    assert levels[0].shape == (21000, 6700, 9100)
    out = export_dicom(levels, tmp_path / "d", level=5, center=(10500, 3350, 4550), size=(4, 64, 64),
                       voxel_um=scroll_voxel_um(vol.name), scroll="PHerc0172", volume_name=vol.name)
    series = [pydicom.dcmread(f) for f in sorted(out.glob("*.dcm"))]
    assert len(series) == 4 and series[0].pixel_array.shape == (64, 64)
    assert float(series[0].PixelSpacing[0]) == pytest.approx(7.91 * 32 / 1000)
    assert series[2].pixel_array.any()  # inside the scroll, not the zero mask


def test_online_deep_offset_matches_surface_layers(settings):
    """Decides deep.SIGN: offset k along the mesh normal must look like surface layer 16 + k."""
    import numpy as np
    from zarr.storage import FsspecStore

    from scrollkit.catalog import load_tifxyz, mesh_for, scroll_volume_for
    from scrollkit.deep import SurfaceMesh, sample
    from scrollkit.dicom import open_scroll_volume
    from scrollkit.volume import SurfaceVolume, project

    cat = Catalog(settings)
    info = cat.describe(DEMO_SCROLL, DEMO_SEG)
    root = f"{DEMO_SCROLL}/segments/{DEMO_SEG}"
    mesh = SurfaceMesh(load_tifxyz(cat.fs, f"{settings.bucket}/{root}/mesh/{mesh_for(info, DEMO_VOL)}"), (12600, 13740))
    sv = scroll_volume_for(cat.list_volumes(DEMO_SCROLL), DEMO_VOL)
    opts = {"anon": True}
    levels = open_scroll_volume(FsspecStore.from_url(f"s3://{settings.bucket}/{sv.path}", storage_options=opts, read_only=True))
    surf = SurfaceVolume.open(FsspecStore.from_url(f"s3://{settings.bucket}/{root}/surface-volumes/{DEMO_VOL}.zarr",
                                                   storage_options=opts, read_only=True))
    ty, tx = 5770 // 256, 5500 // 256
    for k in (-4, 0, 4):
        xyz, ok = mesh.points(0, ty, tx, offset=k)
        img = sample(levels, xyz, ok, 0).astype(float)
        cors = {L: np.corrcoef(img[ok], project(surf, 0, ty * 256, tx * 256, 256, 256, L).astype(float)[ok])[0, 1]
                for L in (12, 16, 20)}
        assert max(cors, key=cors.get) == 16 + k and cors[16 + k] > 0.6, (k, cors)


def _demo_deep(settings):
    from zarr.storage import FsspecStore

    from scrollkit.catalog import load_tifxyz, mesh_for, scroll_volume_for
    from scrollkit.deep import SurfaceMesh
    from scrollkit.dicom import open_scroll_volume
    from scrollkit.volume import SurfaceVolume

    cat = Catalog(settings)
    info = cat.describe(DEMO_SCROLL, DEMO_SEG)
    root = f"{DEMO_SCROLL}/segments/{DEMO_SEG}"
    mesh = SurfaceMesh(load_tifxyz(cat.fs, f"{settings.bucket}/{root}/mesh/{mesh_for(info, DEMO_VOL)}"), (12600, 13740))
    sv = scroll_volume_for(cat.list_volumes(DEMO_SCROLL), DEMO_VOL)
    opts = {"anon": True}
    levels = open_scroll_volume(FsspecStore.from_url(f"s3://{settings.bucket}/{sv.path}", storage_options=opts, read_only=True))
    surf = SurfaceVolume.open(FsspecStore.from_url(f"s3://{settings.bucket}/{root}/surface-volumes/{DEMO_VOL}.zarr",
                                                   storage_options=opts, read_only=True))
    return mesh, levels, surf, sv


def test_online_depth_probe_matches_surface_layers(settings):
    """The 3D profile (offset k) follows the segment's own profile (layer 16 + k) at real points."""
    import numpy as np

    from scrollkit.deep import probe
    from scrollkit.volume import probe_layers

    mesh, levels, surf, _ = _demo_deep(settings)
    a, b = [], []
    for x, y in ((5600, 5800), (5900, 5900), (6200, 6100)):
        lay = probe_layers(surf, x, y, r=2)
        _, deep = probe(mesh, levels, x, y, range(-8, 9), r=2)
        for k, v in zip(range(-8, 9), deep):
            if v is not None and lay[16 + k] is not None:
                a.append(v)
                b.append(lay[16 + k])
    assert len(a) > 30 and np.corrcoef(a, b)[0, 1] > 0.6


def test_online_labels_project_onto_the_scroll_volume(settings, tmp_path):
    import json

    from scrollkit.labels import LabelStore
    from scrollkit.project3d import project_labels

    mesh, levels, _, sv = _demo_deep(settings)
    ls = LabelStore(tmp_path / "labels", DEMO_SCROLL, DEMO_SEG, DEMO_VOL, (12600, 13740))
    ls.apply_stroke("ink", [(5600.0, 5800.0), (5700.0, 5800.0)], 6.0)
    out = project_labels(ls, mesh, tuple(levels[0].shape), tmp_path / "out", below=0, above=0)
    info = json.loads((out / "labels3d.json").read_text())
    labelled = int((ls.ink_array()[5790:5811, 5590:5711] > 0).sum())
    assert 0.6 * labelled <= info["voxels"]["ink"] <= 1.05 * labelled
    p, _, ok = mesh.at(5650, 5800)
    bb = info["bbox"]
    assert ok and all(bb[a][0] - 2 <= v <= bb[a][1] + 2 for a, v in zip("xyz", p))


@pytest.mark.online
def test_online_base_checkpoint_matches_model():
    """Reads only the pickle index of the 456 MB checkpoint (HTTP range requests) and checks every
    backbone tensor name and shape against our full-size model."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("timesformer_pytorch")
    import collections
    import pickle
    import zipfile

    import fsspec

    from scrollkit.train.model import BASES, build_model

    repo, fname = BASES["july_retreat"]
    url = f"https://huggingface.co/{repo}/resolve/main/{fname}"

    class Shapes(pickle.Unpickler):
        def find_class(self, mod, name):
            if name == "_rebuild_tensor_v2":
                return lambda storage, offset, size, *a, **k: tuple(size)
            if mod == "collections" and name == "OrderedDict":
                return collections.OrderedDict
            if mod == "torch" and name.endswith("Storage"):
                return name
            return type(name, (), {"__init__": lambda self, *a, **k: None, "__setstate__": lambda self, st: None,
                                   "__setitem__": lambda self, k, v: None})

        def persistent_load(self, pid):
            return None

    with fsspec.open(url, "rb", block_size=1 << 16) as f, zipfile.ZipFile(f) as z:
        pkl = next(n for n in z.namelist() if n.endswith("data.pkl"))
        ckpt = Shapes(z.open(pkl)).load()
    shapes = {k[len("backbone."):]: v for k, v in ckpt["state_dict"].items() if k.startswith("backbone.")}
    want = {k: tuple(v.shape) for k, v in build_model().backbone.state_dict().items()}
    assert shapes == want


@pytest.mark.online
def test_online_heldout_segment_resamples():
    """The pinned PHerc1667 segment exists, its nearest level is ~9.6 um, 109 layers resample to 33,
    and the resampled supervised box at that level stays under the 2 GB cap (estimated from level 4)."""
    import zarr
    from zarr.storage import FsspecStore

    import numpy as np

    from scrollkit.train.heldout import HELDOUT, MAX_BYTES, OUT_LAYERS, TARGET_UM, pick_level, resample_depth

    def grp(path):
        return zarr.open_group(FsspecStore.from_url(f"s3://vesuvius-challenge-open-data/{path}",
                                                    storage_options={"anon": True}, read_only=True), mode="r")

    vol = grp(HELDOUT["volume"])
    scales = [d["coordinateTransformations"][0]["scale"][-1] for d in vol.attrs["multiscales"][0]["datasets"]]
    lvl = pick_level(scales)
    assert abs(scales[lvl] - TARGET_UM) < 2
    depth = vol[str(lvl)].shape[0]
    assert resample_depth(np.zeros((depth, 1, 1), np.uint8), HELDOUT["voxel_um"], TARGET_UM).shape[0] == OUT_LAYERS
    sup4 = np.asarray(grp(HELDOUT["labels"] + "/supervision.zarr")["4"][:])
    ys, xs = np.nonzero(sup4)
    f = 2 ** (4 - lvl)
    box = (ys.max() - ys.min() + 1) * f * (xs.max() - xs.min() + 1) * f
    assert 0 < box * OUT_LAYERS <= MAX_BYTES
    assert grp(HELDOUT["labels"] + "/inklabels.zarr")[str(lvl)].shape == vol[str(lvl)].shape[1:]
