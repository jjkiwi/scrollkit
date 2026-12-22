import json

import numpy as np
import pytest
import zarr
from zarr.storage import LocalStore

cv2 = pytest.importorskip("cv2")

from scrollkit import weave as W  # noqa: E402
from scrollkit.volume import SurfaceVolume, project  # noqa: E402

H, WID = 1300, 900
CRACK = (slice(600, 760), slice(300, 460))


def _papyrus():
    """Clean woven grid everywhere, one patch of polygonal/diagonal cracks, an air hole and an outside corner."""
    rng = np.random.default_rng(1)
    yy, xx = np.mgrid[0:H, 0:WID]
    base = 160 + 14 * np.sin(yy / 2.5) + 14 * np.sin(xx / 2.5)
    v = np.repeat(base[None], 5, 0) + rng.normal(0, 4, (5, H, WID))
    crack = (((yy + xx) % 14) < 3) | (((yy - xx) % 17) < 3)
    v[(slice(None), *CRACK)] = np.where(crack[CRACK], 105, 165)
    v[:, 200:300, 600:760] = 90        # air
    v[:, :128, :128] = 0               # outside the segment
    return np.clip(v, 0, 255).astype(np.uint8)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    d = tmp_path_factory.mktemp("weave")
    src = zarr.create_array(LocalStore(d / "src"), data=_papyrus(), chunks=(5, 128, 128))
    out = W.build(src, d / "out.zarr", n_levels=3, source="volA", voxel_um=7.91, keep=0.05)
    return src, out


def test_clean_weave_becomes_white_and_cracks_stay(built):
    src, out = built
    a, s = zarr.open_group(LocalStore(out), mode="r")["0"][2], src[2]
    kept = (a > 0) & (a < 255)
    inner = (slice(630, 730), slice(330, 430))
    assert kept[inner].mean() > 0.8
    assert np.array_equal(a[kept], np.clip(s[kept], 1, 254))        # untouched scan values, nothing invented
    far = kept.copy()
    far[560:800, 260:500] = False
    assert far.mean() < 0.02
    assert (a[210:290, 610:750] == 255).all()                       # air is white
    assert (a[:128, :128] == 0).all()                               # outside the segment stays "no data"


def test_strips_do_not_seam(built):
    src, out = built
    a = zarr.open_group(LocalStore(out), mode="r")["0"][:]
    cal = W.Calibration(**json.loads(json.dumps(dict(zarr.open_group(LocalStore(out), mode="r").attrs["scrollkit"])["calibration"])))
    np.testing.assert_array_equal(a, W.clean(src[:], cal))


def test_pyramid_matches_source_shapes_and_keeps_marks(built):
    _, out = built
    v = SurfaceVolume.open(LocalStore(out))
    assert v.levels == [(5, 1300, 900), (5, 650, 450), (5, 325, 225)]
    assert v.white
    lvl2 = v.read(2, slice(2, 3), slice(158, 182), slice(83, 107))[0]
    assert ((lvl2 > 0) & (lvl2 < 255)).mean() > 0.8


def test_projections_look_through_white():
    g = zarr.open_group(zarr.storage.MemoryStore(), mode="w")
    a = np.full((3, 4, 4), 255, np.uint8)
    a[0, 0, 0], a[2, 0, 0] = 100, 140
    a[:, 3, 3] = 0
    g.create_array("0", data=a)
    g.attrs["scrollkit"] = {"white": True}
    v = SurfaceVolume.open(g.store)
    assert project(v, 0, 0, 0, 4, 4, 1, "max", 1)[0, 0] == 140
    assert project(v, 0, 0, 0, 4, 4, 1, "mean", 1)[0, 0] == 120
    assert project(v, 0, 0, 0, 4, 4, 1, "max", 1)[1, 1] == 255      # a hole through every layer is white
    assert project(v, 0, 0, 0, 4, 4, 1, "mean", 1)[3, 3] == 0


def test_interrupted_build_resumes_and_is_hidden_until_done(tmp_path):
    src = zarr.create_array(LocalStore(tmp_path / "src"), data=_papyrus(), chunks=(5, 128, 128))
    seen = []

    def stop(done, total):
        seen.append(done)
        raise KeyboardInterrupt

    root = tmp_path / "vols"
    out = root / "S" / "seg" / "Claude is my friend.zarr"
    with pytest.raises(KeyboardInterrupt):
        W.build(src, out, n_levels=3, source="volA", voxel_um=7.91, keep=0.05, progress=stop)
    assert W.local_volumes(root, "S", "seg") == []
    seen.clear()
    W.build(src, out, n_levels=3, source="volA", voxel_um=7.91, keep=0.05, progress=lambda d, n: seen.append(d))
    assert seen == [2]                                             # only the missing strip was computed
    (v,) = W.local_volumes(root, "S", "seg")
    assert (v.name, v.source, v.voxel_um) == ("Claude is my friend", "volA", 7.91)


def _plain(cal_score=1.0):
    rng = np.random.default_rng(2)
    return np.clip(rng.normal(165, 4, (3, 256, 256)), 1, 254).astype(np.uint8), W.Calibration(
        fill=100, solid=130, clip=210, score=cal_score)


def test_mineral_grain_is_not_a_crack():
    box, cal = _plain()
    box[:, 126:131, 126:131] = 255
    assert (W.clean(box, cal) == 255).all()


def test_wide_crack_inside_a_suspicious_place_is_shown_not_punched_out():
    box, cal = _plain()
    yy, xx = np.mgrid[0:256, 0:256]
    area = (slice(None), slice(80, 180), slice(80, 180))
    box[area] = np.where(((yy + xx) % 14 < 3)[area[1:]], 100, 165)
    box[:, 125:134, 100:160] = 90                               # a crack too wide to count as papyrus
    out = W.clean(box, cal)
    assert (out[1, 125:134, 110:150] == 90).all()
