import numpy as np
import pytest

from scrollkit.catalog import SegmentInfo, Tifxyz, VolumeInfo, mesh_for, scroll_volume_for
from scrollkit.deep import SurfaceMesh, sample


def flat_mesh(h=40, w=50, z=100.0, scale=0.05, hole=False):
    """Surface pixel (row, col) lies at voxel (x, y) = (col, row): the middle of a pixel is half a pixel in."""
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
    x = gx / scale - 0.5
    y = gy / scale - 0.5
    zz = np.full_like(x, z)
    if hole:
        x[5:10, 5:10] = y[5:10, 5:10] = zz[5:10, 5:10] = -1
    return Tifxyz(x=x, y=y, z=zz, meta={"scale": [scale, scale]})


def test_points_on_flat_mesh():
    m = SurfaceMesh(flat_mesh(), (800, 1000))
    p0, v = m.points(0, 0, 0, offset=0)
    assert v[10:20, 10:20].all()
    assert np.allclose(p0[v][:, 2], 100.0)
    assert np.allclose(p0[12, 34, :2], [34, 12], atol=1e-3)     # (x, y) follow the surface pixel
    p5, _ = m.points(0, 0, 0, offset=5)
    assert np.allclose(np.abs(p5[v][:, 2] - 100.0), 5.0, atol=1e-3)
    pm5, _ = m.points(0, 0, 0, offset=-5)
    assert np.allclose(p5[v][:, 2] - 100.0, -(pm5[v][:, 2] - 100.0), atol=1e-3)   # opposite sides


def test_a_pixel_is_read_at_its_middle_as_in_the_published_surface_volumes():
    gy, gx = np.mgrid[0:40, 0:50].astype(np.float32)
    m = SurfaceMesh(Tifxyz(x=gx * 20, y=gy * 20, z=gx * 0 + 100, meta={"scale": [0.05, 0.05]}), (800, 1000))
    assert np.allclose(m.points(0, 0, 0)[0][12, 34], [34.5, 12.5, 100])
    assert np.allclose(m.points(2, 0, 0)[0][12, 34], [34.5 * 4, 12.5 * 4, 100])    # a level-2 pixel covers 4 x 4
    assert np.allclose(m.at(34, 12)[0], [34.5, 12.5, 100])


def test_normal_is_the_one_of_the_nearest_mesh_point():
    """The published surface volumes are rendered this way (checked voxel by voxel on PHerc0009B)."""
    gy, gx = np.mgrid[0:40, 0:50].astype(np.float32)
    m = SurfaceMesh(Tifxyz(x=gx * 20, y=gy * 20, z=(gx - 25) ** 2, meta={"scale": [0.05, 0.05]}), (800, 1000))
    _, n, ok = m.grid(np.array([200]), np.arange(480, 520))      # mesh columns 24.0 to 26.0
    assert ok.all()
    for c in range(40):
        near = round((480.5 + c) / 20)
        assert np.allclose(n[0, c], m.n[10, near]) and np.allclose(m.at(480 + c, 200)[1], n[0, c])


def test_a_pixel_needs_the_normal_of_its_nearest_point_only():
    m = SurfaceMesh(flat_mesh(hole=True), (800, 1000))           # points 5..9 are missing, so 4 and 10 have no normal
    _, _, ok = m.grid(np.array([140]), np.arange(1000))
    assert ok[0, :70].all() and not ok[0, 70:210].any() and ok[0, 210:900].all()


def test_invalid_mesh_points_render_black():
    m = SurfaceMesh(flat_mesh(hole=True), (800, 1000))
    p, v = m.points(0, 0, 0, offset=0)
    assert not v[int(7 / 0.05), int(7 / 0.05)]
    vol = [np.full((200, 800, 1000), 77, np.uint8)]
    img = sample(vol, p, v, 0)
    assert img[int(7 / 0.05), int(7 / 0.05)] == 0 and img[30, 30] == 77


def test_sample_outside_volume_is_zero():
    vol = [np.arange(10 * 10 * 10, dtype=np.uint16).reshape(10, 10, 10).astype(np.uint8)]
    xyz = np.array([[[2, 3, 4], [50, 3, 4]]], np.float32)       # second point is outside (x = 50)
    out = sample(vol, xyz, np.ones((1, 2), bool), 0)
    assert out[0, 0] == vol[0][4, 3, 2] and out[0, 1] == 0


def test_sample_at_lower_level_scales_coordinates():
    lv0 = np.zeros((20, 20, 20), np.uint8)
    lv1 = np.zeros((10, 10, 10), np.uint8)
    lv1[5, 4, 3] = 200
    out = sample([lv0, lv1], np.array([[[6, 8, 10]]], np.float32), np.ones((1, 1), bool), 1)
    assert out[0, 0] == 200


def test_mesh_for_matches_volume_id():
    info = SegmentInfo("S", "seg", volumes=[VolumeInfo("7.91um-53keV-volume-20241024131838", "p")],
                       meshes=["seg-on-20241024131839-7.91um.tifxyz", "seg-on-20241024131838-7.91um.tifxyz"])
    assert mesh_for(info, "7.91um-53keV-volume-20241024131838") == "seg-on-20241024131838-7.91um.tifxyz"
    assert mesh_for(info, "7.91um-53keV-volume-20261206143101") is None


def test_mesh_for_tells_the_two_meshes_of_one_scan_apart():
    v, meshes = "2.401um-0.35m-77keV-volume-20250820154339", [
        "a-on-20250820154339-2.401um-t2.tifxyz", "a-on-20250820154339-2.401um.tifxyz"]   # the order of a listing
    info = SegmentInfo("S", "seg", meshes=meshes)
    assert mesh_for(info, v + "-t2") == meshes[0] and mesh_for(info, v) == meshes[1]
    assert mesh_for(info, v + "-L1") == meshes[1] and mesh_for(info, v + "-L1-t2") == meshes[0]
    assert mesh_for(SegmentInfo("S", "seg", meshes=meshes[:1]), v) is None      # the wrong grid is worse than none


def test_scroll_volume_for_skips_vcd3d():
    vols = [VolumeInfo("20241024131838-7.910um-53keV-masked-fast-q1-c64-v0.3.2.vcd3d", "a"),
            VolumeInfo("20241024131838-7.910um-53keV-masked", "b"),
            VolumeInfo("20241024131839-7.910um-53keV-masked", "c")]
    assert scroll_volume_for(vols, "7.91um-53keV-volume-20241024131838").path == "b"
    assert scroll_volume_for(vols, "7.91um-53keV-volume-20990101000000") is None


def test_sample_scales_uint16_volumes_to_8_bit():
    """Review #4: uint16 scroll volumes must not wrap around when written into the 8-bit tile."""
    vol = [np.full((4, 4, 4), 40000, np.uint16)]
    out = sample(vol, np.array([[[1, 1, 1]]], np.float32), np.ones((1, 1), bool), 0)
    assert out[0, 0] == 40000 >> 8


def test_mesh_point_and_normal_at_a_pixel():
    m = SurfaceMesh(flat_mesh(), (800, 1000))
    p, n, ok = m.at(340, 120)
    assert ok and np.allclose(p, [340, 120, 100], atol=1e-3) and np.isclose(abs(n[2]), 1)
    assert not SurfaceMesh(flat_mesh(hole=True), (800, 1000)).at(140, 140)[2]


def test_probe_along_normal_reads_each_offset():
    from scrollkit.deep import SIGN, probe
    vol = np.zeros((200, 800, 1000), np.uint8)
    for k in range(-5, 6):
        vol[100 + k, 110:130, 330:350] = 100 + k        # brightness encodes the depth
    m = SurfaceMesh(flat_mesh(), (800, 1000))
    offs, vals = probe(m, [vol], 340, 120, range(-5, 6), r=1)
    z_of = {o: 100 + round(SIGN * o * m.at(340, 120)[1][2]) for o in offs}
    assert vals == [100 + (z_of[o] - 100) for o in offs]


def test_probe_outside_mesh_is_none():
    from scrollkit.deep import probe
    m = SurfaceMesh(flat_mesh(hole=True), (800, 1000))
    _, vals = probe(m, [np.ones((200, 800, 1000), np.uint8)], 140, 140, [0, 1])
    assert vals == [None, None]


def vertical_mesh(h=40, w=50, x0=100.0, scale=0.05):
    """A sheet standing in the y-z plane (normal along x), like a scroll wrap seen from the side."""
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
    return Tifxyz(x=np.full_like(gx, x0), y=gy / scale - 0.5, z=gx / scale - 0.5, meta={"scale": [scale, scale]})


def test_probe_patch_lies_in_the_surface_not_across_it():
    from scrollkit.deep import probe
    vol = np.full((1000, 800, 200), 50, np.uint8)
    vol[:, :, 100] = 200                                 # the sheet itself is bright, 1 voxel thick
    m = SurfaceMesh(vertical_mesh(), (800, 1000))
    _, vals = probe(m, [vol], 300, 300, [0], r=2)
    assert vals == [200.0]                               # an x-y square would mix in 4/5 of the dark neighbours
