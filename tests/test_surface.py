import tracemalloc

import numpy as np
import pytest
import zarr
from zarr.storage import LocalStore

from scrollkit import surface
from scrollkit.catalog import Tifxyz
from scrollkit.deep import SurfaceMesh

SCALE = 0.05


class Scan:
    """A scan computed on demand: value = f(z, y, x). Counts what is read; can break after some reads."""

    def __init__(self, f, shape=(300, 900, 900), chunks=(64, 64, 64), dtype=np.uint8, fail_after=None):
        self.f, self.shape, self.chunks, self.dtype, self.fail_after = f, shape, chunks, np.dtype(dtype), fail_after
        self.reads = 0

    def __getitem__(self, box):
        self.reads += 1
        if self.fail_after is not None and self.reads > self.fail_after:
            raise OSError("connection lost")
        z, y, x = np.ogrid[tuple(slice(s.start, min(s.stop, n)) for s, n in zip(box, self.shape))]
        return np.broadcast_to(self.f(z, y, x), np.broadcast_shapes(z.shape, y.shape, x.shape)).astype(self.dtype)


def tifxyz(h=520, w=520, slope=0.0, z0=100.0, hole=None):
    """A plane z = z0 + slope * x over h x w surface pixels."""
    gy, gx = np.mgrid[0:int(h * SCALE), 0:int(w * SCALE)].astype(np.float32)
    x, y = 39.5 + gx / SCALE, 29.5 + gy / SCALE       # pixel (row, col) lies at voxel x = 40 + col, y = 30 + row
    z = z0 + slope * x
    if hole:
        for a in (x, y, z):
            a[hole] = -1
    return Tifxyz(x, y, z, {"scale": [SCALE, SCALE]})


def mesh(**kw):
    t = tifxyz(**kw)
    return SurfaceMesh(t, surface.size_of(t))


def test_flat_surface_layer_15_is_the_mesh_and_layers_step_along_the_normal(tmp_path):
    out = surface.render(mesh(), Scan(lambda z, y, x: z), tmp_path / "s.zarr", {})
    a = out["0"][:]
    assert a.shape == (31, 520, 520)
    # SIGN = -1 and normal = cross(d/dcol, d/drow) = +z here, so layer 15 + k is z0 - k
    assert (a[:, 200, 300] == 100 - np.arange(-15, 16)).all()


def test_tilted_surface_is_followed(tmp_path):
    slope = 0.5
    # distance of a voxel from the plane, times 4, around 128
    f = lambda z, y, x: np.clip(np.round(128 + 4 * (z - 40 - slope * x) / np.hypot(1, slope)), 1, 255)  # noqa: E731
    a = surface.render(mesh(slope=slope, z0=40), Scan(f, shape=(500, 900, 900)), tmp_path / "s.zarr", {})["0"][:]
    on = a[:, 50:490, 50:490].astype(float)
    want = 128 - 4 * np.arange(-15, 16)
    assert np.abs(on - want[:, None, None]).max() <= 1.5     # between voxels, so not a whole voxel (4) off


def test_values_are_interpolated_and_cut_to_whole_numbers(tmp_path):
    """Trilinear, then truncated: the rule of the published surface volumes."""
    f = lambda z, y, x: z // 1 + 100 * (x % 2)  # noqa: E731
    t = tifxyz(z0=50.25)
    t.x += 0.25
    a = surface.render(SurfaceMesh(t, surface.size_of(t)), Scan(f), tmp_path / "s.zarr", {})["0"][15]
    assert (a[:500, 100:500:2] == int(50.25 + 25)).all() and (a[:500, 101:500:2] == int(50.25 + 75)).all()


def test_neighbours_across_chunk_borders_are_used(tmp_path):
    rng = np.random.default_rng(0).integers(0, 255, (300, 900, 900), dtype=np.uint8)
    t = tifxyz(slope=0.3, z0=20)
    m = SurfaceMesh(t, surface.size_of(t))
    out = [surface.render(m, Scan(lambda z, y, x: rng[z, y, x], chunks=c), tmp_path / f"{i}.zarr", {})["0"][:]
           for i, c in enumerate(((64, 64, 64), (300, 900, 900)))]
    assert out[0].any() and np.array_equal(*out)


def test_edge_of_the_scan_blends_into_nothing(tmp_path):
    """Past the last voxel there is 0, as in the organizers' renderer; a whole voxel outside there is no papyrus."""
    t = tifxyz()
    t.x -= 0.5                                                   # pixel column c lies at x = 39.5 + c
    m = SurfaceMesh(t, surface.size_of(t))
    a = surface.render(m, Scan(lambda z, y, x: z * 0 + 101, shape=(300, 900, 200)), tmp_path / "s.zarr", {})["0"][15]
    assert a[100, 158:163].tolist() == [101, 101, 50, 0, 0]
    a = surface.render(mesh(z0=299), Scan(lambda z, y, x: z * 0 + 101), tmp_path / "z.zarr", {})["0"][:]
    assert (a[15:, 100, 100] == 101).all() and not a[:15, 100, 100].any()


def test_window_is_a_cut_of_the_whole(tmp_path):
    scan = Scan(lambda z, y, x: (z * 3 + y * 5 + x * 7) % 251)
    whole = surface.render(mesh(slope=0.1), scan, tmp_path / "a.zarr", {})["0"][:]
    part = surface.render(mesh(slope=0.1), scan, tmp_path / "b.zarr", {}, window=(113, 207, 260, 300))["0"][:]
    assert np.array_equal(part, whole[:, 113:373, 207:507])


def test_invalid_mesh_cells_and_places_outside_the_scan_are_zero(tmp_path):
    m = mesh(hole=(slice(10, 14), slice(10, 14)))
    a = surface.render(m, Scan(lambda z, y, x: z * 0 + 77, shape=(300, 900, 500)), tmp_path / "s.zarr", {})["0"][:]
    assert not a[:, 210:250, 210:250].any()
    assert (a[:, 50:150, 50:400] == 77).all()
    assert not a[:, :, 465:].any()          # x = 40 + column, and the scan ends at x = 500


def test_16_bit_scans_use_the_top_byte(tmp_path):
    a = surface.render(mesh(), Scan(lambda z, y, x: z * 0 + 0x4DFF, dtype=np.uint16), tmp_path / "s.zarr", {})["0"][:]
    assert a[15, 200, 200] == 0x4D


def test_16_bit_values_are_interpolated_before_the_top_byte_is_taken(tmp_path):
    t = tifxyz()
    t.x += 0.5
    scan = Scan(lambda z, y, x: np.where(x % 2, 0x5000, 0x4F00), dtype=np.uint16)
    a = surface.render(SurfaceMesh(t, surface.size_of(t)), scan, tmp_path / "s.zarr", {})["0"][15]
    assert a[200, 200] == 0x4F                                   # 0x4F80, not the mean of rounded bytes


def test_other_scan_types_are_refused(tmp_path):
    with pytest.raises(ValueError, match="float32"):
        surface.render(mesh(), Scan(lambda z, y, x: z, dtype=np.float32), tmp_path / "s.zarr", {})


def test_restart_continues_and_gives_the_same_result(tmp_path, monkeypatch):
    monkeypatch.setattr(surface, "RETRY_WAIT_S", 0)
    f = lambda z, y, x: (z * 3 + y * 5 + x * 7) % 251  # noqa: E731
    whole = Scan(f)
    want = surface.render(mesh(slope=0.1), whole, tmp_path / "whole.zarr", {"scan": "a"})
    out = tmp_path / "with spaces" / "cut.zarr"
    with pytest.raises(RuntimeError, match="again"):
        surface.render(mesh(slope=0.1), Scan(f, fail_after=whole.reads // 2), out, {"scan": "a"})
    done = surface.pieces_done(out)
    assert 0 < done < surface.piece_count(520, 520)
    rest = Scan(f)
    got = surface.render(mesh(slope=0.1), rest, out, {"scan": "a"})
    assert rest.reads < whole.reads
    for level in ("0", "3"):
        assert np.array_equal(got[level][:], want[level][:])
    again = Scan(f)
    surface.render(mesh(slope=0.1), again, out, {"scan": "a"})
    assert again.reads == 0


def test_a_folder_with_another_surface_is_not_mixed_or_overwritten(tmp_path):
    scan = Scan(lambda z, y, x: z)
    surface.render(mesh(), scan, tmp_path / "s.zarr", {"scan": "a"})
    with pytest.raises(ValueError, match="another surface"):
        surface.render(mesh(), scan, tmp_path / "s.zarr", {"scan": "b"})
    with pytest.raises(ValueError, match="another surface"):
        surface.render(mesh(), scan, tmp_path / "s.zarr", {"scan": "a"}, window=(0, 0, 300, 300))


def test_a_lost_connection_is_tried_again(tmp_path, monkeypatch):
    monkeypatch.setattr(surface, "RETRY_WAIT_S", 0)

    class Flaky(Scan):
        def __getitem__(self, box):
            if self.reads % 3 == 0:
                self.reads += 1
                raise OSError("reset")
            return super().__getitem__(box)

    a = surface.render(mesh(), Flaky(lambda z, y, x: z), tmp_path / "s.zarr", {})["0"]
    assert a[15, 200, 200] == 100


def test_layout_is_the_one_the_models_runner_reads(tmp_path):
    import json
    rng = np.random.default_rng(0).integers(1, 250, (300, 900, 900), dtype=np.uint8)
    out = tmp_path / "s.zarr"
    g = surface.render(mesh(), Scan(lambda z, y, x: rng[z, y, x]), out, {}, window=(0, 0, 300, 517))
    assert json.loads((out / ".zgroup").read_text())["zarr_format"] == 2
    for level, shape in (("0", [31, 300, 517]), ("3", [31, 37, 64])):
        z = json.loads((out / level / ".zarray").read_text())
        assert z["zarr_format"] == 2 and z["shape"] == shape and z["chunks"] == [31, 128, 128]
        assert z["dtype"] == "|u1" and z["compressor"] is None and not z["filters"]
        assert z["dimension_separator"] == "/" and z["fill_value"] == 0
    assert (out / "0" / "0" / "1" / "2").stat().st_size == 31 * 128 * 128
    a = g["0"][:]
    small = a[:, :296, :512].reshape(31, 37, 8, 64, 8).mean((2, 4))
    assert np.abs(g["3"][:] - small).max() <= 0.51


def test_memory_stays_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(surface, "CACHE_BYTES", 4 * 2**20)
    scan = Scan(lambda z, y, x: z, shape=(400, 700, 2100))

    def peak(w):
        t = tifxyz(h=520, w=w, slope=0.1)
        tracemalloc.start()
        try:
            surface.render(SurfaceMesh(t, surface.size_of(t)), scan, tmp_path / f"{w}.zarr", {})
            return tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    small, large = peak(520), peak(2000)
    assert large < small + 8 * 2**20         # four times the surface, the same memory


def stripes(angle, h=900, w=1000, hole=True):
    """A surface scan with fibres turned by `angle` degrees and an empty corner."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = np.radians(angle)
    u, v = xx * np.cos(t) - yy * np.sin(t), xx * np.sin(t) + yy * np.cos(t)
    a = 120 + 40 * np.sin(v / 2.5) + 15 * np.sin(u / 3)
    a += np.random.default_rng(1).normal(0, 8, a.shape)
    a = np.clip(a, 1, 255).astype(np.uint8)
    if hole:
        a[:300, :350] = 0
    return np.repeat(a[None], 31, 0)


def stored(path, a):
    g = surface.create(path, a.shape[1:], {})
    surface.put(g, 0, 0, a)
    return g


@pytest.mark.parametrize("angle", [-31, 12, 0])
def test_fibre_angle_is_found(tmp_path, angle):
    found, contrast = surface.fibre_angle(stored(tmp_path / "s.zarr", stripes(-angle)))
    assert abs(found - angle) <= 2 and contrast > surface.CLEAR_FIBRES


def test_no_fibres_means_no_clear_angle(tmp_path):
    a = np.random.default_rng(0).integers(1, 255, (1, 600, 600), dtype=np.uint8).repeat(31, 0)
    assert surface.fibre_angle(stored(tmp_path / "n.zarr", a))[1] < surface.CLEAR_FIBRES
    assert surface.fibre_angle(stored(tmp_path / "e.zarr", a * 0)) == (0.0, 0.0)


def test_straightened_fibres_run_along_the_axes_and_empty_stays_empty(tmp_path):
    src = stored(tmp_path / "s.zarr", stripes(17, h=1100, w=1300))
    angle, _ = surface.fibre_angle(src)
    out = surface.straighten(src, tmp_path / "r.zarr", angle)
    assert abs(surface.fibre_angle(out)[0]) <= 2
    a, before = out["0"][:], src["0"][:]
    assert set(k for k in out.array_keys()) == {"0", "3"} and a.shape[0] == 31
    assert (a[15] == 0).mean() > 0.2                              # the corner and the frame around the turned sheet
    assert abs((a[15] > 0).sum() / (before[15] > 0).sum() - 1) < 0.01    # no papyrus lost, none invented
    # centre of the empty corner, followed through the rotation
    m = np.array(out.attrs["scrollkit"]["matrix"])
    x, y = m @ [175, 150, 1]
    assert not a[:, int(y) - 60:int(y) + 60, int(x) - 60:int(x) + 60].any()


def test_straightening_in_tiles_equals_one_piece(tmp_path, monkeypatch):
    src = stored(tmp_path / "s.zarr", stripes(17, h=700, w=800))
    one = surface.straighten(src, tmp_path / "one.zarr", 17.0)["0"][:]
    monkeypatch.setattr(surface, "TILE", 256)
    many = surface.straighten(src, tmp_path / "many.zarr", 17.0)["0"][:]
    assert np.abs(one.astype(int) - many)[(one > 0) & (many > 0)].max() <= 4
    assert ((one > 0) != (many > 0)).mean() < 0.001


def test_an_unfinished_straightening_is_made_again(tmp_path):
    src = stored(tmp_path / "s.zarr", stripes(17, h=400, w=400, hole=False))
    out = tmp_path / "r.zarr"
    surface.create(out, (300, 300), {"complete": False})
    a = surface.straighten(src, out, 17.0)
    assert a["0"].shape[1] > 400 and a.attrs["scrollkit"]["complete"]
    assert zarr.open_group(LocalStore(out), mode="r")["0"][15].any()


# ----- what may be continued, made again or never touched -----
def test_a_zarr_made_by_something_else_is_never_wiped(tmp_path):
    scan = Scan(lambda z, y, x: z)
    v2 = tmp_path / "v2.zarr"
    zarr.open_group(LocalStore(v2), mode="w", zarr_format=2).create_array("0", data=np.ones((4, 4), np.uint8))
    v3 = tmp_path / "v3.zarr"
    zarr.open_group(LocalStore(v3), mode="w", zarr_format=3).create_array("0", data=np.ones((4, 4), np.uint8))
    other = tmp_path / "other.zarr"
    other.mkdir()
    (other / "notes.txt").write_text("mine")
    src = stored(tmp_path / "s.zarr", stripes(17, h=300, w=300, hole=False))
    for p in (v2, v3, other):
        before = sorted(q for q in p.rglob("*"))
        with pytest.raises(ValueError, match="not made by scrollkit"):
            surface.render(mesh(), scan, p, {})
        with pytest.raises(ValueError, match="not made by scrollkit"):
            surface.straighten(src, p, 17.0)
        assert sorted(q for q in p.rglob("*")) == before
    (tmp_path / "empty.zarr").mkdir()
    surface.render(mesh(), scan, tmp_path / "empty.zarr", {}, window=(0, 0, 256, 256))


def test_a_surface_rendered_by_an_older_rule_is_rendered_again(tmp_path, monkeypatch):
    out = tmp_path / "s.zarr"
    scan = Scan(lambda z, y, x: z)
    monkeypatch.setattr(surface, "RENDERER", surface.RENDERER - 1)
    surface.render(mesh(), scan, out, {"scan": "a"}, window=(0, 0, 256, 256))
    monkeypatch.undo()
    g = surface.render(mesh(z0=90), scan, out, {"scan": "a"}, window=(0, 0, 256, 256))
    assert g["0"][15, 100, 100] == 90 and surface.origin(out)["renderer"] == surface.RENDERER
    # the first version did not say which rule it used
    info = {k: v for k, v in g.attrs["scrollkit"].items() if k != "renderer"}
    g.attrs["scrollkit"] = info
    reads = scan.reads
    surface.render(mesh(), scan, out, {"scan": "a"}, window=(0, 0, 256, 256))
    assert scan.reads > reads


def test_an_interruption_before_the_first_piece_is_no_obstacle(tmp_path):
    out = tmp_path / "s.zarr"
    zarr.open_group(LocalStore(out), mode="w", zarr_format=2,
                    attributes={"scrollkit": {"source": {"window": [0, 0, 256, 256]}, "renderer": surface.RENDERER,
                                              "pieces": 0}})
    g = surface.render(mesh(), Scan(lambda z, y, x: z), out, {}, window=(0, 0, 256, 256))
    assert g["0"][15, 100, 100] == 100


def test_straightening_another_surface_by_the_same_angle_is_done_again(tmp_path):
    a = stripes(17, h=300, w=300, hole=False)
    one = surface.create(tmp_path / "a.zarr", a.shape[1:], {"source": {"scan": "a"}})
    surface.put(one, 0, 0, a)
    two = surface.create(tmp_path / "b.zarr", a.shape[1:], {"source": {"scan": "b"}})
    surface.put(two, 0, 0, a // 2)
    first = surface.straighten(one, tmp_path / "r.zarr", 17.0)["0"][15]
    second = surface.straighten(two, tmp_path / "r.zarr", 17.0)["0"][15]
    assert second.max() < first.max()
    assert surface.origin(tmp_path / "r.zarr")["source"] == {"scan": "b"}
