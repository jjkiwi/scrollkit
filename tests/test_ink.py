import json
from collections import namedtuple

import fsspec
import numpy as np
import pytest
import tifffile
import zarr
from PIL import Image

from scrollkit import ink, reader, surface
from scrollkit.cli import main, parse_args
from scrollkit.config import Settings

SEG = "20250101000000-seg"
MESH = f"S/segments/{SEG}/mesh/seg-on-20250202000000-8.64um.tifxyz"
VOLUME = "20250202000000-8.640um-masked"
SURFACE = "8.64um-volume-20250202000000"
SCALE = 0.05
H, W = 600, 640


def write_mesh(folder, x0=20, scale=SCALE):
    gy, gx = np.mgrid[0:int(H * SCALE), 0:int(W * SCALE)].astype(np.float32)
    folder.mkdir(parents=True)
    for name, a in (("x", x0 + gx / SCALE), ("y", 20 + gy / SCALE), ("z", np.full_like(gx, 32))):
        tifffile.imwrite(folder / f"{name}.tif", a)
    (folder / "meta.json").write_text(json.dumps({"scale": [scale, scale]}))


@pytest.fixture
def place(tmp_path, monkeypatch):
    """A bucket in a folder with spaces, stand-ins for the environment and the models."""
    root = tmp_path / "open data"
    write_mesh(root / MESH)
    vol = root / "S/volumes" / f"{VOLUME}.zarr"
    g = zarr.open_group(str(vol), mode="w", zarr_format=2)
    a = np.random.default_rng(0).integers(1, 255, (64, 640, 680), dtype=np.uint8)
    g.create_array("0", data=a, chunks=(64, 128, 128), compressors=None)
    (root / f"S/segments/{SEG}/surface-volumes/{SURFACE}.zarr").mkdir(parents=True)
    settings = Settings(tmp_path / "c", tmp_path / "l", bucket=str(root).replace("\\", "/"),
                        maps_dir=tmp_path / "maps")
    calls = {"setup": [], "infer": [], "origin": []}
    monkeypatch.setattr(ink.shutil, "which", lambda name: name)
    monkeypatch.setattr(ink, "open_scan", lambda bucket, path: zarr.open_group(f"{bucket}/{path}", mode="r")["0"])
    monkeypatch.setattr(reader, "setup", lambda work, models, cpu: calls["setup"].append((work, models)))

    def infer(scan, work, model, maps, batch, workers, origin):
        calls["infer"].append((scan, model, batch, workers))
        calls["origin"].append(origin)
        shape = zarr.open_group(str(scan), mode="r")["0"].shape[1:]
        for i, p in enumerate(maps):
            p.parent.mkdir(parents=True, exist_ok=True)
            tifffile.imwrite(p, np.full(shape, 100 + 10 * i + 2 * len(model), np.uint8))
        return maps

    monkeypatch.setattr(reader, "infer", infer)
    Place = namedtuple("Place", "run calls root out settings tmp")

    def run(mesh=MESH, volume=VOLUME, **kw):
        kw = {"out": tmp_path / "my out", "work": tmp_path / "work", "models": ["reader-v4", "argus-v3"], **kw}
        return ink.run("S", mesh, volume, settings=settings, fs=fsspec.filesystem("file"), **kw)

    return Place(run, calls, root, tmp_path / "my out", settings, tmp_path)


def test_from_mesh_to_maps_previews_and_viewer(place):
    done = place.run()
    names = {f"{m}{d}" for m in ("reader-v4", "argus-v3", "mean") for d in ("", "-reverse")}
    assert {p.stem for p in place.out.glob("*.tif")} == names == {p.stem for p in place.out.glob("*.png")}
    assert set(done) == set(place.out.glob("*.tif"))
    a = tifffile.imread(place.out / "mean.tif")
    assert a.shape == (H, W) and (a == 117).all()        # mean of 118 and 116
    assert Image.open(place.out / "mean.png").size == (W, H)
    assert zarr.open_group(str(place.out / "surface.zarr"), mode="r")["0"].shape == (31, H, W)
    assert place.calls["setup"] == [(place.tmp / "work", ["reader-v4", "argus-v3"])]
    assert [c[1:] for c in place.calls["infer"]] == [("reader-v4", 2, 1), ("argus-v3", 2, 1)]
    from scrollkit.maps import local_maps
    shown = local_maps(place.settings.maps_dir, "S", SEG)
    assert {m.name for m in shown} == {f"mine-ink-{n}" for n in names} and {m.volume_hint for m in shown} == {SURFACE}


def test_a_window_lands_in_its_place_in_the_viewer(place):
    place.run(window=(100, 200, 300, 260), models=["reader-v4"])
    assert {p.stem for p in place.out.glob("*.tif")} == {"reader-v4", "reader-v4-reverse"}   # no mean of one model
    p = next(place.settings.maps_dir.glob("ink-reader-v4-100-200-300-260__*.tif"))
    a = tifffile.imread(p)
    assert a.shape == (H, W) and (a[100:400, 200:460] == 118).all()
    assert (a > 0).sum() == 300 * 260


def test_maps_the_viewer_has_no_scan_for_are_not_given_to_it(place, capsys):
    write_mesh(place.tmp / "my mesh.tifxyz")
    place.run(mesh=str(place.tmp / "my mesh.tifxyz"))
    assert (place.out / "mean.tif").is_file() and not list(place.settings.maps_dir.glob("*"))
    assert "viewer" in capsys.readouterr().out


def test_straightened_maps_are_kept_apart_and_the_rendering_is_reused(place, monkeypatch):
    place.run(models=["reader-v4"])
    monkeypatch.setattr(surface, "fibre_angle", lambda g: (20.0, 0.1))
    monkeypatch.setattr(surface, "_piece", lambda *a: pytest.fail("rendered again"))
    before = set(place.settings.maps_dir.glob("*"))
    place.run(models=["reader-v4"], straighten=True)
    sub = place.out / "straightened"
    assert tifffile.imread(sub / "reader-v4.tif").shape[0] > H
    assert place.calls["infer"][-1][0] == sub / "surface.zarr"
    assert set(place.settings.maps_dir.glob("*")) == before


@pytest.mark.parametrize("found", [(20.0, 0.01), (0.7, 0.1)])
def test_a_straight_or_unclear_surface_is_not_turned(place, monkeypatch, found):
    monkeypatch.setattr(surface, "fibre_angle", lambda g: found)
    place.run(models=["reader-v4"], straighten=True)
    assert place.calls["infer"][-1][0] == place.out / "surface.zarr" and not (place.out / "straightened").exists()


def test_default_folder_names_the_mesh_and_the_window(tmp_path):
    a = ink.default_out(tmp_path, "S", MESH, None)
    assert a == tmp_path / "S" / "seg-on-20250202000000-8.64um"
    assert ink.default_out(tmp_path, "S", MESH + "/", (1, 2, 300, 400)).name == a.name + "-1-2-300-400"


@pytest.mark.parametrize("kw, message", [
    ({"mesh": "S/segments/nope.tifxyz"}, "no mesh.*nope"),
    ({"volume": "nope"}, f"no volume.*nope.*{VOLUME}"),
    ({"volume": "20990101000000-other"}, "no volume"),
    ({"models": ["reader-v9"]}, "reader-v9.*reader-v4"),
    ({"window": (0, 0, 700, 300)}, "600 x 640"),
    ({"window": (0, 0, 100, 300)}, "at least 256"),
])
def test_wrong_input_is_explained_before_any_work(place, kw, message):
    with pytest.raises(ValueError, match=f"(?s){message}"):
        place.run(**kw)
    assert not place.calls["setup"] and not place.out.exists()


def test_a_volume_name_may_end_with_zarr(place):
    place.run(volume=VOLUME + ".zarr", models=["reader-v4"])


def test_a_mesh_made_on_another_scan_is_refused(place):
    write_mesh(place.root / "S/segments/x/mesh/x-on-20990101000000-8um.tifxyz")
    with pytest.raises(ValueError, match="20990101000000"):
        place.run(mesh="S/segments/x/mesh/x-on-20990101000000-8um.tifxyz")


def test_a_mesh_outside_the_volume_is_refused(place):
    write_mesh(place.tmp / "far.tifxyz", x0=5000)
    with pytest.raises(ValueError, match="outside"):
        place.run(mesh=str(place.tmp / "far.tifxyz"))
    assert not place.calls["setup"]


def test_an_empty_window_is_refused(place):
    write_mesh(place.tmp / "hole.tifxyz")
    x = tifffile.imread(place.tmp / "hole.tifxyz/x.tif")
    x[:20, :20] = -1
    tifffile.imwrite(place.tmp / "hole.tifxyz/x.tif", x)
    with pytest.raises(ValueError, match="no valid mesh"):
        place.run(mesh=str(place.tmp / "hole.tifxyz"), window=(0, 0, 300, 300))


def test_too_little_disk_space_is_said_before_any_work(place, monkeypatch):
    monkeypatch.setattr(ink.shutil, "disk_usage", lambda p: namedtuple("U", "total used free")(10**9, 10**9, 10**7))
    with pytest.raises(ValueError, match="disk space.*GB"):
        place.run()
    assert not place.calls["setup"] and not place.out.exists()


def test_a_changed_mesh_does_not_continue_the_old_rendering(place):
    write_mesh(place.tmp / "m.tifxyz")
    place.run(mesh=str(place.tmp / "m.tifxyz"), models=["reader-v4"])
    z = tifffile.imread(place.tmp / "m.tifxyz/z.tif")
    tifffile.imwrite(place.tmp / "m.tifxyz/z.tif", z + 3)
    with pytest.raises(ValueError, match="another surface"):
        place.run(mesh=str(place.tmp / "m.tifxyz"), models=["reader-v4"])


def test_cli_arguments(tmp_path):
    a = parse_args(["ink", "--scroll", "S", "--mesh", "m", "--volume", "v"])
    assert (a.window, a.straighten, a.out, a.work) == (None, False, None, None)
    assert a.models == ["reader-v4", "argus-v3", "reader-v3"]
    a = parse_args(["ink", "--scroll", "S", "--mesh", "m", "--volume", "v", "--window", "1,2,300,400", "--straighten",
                    "--models", "argus-v3", "--out", str(tmp_path / "a b")])
    assert a.window == (1, 2, 300, 400) and a.straighten and a.models == ["argus-v3"] and a.out == tmp_path / "a b"
    for bad in ("1,2,3", "1,2,0,5", "-1,2,3,4", "a,b,c,d"):
        with pytest.raises(SystemExit):
            parse_args(["ink", "--scroll", "S", "--mesh", "m", "--volume", "v", f"--window={bad}"])


def test_cli_shows_errors_without_a_traceback(monkeypatch):
    def fail(*a, **k):
        raise ValueError("no mesh there")
    monkeypatch.setattr(ink, "run", fail)
    with pytest.raises(SystemExit, match="error: no mesh there"):
        main(["ink", "--scroll", "S", "--mesh", "m", "--volume", "v"])


@pytest.mark.parametrize("tool", ["git", "uv"])
def test_missing_tools_are_named_before_any_work(place, monkeypatch, tool):
    monkeypatch.setattr(ink.shutil, "which", lambda name: None if name == tool else name)
    monkeypatch.setattr(ink, "find_spec", lambda name: None)
    with pytest.raises(ValueError, match=f"{tool}.*install"):
        place.run()
    assert not place.calls["setup"] and not place.out.exists()


def test_maps_are_tied_to_the_surface_they_were_made_from(place):
    """The same folder after the surface was deleted: another window must not get the old maps."""
    import shutil
    place.run(models=["reader-v4"], window=(0, 0, 300, 300))
    shutil.rmtree(place.out / "surface.zarr")
    place.run(models=["reader-v4"], window=(100, 0, 300, 300))
    a, b = place.calls["origin"]
    assert a["source"]["window"] == [0, 0, 300, 300] and b["source"]["window"] == [100, 0, 300, 300]
    assert {k: v for k, v in a["source"].items() if k != "window"} == {k: v for k, v in b["source"].items() if k != "window"}
    assert a["renderer"] == surface.RENDERER and a["source"]["volume"] == VOLUME


def test_a_mesh_with_another_scale_is_another_surface(place):
    import shutil
    m = place.tmp / "m.tifxyz"
    write_mesh(m)
    place.run(mesh=str(m), models=["reader-v4"])
    shutil.rmtree(place.out / "surface.zarr")
    (m / "meta.json").write_text(json.dumps({"scale": [SCALE / 2, SCALE / 2]}))
    place.run(mesh=str(m), models=["reader-v4"])
    a, b = place.calls["origin"]
    assert a["source"]["mesh"] != b["source"]["mesh"]


def test_old_maps_left_in_the_folder_are_pointed_out(place, capsys):
    import shutil
    place.run(window=(0, 0, 300, 300))
    shutil.rmtree(place.out / "surface.zarr")
    capsys.readouterr()
    place.run(models=["reader-v4"], window=(100, 0, 300, 300))
    said = capsys.readouterr().out
    assert "older" in said and "argus-v3.tif" in said and "mean.tif" in said and "reader-v4.tif," not in said
    assert (place.out / "argus-v3.tif").is_file()


def test_the_viewer_never_sees_a_half_written_map(place, monkeypatch):
    seen = []
    real = ink.replace_file

    def watch(tmp, dst):
        seen.append((tmp.suffix, dst.suffix, tifffile.imread(tmp).shape))
        real(tmp, dst)

    monkeypatch.setattr(ink, "replace_file", watch)
    place.run(models=["reader-v4"])
    assert seen == [(".part", ".tif", (H, W))] * 2 and not list(place.settings.maps_dir.glob("*.part"))


def test_the_space_check_covers_the_runners_temporary_files(tmp_path):
    h, w = 3000, 3000
    assert ink._need_bytes(tmp_path / "none", h, w, False) > h * w * (surface.LAYERS + 8 + 8)


@pytest.mark.parametrize("kind", ["boto", "aiohttp"])
def test_no_network_is_said_plainly(monkeypatch, kind):
    import aiohttp
    from botocore.exceptions import EndpointConnectionError
    error = EndpointConnectionError(endpoint_url="https://x") if kind == "boto" else aiohttp.ClientError("reset")

    def fail(*a, **k):
        raise error
    monkeypatch.setattr(ink, "run", fail)
    with pytest.raises(SystemExit, match="(?s)internet connection.*again"):
        main(["ink", "--scroll", "S", "--mesh", "m", "--volume", "v"])
    from scrollkit.catalog import Catalog
    monkeypatch.setattr(Catalog, "list_volumes", fail)
    with pytest.raises(SystemExit, match="internet connection"):
        main(["volumes", "S"])


def test_a_failed_tool_is_named(monkeypatch):
    import subprocess

    def fail(*a, **k):
        raise subprocess.CalledProcessError(128, ["git", "fetch", "-q"])
    monkeypatch.setattr(ink, "run", fail)
    with pytest.raises(SystemExit, match="git fetch.*128"):
        main(["ink", "--scroll", "S", "--mesh", "m", "--volume", "v"])
