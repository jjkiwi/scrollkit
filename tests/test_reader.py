import hashlib

import fsspec
import numpy as np
import pytest
import tifffile
import zarr
from zarr.storage import LocalStore

from scrollkit import reader


def make_bucket(root):
    p = root / "bucket/S/segments/g/surface-volumes/v.zarr"
    g = zarr.open_group(LocalStore(p), mode="w", zarr_format=2)
    a = np.random.default_rng(0).integers(1, 200, (5, 40, 50), dtype=np.uint8)
    for lvl in range(4):
        z = g.create_array(str(lvl), shape=a.shape, chunks=(5, 16, 16), dtype="uint8", compressors=None, fill_value=0)
        z[:] = a
        a = a[:, ::2, ::2]
    return str(root / "bucket").replace("\\", "/")


JOB = reader.Job("S", "g", "v")


def test_fetch_copies_only_the_levels_the_model_reads(tmp_path):
    b = make_bucket(tmp_path)
    out = reader.fetch_scan(JOB, tmp_path / "in", fs=fsspec.filesystem("file"), bucket=b)
    assert sorted(p.name for p in out.iterdir() if p.is_dir()) == ["0", "3"]
    src = zarr.open_group(f"{b}/S/segments/g/surface-volumes/v.zarr", mode="r")
    assert np.array_equal(zarr.open_group(str(out), mode="r")["0"][:], src["0"][:])


def test_fetch_repairs_a_chunk_cut_short_by_a_lost_session(tmp_path):
    b = make_bucket(tmp_path)
    fs = fsspec.filesystem("file")
    out = reader.fetch_scan(JOB, tmp_path / "in", fs=fs, bucket=b)
    chunk = next(p for p in (out / "0").rglob("*") if p.is_file() and not p.name.startswith("."))
    whole = chunk.read_bytes()
    chunk.write_bytes(whole[:10])
    reader.fetch_scan(JOB, tmp_path / "in", fs=fs, bucket=b)
    assert chunk.read_bytes() == whole


def test_fetch_names_a_scan_that_does_not_exist(tmp_path):
    b = make_bucket(tmp_path)
    with pytest.raises(ValueError, match="S/g/nope"):
        reader.fetch_scan(reader.Job("S", "g", "nope"), tmp_path / "in", fs=fsspec.filesystem("file"), bucket=b)


def test_wrong_model_file_is_refused(tmp_path):
    p = tmp_path / "m.pth"
    p.write_bytes(b"not the model")
    with pytest.raises(ValueError, match="sha256"):
        reader.check_sha256(p, "0" * 64)
    reader.check_sha256(p, hashlib.sha256(b"not the model").hexdigest())


def test_partly_loaded_weights_are_an_error():
    ok = "Loaded checkpoint x using model weights (missing_keys=0 unexpected_keys=0)"
    reader.check_log(ok)
    with pytest.raises(RuntimeError, match="weights"):
        reader.check_log(ok.replace("missing_keys=0", "missing_keys=7"))
    with pytest.raises(RuntimeError, match="weights"):
        reader.check_log("nothing about it")


def test_agreement_handles_other_sizes_and_empty_maps(tmp_path):
    yy, xx = np.mgrid[0:160, 0:200]
    a = (127 + 100 * np.sin(yy / 9) * np.cos(xx / 11)).astype(np.uint8)
    tifffile.imwrite(tmp_path / "a.tif", a)
    tifffile.imwrite(tmp_path / "half.tif", a[::2, ::2])
    tifffile.imwrite(tmp_path / "inv.tif", 255 - a)
    tifffile.imwrite(tmp_path / "flat.tif", np.zeros_like(a))
    assert reader.agreement(tmp_path / "a.tif", tmp_path / "half.tif") > 0.95
    assert reader.agreement(tmp_path / "a.tif", tmp_path / "inv.tif") < -0.95
    assert reader.agreement(tmp_path / "a.tif", tmp_path / "flat.tif") == 0.0


def test_preview_is_dark_ink_on_light_and_small(tmp_path):
    a = np.full((3000, 4000), 70, np.uint8)
    a[1000:1200, 1000:3000] = 190
    tifffile.imwrite(tmp_path / "a.tif", a)
    im = reader.preview(tmp_path / "a.tif", max_side=1000)
    assert max(im.shape) <= 1000
    assert im[im.shape[0] * 1100 // 3000, im.shape[1] // 2] < 60 and im[5, 5] > 200


def test_result_file_names_are_the_ones_scrollkit_looks_for(tmp_path):
    from scrollkit.maps import local_maps, map_filename
    fwd, rev = reader.output_paths(JOB, tmp_path, "reader-v4")
    for p in (fwd, rev):
        tifffile.imwrite(p, np.zeros((2, 2), np.uint8))
    assert fwd.name == map_filename("reader-v4", "S", "g", "v")
    assert {m.name for m in local_maps(tmp_path, "S", "g")} == {"mine-reader-v4", "mine-reader-v4-reverse"}


def test_notebook_code_parses_and_uses_names_that_exist():
    import ast
    import json
    import re
    from pathlib import Path
    nb = json.loads((Path(__file__).parents[1] / "notebooks/reader_v4_colab.ipynb").read_text(encoding="utf-8"))
    src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    ast.parse(re.sub(r"(?m)^!.*$", "", src))
    used = set(re.findall(r"\breader\.(\w+)", src)) - {"git"}
    assert used and all(hasattr(reader, n) for n in used), used


def _three_maps(out, job=JOB):
    for i, m in enumerate(reader.MODELS):
        for d, p in enumerate(reader.output_paths(job, out, m)):
            a = np.full((6, 8), 90 + 30 * i + d, np.uint8)
            a[0] = 0 if i == 1 else 50   # one model saw no papyrus in this row
            tifffile.imwrite(p, a)


def test_combined_map_is_the_plain_mean_of_all_models_per_direction(tmp_path):
    _three_maps(tmp_path)
    fwd, rev = reader.combine(JOB, tmp_path)
    f, r = tifffile.imread(fwd), tifffile.imread(rev)
    assert f.dtype == np.uint8 and (f[1:] == 120).all() and (r[1:] == 121).all()
    assert (f[0] == 0).all()   # outside the papyrus stays empty instead of turning into faint ink
    from scrollkit.maps import local_maps
    assert {"mine-combined", "mine-combined-reverse"} <= {m.name for m in local_maps(tmp_path, "S", "g")}


def test_combining_without_every_model_is_refused(tmp_path):
    _three_maps(tmp_path)
    reader.output_paths(JOB, tmp_path, "argus-v3")[1].unlink()
    with pytest.raises(ValueError, match="argus-v3"):
        reader.combine(JOB, tmp_path)


def test_pack_holds_every_finished_map(tmp_path):
    import zipfile
    _three_maps(tmp_path)
    reader.combine(JOB, tmp_path)
    z = reader.pack([JOB, reader.SEEN], tmp_path, tmp_path / "o.zip")
    assert len(zipfile.ZipFile(z).namelist()) == 8


def test_notebooks_are_in_english():
    import json
    from pathlib import Path
    for p in sorted((Path(__file__).parents[1] / "notebooks").glob("*.ipynb")):
        text = "".join("".join(c["source"]) for c in json.loads(p.read_text(encoding="utf-8"))["cells"])
        assert not set(text) & set("ąćęłńóśźżĄĆĘŁŃÓŚŹŻ"), p.name


# ----- setup, running and averaging for `scrollkit ink` -----
@pytest.fixture
def fake_models(tmp_path, monkeypatch):
    """Two small 'published models', a home folder, and recorded commands and downloads instead of real ones."""
    files = {"m1": b"weights one", "m2": b"weights two"}
    monkeypatch.setattr(reader, "MODELS", {n: (f"https://x/{n}.pth", hashlib.sha256(b).hexdigest()) for n, b in files.items()})
    monkeypatch.setattr(reader, "MODELS_DIR", tmp_path / "home models")
    calls = {"run": [], "get": []}

    def get(url, to):
        calls["get"].append(url)
        to.write_bytes(files[url.split("/")[-1][:-4]])

    monkeypatch.setattr(reader.urllib.request, "urlretrieve", get)
    monkeypatch.setattr(reader.subprocess, "run", lambda cmd, **k: calls["run"].append(cmd))
    calls["files"] = files
    return calls


def test_setup_takes_a_model_already_on_this_computer(tmp_path, fake_models):
    reader.MODELS_DIR.mkdir()
    (reader.MODELS_DIR / "m1.pth").write_bytes(fake_models["files"]["m1"])
    (reader.MODELS_DIR / "m2.pth").write_bytes(b"damaged")
    reader.setup(tmp_path / "work")
    assert fake_models["get"] == ["https://x/m2.pth"]
    assert {n: (tmp_path / "work" / f"{n}.pth").read_bytes() for n in ("m1", "m2")} == fake_models["files"]
    assert (reader.MODELS_DIR / "m2.pth").read_bytes() == b"damaged"      # not ours to repair


def test_setup_without_models_on_this_computer_downloads_all_of_them(tmp_path, fake_models):
    reader.setup(tmp_path / "work")
    assert len(fake_models["get"]) == 2 and not reader.MODELS_DIR.exists()


def test_setup_fetches_only_the_chosen_models(tmp_path, fake_models):
    reader.setup(tmp_path / "work", ["m2"])
    assert fake_models["get"] == ["https://x/m2.pth"]


def test_setup_does_not_fetch_code_it_already_has(tmp_path, fake_models):
    git = tmp_path / "work" / "villa" / ".git"
    git.mkdir(parents=True)
    (git / "HEAD").write_text(reader.VILLA_SHA + "\n")
    reader.setup(tmp_path / "work")
    assert not [c for c in fake_models["run"] if c[0] == "git"]
    (git / "HEAD").write_text("0" * 40)
    reader.setup(tmp_path / "work")
    assert [c for c in fake_models["run"] if c[:2] == ["git", "fetch"]]


def test_average_of_any_number_of_maps(tmp_path):
    for i, v in enumerate((100, 131)):
        a = np.full((4, 5), v, np.uint8)
        a[i] = 0
        tifffile.imwrite(tmp_path / f"{i}.tif", a)
    reader.average([tmp_path / "0.tif", tmp_path / "1.tif"], tmp_path / "mean.tif")
    m = tifffile.imread(tmp_path / "mean.tif")
    assert (m[2:] == 116).all() and not m[:2].any()


@pytest.fixture
def runner(monkeypatch):
    """Stands in for the organizers' command: writes maps full of its call number, and a big temporary file."""
    calls = []

    class Popen:
        returncode = 0

        def __init__(self, cmd, env, **k):
            calls.append((cmd, env))
            tmp = reader.Path(cmd[5])
            tifffile.imwrite(tmp, np.full((3, 3), len(calls), np.uint8))
            tifffile.imwrite(tmp.with_name(tmp.stem + "_reverse.tif"), np.full((3, 3), 100 + len(calls), np.uint8))
            (reader.Path(env["TMPDIR"]) / "prob_sum").write_bytes(b"big")
            self.stdout = iter(["(missing_keys=0 unexpected_keys=0)\n"])

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(reader.subprocess, "Popen", Popen)
    return calls


def _first(p):
    return int(tifffile.imread(p)[0, 0])


def test_infer_saves_both_directions_and_leaves_no_temporary_files(tmp_path, runner):
    """Paths may have spaces. The runner's gigabytes of temporary files go beside the results, not to the system disk."""
    out = tmp_path / "my maps"
    pair = out / "a.tif", out / "a-reverse.tif"
    reader.infer(tmp_path / "s.zarr", tmp_path / "work", "reader-v4", pair, batch=2, workers=1)
    assert [_first(p) for p in pair] == [1, 101]
    assert sorted(p.name for p in out.iterdir()) == ["a-reverse.tif", "a.tif"]
    cmd, env = runner[0]
    assert out in reader.Path(cmd[5]).parents
    assert all(out in reader.Path(env[k]).parents for k in ("TMPDIR", "TEMP", "TMP"))
    reader.infer(tmp_path / "s.zarr", tmp_path / "work", "reader-v4", pair)      # as in the notebook: finished maps stay
    assert len(runner) == 1


def test_temporary_files_are_removed_after_a_failure_too(tmp_path, runner, monkeypatch):
    monkeypatch.setattr(reader.subprocess.Popen, "returncode", 1)
    with pytest.raises(RuntimeError, match="code 1"):
        reader.infer(tmp_path / "s.zarr", tmp_path / "work", "reader-v4", (tmp_path / "o/a.tif", tmp_path / "o/b.tif"))
    assert not list((tmp_path / "o").iterdir())


def test_a_finished_map_counts_only_for_the_surface_and_model_it_was_made_from(tmp_path, runner, monkeypatch):
    pair = tmp_path / "o/a.tif", tmp_path / "o/a-reverse.tif"

    def run(origin, model="reader-v4"):
        reader.infer(tmp_path / "s.zarr", tmp_path / "work", model, pair, origin=origin)
        return len(runner), _first(pair[0])

    one, two = ({"source": {"mesh": m, "window": [0, 0, 9, 9]}, "renderer": 2} for m in "ab")
    assert run(one) == (1, 1) and run(one) == (1, 1)
    assert run(two) == (2, 2)
    assert run({**two, "angle": 3.5}) == (3, 3)
    assert run({**two, "angle": 3.5}, "argus-v3") == (4, 4)
    (tmp_path / "o/a.json").unlink()                       # made by a version that kept no record: not trusted
    assert run({**two, "angle": 3.5}, "argus-v3") == (5, 5)
    (tmp_path / "o/a.json").write_text("{")
    assert run({**two, "angle": 3.5}, "argus-v3") == (6, 6)


def test_a_failed_second_run_does_not_pass_off_the_first_map(tmp_path, runner, monkeypatch):
    pair = tmp_path / "o/a.tif", tmp_path / "o/a-reverse.tif"
    reader.infer(tmp_path / "s.zarr", tmp_path / "work", "reader-v4", pair, origin={"source": 1})
    monkeypatch.setattr(reader.subprocess.Popen, "returncode", 1)
    with pytest.raises(RuntimeError):
        reader.infer(tmp_path / "s.zarr", tmp_path / "work", "reader-v4", pair, origin={"source": 2})
    monkeypatch.setattr(reader.subprocess.Popen, "returncode", 0)
    reader.infer(tmp_path / "s.zarr", tmp_path / "work", "reader-v4", pair, origin={"source": 2})
    assert len(runner) == 3


@pytest.mark.parametrize("kw, wanted", [({}, False), ({"cpu": True}, True)])
def test_the_cpu_build_of_torch_is_installed_only_when_asked_for(tmp_path, fake_models, kw, wanted):
    reader.setup(tmp_path / "work", **kw)
    install = next(c for c in fake_models["run"] if "torch==2.10.0" in c)
    assert ("--torch-backend=cpu" in install) == wanted      # the notebook calls setup(WORK) and keeps CUDA


@pytest.mark.parametrize("system, tool, cpu", [("linux", None, True), ("linux", "/usr/bin/nvidia-smi", False),
                                               ("win32", None, False), ("darwin", None, False)])
def test_only_linux_without_a_graphics_card_needs_another_torch(monkeypatch, system, tool, cpu):
    monkeypatch.setattr(reader.sys, "platform", system)
    monkeypatch.setattr(reader.shutil, "which", lambda name: tool)
    assert reader.needs_cpu_torch() == cpu
