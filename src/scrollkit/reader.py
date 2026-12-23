"""Run three community ink models on segment scans and average their maps (notebooks/reader_v4_colab.ipynb).

The models run through the organizers' own inference command in a separate Python environment, because
that code needs zarr 2 and scrollkit needs zarr 3. Models (all MIT, same network): reader-v3 and reader-v4 by
DomRusso2, argus-v3 by ruiconte. On four segments with official ink labels (none in reader-v3's published training
configuration; the authors describe the other two as built on the same data) the plain mean of the three maps scored
AP 0.791, against 0.780 for the best single model (argus-v3) and 0.751 for reader-v4.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tifffile

from .maps import map_filename

BUCKET = "vesuvius-challenge-open-data"
VILLA_SHA = "47a9c37f6f8e99afdab47bb46ad425aa726f5dc0"   # branch merge-ink-pipelines, 2026-10-21
HF = "https://huggingface.co"
# name -> (file at a fixed version, sha256). The files were inspected: plain weights, no code in them.
MODELS = {
    "reader-v4": (f"{HF}/domenicor046/reader-v4/resolve/56c942feb458384fc0c7848934f67f3c6d393aaf/reader-v4.pth",
                  "d3bf96b910916d0a9653aaaf11d6033cbc17b3db32c0130a56084917fab8fecb"),
    "argus-v3": (f"{HF}/ruiconte/argus-v3/resolve/dc8eaad65adda3722a8c57d93fb5cb98811e845b/argus-v3.pth",
                 "2d887d2bffaadcefae1507bea269e04e1e79c47a6320cce6071d701b4089bbe3"),
    "reader-v3": (f"{HF}/domenicor046/reader-v3/resolve/aee1d64bced4eb35546348f3d276b9e2a0b99c46/reader-v3.pth",
                  "ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a"),
}
MODELS_DIR = Path.home() / ".scrollkit" / "models"   # model files already on this computer, if any
COMBINED = "combined"
PACKAGES = ["torch==2.10.0", "torchvision==0.25.0", "timm==1.0.25", "numpy==2.2.0", "zarr==2.18.7",
            "numcodecs==0.15.1", "tifffile==2026.12.12", "imagecodecs==2026.11.11", "tqdm==4.70.2",
            "fsspec==2026.9.0", "pyyaml==6.0.5", "requests==2.34.2", "pynrrd==1.1.4", "pillow==12.1.1",
            "einops==0.8.2"]
LEVELS = ("0", "3")   # full resolution, and the small copy the command uses to skip empty areas


@dataclass(frozen=True)
class Job:
    scroll: str
    segment: str
    volume: str

    def __str__(self) -> str:
        return f"{self.scroll}/{self.segment}/{self.volume}"


# Published maps of all three models exist here: our runs must reproduce them. Not in reader-v3's published training
# configuration; the authors describe the other two models as built on the same data.
CONTROL = Job("PHerc0009B", "20250919125754-auto_grown_20250919055754487_inp_hr",
              "8.64um-1.2m-116keV-volume-20250521125136")
# PHerc0172, not in that configuration either: shows what they do on this scroll by themselves.
UNSEEN = Job("PHerc0172", "20251114202035-w081_20251114202035261_flatboi", "7.91um-53keV-volume-20241024131838")
# PHerc0172 w062 WAS a training segment in it, with the blurry published map as its answer key.
SEEN = Job("PHerc0172", "20250917143559-w062_20250917143559205_flatboi", "7.91um-53keV-volume-20241024131838")


# ----- data -----
def _s3():
    import s3fs
    return s3fs.S3FileSystem(anon=True)


def fetch_scan(job: Job, dest: Path, fs=None, bucket: str = BUCKET) -> Path:
    """Copy a scan's needed levels; files already here with the right size are kept, so it can be resumed."""
    fs = fs or _s3()
    remote = f"{bucket}/{job.scroll}/segments/{job.segment}/surface-volumes/{job.volume}.zarr"
    out = Path(dest) / job.scroll / job.segment / f"{job.volume}.zarr"
    want: dict[str, int] = {}
    for name in (".zgroup", ".zattrs"):
        if fs.exists(f"{remote}/{name}"):
            want[name] = int(fs.info(f"{remote}/{name}")["size"])
    for lvl in LEVELS:
        if not fs.exists(f"{remote}/{lvl}/.zarray"):
            raise ValueError(f"no such scan (or no level {lvl}): {job}")
        for key, info in fs.find(f"{remote}/{lvl}", detail=True).items():
            key = key.replace("\\", "/")
            want[f"{lvl}/" + key.split(f"/{job.volume}.zarr/{lvl}/", 1)[1]] = int(info["size"])
    todo = [k for k, n in want.items() if not (out / k).is_file() or (out / k).stat().st_size != n]
    for k in todo:
        (out / k).parent.mkdir(parents=True, exist_ok=True)
    print(f"{job}: {len(todo)} of {len(want)} files to download", flush=True)
    for i in range(0, len(todo), 2000):
        part = todo[i:i + 2000]
        fs.get([f"{remote}/{k}" for k in part], [str(out / k) for k in part])
        print(f"  {min(i + 2000, len(todo))}/{len(todo)}", flush=True)
    short = [k for k, n in want.items() if not (out / k).is_file() or (out / k).stat().st_size != n]
    if short:
        raise RuntimeError(f"{job}: {len(short)} files did not arrive whole; run the cell again")
    return out


def check_sha256(path: Path, expected: str) -> None:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    if h.hexdigest() != expected:
        raise ValueError(f"{path}: sha256 differs from the published model; delete the file and download it again")


# ----- environment -----
def env_python(work: Path) -> Path:
    return Path(work) / "env" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _local_model(name: str, sha: str, target: Path) -> bool:
    """Use a model file from MODELS_DIR if it is the published one. A hard link, where possible, takes no space."""
    have = MODELS_DIR / target.name
    if not have.is_file():
        return False
    try:
        check_sha256(have, sha)
    except ValueError:
        print(f"{have} is not the published {name}; downloading that one")
        return False
    try:
        os.link(have, target)
    except OSError:
        part = target.with_suffix(".part")
        shutil.copyfile(have, part)
        part.replace(target)
    return True


def _has_code(villa: Path) -> bool:
    head = villa / ".git" / "HEAD"
    return head.is_file() and head.read_text().strip() == VILLA_SHA


def needs_cpu_torch() -> bool:
    """On Linux the usual torch package brings gigabytes of CUDA libraries, useless without an NVIDIA card."""
    return sys.platform == "linux" and shutil.which("nvidia-smi") is None


def setup(work: Path, models=None, cpu: bool = False) -> None:
    """Organizers' code (fixed version), its libraries in their own environment, and the checked model files
    (all of MODELS, or only the named ones). What is already there is kept. `cpu` asks for torch without CUDA."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    villa = work / "villa"
    uv = [shutil.which("uv")] if shutil.which("uv") else [sys.executable, "-m", "uv"]

    def sh(*cmd, cwd=None):
        subprocess.run([str(c) for c in cmd], check=True, cwd=cwd)

    if not _has_code(villa):
        if not (villa / ".git").is_dir():
            sh("git", "init", "-q", villa)
            sh("git", "remote", "add", "origin", "https://github.com/ScrollPrize/villa", cwd=villa)
        sh("git", "sparse-checkout", "set", "ink-detection/koine_machines", "vesuvius/src", cwd=villa)
        sh("git", "fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", VILLA_SHA, cwd=villa)
        sh("git", "checkout", "-q", VILLA_SHA, cwd=villa)
    if not env_python(work).is_file():
        sh(*uv, "venv", "-q", "--python", "3.12", work / "env")
    sh(*uv, "pip", "install", "-q", "--python", env_python(work),
       *(["--torch-backend=cpu"] if cpu else []), *PACKAGES)
    for name in models or MODELS:
        url, sha = MODELS[name]
        model = work / f"{name}.pth"
        if not model.is_file() and not _local_model(name, sha, model):
            part = model.with_suffix(".part")
            urllib.request.urlretrieve(url, part)
            part.replace(model)
        check_sha256(model, sha)
    print("ready")


# ----- run -----
def output_paths(job: Job, out: Path, model: str) -> tuple[Path, Path]:
    """(layers read forward, layers read in reverse)"""
    return tuple(Path(out) / map_filename(n, job.scroll, job.segment, job.volume)
                 for n in (model, f"{model}-reverse"))


def check_log(log: str) -> None:
    m = re.search(r"missing_keys=(\d+) unexpected_keys=(\d+)", log)
    if not m or m.groups() != ("0", "0"):
        raise RuntimeError("the model's weights did not load completely, so its map would be noise: "
                           + (m.group(0) if m else "no loading message in the log"))


def run_model(scan: Path, job: Job, work: Path, out: Path, model: str = "reader-v4", batch: int = 4,
              workers: int | None = None) -> tuple[Path, Path]:
    """Both reading directions; finished maps are not computed again."""
    return infer(scan, work, model, output_paths(job, out, model), batch, workers)


def made_from(record: Path) -> dict | None:
    """What a map was made from, or None if there is no readable record."""
    try:
        return json.loads(record.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def infer(scan: Path, work: Path, model: str, maps: tuple[Path, Path], batch: int = 4,
          workers: int | None = None, origin: dict | None = None) -> tuple[Path, Path]:
    """Run a model on a surface volume and save its maps (layers forward, layers in reverse) at the given paths.

    Finished maps are not computed again. With `origin` (what the surface volume was made from) that holds only if a
    record next to the maps names the same origin, model and code; otherwise their names are trusted, as in the
    notebook, where a name belongs to one published scan."""
    work = Path(work)
    fwd, rev = (Path(p) for p in maps)
    record = fwd.with_suffix(".json")
    source = {"surface": origin, "model": MODELS[model][1], "code": VILLA_SHA}
    if fwd.is_file() and rev.is_file() and (origin is None or made_from(record) == source):
        print(f"{fwd.name}: already done")
        return fwd, rev
    temp = fwd.with_name("running")      # the runner needs 8 bytes a pixel for temporary files
    shutil.rmtree(temp, ignore_errors=True)
    temp.mkdir(parents=True)
    try:
        tmp = temp / "map.tif"
        _run(scan, work, model, tmp, batch, workers)
        record.unlink(missing_ok=True)
        tmp.with_name("map_reverse.tif").replace(rev)
        tmp.replace(fwd)
        if origin is not None:
            record.write_text(json.dumps(source, indent=1), encoding="utf-8")
    finally:
        shutil.rmtree(temp, ignore_errors=True)
    return fwd, rev


def _run(scan: Path, work: Path, model: str, tmp: Path, batch: int, workers: int | None) -> None:
    """The organizers' inference command; it writes `tmp` and `<tmp>_reverse.tif`, and its own files beside them."""
    villa = work / "villa"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(villa / "ink-detection"), str(villa / "vesuvius" / "src")]),
           "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8",
           **dict.fromkeys(("TMPDIR", "TEMP", "TMP"), str(tmp.parent))}
    cmd = [env_python(work), "-m", "koine_machines.inference.infer", scan, work / f"{model}.pth", tmp,
           "--overlap", "0.5", "--blend-mode", "hann", "--direction", "both", "--no-compile",
           "--batch-size", batch, "--num-workers", (os.cpu_count() or 2) if workers is None else workers]
    log = []
    with subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                          text=True, encoding="utf-8", errors="replace") as p:
        for line in p.stdout:
            log.append(line)
            progress = line.startswith("Infer:")   # a progress bar: redraw one line instead of adding thousands
            print("\r" + line.rstrip() if progress else line, end="", flush=True)
    text = "".join(log)
    if p.returncode:
        raise RuntimeError(f"the model stopped with an error (code {p.returncode}); see the last lines above")
    check_log(text)


def average(maps: list[Path], target: Path) -> None:
    """Plain mean of maps of the same surface; 0 where any of them saw no papyrus."""
    total = papyrus = None
    for p in maps:
        a = tifffile.imread(p)
        total = a.astype(np.uint16) if total is None else total + a
        papyrus = a > 0 if papyrus is None else papyrus & (a > 0)
    mean = ((total + len(maps) // 2) // len(maps)).astype(np.uint8)
    tifffile.imwrite(target, np.where(papyrus, mean, 0).astype(np.uint8), tile=(256, 256), compression="zlib")


def combine(job: Job, out: Path) -> tuple[Path, Path]:
    """Plain mean of all models' maps, for each reading direction."""
    result = output_paths(job, out, COMBINED)
    parts = {m: output_paths(job, out, m) for m in MODELS}
    missing = [m for m, ps in parts.items() if not all(p.is_file() for p in ps)]
    if missing:
        raise ValueError(f"{job}: no finished map from {', '.join(missing)}; run the cell again")
    for k, target in enumerate(result):
        average([ps[k] for ps in parts.values()], target)
    return result


# ----- look at the result -----
def _small(path: Path, max_side: int) -> np.ndarray:
    a = tifffile.imread(path)
    f = max(1, -(-max(a.shape) // max_side))
    h, w = a.shape[0] // f, a.shape[1] // f
    return a[:h * f, :w * f].reshape(h, f, w, f).mean(axis=(1, 3), dtype=np.float32)


def preview(path: Path, max_side: int = 1800) -> np.ndarray:
    """Small dark-ink-on-light picture, stretched from the median to the 99.5th percentile (author's advice)."""
    a = _small(path, max_side)
    on = a[a > 0]
    if on.size == 0:
        return np.full(a.shape, 255, np.uint8)
    lo, hi = np.percentile(on, (50, 99.5))
    return (255 - np.clip((a - lo) / max(hi - lo, 1e-3), 0, 1) * 255).astype(np.uint8)


def agreement(a: Path, b: Path) -> float:
    """Correlation of two maps of the same segment on a common coarse grid (1 = same, 0 = unrelated)."""
    x, y = _small(a, 1000), _small(b, 1000)
    yi = np.minimum((np.arange(x.shape[0]) + .5) * y.shape[0] / x.shape[0], y.shape[0] - 1).astype(int)
    xi = np.minimum((np.arange(x.shape[1]) + .5) * y.shape[1] / x.shape[1], y.shape[1] - 1).astype(int)
    y = y[np.ix_(yi, xi)]
    on = (x > 0) & (y > 0)
    if on.sum() < 10 or x[on].std() == 0 or y[on].std() == 0:
        return 0.0
    return float(np.corrcoef(x[on], y[on])[0, 1])


def fetch_published(job: Job, dest: Path, model: str = "reader-v4", fs=None, bucket: str = BUCKET) -> Path:
    """A model's published map of a scan."""
    fs = fs or _s3()
    hits = [k for k in fs.glob(f"{bucket}/{job.scroll}/segments/{job.segment}/ink-detection/*{model}*.tif")
            if job.volume in k]
    if not hits:
        raise ValueError(f"no published {model} map for {job}")
    out = Path(dest) / "published" / hits[0].replace("\\", "/").rsplit("/", 1)[1]
    if not out.is_file():
        out.parent.mkdir(parents=True, exist_ok=True)
        part = out.with_suffix(".part")
        fs.get(hits[0], str(part))
        part.replace(out)
    return out


def pack(jobs: list[Job], out: Path, zip_path: Path) -> Path:
    """All finished maps in one ZIP, to unpack into ~/.scrollkit/maps on the laptop."""
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in [p for j in jobs for m in (*MODELS, COMBINED) for p in output_paths(j, out, m) if p.is_file()]:
            z.write(p, p.name)
    return Path(zip_path)
