"""Run the community ink model reader-v4 on segment scans (called from notebooks/reader_v4_colab.ipynb).

The model runs through the organizers' own inference command in a separate Python environment, because
that code needs zarr 2 and scrollkit needs zarr 3. Model: github.com/DomRusso2/reader-v4 (MIT).
"""
from __future__ import annotations

import hashlib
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
MODEL_URL = ("https://huggingface.co/domenicor046/reader-v4/resolve/"
             "56c942feb458384fc0c7848934f67f3c6d393aaf/reader-v4.pth")
MODEL_SHA256 = "d3bf96b910916d0a9653aaaf11d6033cbc17b3db32c0130a56084917fab8fecb"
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


# A published reader-v4 map exists here and the model never trained on it: our run must reproduce that map.
CONTROL = Job("PHerc0009B", "20250919125754-auto_grown_20250919055754487_inp_hr",
              "8.64um-1.2m-116keV-volume-20250521125136")
# PHerc0172, not among the model's training segments: shows what it does on this scroll by itself.
UNSEEN = Job("PHerc0172", "20251114202035-w081_20251114202035261_flatboi", "7.91um-53keV-volume-20241024131838")
# PHerc0172 w062 WAS a training segment, with the blurry published map as its answer key.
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


def setup(work: Path) -> None:
    """Organizers' code (fixed version), its libraries in their own environment, and the checked model file."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    villa = work / "villa"
    uv = [shutil.which("uv")] if shutil.which("uv") else [sys.executable, "-m", "uv"]

    def sh(*cmd, cwd=None):
        subprocess.run([str(c) for c in cmd], check=True, cwd=cwd)

    if not (villa / ".git").is_dir():
        sh("git", "init", "-q", villa)
        sh("git", "remote", "add", "origin", "https://github.com/ScrollPrize/villa", cwd=villa)
    sh("git", "sparse-checkout", "set", "ink-detection/koine_machines", "vesuvius/src", cwd=villa)
    sh("git", "fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", VILLA_SHA, cwd=villa)
    sh("git", "checkout", "-q", VILLA_SHA, cwd=villa)
    if not env_python(work).is_file():
        sh(*uv, "venv", "-q", "--python", "3.12", work / "env")
    sh(*uv, "pip", "install", "-q", "--python", env_python(work), *PACKAGES)
    model = work / "reader-v4.pth"
    if not model.is_file():
        part = model.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, part)
        part.replace(model)
    check_sha256(model, MODEL_SHA256)
    print("ready")


# ----- run -----
def output_paths(job: Job, out: Path) -> tuple[Path, Path]:
    """(layers read forward, layers read in reverse)"""
    return tuple(Path(out) / map_filename(n, job.scroll, job.segment, job.volume)
                 for n in ("reader-v4", "reader-v4-reverse"))


def check_log(log: str) -> None:
    m = re.search(r"missing_keys=(\d+) unexpected_keys=(\d+)", log)
    if not m or m.groups() != ("0", "0"):
        raise RuntimeError("the model's weights did not load completely, so its map would be noise: "
                           + (m.group(0) if m else "no loading message in the log"))


def run_model(scan: Path, job: Job, work: Path, out: Path, model: Path | None = None, batch: int = 4,
              workers: int | None = None) -> tuple[Path, Path]:
    """Both reading directions; finished maps are not computed again."""
    work, out = Path(work), Path(out)
    fwd, rev = output_paths(job, out)
    if fwd.is_file() and rev.is_file():
        print(f"{job}: already done")
        return fwd, rev
    out.mkdir(parents=True, exist_ok=True)
    tmp = work / "running.tif"
    villa = work / "villa"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(villa / "ink-detection"), str(villa / "vesuvius" / "src")]),
           "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    cmd = [env_python(work), "-m", "koine_machines.inference.infer", scan, model or work / "reader-v4.pth", tmp,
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
    tmp.with_name("running_reverse.tif").replace(rev)
    tmp.replace(fwd)
    return fwd, rev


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


def fetch_published(job: Job, dest: Path, fs=None, bucket: str = BUCKET) -> Path:
    """The published reader-v4 map of a scan."""
    fs = fs or _s3()
    hits = [k for k in fs.glob(f"{bucket}/{job.scroll}/segments/{job.segment}/ink-detection/*reader-v4*.tif")
            if job.volume in k]
    if not hits:
        raise ValueError(f"no published reader-v4 map for {job}")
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
        for p in [p for j in jobs for p in output_paths(j, out) if p.is_file()]:
            z.write(p, p.name)
    return Path(zip_path)
