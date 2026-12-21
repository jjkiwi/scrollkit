"""One training round, called from the Colab notebook: snapshot -> train -> predict -> uncertain -> held-out.

Every round is a new numbered folder under `<drive>/runs`; each finished stage is recorded in its
`run.json`, so `resume()` after a dropped Colab session redoes only what is missing. A round left
`running` is marked `failed` when the next round starts.
"""
from __future__ import annotations

import json
import shutil
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from ..drive import next_run_id, runs_dir
from ..export import voxel_um as volume_voxel_um
from ..labels import LabelStore
from .heldout import run_heldout
from .loop import fine_tune
from .model import BASES, build_model, load_base
from .patches import PatchIndex, layer_window
from .predict import predict_map, write_prediction_tif
from .snapshot import snapshot_labels
from .uncertain import uncertain_places

STAGES = ["snapshot", "train", "predict", "uncertain", "heldout"]
OFFSET = 1_000_000          # patch y offset per label store when several stores train together
DEFAULTS = dict(lr=1e-5, epochs=10, batch=64)


# ----- run.json helpers -----
def _meta_path(drive: Path, rid: str) -> Path:
    return runs_dir(drive) / rid / "run.json"


def _read(drive: Path, rid: str) -> dict:
    return json.loads(_meta_path(drive, rid).read_text(encoding="utf-8"))


def _write(drive: Path, rid: str, meta: dict) -> None:
    p = _meta_path(drive, rid)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    tmp.replace(p)


def _fail_stale(drive: Path) -> None:
    root = runs_dir(drive)
    if not root.is_dir():
        return
    for d in root.iterdir():
        p = d / "run.json"
        if not p.is_file():
            continue
        try:
            meta = json.loads(p.read_text(encoding="utf-8"))
        except ValueError:
            continue
        if meta.get("status") == "running":
            meta["status"] = "failed"
            meta["failed_note"] = "left running by an earlier session; marked failed when a new round started"
            p.write_text(json.dumps(meta, indent=1), encoding="utf-8")


# ----- data access -----
def _fetch_volume(key: tuple[str, str, str], dest: Path, bucket: str = "vesuvius-challenge-open-data"):
    """Full-resolution surface volume (depth, H, W) copied once from S3 into a local memmap."""
    import zarr
    from zarr.storage import FsspecStore

    scroll, segment, volume = key
    path = f"s3://{bucket}/{scroll}/segments/{segment}/surface-volumes/{volume}.zarr"
    arr = zarr.open_group(FsspecStore.from_url(path, storage_options={"anon": True}, read_only=True), mode="r")["0"]
    f = Path(dest) / ("__".join(key) + ".u8")
    done = f.with_suffix(".done")
    if done.is_file():
        return np.memmap(f, np.uint8, "r", shape=tuple(arr.shape))
    f.parent.mkdir(parents=True, exist_ok=True)
    mm = np.memmap(f, np.uint8, "w+", shape=tuple(arr.shape))
    for y in range(0, arr.shape[1], 1024):
        a = np.asarray(arr[:, y:y + 1024])
        mm[:, y:y + a.shape[1]] = (a >> 8).astype(np.uint8) if a.dtype == np.uint16 else a
    mm.flush()
    done.touch()
    return np.memmap(f, np.uint8, "r", shape=tuple(arr.shape))


def _interline_from_published(key, shape, voxel_um):
    """Space between text lines (1 = interline) at full resolution, from the published maps' mean."""
    from ..catalog import Catalog
    from ..config import Settings
    from ..predictions import PredictionOverlay
    from ..textlines import band_masks, find_lines

    s = Settings.default()
    cat = Catalog(s)
    info = cat.describe(key[0], key[1])
    maps = [PredictionOverlay.load(cat.fs, s, p, shape) for p in info.predictions]
    if not maps:
        raise ValueError(f"{key[0]}/{key[1]} has no published ink maps to find text lines from")
    lvl = 3
    h8, w8 = -(-shape[0] // 8), -(-shape[1] // 8)
    acc = np.zeros((h8, w8), np.float32)
    for m in maps:
        for ty in range(-(-h8 // 256)):
            for tx in range(-(-w8 // 256)):
                t = m.tile(lvl, ty, tx).astype(np.float32)
                ph, pw = min(256, h8 - ty * 256), min(256, w8 - tx * 256)
                acc[ty * 256:ty * 256 + ph, tx * 256:tx * 256 + pw] += t[:ph, :pw]
    img = (acc / len(maps)).astype(np.uint8)
    model = find_lines(img, img > 0, scale=8, voxel_um=voxel_um)
    _, inter = band_masks(model, img.shape, 8, img > 0)
    return np.repeat(np.repeat(inter, 8, 0), 8, 1)[: shape[0], : shape[1]]


# ----- stages -----
def _stage_snapshot(drive, rid, segments):
    snap_dir = runs_dir(drive) / rid / "labels-snapshot"
    shutil.rmtree(snap_dir, ignore_errors=True)
    snap = snapshot_labels(drive, snap_dir)
    dropped = dict(snap.dropped)
    stores = []
    for k in snap.stores:
        if segments is not None and k not in segments:
            continue
        z = snap_dir.joinpath(*k) / "labels.zarr"
        if not any(p.is_file() for name in ("ink", "notink") for p in (z / name / "c").rglob("*")):
            dropped["/".join(k)] = "no labels painted"   # a scan only opened in the viewer: never downloaded
            continue
        stores.append(k)
    if not stores:
        raise ValueError("no labels to train on: paint ink / not-ink in scrollkit with --drive-dir set, "
                         "wait for 'labels synced', then run again")
    return {"stores": [list(k) for k in stores], "manifest_sha": snap.manifest_sha, "skipped_chunks": snap.skipped,
            "dropped": dropped}


def _labels(drive, rid, key, shape):
    st = LabelStore(runs_dir(drive) / rid / "labels-snapshot", *key, shape)
    return np.asarray(st.ink_array()[:]) > 0, np.asarray(st.notink_array()[:]) > 0


def _stage_train(drive, rid, meta, volumes, interline, model_fn, device, budget_min, lr, epochs, batch):
    readers, idxs, used = [], [], {}
    for k, key in enumerate(map(tuple, meta["stores"])):
        vol = volumes(key)
        depth, h, w = vol.shape
        a, b = layer_window(depth)
        ink, notink = _labels(drive, rid, key, (h, w))
        if meta["settings"]["use_interline_notink"]:
            inter = interline(key, (h, w), volume_voxel_um(key[2]))
            notink = notink | (inter & ~ink)
        used["/".join(key)] = {"ink": int(ink.sum()), "notink": int(notink.sum())}
        valid = vol[depth // 2] > 0
        idx = PatchIndex.build(ink, notink, valid, seed=k)
        off = np.array([k * OFFSET, 0])
        idxs.append(PatchIndex(idx.train + off, idx.val + off, idx.classes))

        def reader(y, x, shift=0, vol=vol, a=a, b=b, ink=ink, notink=notink, depth=depth):
            if a + shift < 0 or b + shift > depth:
                shift = 0
            return vol[a + shift:b + shift, y:y + 64, x:x + 64], ink[y:y + 64, x:x + 64], notink[y:y + 64, x:x + 64]

        readers.append(reader)
    index = PatchIndex(np.concatenate([i.train for i in idxs]), np.concatenate([i.val for i in idxs]),
                       {c: sum(i.classes[c] for i in idxs) for c in ("ink", "notink")})
    if len(index.train) == 0:
        raise ValueError("no training patches: the labels lie outside the papyrus or are too thin "
                         "(a 16 px cell must be at least half covered); paint wider strokes on the surface")

    def reader(y, x, shift=0):
        return readers[y // OFFSET](y % OFFSET, x, shift)

    print(f"training on {len(index.train)} patches ({len(index.val)} held back), budget {budget_min:.0f} min ...")
    model = model_fn()
    rep = fine_tune(model, reader, index, budget_s=budget_min * 60, lr=lr, epochs=epochs, batch=batch, device=device)
    torch.save({"state_dict": {f"backbone.{k}": v.cpu() for k, v in model.backbone.state_dict().items()},
                "cfg": model.cfg}, runs_dir(drive) / rid / "checkpoint.ckpt")
    return model, {"labels_used": used,
                   "val": {"f1": rep.val_f1, "loss": rep.val_loss},
                   "train": {"epochs_done": rep.epochs_done, "stopped_by_budget": rep.stopped_by_budget,
                             "one_class": rep.one_class, "history": rep.history}}


def _stage_predict(drive, rid, meta, model, volumes, device, stride):
    for key in map(tuple, meta["stores"]):
        vol = volumes(key)
        depth, h, w = vol.shape
        a, b = layer_window(depth)
        t0 = time.monotonic()
        pred = predict_map(model, lambda y, x: vol[a:b, y:y + 64, x:x + 64], (h, w), vol[depth // 2] > 0,
                           stride=stride, device=device,
                           progress=lambda d, n: print(f"\r  predicting {'/'.join(key)}: {d}/{n}", end=""))
        print(f"  ({time.monotonic() - t0:.0f} s)")
        write_prediction_tif(runs_dir(drive) / rid / Path(*key) / "prediction.tif", pred)


def _stage_uncertain(drive, rid, meta, volumes):
    import tifffile

    for key in map(tuple, meta["stores"]):
        vol = volumes(key)
        depth, h, w = vol.shape
        d = runs_dir(drive) / rid / Path(*key)
        pred = tifffile.imread(d / "prediction.tif")
        ink, notink = _labels(drive, rid, key, (h, w))
        pts = uncertain_places(pred, ink, notink, volume_voxel_um(key[2]), mid_layer=depth // 2)
        (d / "uncertain.json").write_text(json.dumps(pts, indent=1), encoding="utf-8")


def _stage_heldout(drive, rid, meta, model, model_fn, device, heldout_data, work_dir):
    base_key = "/".join(meta["base"]["repo_file"])
    res = run_heldout(model, drive, device, base_key=base_key, base_model_fn=model_fn, data=heldout_data,
                      cache_dir=Path(work_dir) / "heldout")
    (runs_dir(drive) / rid / "heldout.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


# ----- entry points -----
def _run(drive: Path, rid: str, segments, device, _tiny, _base_ckpt, _volumes, _interline, _heldout_data,
         work_dir, stride, budget_min, lr, epochs, batch):
    meta = _read(drive, rid)
    done = meta.setdefault("stages", [])
    work = Path(work_dir)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if _base_ckpt is None:
        from huggingface_hub import hf_hub_download

        repo, fname = meta["base"]["repo_file"]
        _base_ckpt = hf_hub_download(repo, fname, cache_dir=str(work / "hf"))   # never into the Drive folder
    base_fn = lambda: load_base(Path(_base_ckpt), tiny=_tiny)   # noqa: E731
    volumes_cache: dict = {}

    def volumes(key):
        if key not in volumes_cache:
            volumes_cache[key] = _volumes(key) if _volumes else _fetch_volume(key, work / "volumes")
        return volumes_cache[key]

    def mark(stage, extra=None):
        meta.update(extra or {})
        if stage not in done:
            done.append(stage)
        meta.setdefault("timings", {})[stage] = round(time.time(), 1)
        _write(drive, rid, meta)

    if "snapshot" not in done:
        mark("snapshot", _stage_snapshot(drive, rid, segments))
    model = None
    if "train" not in done:
        model, extra = _stage_train(drive, rid, meta, volumes, _interline or _interline_from_published, base_fn,
                                    device, budget_min, lr, epochs, batch)
        mark("train", extra)
    if model is None:   # resumed after training: reload the fine-tuned weights
        model = load_base(runs_dir(drive) / rid / "checkpoint.ckpt", tiny=_tiny)
    if "predict" not in done:
        _stage_predict(drive, rid, meta, model, volumes, device, stride)
        mark("predict")
    if "uncertain" not in done:
        _stage_uncertain(drive, rid, meta, volumes)
        mark("uncertain")
    if "heldout" not in done:
        _stage_heldout(drive, rid, meta, model, base_fn, device, _heldout_data, work)
        mark("heldout")
    root = runs_dir(drive) / rid
    meta["files"] = {p.relative_to(root).as_posix(): p.stat().st_size for p in
                     [root / "heldout.json", *root.rglob("prediction.tif"), *root.rglob("uncertain.json")]}
    meta["status"] = "done"
    meta["finished"] = datetime.now().isoformat(timespec="seconds")
    _write(drive, rid, meta)
    (runs_dir(drive) / "latest.txt").write_text(rid + "\n", encoding="utf-8")
    held = json.loads((runs_dir(drive) / rid / "heldout.json").read_text(encoding="utf-8"))
    f1 = (meta.get("val") or {}).get("f1")
    print(f"run {rid} done · own check F1 {f1 if f1 is None else round(f1, 3)} · "
          f"PHerc1667 F0.5 base {(held.get('base') or {}).get('f05')} -> {held['run']['f05']}")
    return rid


def train_round(drive: Path, segments: list[tuple[str, str, str]] | None = None, budget_min: float = 30,
                stride: int = 32, use_interline_notink: bool = False, base: str = "july_retreat",
                device: str | None = None, work_dir: Path = Path("/content/scrollkit-work"),
                lr: float = DEFAULTS["lr"], epochs: int = DEFAULTS["epochs"], batch: int = DEFAULTS["batch"],
                _tiny: bool = False, _base_ckpt: Path | None = None, _volumes=None, _interline=None,
                _heldout_data=None) -> str:
    """Start a new training round; returns its run id."""
    drive = Path(drive)
    if base not in BASES:
        raise ValueError(f"unknown base model {base!r}; choose from {sorted(BASES)}")
    _fail_stale(drive)
    rid = next_run_id(runs_dir(drive), datetime.now())
    (runs_dir(drive) / rid).mkdir(parents=True)
    meta = {"id": rid, "created": datetime.now().isoformat(timespec="seconds"), "status": "running", "stages": [],
            "base": {"name": base, "repo_file": list(BASES[base])},
            "settings": {"budget_min": budget_min, "stride": stride, "use_interline_notink": use_interline_notink,
                         "lr": lr, "epochs": epochs, "batch": batch,
                         "segments": [list(s) for s in segments] if segments else None}}
    _write(drive, rid, meta)
    (runs_dir(drive) / "latest-started.txt").write_text(rid + "\n", encoding="utf-8")
    return _run(drive, rid, [tuple(s) for s in segments] if segments else None, device, _tiny, _base_ckpt, _volumes,
                _interline, _heldout_data, work_dir, stride, budget_min, lr, epochs, batch)


def resume(drive: Path, run_id: str, device: str | None = None, work_dir: Path = Path("/content/scrollkit-work"),
           _tiny: bool = False, _base_ckpt: Path | None = None, _volumes=None, _interline=None,
           _heldout_data=None, **_ignored) -> str:
    """Finish a round that stopped part-way, with the settings it was started with."""
    drive = Path(drive)
    meta = _read(drive, run_id)
    if meta.get("status") == "done":
        return run_id
    meta["status"] = "running"
    _write(drive, run_id, meta)
    s = meta["settings"]
    segs = [tuple(x) for x in s["segments"]] if s.get("segments") else None
    return _run(drive, run_id, segs, device, _tiny, _base_ckpt, _volumes, _interline, _heldout_data, work_dir,
                s["stride"], s["budget_min"], s["lr"], s["epochs"], s["batch"])
