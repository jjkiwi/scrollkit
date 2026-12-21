"""Held-out check: does the fine-tuned model still find ink on a scroll it never saw (PHerc1667)?

PHerc1667's official labels exist only on a 2.399 um volume, while the model works at 7.91 um. The
segment is read at the pyramid level nearest 7.91 um in-plane (9.596 um) and resampled along depth to
33 layers at 7.91 um around the middle layer. The score is a trend indicator, not an absolute quality.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..drive import runs_dir

# Smallest supervised area among the six labelled PHerc1667 segments (about 20 M px at 2.4 um, ~21 k ink px
# at 1/16) that still has text; checked 2026-12-21. Labels and volume share the 2.399 um pixel grid.
_SEG = "PHerc1667/segments/20251208130119-w028_20251208130119156_flatboi"
HELDOUT = {
    "scroll": "PHerc1667",
    "segment": "20251208130119-w028_20251208130119156_flatboi",
    "volume": f"{_SEG}/surface-volumes/2.399um-0.22m-78keV-volume-20251217075048.zarr",
    "labels": f"{_SEG}/ink-labels/2.399um-volume-20251217075048/20260918",
    "voxel_um": 2.399,
}
TARGET_UM = 7.91
OUT_LAYERS = 33
MAX_BYTES = 2 * 1024**3   # cap on the resampled (33-layer) box kept in memory
STRIP = 512


def pick_level(level_um: list[float], target_um: float = TARGET_UM) -> int:
    return int(np.argmin([abs(u - target_um) for u in level_um]))


def resample_depth(stack: np.ndarray, src_um: float, dst_um: float, n_out: int = OUT_LAYERS) -> np.ndarray:
    """Linear resampling along axis 0 to `n_out` layers spaced `dst_um`, centred on the middle layer."""
    d = stack.shape[0]
    mid = (d - 1) / 2
    pos = mid + (np.arange(n_out) - n_out // 2) * dst_um / src_um
    if pos[0] < 0 or pos[-1] > d - 1:
        raise ValueError(f"{d} layers at {src_um} um cannot give {n_out} layers at {dst_um} um")
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, d - 1)
    f = (pos - lo).astype(np.float32)[:, None, None]
    out = stack[lo].astype(np.float32) * (1 - f) + stack[hi].astype(np.float32) * f
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def scores(pred: np.ndarray, ink: np.ndarray, supervised: np.ndarray) -> dict:
    """F0.5 at p >= 0.5 and area under the precision-recall curve, over supervised pixels only."""
    m = supervised > 0
    p = pred[m].astype(np.int64)
    y = ink[m] > 0
    npos = int(y.sum())
    if npos == 0 or not m.any():
        return {"f05": 0.0, "prauc": 0.0}
    hp = np.bincount(p[y], minlength=256)
    hn = np.bincount(p[~y], minlength=256)
    tp = np.cumsum(hp[::-1])            # predicted positive at threshold t = 255..0
    fp = np.cumsum(hn[::-1])
    prec = tp / np.maximum(tp + fp, 1)
    rec = tp / npos
    prauc = float(np.sum(np.diff(np.concatenate([[0.0], rec])) * prec))
    t = 255 - 128                        # index of threshold 128 in the reversed cumsum
    P, R = prec[t], rec[t]
    b2 = 0.25
    f05 = float((1 + b2) * P * R / (b2 * P + R)) if (P + R) > 0 else 0.0
    return {"f05": round(f05, 4), "prauc": round(prauc, 4)}


@dataclass
class HeldoutData:
    stack: np.ndarray      # (33, h, w) uint8 at ~7.91 um
    ink: np.ndarray        # (h, w)
    supervised: np.ndarray


def load_heldout(cache_dir: Path, bucket: str = "vesuvius-challenge-open-data", _open=None, _on_read=None) -> HeldoutData:
    """Read the supervised bounding box of the pinned segment from S3 (cached as .npz in `cache_dir`)."""
    cache = Path(cache_dir) / "heldout-PHerc1667-w028.npz"
    if cache.is_file():
        z = np.load(cache)
        return HeldoutData(z["stack"], z["ink"], z["supervised"])
    def grp(path):
        if _open is not None:
            return _open(path)
        import zarr
        from zarr.storage import FsspecStore

        return zarr.open_group(FsspecStore.from_url(f"s3://{bucket}/{path}", storage_options={"anon": True},
                                                    read_only=True), mode="r")

    vol = grp(HELDOUT["volume"])
    scales = [d["coordinateTransformations"][0]["scale"][-1] for d in vol.attrs["multiscales"][0]["datasets"]]
    lvl = pick_level(scales)
    sup = np.asarray(grp(HELDOUT["labels"] + "/supervision.zarr")[str(lvl)][:])
    ys, xs = np.nonzero(sup)
    if not len(ys):
        raise ValueError("held-out segment has no supervised pixels")
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    arr = vol[str(lvl)]
    if OUT_LAYERS * (y1 - y0) * (x1 - x0) > MAX_BYTES:
        raise ValueError(f"held-out box {(y1 - y0)}x{(x1 - x0)}x{OUT_LAYERS} is larger than {MAX_BYTES} bytes")
    # read in row strips (all 109 layers of the whole box would be ~3.5 GB), only where there is supervision
    stack = np.zeros((OUT_LAYERS, y1 - y0, x1 - x0), np.uint8)
    for sy in range(y0, y1, STRIP):
        ey = min(sy + STRIP, y1)
        cols = np.nonzero(sup[sy:ey, x0:x1].any(axis=0))[0]
        if not len(cols):
            continue
        cx0, cx1 = x0 + cols.min(), x0 + cols.max() + 1
        part = np.asarray(arr[:, sy:ey, cx0:cx1])
        if _on_read:
            _on_read((sy, ey, cx0, cx1))
        stack[:, sy - y0:ey - y0, cx0 - x0:cx1 - x0] = resample_depth(part, HELDOUT["voxel_um"], TARGET_UM)
    ink = np.asarray(grp(HELDOUT["labels"] + "/inklabels.zarr")[str(lvl)][y0:y1, x0:x1])
    data = HeldoutData(stack, ink, sup[y0:y1, x0:x1])
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, stack=data.stack, ink=data.ink, supervised=data.supervised)
    return data


def _predict(model, data: HeldoutData, device, stride: int) -> np.ndarray:
    from .patches import layer_window
    from .predict import predict_map

    a, b = layer_window(data.stack.shape[0])
    return predict_map(model, lambda y, x: data.stack[a:b, y:y + 64, x:x + 64], data.ink.shape,
                       data.supervised > 0, stride=stride, device=device)


def run_heldout(model, drive: Path, device, base_key: str, base_model_fn=None, cache_base: bool = True,
                data: HeldoutData | None = None, cache_dir: Path | None = None, stride: int = 32) -> dict:
    """Score `model`, and the base model (cached on Drive per `base_key`), on the held-out segment."""
    data = data or load_heldout(cache_dir or Path("/content/scrollkit-heldout"))
    run = scores(_predict(model, data, device, stride), data.ink, data.supervised)
    base_file = runs_dir(drive) / "heldout-base.json"
    cached = {}
    if cache_base and base_file.is_file():
        try:
            cached = json.loads(base_file.read_text(encoding="utf-8"))
        except ValueError:
            cached = {}
    base = cached.get(base_key)
    if base is None and base_model_fn is not None:
        base = scores(_predict(base_model_fn(), data, device, stride), data.ink, data.supervised)
        if cache_base:
            cached[base_key] = base
            base_file.parent.mkdir(parents=True, exist_ok=True)
            base_file.write_text(json.dumps(cached, indent=1), encoding="utf-8")
    return {"segment": f"{HELDOUT['scroll']}/{HELDOUT['segment']}", "base": base, "run": run}
