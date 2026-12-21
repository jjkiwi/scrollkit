"""Copy a consistent snapshot of the mirrored labels from Drive to local disk.

Only files whose sha256 matches `labels-manifest.json` are copied; a file still being synced is
re-checked for up to `wait_s` seconds, then skipped and reported.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from ..drive import labels_mirror_dir, manifest_path


@dataclass
class Snapshot:
    stores: list[tuple[str, str, str]]
    manifest_sha: str
    skipped: list[str] = field(default_factory=list)
    dropped: dict[str, str] = field(default_factory=dict)   # store key -> why it was left out


def snapshot_labels(drive: Path, dest: Path, wait_s: float = 120, poll_s: float = 5) -> Snapshot:
    mpath = manifest_path(drive)
    if not mpath.is_file():
        raise FileNotFoundError(f"{mpath} not found: is scrollkit running with --drive-dir and synced at least once?")
    raw = mpath.read_bytes()
    man = json.loads(raw)
    src_root, dest = labels_mirror_dir(drive), Path(dest)
    pending = dict(man.get("chunks", {}))
    deadline = time.monotonic() + wait_s
    while True:
        for rel, sha in list(pending.items()):
            src = src_root / rel
            try:
                data = src.read_bytes()
            except OSError:
                continue
            if hashlib.sha256(data).hexdigest() != sha:
                continue
            out = dest / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)
            del pending[rel]
        if not pending or time.monotonic() >= deadline:
            break
        time.sleep(poll_s)
    stores, dropped = [], {}
    missing_meta = {rel.split("/labels.zarr/")[0] for rel in pending
                    if rel.rsplit("/", 1)[-1] in ("zarr.json", ".zarray", ".zgroup", ".zattrs")}
    for key, meta in sorted(man.get("meta", {}).items()):
        parts = tuple(key.split("/"))
        d = dest.joinpath(*parts)
        if key in missing_meta:   # without its zarr metadata the store cannot be opened at all
            dropped[key] = "zarr metadata not synced yet"
            continue
        if not (d / "labels.zarr").is_dir():
            continue
        (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        stores.append(parts)
    return Snapshot(stores, hashlib.sha256(raw).hexdigest(), sorted(pending), dropped)
