"""Mirror scrollkit's label chunks into the shared Drive folder, with a hash manifest written last.

Labels stay on the local disk (fast painting); Colab reads the mirror and trusts only files whose
sha256 matches `labels-manifest.json`, so a half-synced chunk is never used for training.
Nothing on Drive is ever deleted.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .drive import labels_mirror_dir, manifest_path


@dataclass
class SyncResult:
    copied: int
    unchanged: int
    error: str | None
    at: float


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _atomic_write(dst: Path, write) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.tmp-{uuid.uuid4().hex[:8]}")
    try:
        write(tmp)
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            tmp.unlink()



def _is_temp(name: str) -> bool:
    """zarr's in-flight '<chunk>.<uuid>.partial' and our own '.tmp' files are never mirrored."""
    return name.endswith((".partial", ".tmp")) or ".tmp-" in name

class LabelMirror:
    def __init__(self, labels_dir: Path, drive_dir: Path):
        self.labels_dir = Path(labels_dir)
        self.drive_dir = Path(drive_dir)
        self._index: dict[str, tuple[int, int, str]] = {}   # rel -> (size, mtime_ns, sha) of what is on Drive
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last: SyncResult | None = None

    # ----- one pass -----
    def _stores(self):
        """(rel store dir 'scroll/segment/volume', abs dir) for every label store."""
        if not self.labels_dir.is_dir():
            return
        for meta in sorted(self.labels_dir.glob("*/*/*/meta.json")):
            d = meta.parent
            if (d / "labels.zarr").is_dir():
                yield d.relative_to(self.labels_dir).as_posix(), d

    def sync_once(self) -> SyncResult:
        with self._lock:
            copied = unchanged = 0
            try:
                dst_root = labels_mirror_dir(self.drive_dir)
                chunks: dict[str, str] = {}
                metas: dict[str, dict] = {}
                for rel_store, d in self._stores():
                    try:   # one short read: a second open handle would make a stroke's meta replace fail on Windows
                        meta_bytes = (d / "meta.json").read_bytes()
                    except FileNotFoundError:
                        continue
                    metas[rel_store] = json.loads(meta_bytes)
                    for f in sorted((d / "labels.zarr").rglob("*")):
                        if _is_temp(f.name):
                            continue
                        try:
                            if not f.is_file():
                                continue
                            stt = f.stat()
                            rel = f"{rel_store}/{f.relative_to(d).as_posix()}"
                            known = self._index.get(rel)
                            if known and known[:2] == (stt.st_size, stt.st_mtime_ns) and (dst_root / rel).exists():
                                chunks[rel] = known[2]
                                unchanged += 1
                                continue
                            data = f.read_bytes()
                            after = f.stat()
                        except FileNotFoundError:
                            continue   # renamed or removed by zarr mid-pass: next pass sees the final file
                        if (after.st_size, after.st_mtime_ns) != (stt.st_size, stt.st_mtime_ns):
                            continue   # a stroke is writing this chunk right now: take it on the next pass
                        sha = hashlib.sha256(data).hexdigest()
                        dst = dst_root / rel
                        if not (known and known[2] == sha and dst.exists()):
                            _atomic_write(dst, lambda t, data=data: t.write_bytes(data))
                            copied += 1
                        else:
                            unchanged += 1
                        self._index[rel] = (stt.st_size, stt.st_mtime_ns, sha)
                        chunks[rel] = sha
                    meta_dst = dst_root / rel_store / "meta.json"
                    _atomic_write(meta_dst, lambda t, b=meta_bytes: t.write_bytes(b))
                manifest = {"version": 1, "written": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                            "chunks": chunks, "meta": metas}
                _atomic_write(manifest_path(self.drive_dir),
                              lambda t: t.write_text(json.dumps(manifest, indent=1), encoding="utf-8"))
                res = SyncResult(copied, unchanged, None, time.time())
            except Exception as e:   # Drive offline, folder missing, permission error: report and retry later
                res = SyncResult(copied, unchanged, f"{type(e).__name__}: {e}", time.time())
            self._last = res
            return res

    # ----- background -----
    def start(self, period: float = 30.0) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()

        def loop():
            while not self._stop.is_set():
                self.sync_once()
                self._stop.wait(period)

        self._thread = threading.Thread(target=loop, name="scrollkit-label-mirror", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=10)

    def status(self) -> dict:
        r = self._last
        return {"enabled": True, "last_sync": r.at if r else None, "copied": r.copied if r else 0,
                "error": r.error if r else None}
