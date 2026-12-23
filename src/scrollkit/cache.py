"""Size-limited on-disk LRU cache and a zarr store that reads through it."""
from __future__ import annotations

import hashlib
import os
import shutil
import sqlite3
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Iterable

from zarr.storage import FsspecStore, WrapperStore

if TYPE_CHECKING:
    from zarr.abc.store import ByteRequest
    from zarr.core.buffer import Buffer, BufferPrototype

    from .config import Settings


class DiskLRU:
    """Key -> bytes cache on disk, evicting least recently used entries above ``limit_bytes``."""

    def __init__(self, root: Path, limit_bytes: int):
        self.root = Path(root)
        self.limit_bytes = int(limit_bytes)
        self.blobs = self.root / "blobs"
        self.blobs.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.root / "index.sqlite", check_same_thread=False)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS entries (key TEXT PRIMARY KEY, path TEXT, size INTEGER, last_access REAL)"
        )
        self._db.commit()
        self._last = 0.0

    def _now(self) -> float:
        """The time, but never the same twice: the order of uses must survive a coarse clock."""
        self._last = max(time.time(), self._last + 1e-6)
        return self._last

    def _blob_path(self, key: str) -> Path:
        return self.blobs / hashlib.sha1(key.encode()).hexdigest()

    def get(self, key: str) -> bytes | None:
        with self._lock:
            row = self._db.execute("SELECT path FROM entries WHERE key=?", (key,)).fetchone()
            if row is None:
                return None
            try:
                data = Path(row[0]).read_bytes()
            except OSError:
                self._db.execute("DELETE FROM entries WHERE key=?", (key,))
                self._db.commit()
                return None
            self._db.execute("UPDATE entries SET last_access=? WHERE key=?", (self._now(), key))
            self._db.commit()
            return data

    def put(self, key: str, data: bytes) -> None:
        size = len(data)
        if size > self.limit_bytes:
            return
        path = self._blob_path(key)
        with self._lock:
            self._remove(key)
            self._make_room(size)
            tmp = path.with_suffix(f".tmp{threading.get_ident()}")
            tmp.write_bytes(data)
            os.replace(tmp, path)
            self._db.execute(
                "INSERT OR REPLACE INTO entries VALUES (?,?,?,?)", (key, str(path), size, self._now())
            )
            self._db.commit()

    def register_external(self, key: str, path: Path, size: int) -> bool:
        """Account for a file/directory created outside the cache; it is deleted on eviction.

        Returns False (and registers nothing) when it can never fit under the limit."""
        if size > self.limit_bytes:
            return False
        with self._lock:
            self._db.execute("DELETE FROM entries WHERE key=?", (key,))
            self._make_room(size)
            self._db.execute(
                "INSERT OR REPLACE INTO entries VALUES (?,?,?,?)", (key, str(path), int(size), self._now())
            )
            self._db.commit()
        return True

    def touch(self, key: str) -> bool:
        with self._lock:
            cur = self._db.execute("UPDATE entries SET last_access=? WHERE key=?", (self._now(), key))
            self._db.commit()
            return cur.rowcount > 0

    def remove(self, key: str) -> None:
        with self._lock:
            self._remove(key)
            self._db.commit()

    def used_bytes(self) -> int:
        with self._lock:
            return int(self._db.execute("SELECT COALESCE(SUM(size),0) FROM entries").fetchone()[0])

    # --- internals, caller holds the lock ---
    def _remove(self, key: str) -> None:
        row = self._db.execute("SELECT path FROM entries WHERE key=?", (key,)).fetchone()
        if row is not None:
            _delete_path(Path(row[0]))
            self._db.execute("DELETE FROM entries WHERE key=?", (key,))

    def _make_room(self, incoming: int) -> None:
        used = int(self._db.execute("SELECT COALESCE(SUM(size),0) FROM entries").fetchone()[0])
        while used + incoming > self.limit_bytes:
            row = self._db.execute(
                "SELECT key, path, size FROM entries ORDER BY last_access ASC LIMIT 1"
            ).fetchone()
            if row is None:
                break
            _delete_path(Path(row[1]))
            self._db.execute("DELETE FROM entries WHERE key=?", (row[0],))
            used -= row[2]


def _delete_path(p: Path) -> None:
    try:
        if p.is_dir():
            (p / "DONE").unlink(missing_ok=True)   # first, so a half-deleted map never looks complete
            shutil.rmtree(p, ignore_errors=True)
        else:
            p.unlink(missing_ok=True)
    except OSError:
        pass


def _range_key(byte_range: "ByteRequest | None") -> str:
    return "" if byte_range is None else repr(byte_range)


class CachingStore(WrapperStore):
    """Read-through cache in front of any (remote) zarr store."""

    def __init__(self, store, cache: DiskLRU, prefix: str):
        super().__init__(store)
        self._cache = cache
        self._prefix = prefix

    def _ckey(self, key: str, byte_range) -> str:
        return f"{self._prefix}/{key}|{_range_key(byte_range)}"

    async def get(self, key: str, prototype: "BufferPrototype", byte_range: "ByteRequest | None" = None):
        ck = self._ckey(key, byte_range)
        hit = self._cache.get(ck)
        if hit is not None:
            return prototype.buffer.from_bytes(hit)
        if self._cache.get(ck + "|missing") is not None:
            return None
        buf = await self._store.get(key, prototype, byte_range)
        if buf is not None:
            self._cache.put(ck, buf.to_bytes())
        else:
            # remember absent keys (sparse chunks, probe keys) so we do not ask S3 again
            self._cache.put(ck + "|missing", b"")
        return buf

    async def get_partial_values(
        self, prototype: "BufferPrototype", key_ranges: Iterable[tuple[str, "ByteRequest | None"]]
    ) -> list["Buffer | None"]:
        return [await self.get(k, prototype, r) for k, r in key_ranges]


_caches: dict[tuple[str, int], DiskLRU] = {}
_caches_lock = threading.Lock()


def get_cache(settings: "Settings") -> DiskLRU:
    key = (str(Path(settings.cache_dir).resolve()), settings.cache_limit_bytes)
    with _caches_lock:
        if key not in _caches:
            _caches[key] = DiskLRU(Path(settings.cache_dir) / "chunks", settings.cache_limit_bytes)
        return _caches[key]


def open_remote_store(settings: "Settings", path: str) -> CachingStore:
    url = f"s3://{settings.bucket}/{path.strip('/')}"
    remote = FsspecStore.from_url(url, storage_options={"anon": True}, read_only=True)
    return CachingStore(remote, get_cache(settings), prefix=path.strip("/"))
