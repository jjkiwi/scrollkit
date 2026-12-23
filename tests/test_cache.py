import threading

import numpy as np
import zarr
from zarr.storage import LocalStore

from scrollkit.cache import CachingStore, DiskLRU


def test_put_get_roundtrip(tmp_path):
    c = DiskLRU(tmp_path, 1000)
    c.put("a", b"hello")
    assert c.get("a") == b"hello"
    assert c.get("missing") is None


def test_evicts_least_recently_used(tmp_path):
    c = DiskLRU(tmp_path, 300)
    for k in "abc":
        c.put(k, bytes(100))
    assert c.get("a") is not None
    c.put("d", bytes(100))
    assert c.get("b") is None
    assert c.get("a") is not None
    assert c.used_bytes() <= 300


def test_uses_within_one_clock_tick_keep_their_order(tmp_path, monkeypatch):
    """The Windows clock may stand still for 16 ms; the least recently used entry must go all the same."""
    monkeypatch.setattr("scrollkit.cache.time.time", lambda: 1000.0)
    c = DiskLRU(tmp_path, 300)
    for k in "zyx":
        c.put(k, bytes(100))
    c.touch("z")
    c.get("y")
    c.put("d", bytes(100))
    assert c.get("x") is None and c.get("z") is not None


def test_item_larger_than_limit_not_stored(tmp_path):
    c = DiskLRU(tmp_path, 300)
    c.put("big", bytes(400))
    assert c.get("big") is None
    assert c.used_bytes() == 0


def test_concurrent_puts_stay_under_limit(tmp_path):
    c = DiskLRU(tmp_path, 1000)

    def work(t):
        for i in range(50):
            key = f"{t}-{i}"
            data = bytes([t]) * 64
            c.put(key, data)
            got = c.get(key)
            assert got is None or got == data

    threads = [threading.Thread(target=work, args=(t,)) for t in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert c.used_bytes() <= 1000
    on_disk = sum(p.stat().st_size for p in (tmp_path / "blobs").iterdir())
    assert on_disk <= 1000


def test_persists_across_instances(tmp_path):
    DiskLRU(tmp_path, 1000).put("k", b"v")
    assert DiskLRU(tmp_path, 1000).get("k") == b"v"


class CountingStore(LocalStore):
    calls = 0

    async def get(self, key, prototype, byte_range=None):
        if not key.endswith("zarr.json"):
            CountingStore.calls += 1
        return await super().get(key, prototype, byte_range)


def test_caching_store_hits_cache(tmp_path):
    data = np.arange(64 * 64, dtype=np.uint8).reshape(64, 64)
    zarr.create_array(LocalStore(tmp_path / "arr"), data=data, chunks=(32, 32))
    inner = CountingStore(tmp_path / "arr", read_only=True)
    store = CachingStore(inner, DiskLRU(tmp_path / "cache", 10**7), prefix="arr")
    a = zarr.open_array(store, mode="r")
    np.testing.assert_array_equal(a[:], data)
    first = CountingStore.calls
    assert first > 0
    b = zarr.open_array(store, mode="r")
    np.testing.assert_array_equal(b[:], data)
    assert CountingStore.calls == first
