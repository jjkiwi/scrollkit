"""Review minors #8, #9, #12, #13: bounded memory and caches that neither repeat work nor go stale."""
import threading
import time

import numpy as np

from scrollkit.server.state import LineState, _LRU, line_cache_path
from scrollkit.textlines import LineModel


def test_lru_builds_each_key_once_under_concurrency():
    lru, calls = _LRU(4), []

    def make():
        calls.append(1)
        time.sleep(0.2)
        return object()
    out = []
    ts = [threading.Thread(target=lambda: out.append(lru.get_or_create("k", make))) for _ in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(calls) == 1 and len({id(o) for o in out}) == 1


def test_lru_stores_the_object_before_letting_waiters_go():
    """The builder used to release the key first and store the object later: a thread in between built it again."""
    lru, calls = _LRU(4), []
    built, second_done = threading.Event(), threading.Event()

    class Gate:
        """The cache's lock; stops the builder whenever it comes back for the lock after giving up the key."""
        lock = threading.Lock()

        def __enter__(self):
            if threading.current_thread().name == "builder" and calls and "k" not in lru._making:
                built.set()
                second_done.wait(30)
            self.lock.acquire()

        def __exit__(self, *_):
            self.lock.release()

    lru.lock = Gate()

    def make():
        calls.append(1)
        return object()

    out = []

    def first():
        out.append(lru.get_or_create("k", make))
        built.set()

    t = threading.Thread(target=first, name="builder")
    t.start()
    assert built.wait(30)
    out.append(lru.get_or_create("k", make))
    second_done.set()
    t.join()
    assert len(calls) == 1 and out[0] is out[1]


def test_line_state_keeps_few_compact_thresholds():
    mean = np.random.default_rng(0).integers(0, 255, (300, 300)).astype(np.uint8)
    inter = np.ones_like(mean, bool)
    ls = LineState(LineModel(50.0, 10.0, [], 8), 8, mean, inter, inter)
    for q in (0.9, 0.95, 0.98, 0.99):
        t = ls.threshold(q)
    assert t.dtype == np.uint8 and len(ls.thresholds) <= 2


def test_line_cache_path_changes_with_predictions_and_version(tmp_path):
    a = line_cache_path(tmp_path, "S", "g", "v", ["p.tif", "q.tif"])
    assert a == line_cache_path(tmp_path, "S", "g", "v", ["q.tif", "p.tif"])
    assert a != line_cache_path(tmp_path, "S", "g", "v", ["p.tif"])
