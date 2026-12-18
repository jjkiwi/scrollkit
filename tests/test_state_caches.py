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
