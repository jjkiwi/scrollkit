import hashlib
import json
import threading

import pytest

from scrollkit.drive import labels_mirror_dir, manifest_path
from scrollkit.labels import LabelStore
from scrollkit.mirror import LabelMirror
from scrollkit.train.snapshot import snapshot_labels

KEY = ("S", "seg", "vol")


def _mirrored(tmp_path):
    labels, drive = tmp_path / "labels", tmp_path / "drive"
    st = LabelStore(labels, *KEY, (1200, 1300))
    st.apply_stroke("ink", [(100, 100)], 10)
    st.apply_stroke("notink", [(900, 900)], 10)
    LabelMirror(labels, drive).sync_once()
    return drive


def _a_chunk(drive):
    man = json.loads(manifest_path(drive).read_text())
    rel = next(k for k in man["chunks"] if "/c/" in k)
    return rel, labels_mirror_dir(drive) / rel


def test_snapshot_copies_tree_and_opens(tmp_path):
    drive = _mirrored(tmp_path)
    snap = snapshot_labels(drive, tmp_path / "snap", wait_s=0.2, poll_s=0.05)
    assert snap.stores == [KEY] and snap.skipped == []
    assert len(snap.manifest_sha) == 64
    st = LabelStore(tmp_path / "snap", *KEY, (1200, 1300))
    assert st.ink_array()[100, 100] > 0 and st.notink_array()[900, 900] > 0


def test_snapshot_copies_only_manifest_matching_chunks(tmp_path):
    drive = _mirrored(tmp_path)
    rel, f = _a_chunk(drive)
    f.write_bytes(b"torn")                                 # Drive still uploading a newer version
    snap = snapshot_labels(drive, tmp_path / "snap", wait_s=0.2, poll_s=0.05)
    assert rel in snap.skipped
    assert not (tmp_path / "snap" / rel).exists()


def test_snapshot_waits_for_lagging_chunk(tmp_path):
    drive = _mirrored(tmp_path)
    rel, f = _a_chunk(drive)
    good = f.read_bytes()
    f.write_bytes(b"torn")
    threading.Timer(0.1, f.write_bytes, args=(good,)).start()
    snap = snapshot_labels(drive, tmp_path / "snap", wait_s=3, poll_s=0.05)
    assert snap.skipped == []
    assert hashlib.sha256((tmp_path / "snap" / rel).read_bytes()).hexdigest() == hashlib.sha256(good).hexdigest()


def test_snapshot_without_manifest_fails_clearly(tmp_path):
    with pytest.raises(FileNotFoundError, match="labels-manifest.json"):
        snapshot_labels(tmp_path, tmp_path / "snap")


def test_store_missing_zarr_metadata_is_dropped_not_crashed(tmp_path):
    drive = _mirrored(tmp_path)
    meta = labels_mirror_dir(drive) / "S/seg/vol/labels.zarr/ink/zarr.json"
    meta.unlink()                                          # Drive has not uploaded it yet
    snap = snapshot_labels(drive, tmp_path / "snap", wait_s=0.1, poll_s=0.05)
    assert snap.stores == []
    assert "S/seg/vol/labels.zarr/ink/zarr.json" in snap.skipped
    assert snap.dropped == {"S/seg/vol": "zarr metadata not synced yet"}
