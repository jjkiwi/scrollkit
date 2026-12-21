import hashlib
import json
import os

from scrollkit.drive import labels_mirror_dir, manifest_path
from scrollkit.labels import LabelStore
from scrollkit.mirror import LabelMirror

KEY = ("S", "seg", "vol")


def _store(labels):
    return LabelStore(labels, *KEY, (1200, 1300))


def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_sync_copies_new_and_changed_chunks_only(tmp_path):
    labels, drive = tmp_path / "labels", tmp_path / "drive"
    st = _store(labels)
    st.apply_stroke("ink", [(100, 100), (120, 110)], 8)
    m = LabelMirror(labels, drive)
    first = m.sync_once()
    assert first.error is None and first.copied > 0
    assert m.sync_once().copied == 0
    st.apply_stroke("notink", [(1100, 1100)], 5)          # a different 512 px chunk
    third = m.sync_once()
    assert 1 <= third.copied <= 3                           # the touched chunk (+ meta.json)
    mirrored = labels_mirror_dir(drive) / "S" / "seg" / "vol" / "labels.zarr"
    assert any(mirrored.rglob("*"))


def test_manifest_written_last_and_matches_files(tmp_path):
    labels, drive = tmp_path / "labels", tmp_path / "drive"
    _store(labels).apply_stroke("ink", [(300, 300)], 10)
    LabelMirror(labels, drive).sync_once()
    man = json.loads(manifest_path(drive).read_text())
    assert man["version"] == 1 and man["chunks"]
    root = labels_mirror_dir(drive)
    mt = manifest_path(drive).stat().st_mtime_ns
    for rel, h in man["chunks"].items():
        f = root / rel
        assert _sha(f) == h
        assert f.stat().st_mtime_ns <= mt
    assert man["meta"]["S/seg/vol"]["shape"] == [1200, 1300]


def test_copy_is_atomic(tmp_path, monkeypatch):
    labels, drive = tmp_path / "labels", tmp_path / "drive"
    _store(labels).apply_stroke("ink", [(300, 300)], 10)
    calls = []
    real = os.replace

    def spy(a, b):
        calls.append((str(a), str(b)))
        return real(a, b)

    monkeypatch.setattr("scrollkit.mirror.os.replace", spy)
    LabelMirror(labels, drive).sync_once()
    assert calls and all(".tmp-" in a for a, _ in calls)
    assert calls[-1][1].endswith("labels-manifest.json")
    assert not [p for p in drive.rglob("*") if ".tmp-" in p.name]


def test_drive_missing_reports_error_and_recovers(tmp_path):
    labels = tmp_path / "labels"
    _store(labels).apply_stroke("ink", [(300, 300)], 10)
    blocker = tmp_path / "notadir"
    blocker.write_text("x")                                 # a file where the Drive folder's parent should be
    m = LabelMirror(labels, blocker / "drive")
    r = m.sync_once()
    assert r.error and m.status()["error"]
    blocker.unlink()
    blocker.mkdir()
    r = m.sync_once()
    assert r.error is None and r.copied > 0 and m.status()["error"] is None


def test_never_deletes_on_drive(tmp_path):
    labels, drive = tmp_path / "labels", tmp_path / "drive"
    _store(labels).apply_stroke("ink", [(300, 300)], 10)
    extra = labels_mirror_dir(drive) / "other" / "keep.bin"
    extra.parent.mkdir(parents=True)
    extra.write_bytes(b"1")
    LabelMirror(labels, drive).sync_once()
    assert extra.exists()


def test_file_changing_during_read_is_left_for_next_sync(tmp_path, monkeypatch):
    labels, drive = tmp_path / "labels", tmp_path / "drive"
    _store(labels).apply_stroke("ink", [(300, 300)], 10)
    from pathlib import Path
    real = Path.read_bytes

    def busy_read(self):
        data = real(self)
        if "labels.zarr" in self.as_posix() and "/c/" in self.as_posix():
            os.utime(self, ns=(self.stat().st_atime_ns, self.stat().st_mtime_ns + 10_000_000))   # a stroke lands meanwhile
        return data

    monkeypatch.setattr(Path, "read_bytes", busy_read)
    m = LabelMirror(labels, drive)
    m.sync_once()
    man = json.loads(manifest_path(drive).read_text())
    assert not [k for k in man["chunks"] if "/c/" in k]
    monkeypatch.setattr(Path, "read_bytes", real)
    m.sync_once()
    man = json.loads(manifest_path(drive).read_text())
    assert [k for k in man["chunks"] if "/c/" in k]


def test_mirror_reads_meta_once_and_never_copies_the_live_file(tmp_path, monkeypatch):
    """Windows: a second handle on meta.json while a stroke replaces it makes the stroke fail."""
    import scrollkit.mirror as M

    labels, drive = tmp_path / "labels", tmp_path / "drive"
    _store(labels).apply_stroke("ink", [(100, 100)], 8)
    monkeypatch.setattr(M.shutil, "copyfile", lambda *a, **k: (_ for _ in ()).throw(AssertionError("copyfile")))
    res = LabelMirror(labels, drive).sync_once()
    assert res.error is None
    assert json.loads((labels_mirror_dir(drive) / "S/seg/vol/meta.json").read_text())


def test_save_meta_retries_when_windows_holds_the_file(tmp_path, monkeypatch):
    import pathlib

    st = _store(tmp_path / "labels")
    real = pathlib.Path.replace
    fails = {"n": 2}

    def flaky(self, target):
        if fails["n"] and self.name == "meta.tmp":         # only the label meta replace, not zarr's own
            fails["n"] -= 1
            raise PermissionError(5, "Access is denied")
        return real(self, target)

    monkeypatch.setattr(pathlib.Path, "replace", flaky)
    st.apply_stroke("ink", [(100, 100)], 8)                # must not raise
    assert fails["n"] == 0


def test_mirror_skips_temp_files_and_vanished_files(tmp_path, monkeypatch):
    import pathlib

    labels, drive = tmp_path / "labels", tmp_path / "drive"
    st = _store(labels)
    st.apply_stroke("ink", [(100, 100)], 8)
    st.apply_stroke("notink", [(1100, 1100)], 8)
    z = labels / "S/seg/vol/labels.zarr"
    (z / "ink" / "c" / "0" / "0.1234abcd.partial").write_bytes(b"half")
    gone = next(p for p in (z / "notink").rglob("*") if p.is_file() and "c" in p.parts)
    real = pathlib.Path.read_bytes

    def vanish(self):
        if self == gone:
            raise FileNotFoundError(2, "renamed by zarr", str(self))
        return real(self)

    monkeypatch.setattr(pathlib.Path, "read_bytes", vanish)
    res = LabelMirror(labels, drive).sync_once()
    assert res.error is None
    man = json.loads(manifest_path(drive).read_text())
    assert not any(k.endswith(".partial") for k in man["chunks"])
    assert any("/ink/c/" in k for k in man["chunks"])
