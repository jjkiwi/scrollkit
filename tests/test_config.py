from pathlib import Path

from scrollkit.config import Settings


def test_default_limit_is_10gb(monkeypatch):
    monkeypatch.delenv("SCROLLKIT_CACHE_GB", raising=False)
    assert Settings.default().cache_limit_bytes == 10 * 1024**3


def test_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv("SCROLLKIT_CACHE_GB", "2")
    monkeypatch.setenv("SCROLLKIT_LABELS_DIR", str(tmp_path))
    s = Settings.default()
    assert s.cache_limit_bytes == 2 * 1024**3
    assert s.labels_dir == Path(tmp_path)
    assert s.bucket == "vesuvius-challenge-open-data"


def test_drive_dir_from_env(monkeypatch, tmp_path):
    monkeypatch.setenv("SCROLLKIT_DRIVE_DIR", str(tmp_path))
    assert Settings.default().drive_dir == tmp_path


def test_drive_dir_default_none(monkeypatch):
    monkeypatch.delenv("SCROLLKIT_DRIVE_DIR", raising=False)
    assert Settings.default().drive_dir is None
