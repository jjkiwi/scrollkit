from datetime import datetime

from scrollkit.drive import labels_mirror_dir, manifest_path, next_run_id, runs_dir


def test_layout(tmp_path):
    assert labels_mirror_dir(tmp_path) == tmp_path / "labels"
    assert manifest_path(tmp_path) == tmp_path / "labels-manifest.json"
    assert runs_dir(tmp_path) == tmp_path / "runs"


def test_next_run_id_counts_up(tmp_path):
    (tmp_path / "0001-20270104-1530").mkdir()
    (tmp_path / "junk").mkdir()
    assert next_run_id(tmp_path, datetime(2027, 1, 5, 9, 7)) == "0002-20270105-0907"
    assert next_run_id(tmp_path / "missing", datetime(2027, 1, 5, 9, 7)) == "0001-20270105-0907"
