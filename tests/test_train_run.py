import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timesformer_pytorch")

from scrollkit.drive import runs_dir  # noqa: E402
from scrollkit.labels import LabelStore  # noqa: E402
from scrollkit.mirror import LabelMirror  # noqa: E402
from scrollkit.runs import list_runs  # noqa: E402
from scrollkit.train import run as R  # noqa: E402
from scrollkit.train.heldout import HeldoutData  # noqa: E402
from scrollkit.train.model import build_model  # noqa: E402

KEY = ("S", "seg", "7.91um-53keV-volume-20241024131838")
H, W = 384, 448


def _volume():
    vol = np.full((33, H, W), 60, np.uint8)
    vol[:, 100:140, 40:400] = 180
    return vol


@pytest.fixture
def drive(tmp_path):
    labels, drive = tmp_path / "labels", tmp_path / "drive"
    st = LabelStore(labels, *KEY, (H, W))
    st.apply_stroke("ink", [(60, 120), (380, 120)], 14)
    st.apply_stroke("notink", [(60, 260), (380, 260)], 14)
    st.apply_stroke("notink", [(60, 330), (200, 330)], 10)
    LabelMirror(labels, drive).sync_once()
    return drive


@pytest.fixture
def opts(tmp_path):
    torch.manual_seed(0)
    base = tmp_path / "base.ckpt"
    m = build_model(tiny=True)
    torch.save({"state_dict": {f"backbone.{k}": v for k, v in m.backbone.state_dict().items()}}, base)
    vol = _volume()
    held = HeldoutData(vol[:, :128, :128].copy(), np.zeros((128, 128), np.uint8), np.full((128, 128), 255, np.uint8))
    held.ink[100:128, 40:128] = 255
    return dict(budget_min=0.5, device="cpu", _tiny=True, _base_ckpt=base, _volumes=lambda key: vol,
                _heldout_data=held, work_dir=tmp_path / "work", epochs=1, batch=8)


def test_train_round_writes_complete_run_folder(drive, opts):
    rid = R.train_round(drive, **opts)
    d = runs_dir(drive) / rid
    meta = json.loads((d / "run.json").read_text())
    assert meta["status"] == "done"
    assert meta["stages"] == ["snapshot", "train", "predict", "uncertain", "heldout"]
    assert meta["base"]["name"] == "july_retreat" and len(meta["manifest_sha"]) == 64
    assert meta["labels_used"]["/".join(KEY)]["ink"] > 0
    seg = d.joinpath(*KEY)
    assert (seg / "prediction.tif").is_file() and isinstance(json.loads((seg / "uncertain.json").read_text()), list)
    held = json.loads((d / "heldout.json").read_text())
    assert set(held["run"]) == {"f05", "prauc"} and set(held["base"]) == {"f05", "prauc"}
    assert (d / "checkpoint.ckpt").is_file()
    assert (runs_dir(drive) / "latest.txt").read_text().strip() == rid
    assert [r.id for r in list_runs(drive)] == [rid]


def test_stale_running_run_marked_failed(drive, opts):
    stale = runs_dir(drive) / "0001-20270101-0000"
    stale.mkdir(parents=True)
    (stale / "run.json").write_text(json.dumps({"id": stale.name, "status": "running", "stages": []}))
    rid = R.train_round(drive, **opts)
    assert rid.startswith("0002-")
    assert json.loads((stale / "run.json").read_text())["status"] == "failed"


def test_resume_skips_finished_stages(drive, opts, monkeypatch):
    calls = {"snapshot": 0}
    real_snap = R._stage_snapshot

    def counting(*a, **k):
        calls["snapshot"] += 1
        return real_snap(*a, **k)

    monkeypatch.setattr(R, "_stage_snapshot", counting)

    def boom(*a, **k):
        raise RuntimeError("Colab disconnected")

    monkeypatch.setattr(R, "_stage_predict", boom)
    with pytest.raises(RuntimeError):
        R.train_round(drive, **opts)
    rid = (runs_dir(drive) / "latest-started.txt").read_text().strip()
    meta = json.loads((runs_dir(drive) / rid / "run.json").read_text())
    assert meta["status"] == "running" and meta["stages"] == ["snapshot", "train"]
    monkeypatch.undo()
    monkeypatch.setattr(R, "_stage_snapshot", counting)
    R.resume(drive, rid, **opts)
    meta = json.loads((runs_dir(drive) / rid / "run.json").read_text())
    assert meta["status"] == "done" and calls["snapshot"] == 1


def test_interline_notink_off_by_default_and_recorded(drive, opts):
    rid = R.train_round(drive, **opts)
    assert json.loads((runs_dir(drive) / rid / "run.json").read_text())["settings"]["use_interline_notink"] is False
    seen = []

    def interline(key, shape, voxel_um):
        seen.append(key)
        m = np.zeros(shape, bool)
        m[300:340, :] = True
        return m

    rid2 = R.train_round(drive, use_interline_notink=True, _interline=interline, **opts)
    meta = json.loads((runs_dir(drive) / rid2 / "run.json").read_text())
    assert meta["settings"]["use_interline_notink"] is True and seen == [KEY]
    assert meta["labels_used"]["/".join(KEY)]["notink"] > json.loads(
        (runs_dir(drive) / rid / "run.json").read_text())["labels_used"]["/".join(KEY)]["notink"]


def test_no_labels_fails_clearly(tmp_path, opts):
    drive = tmp_path / "empty"
    LabelMirror(tmp_path / "nolabels", drive).sync_once()
    with pytest.raises(ValueError, match="no labels"):
        R.train_round(drive, **opts)


def test_viewed_only_scan_is_dropped_before_any_download(drive, opts, tmp_path):
    other = ("S", "seg2", "7.91um-53keV-volume-20241024131838")
    labels = tmp_path / "labels"
    LabelStore(labels, *other, (H, W))                    # opened in the viewer, never painted
    LabelMirror(labels, drive).sync_once()
    asked = []
    vol = _volume()

    def volumes(key):
        asked.append(key)
        return vol

    rid = R.train_round(drive, **{**opts, "_volumes": volumes})
    meta = json.loads((runs_dir(drive) / rid / "run.json").read_text())
    assert other not in asked and KEY in asked
    assert meta["dropped"] == {"/".join(other): "no labels painted"}
    assert meta["files"]["/".join(KEY) + "/prediction.tif"] > 0


def test_no_training_patches_fails_instead_of_shipping_the_base(drive, opts):
    blank = np.zeros((33, H, W), np.uint8)                # no papyrus anywhere: every patch is invalid
    with pytest.raises(ValueError, match="no training patches"):
        R.train_round(drive, **{**opts, "_volumes": lambda key: blank})
