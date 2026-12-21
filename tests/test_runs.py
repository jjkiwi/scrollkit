import json

from scrollkit.runs import list_runs, run_prediction, run_uncertain

KEY = ("S", "seg", "vol")


def make_run(drive, rid, status="done", pred=True, uncertain=None, heldout=None, run_json=None):
    d = drive / "runs" / rid
    d.mkdir(parents=True)
    body = run_json if run_json is not None else json.dumps({
        "id": rid, "created": "2027-01-04T15:30:00", "status": status, "settings": {"lr": 1e-5},
        "labels_used": {"S/seg/vol": {"ink": 10, "notink": 5}}, "val": {"f1": 0.5}})
    (d / "run.json").write_text(body)
    seg = d.joinpath(*KEY)
    seg.mkdir(parents=True)
    if pred:
        (seg / "prediction.tif").write_bytes(b"x")
    if uncertain is not None:
        (seg / "uncertain.json").write_text(json.dumps(uncertain))
    if heldout is not None:
        (d / "heldout.json").write_text(json.dumps(heldout))
    return d


def test_list_runs_skips_running_failed_and_malformed(tmp_path):
    make_run(tmp_path, "0001-20270104-1530")
    make_run(tmp_path, "0002-20270104-1600", status="running")
    make_run(tmp_path, "0003-20270104-1700", status="failed")
    make_run(tmp_path, "0004-20270104-1800", run_json="{not json")
    make_run(tmp_path, "0005-20270105-0900", heldout={"segment": "h", "base": {"f05": 0.4, "prauc": 0.5},
                                                     "run": {"f05": 0.45, "prauc": 0.55}})
    runs = list_runs(tmp_path)
    assert [r.id for r in runs] == ["0005-20270105-0900", "0001-20270104-1530"]
    assert runs[0].heldout["run"]["f05"] == 0.45 and runs[0].base_heldout["f05"] == 0.4
    assert runs[1].heldout is None and runs[1].labels_used["S/seg/vol"]["ink"] == 10


def test_list_runs_without_runs_dir(tmp_path):
    assert list_runs(tmp_path / "nope") == []


def test_run_prediction_path_and_missing(tmp_path):
    make_run(tmp_path, "0001-20270104-1530")
    make_run(tmp_path, "0002-20270104-1600", pred=False)
    assert run_prediction(tmp_path, "0001-20270104-1530", *KEY).name == "prediction.tif"
    assert run_prediction(tmp_path, "0002-20270104-1600", *KEY) is None
    assert run_prediction(tmp_path, "0001-20270104-1530", "S", "seg", "other") is None
    assert run_prediction(tmp_path, "../x", *KEY) is None


def test_run_uncertain(tmp_path):
    pts = [{"x": 1, "y": 2, "layer": 16, "p": 0.5, "why": "in a line"}]
    make_run(tmp_path, "0001-20270104-1530", uncertain=pts)
    assert run_uncertain(tmp_path, "0001-20270104-1530", *KEY) == pts
    assert run_uncertain(tmp_path, "0001-20270104-1530", "S", "seg", "other") == []


def test_done_run_hidden_until_its_files_have_synced(tmp_path):
    import json as _json

    from scrollkit.drive import runs_dir
    from scrollkit.runs import list_runs

    d = runs_dir(tmp_path) / "0001-20270104-1530"
    (d / "S" / "seg" / "v").mkdir(parents=True)
    (d / "run.json").write_text(_json.dumps({"id": d.name, "status": "done",
                                             "files": {"S/seg/v/prediction.tif": 5, "heldout.json": 2}}))
    assert list_runs(tmp_path) == []                      # Drive delivered run.json first
    (d / "S/seg/v/prediction.tif").write_bytes(b"12")
    (d / "heldout.json").write_text("{}")
    assert list_runs(tmp_path) == []                      # prediction still partial
    (d / "S/seg/v/prediction.tif").write_bytes(b"12345")
    assert [r.id for r in list_runs(tmp_path)] == [d.name]
