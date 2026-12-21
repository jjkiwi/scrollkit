import numpy as np
import pytest
import zarr
from zarr.storage import LocalStore

torch = pytest.importorskip("torch")

from scrollkit.predictions import _convert  # noqa: E402
from scrollkit.train.predict import predict_map, write_prediction_tif  # noqa: E402


class Const(torch.nn.Module):
    def __init__(self, logit):
        super().__init__()
        self.logit = logit

    def forward(self, x):
        return torch.full((x.shape[0], 1, 4, 4), float(self.logit))


def _reader(y, x):
    return np.full((26, 64, 64), 100, np.uint8)


def test_predict_map_blends_without_seams():
    valid = np.ones((300, 410), bool)
    valid[:, 350:] = False
    out = predict_map(Const(0.0), _reader, (300, 410), valid, stride=32, batch=7)
    assert out.dtype == np.uint8 and out.shape == (300, 410)
    inside = out[:, :350]
    assert inside.min() == inside.max() == 128          # sigmoid(0) everywhere, no seams
    assert (out[:, 350:] == 0).all()


def test_predict_map_edges_covered():
    shape = (130, 197)                                   # not multiples of the stride
    out = predict_map(Const(3.0), _reader, shape, np.ones(shape, bool), stride=48)
    assert (out > 0).all()


def test_predict_map_accepts_eighth_resolution_valid_and_reports_progress():
    shape = (256, 256)
    valid8 = np.zeros((32, 32), bool)
    valid8[:, :16] = True
    seen = []
    out = predict_map(Const(0.0), _reader, shape, valid8, stride=64, progress=lambda d, t: seen.append((d, t)))
    assert (out[:, :128] == 128).all() and (out[:, 128:] == 0).all()
    assert seen and seen[-1][0] == seen[-1][1]


def test_written_tif_converts(tmp_path):
    pred = (np.arange(300 * 400) % 251).astype(np.uint8).reshape(300, 400)
    write_prediction_tif(tmp_path / "prediction.tif", pred)
    _convert(tmp_path / "prediction.tif", tmp_path / "z")
    g = zarr.open_group(LocalStore(tmp_path / "z", read_only=True), mode="r")
    np.testing.assert_array_equal(np.asarray(g["0"][:]), pred)
