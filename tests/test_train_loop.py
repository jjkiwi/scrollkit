import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timesformer_pytorch")

from scrollkit.train.loop import fine_tune, masked_loss  # noqa: E402
from scrollkit.train.model import build_model, load_base  # noqa: E402
from scrollkit.train.patches import PatchIndex  # noqa: E402


def test_load_base_roundtrip(tmp_path):
    torch.manual_seed(0)
    m = build_model(tiny=True)
    sd = {f"backbone.{k}": v for k, v in m.backbone.state_dict().items()}
    path = tmp_path / "base.ckpt"
    torch.save({"state_dict": sd, "hyper_parameters": {"num_frames": 26}}, path)
    m2 = load_base(path, tiny=True)
    x = torch.rand(2, 26, 64, 64)
    m.eval(); m2.eval()
    assert m2(x).shape == (2, 1, 4, 4)
    assert torch.allclose(m(x), m2(x))


def test_load_base_rejects_wrong_checkpoint(tmp_path):
    path = tmp_path / "bad.ckpt"
    torch.save({"state_dict": {"encoder.w": torch.zeros(1)}}, path)
    with pytest.raises(ValueError, match="backbone"):
        load_base(path, tiny=True)


def test_masked_loss_ignores_unweighted_cells():
    t = torch.zeros(1, 1, 4, 4)
    w = torch.zeros(1, 1, 4, 4)
    w[..., 0, 0] = 1
    a = torch.zeros(1, 1, 4, 4)
    b = a.clone()
    b[..., 3, 3] = 9.0
    assert masked_loss(a, t, w).item() == pytest.approx(masked_loss(b, t, w).item())
    assert masked_loss(a, t, torch.zeros_like(w)).item() == 0.0


def _synthetic(h=640, w=640):
    ink = np.zeros((h, w), np.uint8)
    notink = np.zeros_like(ink)
    for i, y in enumerate(range(40, h - 80, 96)):       # alternating bright ink / dark papyrus strokes
        (ink if i % 2 == 0 else notink)[y:y + 40, 40:w - 40] = 255
    vol = np.full((33, h, w), 60, np.uint8)
    vol[:, ink > 0] = 180

    def reader(y, x, shift=0):
        return vol[3 + shift:29 + shift, y:y + 64, x:x + 64], ink[y:y + 64, x:x + 64], notink[y:y + 64, x:x + 64]

    return ink, notink, reader


def _frozen():
    """A clock that stands still: these tests are about learning, however slow the computer is."""
    return 0.0


def test_fine_tune_learns_synthetic_ink():
    torch.manual_seed(0)
    ink, notink, reader = _synthetic()
    idx = PatchIndex.build(ink, notink, np.ones_like(ink), val_fraction=0.3, seed=0)
    assert len(idx.val)
    rep = fine_tune(build_model(tiny=True), reader, idx, budget_s=120, lr=1e-3, epochs=4, batch=16, device="cpu",
                    clock=_frozen)
    assert rep.epochs_done == 4 and not rep.stopped_by_budget and not rep.one_class
    assert rep.val_f1 is not None and rep.val_f1 > 0.8
    assert len(rep.history) == 4


def test_fine_tune_stops_on_budget():
    ink, notink, reader = _synthetic()
    idx = PatchIndex.build(ink, notink, np.ones_like(ink))
    steps = -(-len(idx.train) // 8)
    now = iter(range(10_000))                            # every look at the clock is one second later
    # one look per step and one at the end of the epoch: the budget ends two steps into the second epoch
    rep = fine_tune(build_model(tiny=True), reader, idx, budget_s=steps + 3, lr=1e-3, epochs=5, batch=8, device="cpu",
                    clock=lambda: float(next(now)))
    assert rep.stopped_by_budget and rep.epochs_done == 1 and len(rep.history) == 1
    assert next(now) == steps + 5


def test_fine_tune_one_class_runs_and_flags():
    ink, _, reader = _synthetic()
    idx = PatchIndex.build(ink, np.zeros_like(ink), np.ones_like(ink))
    rep = fine_tune(build_model(tiny=True), reader, idx, budget_s=60, lr=1e-3, epochs=1, batch=8, device="cpu",
                    clock=_frozen)
    assert rep.one_class and rep.epochs_done == 1


def test_load_base_survives_unimportable_classes_in_checkpoint(tmp_path):
    """Real Lightning checkpoints also pickle callbacks/hyper-parameters whose classes may not import."""
    import sys
    import types

    mod = types.ModuleType("lightning_only_here")

    class Callback:
        pass

    Callback.__module__, Callback.__qualname__ = "lightning_only_here", "Callback"
    mod.Callback = Callback
    sys.modules["lightning_only_here"] = mod
    m = build_model(tiny=True)
    path = tmp_path / "x.ckpt"
    torch.save({"state_dict": {f"backbone.{k}": v for k, v in m.backbone.state_dict().items()},
                "callbacks": {"cb": Callback()}}, path)
    del sys.modules["lightning_only_here"]
    m2 = load_base(path, tiny=True)
    k = next(iter(m.backbone.state_dict()))
    assert torch.equal(m.backbone.state_dict()[k], m2.backbone.state_dict()[k])
